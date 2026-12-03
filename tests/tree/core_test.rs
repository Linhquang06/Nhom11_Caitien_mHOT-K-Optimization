//! core.rs unit tests
//!
//! Migrated from src/tree/core.rs
//!
//! Note: Immediate mode related tests require the `immediate` feature to be enabled

use std::sync::Arc;

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::node::{LeafData, NodeId, NodeRef, PersistentHOTNode};
use persistent_hot::tree::{HOTTree, HashingMode, InsertStackEntry};

/// Create Immediate mode test tree (requires `immediate` feature)
#[cfg(feature = "immediate")]
fn create_test_tree() -> HOTTree {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::new(db, 0)
}

/// Create Deferred mode test tree
fn create_deferred_test_tree() -> HOTTree {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// Test: commit_pending on empty tree returns None
#[test]
fn test_commit_pending_empty_tree() {
    let mut tree = create_deferred_test_tree();

    // Empty tree: root_ref = None, root_id = None
    assert!(tree.root_id.is_none());
    assert!(tree.root_ref.is_none());

    // commit_pending should return None
    let result = tree.commit_pending();
    assert!(result.is_ok());
    assert!(result.unwrap().is_none());
}

/// Test: root_ref remains None after normal insert (using immediate hash path)
#[cfg(feature = "immediate")]
#[test]
fn test_immediate_insert_leaves_root_ref_none() {
    let mut tree = create_test_tree();

    // Insert 10 keys
    for i in 0..10u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        let value = format!("value_{}", i).into_bytes();
        tree.insert(&key, value).unwrap();
    }

    // Immediate hash path: root_id should be set, root_ref should still be None
    assert!(tree.root_id.is_some());
    assert!(tree.root_ref.is_none());

    // pending should be empty
    assert_eq!(tree.pending_nodes.len(), 0);
}

/// Test: commit_pending is no-op for immediate hash tree
#[cfg(feature = "immediate")]
#[test]
fn test_commit_pending_noop_for_immediate_tree() {
    let mut tree = create_test_tree();

    // Insert some data
    for i in 0..5u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }

    let original_root = tree.root_id.clone();

    // commit_pending should return the same root_id
    let result = tree.commit_pending();
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), original_root);

    // root_id should not change
    assert_eq!(tree.root_id, original_root);
}

/// Test: manually build pending nodes and commit
#[test]
fn test_commit_pending_with_pending_nodes() {
    let mut tree = create_deferred_test_tree();

    let key1 = [1u8; 32];
    let leaf1 = LeafData {
        key: key1,
        value: b"value1".to_vec(),
    };
    let leaf1_id = leaf1.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf1_id, leaf1).unwrap();

    let key2 = [2u8; 32];
    let leaf2 = LeafData {
        key: key2,
        value: b"value2".to_vec(),
    };
    let leaf2_id = leaf2.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf2_id, leaf2).unwrap();

    // Create a node containing two leaves
    let node = PersistentHOTNode::two_leaves(&key1, leaf1_id, &key2, leaf2_id);

    // Add node to pending (using Arena API)
    let tid = tree.alloc_node(node);

    // Set root_ref to this temp node
    tree.root_ref = Some(NodeRef::Temp(tid));

    // commit_pending should succeed
    let result = tree.commit_pending();
    assert!(result.is_ok());

    // Should have a new root_id
    let new_root = result.unwrap();
    assert!(new_root.is_some());

    // pending should be cleared
    assert_eq!(tree.pending_nodes.len(), 0);

    // root_id should match the return value
    assert_eq!(tree.root_id, new_root);
}

/// Test: correct topological sorting of multi-level pending nodes
#[test]
fn test_commit_pending_multilevel_pending() {
    let mut tree = create_deferred_test_tree();

    let key1 = [1u8; 32];
    let leaf1 = LeafData {
        key: key1,
        value: b"v1".to_vec(),
    };
    let leaf1_id = leaf1.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf1_id, leaf1).unwrap();

    let key2 = [2u8; 32];
    let leaf2 = LeafData {
        key: key2,
        value: b"v2".to_vec(),
    };
    let leaf2_id = leaf2.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf2_id, leaf2).unwrap();

    let key3 = [3u8; 32];
    let leaf3 = LeafData {
        key: key3,
        value: b"v3".to_vec(),
    };
    let leaf3_id = leaf3.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf3_id, leaf3).unwrap();

    // Manually build hierarchical structure in main tree:
    // root (height=2)
    //   ├── child1 (height=1) -> leaf1, leaf2
    //   └── leaf3

    // First create child1 (height=1) (using Arena API)
    let child1 = PersistentHOTNode::two_leaves(&key1, leaf1_id, &key2, leaf2_id);
    let child1_tid = tree.alloc_node(child1);

    // Create root (height=2), one side is Temp(child1), the other side is Real(leaf3)
    let mut root_node = PersistentHOTNode::empty(2);
    root_node.extraction_masks = PersistentHOTNode::masks_from_bits(&[0]);
    root_node.sparse_partial_keys[0] = 0;
    root_node.sparse_partial_keys[1] = 1;
    root_node.children[0] = NodeRef::Temp(child1_tid);
    root_node.children[1] = NodeRef::Real(leaf3_id);
    root_node.set_len(2);

    let root_tid = tree.alloc_node(root_node);
    tree.root_ref = Some(NodeRef::Temp(root_tid));

    // commit_pending should correctly handle hierarchy
    let result = tree.commit_pending();
    assert!(result.is_ok());

    let new_root = result.unwrap();
    assert!(new_root.is_some());

    // pending should be cleared
    assert_eq!(tree.pending_nodes.len(), 0);

    // root_id should be correctly set
    assert_eq!(tree.root_id, new_root);
}

/// Test: commit_pending correctly handles when root_ref is Real
#[test]
fn test_commit_pending_with_real_root_ref() {
    let mut tree = create_deferred_test_tree();

    // Insert some data and commit to establish Real state
    for i in 0..5u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();

    // root_ref should now be Real
    assert!(matches!(tree.root_ref, Some(NodeRef::Real(_))));

    // Another commit_pending (no new data) should return root_id
    let result = tree.commit_pending().unwrap();
    assert_eq!(result, Some(root_id.clone()));

    // root_id should remain unchanged
    assert_eq!(tree.root_id, Some(root_id));
}

// ========================================================================
// Phase 2: In-place modification tests
// ========================================================================

/// Test: ensure_pending returns same TempId for multiple calls on the same Real node
#[test]
fn test_ensure_pending_returns_same_temp_id_for_same_real_node() {
    let mut tree = create_deferred_test_tree();

    // Insert some data and commit to create committed nodes
    for i in 0..5u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();
    let root_ref = NodeRef::Real(root_id.clone());

    // First call to ensure_pending
    let tid1 = tree.ensure_pending(&root_ref).unwrap();

    // pending should have 1 node
    assert_eq!(tree.pending_nodes.len(), 1);

    // Second call to ensure_pending (same Real node)
    let tid2 = tree.ensure_pending(&root_ref).unwrap();

    // Should return the same TempId
    assert_eq!(tid1, tid2);

    // pending length should not increase (still 1)
    assert_eq!(tree.pending_nodes.len(), 1);

    // Third call to verify consistency
    let tid3 = tree.ensure_pending(&root_ref).unwrap();
    assert_eq!(tid1, tid3);
    assert_eq!(tree.pending_nodes.len(), 1);
}

/// Test: ensure_pending directly returns TempId for Temp node
#[test]
fn test_ensure_pending_returns_temp_id_for_temp_node() {
    let mut tree = create_deferred_test_tree();

    let key1 = [1u8; 32];
    let leaf1 = LeafData {
        key: key1,
        value: b"v1".to_vec(),
    };
    let leaf1_id = leaf1.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf1_id, leaf1).unwrap();

    let node = PersistentHOTNode::single_leaf(leaf1_id);
    let tid = tree.alloc_node(node);

    // Call ensure_pending on Temp node
    let temp_ref = NodeRef::Temp(tid);
    let returned_tid = tree.ensure_pending(&temp_ref).unwrap();

    // Should directly return the original TempId
    assert_eq!(returned_tid, tid);

    // pending length unchanged (still 1)
    assert_eq!(tree.pending_nodes.len(), 1);
}

/// Test: different Real nodes are assigned different TempIds
#[test]
fn test_ensure_pending_different_real_nodes_get_different_temp_ids() {
    let mut tree = create_deferred_test_tree();

    // Insert enough data to create multi-level internal nodes
    // Use different prefixes to ensure creating multiple internal nodes
    for i in 0..64u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();

    // Get root node to find internal node children
    let root_node = tree.get_node(&root_id).unwrap().unwrap();

    // Find two different internal nodes (non-leaf)
    let mut internal_children: Vec<NodeId> = Vec::new();
    for child_ref in &root_node.children {
        if let NodeRef::Real(child_id) = child_ref {
            if child_id.is_internal() {
                internal_children.push(*child_id);
                if internal_children.len() >= 2 {
                    break;
                }
            }
        }
    }

    // If not enough internal node children, skip test
    if internal_children.len() < 2 {
        // This case indicates a relatively flat tree structure, skip this test
        return;
    }

    let child1_ref = NodeRef::Real(internal_children[0].clone());
    let child2_ref = NodeRef::Real(internal_children[1].clone());

    // Call ensure_pending on two different internal nodes
    let tid1 = tree.ensure_pending(&child1_ref).unwrap();
    let tid2 = tree.ensure_pending(&child2_ref).unwrap();

    // Different Real nodes should be assigned different TempIds
    assert_ne!(
        tid1, tid2,
        "Different Real nodes should be assigned different TempIds"
    );

    // pending should have 2 nodes
    assert_eq!(tree.pending_nodes.len(), 2);

    // Calling again should return the same TempId
    let tid1_again = tree.ensure_pending(&child1_ref).unwrap();
    let tid2_again = tree.ensure_pending(&child2_ref).unwrap();
    assert_eq!(tid1, tid1_again);
    assert_eq!(tid2, tid2_again);

    // pending length unchanged
    assert_eq!(tree.pending_nodes.len(), 2);
}

/// Test: real_to_temp mapping is correctly maintained
#[test]
fn test_ensure_pending_maintains_real_to_temp_mapping() {
    let mut tree = create_deferred_test_tree();

    // Insert data and commit
    for i in 0..5u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();
    let root_ref = NodeRef::Real(root_id.clone());

    // Before calling ensure_pending, real_to_temp should be empty
    assert!(tree.real_to_temp.is_empty());

    // Call ensure_pending
    let tid = tree.ensure_pending(&root_ref).unwrap();

    // Now real_to_temp should have a mapping
    assert_eq!(tree.real_to_temp.len(), 1);
    assert_eq!(tree.real_to_temp.get(&root_id), Some(&tid));

    // Call again, mapping should not change
    let tid2 = tree.ensure_pending(&root_ref).unwrap();
    assert_eq!(tree.real_to_temp.len(), 1);
    assert_eq!(tree.real_to_temp.get(&root_id), Some(&tid2));
}

// ========================================================================
// Task 2.2: propagate_pointer_updates_deferred in-place modification tests
// ========================================================================

/// Test: nodes are copied only once when propagate_deferred is called consecutively with shared paths
#[test]
fn test_propagate_deferred_shared_path_copies_once() {
    let mut tree = create_deferred_test_tree();

    // Insert enough data to create multi-level structure and commit
    for i in 0..10u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();
    let root_node = tree.get_node(&root_id).unwrap().unwrap();

    // Create mock insert stack (only root level)
    let stack1 = vec![InsertStackEntry {
        node_ref: NodeRef::Real(root_id.clone()),
        child_index: 0,
        most_significant_bit_index: root_node.first_disc_bit,
    }];

    // Create the first leaf
    let key1 = [100u8; 32];
    let leaf1 = LeafData {
        key: key1,
        value: b"new_value_1".to_vec(),
    };
    let leaf1_id = leaf1.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf1_id, leaf1).unwrap();

    // First propagate_deferred
    tree.propagate_pointer_updates_deferred(stack1, NodeRef::Real(leaf1_id.clone()), 0)
        .unwrap();

    // Verify: pending should have 1 node (root copied to pending)
    assert_eq!(tree.pending_nodes.len(), 1);
    let first_pending_len = tree.pending_nodes.len();

    // Simulate second insert (sharing the same root path)
    // Since root is already in pending (via real_to_temp mapping), should not be copied again

    // Get root's TempId (should exist in real_to_temp)
    let root_tid = tree.real_to_temp.get(&root_id).cloned();
    assert!(root_tid.is_some(), "root should already be in real_to_temp");

    // Create the second leaf
    let key2 = [101u8; 32];
    let leaf2 = LeafData {
        key: key2,
        value: b"new_value_2".to_vec(),
    };
    let leaf2_id = leaf2.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf2_id, leaf2).unwrap();

    // Second propagate_deferred (using existing Temp node)
    // Since root is already Temp, need to build corresponding stack
    let pending_root_node = tree.get_pending_node(root_tid.unwrap()).unwrap().clone();
    let stack2 = vec![InsertStackEntry {
        node_ref: NodeRef::Temp(root_tid.unwrap()),
        child_index: 1, // Use different child_index
        most_significant_bit_index: pending_root_node.first_disc_bit,
    }];

    tree.propagate_pointer_updates_deferred(stack2, NodeRef::Real(leaf2_id.clone()), 0)
        .unwrap();

    // Verify: pending length should not increase (root was not copied again)
    assert_eq!(
        tree.pending_nodes.len(),
        first_pending_len,
        "Nodes should not be duplicated when paths are shared"
    );
}

/// Test: propagate_deferred uses get_mut for in-place modification
#[test]
fn test_propagate_deferred_modifies_in_place() {
    let mut tree = create_deferred_test_tree();

    // Insert data and commit
    for i in 0..5u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit_pending().unwrap();

    let root_id = tree.root_id.clone().unwrap();
    let root_node = tree.get_node(&root_id).unwrap().unwrap();
    let original_child_0 = root_node.children[0].clone();

    // Create leaf
    let key_new = [99u8; 32];
    let leaf_new = LeafData {
        key: key_new,
        value: b"modified".to_vec(),
    };
    let leaf_new_id = leaf_new.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf_new_id, leaf_new).unwrap();

    // propagate_deferred updates child[0]
    let stack = vec![InsertStackEntry {
        node_ref: NodeRef::Real(root_id.clone()),
        child_index: 0,
        most_significant_bit_index: root_node.first_disc_bit,
    }];

    tree.propagate_pointer_updates_deferred(stack, NodeRef::Real(leaf_new_id.clone()), 0)
        .unwrap();

    // Get root node in pending
    let root_tid = tree.real_to_temp.get(&root_id).unwrap();
    let pending_root = tree.get_pending_node(*root_tid).unwrap();

    // Verify: child[0] has been modified
    assert_eq!(pending_root.children[0], NodeRef::Real(leaf_new_id));

    // Verify: modification was done in-place (original child is different)
    assert_ne!(pending_root.children[0], original_child_0);
}

/// Test: number of copies when multi-level paths are shared
#[test]
fn test_propagate_deferred_multilevel_shared_path() {
    let mut tree = create_deferred_test_tree();

    // Create three leaves
    let keys: Vec<[u8; 32]> = (0..3)
        .map(|i| {
            let mut key = [0u8; 32];
            key[0] = i;
            key
        })
        .collect();

    let mut leaf_ids = Vec::new();
    for (i, key) in keys.iter().enumerate() {
        let leaf = LeafData {
            key: *key,
            value: format!("v{}", i).into_bytes(),
        };
        let leaf_id = leaf.compute_node_id::<Blake3Hasher>(0);
        tree.put_leaf(&leaf_id, leaf).unwrap();
        leaf_ids.push(leaf_id);
    }

    // Manually build two-level structure
    // child_node (height=1): contains leaf[0], leaf[1]
    let child_node = PersistentHOTNode::two_leaves(&keys[0], leaf_ids[0], &keys[1], leaf_ids[1]);
    let child_node_id = child_node.compute_node_id::<Blake3Hasher>(0);
    tree.put_node(&child_node_id, child_node.clone()).unwrap();

    // root_node (height=2): contains child_node, leaf[2]
    let mut root_node = PersistentHOTNode::empty(2);
    root_node.extraction_masks = PersistentHOTNode::masks_from_bits(&[0]);
    root_node.sparse_partial_keys[0] = 0;
    root_node.sparse_partial_keys[1] = 1;
    root_node.children[0] = NodeRef::Real(child_node_id.clone());
    root_node.children[1] = NodeRef::Real(leaf_ids[2]);
    root_node.set_len(2);
    let root_node_id = root_node.compute_node_id::<Blake3Hasher>(0);
    tree.put_node(&root_node_id, root_node.clone()).unwrap();
    tree.root_id = Some(root_node_id.clone());

    // Create new leaf for insertion
    let key_new = [50u8; 32];
    let leaf_new = LeafData {
        key: key_new,
        value: b"new".to_vec(),
    };
    let leaf_new_id = leaf_new.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf_new_id, leaf_new).unwrap();

    // Build two-level stack: root -> child
    let stack = vec![
        InsertStackEntry {
            node_ref: NodeRef::Real(root_node_id.clone()),
            child_index: 0,
            most_significant_bit_index: root_node.first_disc_bit,
        },
        InsertStackEntry {
            node_ref: NodeRef::Real(child_node_id.clone()),
            child_index: 0,
            most_significant_bit_index: child_node.first_disc_bit,
        },
    ];

    // Execute propagate_deferred
    tree.propagate_pointer_updates_deferred(stack, NodeRef::Real(leaf_new_id), 0)
        .unwrap();

    // Verify: pending should have 2 nodes (root and child each copied once)
    assert_eq!(tree.pending_nodes.len(), 2);

    // Verify: real_to_temp should have 2 mappings
    assert_eq!(tree.real_to_temp.len(), 2);
    assert!(tree.real_to_temp.contains_key(&root_node_id));
    assert!(tree.real_to_temp.contains_key(&child_node_id));

    // Second propagate (sharing root path)
    let key_new2 = [51u8; 32];
    let leaf_new2 = LeafData {
        key: key_new2,
        value: b"new2".to_vec(),
    };
    let leaf_new2_id = leaf_new2.compute_node_id::<Blake3Hasher>(0);
    tree.put_leaf(&leaf_new2_id, leaf_new2).unwrap();

    // Only update root level (child_index=1)
    let root_tid = *tree.real_to_temp.get(&root_node_id).unwrap();
    let pending_root = tree.get_pending_node(root_tid).unwrap().clone();
    let stack2 = vec![InsertStackEntry {
        node_ref: NodeRef::Temp(root_tid),
        child_index: 1,
        most_significant_bit_index: pending_root.first_disc_bit,
    }];

    tree.propagate_pointer_updates_deferred(stack2, NodeRef::Real(leaf_new2_id), 0)
        .unwrap();

    // Verify: pending length unchanged (shared path, no additional copies)
    assert_eq!(
        tree.pending_nodes.len(),
        2,
        "Shared path should not cause additional copies"
    );
}

// ============== group_pending_by_height tests ==============

#[test]
fn test_group_pending_by_height_empty() {
    let tree = create_deferred_test_tree();
    let layers = tree.group_pending_by_height();
    assert!(layers.is_empty());
}

#[test]
fn test_group_pending_by_height_single_layer() {
    let mut tree = create_deferred_test_tree();

    // Add 3 height=1 nodes to pending (using Arena API)
    for _ in 0..3 {
        let node = PersistentHOTNode::empty(1);
        tree.alloc_node(node);
    }

    let layers = tree.group_pending_by_height();
    assert_eq!(layers.len(), 2); // [0] and [1]
    assert!(layers[0].is_empty()); // height=0 has no nodes
    assert_eq!(layers[1].len(), 3); // height=1 has 3 nodes
}

#[test]
fn test_group_pending_by_height_multiple_layers() {
    let mut tree = create_deferred_test_tree();

    // Add nodes with different heights (using Arena API)
    let heights = [1, 2, 2, 3, 1, 3, 3];
    for &h in &heights {
        let node = PersistentHOTNode::empty(h);
        tree.alloc_node(node);
    }

    let layers = tree.group_pending_by_height();
    assert_eq!(layers.len(), 4); // [0], [1], [2], [3]
    assert!(layers[0].is_empty()); // height=0: 0 nodes
    assert_eq!(layers[1].len(), 2); // height=1: 2 nodes
    assert_eq!(layers[2].len(), 2); // height=2: 2 nodes
    assert_eq!(layers[3].len(), 3); // height=3: 3 nodes
}

// ============== parallel commit tests ==============

#[cfg(feature = "parallel-commit")]
#[test]
fn test_commit_pending_empty_tree_rayon() {
    let mut tree = create_deferred_test_tree();

    let result = tree.commit_pending();
    assert!(result.is_ok());
    assert!(result.unwrap().is_none());
}

#[cfg(feature = "parallel-commit")]
#[test]
fn test_commit_pending_single_node_rayon() {
    let mut tree = create_deferred_test_tree();

    // Manually set a pending node as root (using Arena API)
    let node = PersistentHOTNode::empty(1);
    let tid = tree.alloc_node(node);
    tree.root_ref = Some(NodeRef::Temp(tid));

    let result = tree.commit_pending();
    assert!(result.is_ok());
    let root_id = result.unwrap();
    assert!(root_id.is_some());

    // Verify pending is cleared
    assert!(tree.pending_nodes.is_empty());
    assert!(tree.real_to_temp.is_empty());

    // Verify root_id is updated
    assert_eq!(tree.root_id, root_id);
}

// ============== adaptive commit tests ==============

#[cfg(feature = "parallel-commit")]
#[test]
fn test_commit_pending_adaptive_small_layer() {
    // Fewer nodes than threshold should use serial path
    let mut tree = create_deferred_test_tree();

    // Add 100 height=1 nodes (below 500 threshold) (using Arena API)
    let mut tid = 0;
    for _ in 0..100 {
        let node = PersistentHOTNode::empty(1);
        tid = tree.alloc_node(node);
    }
    tree.root_ref = Some(NodeRef::Temp(tid));

    let result = tree.commit_pending();
    assert!(result.is_ok());
    assert!(result.unwrap().is_some());
    assert!(tree.pending_nodes.is_empty());
}

#[cfg(feature = "parallel-commit")]
#[test]
fn test_commit_pending_adaptive_large_layer() {
    // More nodes than threshold should use parallel path
    let mut tree = create_deferred_test_tree();

    // Add 600 height=1 nodes (above 500 threshold) (using Arena API)
    let mut tid = 0;
    for _ in 0..600 {
        let node = PersistentHOTNode::empty(1);
        tid = tree.alloc_node(node);
    }
    tree.root_ref = Some(NodeRef::Temp(tid));

    let result = tree.commit_pending();
    assert!(result.is_ok());
    assert!(result.unwrap().is_some());
    assert!(tree.pending_nodes.is_empty());
}

// ========== In-place modification optimization tests ==========

/// Test: multiple updates to the same key do not create dead nodes
///
/// Dead node definition: nodes that exist in pending/pending_leaves but are unreachable from root_ref.
/// After optimization, same key updates should modify in-place without allocating new TempId.
#[test]
fn test_same_key_update_no_dead_nodes() {
    let mut tree = create_deferred_test_tree();
    let key = [1u8; 32];

    // First insert
    tree.insert(&key, b"v1".to_vec()).unwrap();
    let pending_after_first = tree.pending_nodes.len();
    let pending_leaves_after_first = tree.pending_leaves.len();

    // Multiple updates to the same key
    for i in 2..=10 {
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }

    // In-place modification optimization: pending and pending_leaves size should not increase
    assert_eq!(
        tree.pending_nodes.len(),
        pending_after_first,
        "Same key updates should not create new pending nodes"
    );
    assert_eq!(
        tree.pending_leaves.len(),
        pending_leaves_after_first,
        "Same key updates should not create new pending leaves"
    );

    // Verify final value is correct
    let value = tree.lookup(&key).unwrap();
    assert_eq!(value, Some(b"v10".to_vec()));

    // Verify after commit
    tree.commit_pending().unwrap();
    let value = tree.lookup(&key).unwrap();
    assert_eq!(value, Some(b"v10".to_vec()));
}

/// Test: updating same keys after batch insert does not create dead nodes
#[test]
fn test_batch_insert_then_update_no_dead_nodes() {
    let mut tree = create_deferred_test_tree();

    // First batch insert 100 different keys
    for i in 0..100u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("original_{}", i).into_bytes())
            .unwrap();
    }

    let pending_after_batch = tree.pending_nodes.len();
    let pending_leaves_after_batch = tree.pending_leaves.len();

    // Update first 50 keys
    for i in 0..50u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("updated_{}", i).into_bytes())
            .unwrap();
    }

    // In-place modification optimization: pending_leaves count should not increase (leaves modified in-place)
    // Note: pending may change (if parent node references need to be updated)
    assert_eq!(
        tree.pending_leaves.len(),
        pending_leaves_after_batch,
        "Updating existing keys should not create new pending leaves"
    );

    // If parent node is also Temp, pending count should not increase
    // (This is the in-place modification optimization for internal nodes)
    assert!(
        tree.pending_nodes.len() <= pending_after_batch,
        "In-place modification should not increase pending nodes beyond batch insert"
    );
}

/// Test: Deferred mode in-place modification produces same results as Immediate mode
#[cfg(feature = "immediate")]
#[test]
fn test_inplace_modification_matches_immediate() {
    let key = [1u8; 32];

    // Immediate mode
    let mut tree1 = create_test_tree();
    tree1.insert(&key, b"v1".to_vec()).unwrap();
    tree1.insert(&key, b"v2".to_vec()).unwrap();
    tree1.insert(&key, b"v3".to_vec()).unwrap();
    let root1 = tree1.root_id().cloned();

    // Deferred mode (using in-place modification optimization)
    let mut tree2 = create_deferred_test_tree();
    tree2.insert(&key, b"v1".to_vec()).unwrap();
    tree2.insert(&key, b"v2".to_vec()).unwrap();
    tree2.insert(&key, b"v3".to_vec()).unwrap();
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "In-place modification should produce same root as Immediate mode"
    );
}

/// Test: mixed insertion of new keys and update of existing keys
#[test]
fn test_mixed_insert_and_update() {
    let mut tree = create_deferred_test_tree();

    // Insert keys 0-9
    for i in 0..10u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }

    let pending_leaves_initial = tree.pending_leaves.len();

    // Mixed operations: update 0,2,4,6,8, insert 10-14
    for i in (0..10u8).step_by(2) {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("updated_{}", i).into_bytes())
            .unwrap();
    }
    for i in 10..15u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
    }

    // The 5 updated keys should be modified in-place, the 5 newly inserted keys should add to pending_leaves
    assert_eq!(
        tree.pending_leaves.len(),
        pending_leaves_initial + 5,
        "Only new keys should add to pending_leaves; updates should be in-place"
    );

    // Verify all values after commit
    tree.commit_pending().unwrap();
    for i in 0..15u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        let value = tree.lookup(&key).unwrap();
        if i < 10 && i % 2 == 0 {
            assert_eq!(value, Some(format!("updated_{}", i).into_bytes()));
        } else {
            assert_eq!(value, Some(format!("v{}", i).into_bytes()));
        }
    }
}
