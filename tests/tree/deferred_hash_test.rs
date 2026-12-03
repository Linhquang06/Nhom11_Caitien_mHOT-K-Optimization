//! Deferred Hashing Correctness Tests
//!
//! Verify that Deferred mode produces the same root hash as Immediate mode
//!
//! Note: Immediate mode tests require the `immediate` feature to be enabled

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HOTTree, HashingMode};
use std::sync::Arc;

#[path = "../common/mod.rs"]
mod common;

#[cfg(feature = "immediate")]
use common::sample_data::get_random_keys;
use common::sample_data::get_sequential_keys;

/// Helper Functions：Create test tree with immediate hashing mode (requires `immediate` feature)
#[cfg(feature = "immediate")]
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::new(db, 0)
}

/// Helper Functions：Create test tree with deferred hashing mode
fn create_deferred_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

// ============================================================================
// Mode Configuration Tests
// ============================================================================

/// Test: default mode is Immediate (requires `immediate` feature)
#[cfg(feature = "immediate")]
#[test]
fn test_mode_immediate_default() {
    let tree = create_test_tree();
    assert_eq!(tree.mode(), HashingMode::Immediate);
}

/// Test: explicit Deferred mode
#[test]
fn test_mode_deferred_explicit() {
    let tree = create_deferred_tree();
    assert_eq!(tree.mode(), HashingMode::Deferred);
}

/// Test: unified API - Immediate mode (requires `immediate` feature)
#[cfg(feature = "immediate")]
#[test]
fn test_unified_api_immediate() {
    let mut tree = create_test_tree();

    tree.insert(&[1u8; 32], b"v".to_vec()).unwrap();
    tree.commit_pending().unwrap(); // no-op for immediate

    assert!(tree.lookup(&[1u8; 32]).unwrap().is_some());
}

/// Test: unified API - Deferred mode
#[test]
fn test_unified_api_deferred() {
    let mut tree = create_deferred_tree();

    tree.insert(&[1u8; 32], b"v".to_vec()).unwrap();
    tree.commit_pending().unwrap();

    assert!(tree.lookup(&[1u8; 32]).unwrap().is_some());
}

// ============================================================================
// Correctness Tests: Immediate vs Deferred produce same results
// (requires `immediate` feature)
// ============================================================================

/// Test: single key insert - immediate vs deferred hashing produce same root
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_matches_immediate_single() {
    let key = [1u8; 32];
    let value = b"test_value".to_vec();

    // Immediate hash
    let mut tree1 = create_test_tree();
    tree1.insert(&key, value.clone()).unwrap();
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    tree2.insert(&key, value).unwrap();
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "Single key: immediate and deferred should produce same root"
    );
}

/// Test: batch insert multiple keys - 100 keys
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_matches_immediate_batch_100() {
    let keys = get_sequential_keys(100);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "100 keys: immediate and deferred should produce same root"
    );
}

/// Test: batch insert multiple keys - 1000 keys
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_matches_immediate_batch_1000() {
    let keys = get_sequential_keys(1000);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "1000 keys: immediate and deferred should produce same root"
    );
}

/// Test: batch insert random keys
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_matches_immediate_random() {
    let keys = get_random_keys(500, 42);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "Random keys: immediate and deferred should produce same root"
    );
}

/// Test: deferred mode allows reading data before commit
#[test]
fn test_deferred_read_before_commit() {
    let mut tree = create_deferred_tree();

    // Insert multiple keys
    let keys = get_sequential_keys(10);
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }

    // Should be able to read before commit
    for (i, key) in keys.iter().enumerate() {
        let result = tree.lookup(key).unwrap();
        assert!(
            result.is_some(),
            "Key {} should be readable before commit",
            i
        );
        assert_eq!(result.unwrap(), format!("value_{}", i).into_bytes());
    }

    // Should also be able to read after commit
    tree.commit_pending().unwrap();
    for (i, key) in keys.iter().enumerate() {
        let result = tree.lookup(key).unwrap();
        assert!(
            result.is_some(),
            "Key {} should be readable after commit",
            i
        );
    }
}

/// Test: commit_pending works correctly with rayon enabled
#[cfg(feature = "parallel-commit")]
#[test]
fn test_commit_pending_with_rayon() {
    let keys = get_sequential_keys(500);

    let mut tree = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root = tree.commit_pending().unwrap();

    // Verify root exists
    assert!(root.is_some(), "Should have a root after commit");

    // Verify all keys can be found
    for (i, key) in keys.iter().enumerate() {
        let value = tree.lookup(key).unwrap();
        assert_eq!(value, Some(format!("v{}", i).into_bytes()));
    }
}

/// Test: multiple commit_pending calls
#[cfg(feature = "immediate")]
#[test]
fn test_multiple_commits() {
    let keys = get_sequential_keys(100);

    // Control group
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Batch commit (using Deferred mode)
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().take(25).enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree2.commit_pending().unwrap();

    for (i, key) in keys.iter().skip(25).take(25).enumerate() {
        tree2
            .insert(key, format!("v{}", i + 25).into_bytes())
            .unwrap();
    }
    tree2.commit_pending().unwrap();

    for (i, key) in keys.iter().skip(50).take(25).enumerate() {
        tree2
            .insert(key, format!("v{}", i + 50).into_bytes())
            .unwrap();
    }
    tree2.commit_pending().unwrap();

    for (i, key) in keys.iter().skip(75).enumerate() {
        tree2
            .insert(key, format!("v{}", i + 75).into_bytes())
            .unwrap();
    }
    tree2.commit_pending().unwrap();

    let root2 = tree2.root_id().cloned();

    assert_eq!(
        root1, root2,
        "Multiple commits should produce same final root"
    );
}

/// Test: large batch insert triggers overflow
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_with_overflow() {
    // 10000 keys will definitely trigger multiple overflows
    let keys = get_sequential_keys(10000);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "10000 keys with overflow: should produce same root"
    );
}

/// Test: single node overflow boundary (33 keys trigger first overflow)
#[cfg(feature = "immediate")]
#[test]
fn test_overflow_single_node_boundary() {
    // 33 keys: HOT node max 32 entries, 33rd triggers overflow
    let keys = get_sequential_keys(33);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "33 keys (single overflow): should produce same root"
    );
}

/// Test: multi-level Parent Pull Up (1000 keys trigger recursive overflow)
#[cfg(feature = "immediate")]
#[test]
fn test_overflow_multilevel_parent_pullup() {
    // 1000 keys: Enough to trigger multi-level recursive Parent Pull Up
    let keys = get_sequential_keys(1000);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "1000 keys (multi-level overflow): should produce same root"
    );
}

/// Test: mixed distribution scenario (complex interaction of sparse + dense keys)
/// Verify deferred mode correctness under complex tree structure
#[cfg(feature = "immediate")]
#[test]
fn test_overflow_mixed_distribution() {
    // Mixed distribution: sparse keys + dense common prefix keys create complex tree structure
    let mut keys = Vec::new();

    // Phase 1: Sparse keys establish tree structure
    for i in 0u64..50 {
        let mut key = [0u8; 32];
        key[0] = (i * 5) as u8; // Sparse distribution in first byte
        keys.push(key);
    }

    // Phase 2: Dense common prefix keys trigger deep overflow
    for i in 0u64..100 {
        let mut key = [0xFFu8; 32]; // Different prefix
        let bytes = i.to_be_bytes();
        key[24..32].copy_from_slice(&bytes);
        keys.push(key);
    }

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "Height gap scenario: should produce same root"
    );
}

// ============================================================================
// Edge Case Tests
// ============================================================================

/// Test: commit_pending on empty tree
#[test]
fn test_empty_tree_commit() {
    let mut tree = create_deferred_tree();
    let result = tree.commit_pending().unwrap();
    assert!(result.is_none(), "Empty tree commit should return None");
}

/// Test: immediate commit after single key
#[cfg(feature = "immediate")]
#[test]
fn test_single_key_immediate_commit() {
    let key = [42u8; 32];

    let mut tree1 = create_test_tree();
    tree1.insert(&key, b"v".to_vec()).unwrap();
    let root1 = tree1.root_id().cloned();

    let mut tree2 = create_deferred_tree();
    tree2.insert(&key, b"v".to_vec()).unwrap();
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(root1, root2);
}

/// Test: reverse order insertion
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_reverse_order() {
    let keys = get_sequential_keys(500);

    // Immediate hash (reverse order)
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().rev().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash (reverse order)
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().rev().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "Reverse order insertion should produce same root"
    );
}

/// Test: alternating insertion (evens first, odds second)
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_alternating_order() {
    let keys = get_sequential_keys(500);

    // Immediate hash
    let mut tree1 = create_test_tree();
    for i in (0..500).step_by(2) {
        tree1
            .insert(&keys[i], format!("v{}", i).into_bytes())
            .unwrap();
    }
    for i in (1..500).step_by(2) {
        tree1
            .insert(&keys[i], format!("v{}", i).into_bytes())
            .unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for i in (0..500).step_by(2) {
        tree2
            .insert(&keys[i], format!("v{}", i).into_bytes())
            .unwrap();
    }
    for i in (1..500).step_by(2) {
        tree2
            .insert(&keys[i], format!("v{}", i).into_bytes())
            .unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(
        root1, root2,
        "Alternating order insertion should produce same root"
    );
}

/// Test: keys with common prefix (trigger specific overflow pattern)
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_common_prefix_keys() {
    // Generate keys with common prefix
    let mut keys = Vec::new();
    for i in 0u64..200 {
        let mut key = [0xAAu8; 32]; // Common prefix
        let bytes = i.to_be_bytes();
        key[24..32].copy_from_slice(&bytes); // Only last 8 bytes differ
        keys.push(key);
    }

    // Immediate hash
    let mut tree1 = create_test_tree();
    for (i, key) in keys.iter().enumerate() {
        tree1.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root1 = tree1.root_id().cloned();

    // Deferred hash
    let mut tree2 = create_deferred_tree();
    for (i, key) in keys.iter().enumerate() {
        tree2.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    let root2 = tree2.commit_pending().unwrap();

    assert_eq!(root1, root2, "Common prefix keys should produce same root");
}

/// Test: interleaved insert and lookup
#[test]
fn test_deferred_interleaved_insert_lookup() {
    let keys = get_sequential_keys(100);
    let mut tree = create_deferred_tree();

    for (i, key) in keys.iter().enumerate() {
        // Insert
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();

        // Immediately query just-inserted key
        let result = tree.lookup(key).unwrap();
        assert!(
            result.is_some(),
            "Key {} should be found immediately after insert",
            i
        );
        assert_eq!(result.unwrap(), format!("v{}", i).into_bytes());

        // Query previously inserted keys
        for (j, prev_key) in keys.iter().take(i).enumerate() {
            let result = tree.lookup(prev_key).unwrap();
            assert!(
                result.is_some(),
                "Previous key {} should still exist after inserting key {}",
                j,
                i
            );
        }
    }

    // Verify after commit
    tree.commit_pending().unwrap();
    for (i, key) in keys.iter().enumerate() {
        let result = tree.lookup(key).unwrap();
        assert!(result.is_some(), "Key {} should exist after commit", i);
    }
}

/// Test: lookup nonexistent key
#[test]
fn test_deferred_lookup_nonexistent() {
    let keys = get_sequential_keys(50);
    let mut tree = create_deferred_tree();

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }

    // Query nonexistent key
    let nonexistent = [0xFFu8; 32];
    let result = tree.lookup(&nonexistent).unwrap();
    assert!(result.is_none(), "Nonexistent key should return None");

    // Query again after commit
    tree.commit_pending().unwrap();
    let result = tree.lookup(&nonexistent).unwrap();
    assert!(
        result.is_none(),
        "Nonexistent key should still return None after commit"
    );
}

/// Test: value update (same key multiple inserts)
#[cfg(feature = "immediate")]
#[test]
fn test_deferred_value_update() {
    let key = [1u8; 32];

    // Immediate hash: insert then update
    let mut tree1 = create_test_tree();
    tree1.insert(&key, b"first".to_vec()).unwrap();
    tree1.insert(&key, b"second".to_vec()).unwrap();
    let root1 = tree1.root_id().cloned();
    let value1 = tree1.lookup(&key).unwrap();

    // Deferred hash: insert then update
    let mut tree2 = create_deferred_tree();
    tree2.insert(&key, b"first".to_vec()).unwrap();
    tree2.insert(&key, b"second".to_vec()).unwrap();
    let root2 = tree2.commit_pending().unwrap();
    let value2 = tree2.lookup(&key).unwrap();

    // Both modes should behave consistently
    assert_eq!(root1, root2, "Value update should produce same root");
    assert_eq!(value1, value2, "Value should be the same after update");
}

// ============================================================================
// Tree Height Debug Tests
// ============================================================================

/// Debug: Check tree height issue
#[test]
fn debug_tree_height_issue() {
    use tiny_keccak::{Hasher, Keccak};

    let mut tree = create_deferred_tree();

    // Test with 10k keys insert
    let num_keys: u64 = 10_000;

    for i in 0..num_keys {
        let mut hasher = Keccak::v256();
        hasher.update(&i.to_be_bytes());
        let mut key = [0u8; 32];
        hasher.finalize(&mut key);

        tree.insert(&key, vec![i as u8]).unwrap();

        // Check every 1000 keys
        if (i + 1) % 1000 == 0 {
            // Get root node height
            if let Some(ref root_ref) = tree.root_ref {
                match root_ref {
                    persistent_hot::node::NodeRef::Temp(tid) => {
                        if let Some(node) = tree.get_pending_node(*tid) {
                            println!(
                                "After {} keys: root height = {}, pending_nodes = {}",
                                i + 1,
                                node.height,
                                tree.pending_nodes.len()
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Commit and check final height
    let root_id = tree.commit_pending().unwrap();
    if let Some(id) = root_id {
        if !id.is_leaf() {
            let node = tree.get_node(&id).unwrap().unwrap();
            println!(
                "Final tree after {} keys: root height = {}",
                num_keys, node.height
            );
        }
    }

    // Use collect_leaf_depths to check actual tree height
    let depths = tree.collect_leaf_depths().unwrap();
    let max_depth = depths
        .iter()
        .enumerate()
        .filter(|(_, &count)| count > 0)
        .map(|(depth, _)| depth)
        .max()
        .unwrap_or(0);
    println!("Max leaf depth: {}", max_depth);
}
