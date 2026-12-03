//! DFS Traversal Order Tests
//!
//! Verify that HOT tree DFS traversal outputs leaves in lexicographic order

use std::sync::Arc;

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::node::{NodeId, NodeRef};
use persistent_hot::tree::{HOTTree, HashingMode};

/// Helper function: Create test tree (Deferred mode)
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// DFS traverse HOT tree, collect all leaf keys
///
/// Traverse in children array order (0..len())
fn dfs_collect_keys(tree: &HOTTree<Blake3Hasher>, node_id: &NodeId) -> Vec<[u8; 32]> {
    if node_id.is_leaf() {
        // Leaf node, directly get key
        let leaf = tree.get_leaf(node_id).unwrap().unwrap();
        return vec![leaf.key];
    }

    // Internal node, recursively traverse children
    let node = tree.get_node(node_id).unwrap().unwrap();
    let len = node.len();

    let mut keys = Vec::new();
    for i in 0..len {
        let child_ref = &node.children[i];
        match child_ref {
            NodeRef::Real(child_id) => {
                keys.extend(dfs_collect_keys(tree, child_id));
            }
            NodeRef::Temp(_) => {
                panic!("Unexpected Temp node in committed tree");
            }
        }
    }
    keys
}

/// Check if keys are lexicographically sorted
fn is_lexicographically_sorted(keys: &[[u8; 32]]) -> bool {
    for i in 1..keys.len() {
        if keys[i - 1] >= keys[i] {
            return false;
        }
    }
    true
}

/// Helper function: Format key (first 8 bytes)
fn format_key(key: &[u8; 32]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}_{:02x}{:02x}{:02x}{:02x}...",
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7]
    )
}

// ============================================================================
// Test Cases
// ============================================================================

/// Test: DFS traversal order (simple 10 keys)
#[test]
fn test_dfs_order_simple_10_keys() {
    let mut tree = create_test_tree();

    // Create 10 keys with different prefixes
    let mut keys: Vec<[u8; 32]> = Vec::new();
    for i in 0u8..10 {
        let mut key = [0u8; 32];
        key[0] = i * 20; // 0, 20, 40, 60, ..., 180
        keys.push(key);
    }

    // Insert in random order (using fixed pseudo-random order)
    let insert_order = [5, 2, 8, 0, 7, 3, 9, 1, 6, 4];
    for &idx in &insert_order {
        let value = format!("value_{}", idx).into_bytes();
        tree.insert(&keys[idx], value).unwrap();
    }

    // Commit to calculate NodeId
    tree.commit_pending().unwrap();

    // DFS traversal
    let root_id = tree
        .root_id
        .as_ref()
        .expect("Root should exist after commit");
    let dfs_keys = dfs_collect_keys(&tree, root_id);

    // Print traversal results
    println!("\n=== DFS Traversal Results (10 keys) ===");
    for (i, key) in dfs_keys.iter().enumerate() {
        println!("  [{}] {}", i, format_key(key));
    }

    // Verify count
    assert_eq!(dfs_keys.len(), 10, "Should have 10 keys");

    // Verify lexicographic order
    let sorted = is_lexicographically_sorted(&dfs_keys);
    println!("Lexicographic order: {}", if sorted { "YES" } else { "NO" });
    assert!(sorted, "DFS should produce keys in lexicographic order");
}

/// Test: DFS traversal order (keys with common prefix)
#[test]
fn test_dfs_order_common_prefix() {
    let mut tree = create_test_tree();

    // Create 10 keys with shared prefix
    let mut keys: Vec<[u8; 32]> = Vec::new();
    let common_prefix = [0xAB, 0xCD, 0xEF, 0x00];

    for i in 0u8..10 {
        let mut key = [0u8; 32];
        key[0..4].copy_from_slice(&common_prefix);
        key[4] = i * 25; // Variation in 5th byte
        keys.push(key);
    }

    // Reverse order insertion
    for key in keys.iter().rev() {
        let value = b"test_value".to_vec();
        tree.insert(key, value).unwrap();
    }

    // Commit
    tree.commit_pending().unwrap();

    // DFS traversal
    let root_id = tree.root_id.as_ref().expect("Root should exist");
    let dfs_keys = dfs_collect_keys(&tree, root_id);

    // Print traversal results
    println!("\n=== DFS Traversal Results (Common prefix) ===");
    for (i, key) in dfs_keys.iter().enumerate() {
        println!("  [{}] {}", i, format_key(key));
    }

    // Verify lexicographic order
    let sorted = is_lexicographically_sorted(&dfs_keys);
    println!("Lexicographic order: {}", if sorted { "YES" } else { "NO" });
    assert!(sorted, "DFS should produce keys in lexicographic order");
}

/// Test: DFS traversal order (mixed pattern keys)
#[test]
fn test_dfs_order_mixed_patterns() {
    let mut tree = create_test_tree();

    // Create keys with multiple patterns
    let mut keys: Vec<[u8; 32]> = Vec::new();

    // Pattern 1: small prefix (0x00-0x0F)
    for i in 0u8..4 {
        let mut key = [0u8; 32];
        key[0] = i;
        keys.push(key);
    }

    // Pattern 2: medium prefix (0x80-0x8F)
    for i in 0u8..4 {
        let mut key = [0u8; 32];
        key[0] = 0x80 + i;
        keys.push(key);
    }

    // Pattern 3: large prefix (0xF0-0xFF)
    for i in 0u8..4 {
        let mut key = [0u8; 32];
        key[0] = 0xF0 + i;
        keys.push(key);
    }

    // Pattern 4: shared long prefix
    for i in 0u8..3 {
        let mut key = [0u8; 32];
        key[0] = 0x55;
        key[1] = 0x55;
        key[2] = 0x55;
        key[3] = i;
        keys.push(key);
    }

    // Insert in shuffled order
    let insert_order = [10, 3, 7, 14, 1, 8, 12, 5, 0, 13, 6, 9, 2, 11, 4];
    for &idx in &insert_order {
        let value = format!("mixed_{}", idx).into_bytes();
        tree.insert(&keys[idx], value).unwrap();
    }

    // Commit
    tree.commit_pending().unwrap();

    // DFS traversal
    let root_id = tree.root_id.as_ref().expect("Root should exist");
    let dfs_keys = dfs_collect_keys(&tree, root_id);

    // Print traversal results
    println!(
        "\n=== DFS Traversal Results (Mixed patterns, {} keys) ===",
        dfs_keys.len()
    );
    for (i, key) in dfs_keys.iter().enumerate() {
        println!("  [{}] {}", i, format_key(key));
    }

    // Verify count
    assert_eq!(dfs_keys.len(), keys.len(), "Should have all keys");

    // Verify lexicographic order
    let sorted = is_lexicographically_sorted(&dfs_keys);
    println!("Lexicographic order: {}", if sorted { "YES" } else { "NO" });
    assert!(sorted, "DFS should produce keys in lexicographic order");
}

/// Test: DFS traversal order (many keys)
#[test]
fn test_dfs_order_many_keys() {
    let mut tree = create_test_tree();

    // Create 100 keys (using hash-like distribution)
    let mut keys: Vec<[u8; 32]> = Vec::new();
    for i in 0u16..100 {
        let mut key = [0u8; 32];
        // Use simple bit distribution
        key[0] = (i >> 8) as u8;
        key[1] = (i & 0xFF) as u8;
        key[2] = ((i * 17) & 0xFF) as u8;
        key[3] = ((i * 31) & 0xFF) as u8;
        keys.push(key);
    }

    // Insert
    for (i, key) in keys.iter().enumerate() {
        let value = format!("v{}", i).into_bytes();
        tree.insert(key, value).unwrap();
    }

    // Commit
    tree.commit_pending().unwrap();

    // DFS traversal
    let root_id = tree.root_id.as_ref().expect("Root should exist");
    let dfs_keys = dfs_collect_keys(&tree, root_id);

    // Only print first 10 and last 10
    println!("\n=== DFS Traversal Results (100 keys) ===");
    println!("First 10:");
    for (i, key) in dfs_keys.iter().take(10).enumerate() {
        println!("  [{}] {}", i, format_key(key));
    }
    println!("...");
    println!("Last 10:");
    for (i, key) in dfs_keys.iter().skip(90).enumerate() {
        println!("  [{}] {}", 90 + i, format_key(key));
    }

    // Verify count
    assert_eq!(dfs_keys.len(), 100, "Should have 100 keys");

    // Verify lexicographic order
    let sorted = is_lexicographically_sorted(&dfs_keys);
    println!("Lexicographic order: {}", if sorted { "YES" } else { "NO" });
    assert!(sorted, "DFS should produce keys in lexicographic order");
}

/// Test: DFS traversal vs manual sorting comparison
#[test]
fn test_dfs_order_matches_sorted() {
    let mut tree = create_test_tree();

    // Create randomly distributed keys
    let mut keys: Vec<[u8; 32]> = Vec::new();

    // Use pseudo-random generation with fixed seed
    let mut seed: u64 = 12345;
    for _ in 0..50 {
        let mut key = [0u8; 32];
        for byte in key.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = (seed >> 32) as u8;
        }
        keys.push(key);
    }

    // Insert
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("random_{}", i).into_bytes())
            .unwrap();
    }

    // Commit
    tree.commit_pending().unwrap();

    // DFS traversal
    let root_id = tree.root_id.as_ref().expect("Root should exist");
    let dfs_keys = dfs_collect_keys(&tree, root_id);

    // Manually sort original keys
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();

    // Print comparison
    println!("\n=== DFS vs Manual Sorting Comparison (50 keys) ===");
    println!("First 5:");
    for i in 0..5 {
        println!(
            "  DFS[{}]: {} | Sorted[{}]: {}",
            i,
            format_key(&dfs_keys[i]),
            i,
            format_key(&sorted_keys[i])
        );
    }

    // Verify complete match
    assert_eq!(dfs_keys.len(), sorted_keys.len(), "Should have same count");
    for i in 0..dfs_keys.len() {
        assert_eq!(
            dfs_keys[i],
            sorted_keys[i],
            "Key at index {} should match: DFS={} vs Sorted={}",
            i,
            format_key(&dfs_keys[i]),
            format_key(&sorted_keys[i])
        );
    }

    println!("All {} keys match perfectly!", dfs_keys.len());
}
