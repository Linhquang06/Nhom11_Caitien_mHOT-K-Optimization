//! Leaf Path Info Tests
//!
//! Tests for collect_leaf_path_info and get_leaf_path_info methods

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HOTTree, HashingMode};
use std::sync::Arc;

#[path = "../common/mod.rs"]
mod common;

use common::sample_data::get_random_keys;

/// Helper function: Create test tree (Deferred mode)
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// Test: path info for single leaf
#[test]
fn test_single_leaf_path_info() {
    let mut tree = create_test_tree();
    let key = [0x42u8; 32];
    tree.insert(&key, b"value".to_vec()).unwrap();

    let infos = tree.collect_leaf_path_info().unwrap();
    assert_eq!(infos.len(), 1);

    let info = &infos[0];
    assert_eq!(info.key, key);
    // Depth may be 0 (root is leaf) or 1 (root is internal node containing leaf)
    assert!(info.depth <= 1, "Single leaf should have depth 0 or 1");
    // PathMask size should be small
    eprintln!(
        "Single leaf: depth={}, path_mask_size={}, max_d_path={}",
        info.depth,
        info.path_mask_size(),
        info.max_d_path
    );
}

/// Test: path info for multiple leaves
#[test]
fn test_multiple_leaves_path_info() {
    let mut tree = create_test_tree();
    let keys = get_random_keys(100, 12345);

    for key in &keys {
        tree.insert(key, b"value".to_vec()).unwrap();
    }

    let infos = tree.collect_leaf_path_info().unwrap();
    assert_eq!(infos.len(), 100);

    // Verify all keys are collected
    let collected_keys: std::collections::HashSet<_> = infos.iter().map(|info| info.key).collect();
    for key in &keys {
        assert!(
            collected_keys.contains(key),
            "Key should be in collected infos"
        );
    }

    // Verify PathMask size is reasonable
    for info in &infos {
        // PathMask size should be <= depth * 31 (Max 31 disc bits per layer)
        assert!(info.path_mask_size() <= (info.depth.saturating_sub(1)) * 31);
    }
}

/// Test: get_leaf_path_info vs collect_leaf_path_info consistency
#[test]
fn test_get_vs_collect_consistency() {
    let mut tree = create_test_tree();
    let keys = get_random_keys(50, 54321);

    for key in &keys {
        tree.insert(key, b"value".to_vec()).unwrap();
    }

    let all_infos = tree.collect_leaf_path_info().unwrap();

    // Query each key individually, verify consistency
    for key in &keys {
        let single_info = tree
            .get_leaf_path_info(key)
            .unwrap()
            .expect("Key should exist");

        // Find corresponding item in collect results
        let collected = all_infos
            .iter()
            .find(|info| &info.key == key)
            .expect("Key should be in collected infos");

        assert_eq!(single_info.key, collected.key);
        assert_eq!(single_info.path_mask, collected.path_mask);
        assert_eq!(single_info.max_d_path, collected.max_d_path);
        assert_eq!(single_info.depth, collected.depth);
    }
}

/// Test: path info statistics for large tree
#[test]
fn test_large_tree_path_info_stats() {
    let mut tree = create_test_tree();
    let keys = get_random_keys(1000, 98765);

    for key in &keys {
        tree.insert(key, b"value".to_vec()).unwrap();
    }

    let infos = tree.collect_leaf_path_info().unwrap();
    assert_eq!(infos.len(), 1000);

    // Statistics
    let total_path_mask_bits: usize = infos.iter().map(|i| i.path_mask_size()).sum();
    let max_d_path = infos.iter().map(|i| i.max_d_path).max().unwrap();
    let depth_gt_1_count = infos.iter().filter(|i| i.depth > 1).count();

    eprintln!("\n=== Path Info Stats (1000 keys) ===");
    eprintln!("Total PathMask bits: {}", total_path_mask_bits);
    eprintln!(
        "Avg PathMask size: {:.2}",
        total_path_mask_bits as f64 / 1000.0
    );
    eprintln!("Max max_d_path: {}", max_d_path);
    eprintln!(
        "Leaves in depth>1: {} ({:.2}%)",
        depth_gt_1_count,
        depth_gt_1_count as f64 / 10.0
    );

    // Print complete statistics summary
    tree.print_leaf_path_info_summary().unwrap();
}
