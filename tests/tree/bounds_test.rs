//! Boundary Condition Tests
//!
//! Corresponds to boundary tests in C++ HOTSingleThreadedTest.cpp

use std::sync::Arc;
use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HashingMode, HOTTree};

#[path = "../common/mod.rs"]
mod common;

/// Helper function: Create test tree (Deferred mode)
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1)); // 1 column: unified node/leaf storage
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// Test: minimum and maximum keys
///
/// Corresponds to C++ testMinMaxKeys
#[test]
fn test_min_max_keys() {
    let mut tree = create_test_tree();

    let min_key = [0u8; 32];
    let max_key = [0xFFu8; 32];

    tree.insert(&min_key, b"min".to_vec()).unwrap();
    tree.insert(&max_key, b"max".to_vec()).unwrap();

    assert!(tree.lookup(&min_key).unwrap().is_some());
    assert!(tree.lookup(&max_key).unwrap().is_some());
}

/// Test: adjacent keys
///
/// Corresponds to C++ testAdjacentKeys
#[test]
fn test_adjacent_keys() {
    let mut tree = create_test_tree();

    // Create multiple keys differing by only one bit
    for i in 0..32u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        tree.insert(&key, format!("value_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..32u8 {
        let mut key = [0u8; 32];
        key[0] = i;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: single bit difference
///
/// Corresponds to C++ testSingleBitDifference
#[test]
fn test_single_bit_difference() {
    let mut tree = create_test_tree();

    // Base key
    let base_key = [0u8; 32];
    tree.insert(&base_key, b"base".to_vec()).unwrap();

    // Keys differing in each bit of each byte
    for byte_idx in 0..32 {
        for bit_idx in 0..8 {
            let mut key = [0u8; 32];
            key[byte_idx] = 1 << bit_idx;
            tree.insert(&key, format!("bit_{}_{}", byte_idx, bit_idx).into_bytes())
                .unwrap();
        }
    }

    // VerifyBase key
    assert!(tree.lookup(&base_key).unwrap().is_some());

    // Verify all variant keys
    for byte_idx in 0..32 {
        for bit_idx in 0..8 {
            let mut key = [0u8; 32];
            key[byte_idx] = 1 << bit_idx;
            assert!(
                tree.lookup(&key).unwrap().is_some(),
                "Failed for byte {} bit {}",
                byte_idx,
                bit_idx
            );
        }
    }
}

/// Test: keys with same prefix
#[test]
fn test_common_prefix_keys() {
    let mut tree = create_test_tree();

    // All keys share same first 16 bytes
    let prefix = [0xABu8; 16];

    for i in 0..100 {
        let mut key = [0u8; 32];
        key[..16].copy_from_slice(&prefix);
        key[16] = (i >> 8) as u8;
        key[17] = (i & 0xFF) as u8;
        tree.insert(&key, format!("prefix_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..100 {
        let mut key = [0u8; 32];
        key[..16].copy_from_slice(&prefix);
        key[16] = (i >> 8) as u8;
        key[17] = (i & 0xFF) as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: sparse key distribution
///
/// Corresponds to C++ testSparseKeys
#[test]
fn test_sparse_keys() {
    let mut tree = create_test_tree();

    // Only a few non-zero bytes
    for i in 0..100 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        key[31] = (255 - i) as u8;
        tree.insert(&key, format!("sparse_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..100 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        key[31] = (255 - i) as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: clustered keys
#[test]
fn test_clustered_keys() {
    let mut tree = create_test_tree();

    // All keys in very small range
    for i in 0..256 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        tree.insert(&key, format!("clustered_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..256 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: keys differing only in last byte
#[test]
fn test_keys_differ_in_last_byte() {
    let mut tree = create_test_tree();

    for i in 0..256 {
        let mut key = [0xFFu8; 32];
        key[31] = i as u8;
        tree.insert(&key, format!("last_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..256 {
        let mut key = [0xFFu8; 32];
        key[31] = i as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: node split boundary
///
/// Insert exactly enough to trigger node split
#[test]
fn test_split_boundary() {
    let mut tree = create_test_tree();

    // HOT node has max 32 entries, inserting 33 should trigger split
    for i in 0..33 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        tree.insert(&key, format!("split_{}", i).into_bytes())
            .unwrap();
    }

    // Verify all values are still queryable
    for i in 0..33 {
        let mut key = [0u8; 32];
        key[0] = i as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: multi-level split
///
/// Insert enough data to trigger multi-level split
#[test]
fn test_multi_level_split() {
    let mut tree = create_test_tree();

    // Insert 1000+ values, should produce multi-level tree structure
    for i in 0..1024 {
        let mut key = [0u8; 32];
        key[0] = ((i >> 8) & 0xFF) as u8;
        key[1] = (i & 0xFF) as u8;
        tree.insert(&key, format!("multi_{}", i).into_bytes())
            .unwrap();
    }

    // Verify
    for i in 0..1024 {
        let mut key = [0u8; 32];
        key[0] = ((i >> 8) & 0xFF) as u8;
        key[1] = (i & 0xFF) as u8;
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}
