//! Random Insert Tests
//!
//! Corresponds to random insert tests in C++ HOTSingleThreadedTest.cpp

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HOTTree, HashingMode};
use std::sync::Arc;

#[path = "../common/mod.rs"]
mod common;

use common::sample_data::get_random_keys;

/// Helper function: Create test tree (Deferred mode)
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1)); // 1 column: unified node/leaf storage
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// Test: random insert 100 values
///
/// Corresponds to C++ testRandomInsert100
#[test]
fn test_random_insert_100() {
    let mut tree = create_test_tree();

    let keys = get_random_keys(100, 12345);

    for (i, key) in keys.iter().enumerate() {
        let value = format!("random_{}", i).into_bytes();
        let result = tree.insert(key, value);
        assert!(result.is_ok(), "Random insert {} should succeed", i);
    }

    // Verify all values
    for key in &keys {
        assert!(tree.lookup(key).unwrap().is_some());
    }
}

/// Test: random insert 1000 values
///
/// Corresponds to C++ testRandomInsert1000
#[test]
fn test_random_insert_1000() {
    let mut tree = create_test_tree();

    let keys = get_random_keys(1000, 54321);

    for (i, key) in keys.iter().enumerate() {
        let value = format!("random_{}", i).into_bytes();
        let result = tree.insert(key, value);
        assert!(result.is_ok(), "Random insert {} should succeed", i);
    }

    // Verify all values
    for key in &keys {
        assert!(tree.lookup(key).unwrap().is_some());
    }
}

/// Test: random insert 10000 values
///
/// Corresponds to C++ testRandomInsert10000
#[test]
fn test_random_insert_10000() {
    let mut tree = create_test_tree();

    let keys = get_random_keys(10000, 98765);

    for (i, key) in keys.iter().enumerate() {
        let value = format!("random_{}", i).into_bytes();
        let result = tree.insert(key, value);
        assert!(result.is_ok(), "Random insert {} should succeed", i);
    }

    // Sample verification
    for i in (0..10000).step_by(100) {
        assert!(tree.lookup(&keys[i]).unwrap().is_some());
    }
}

/// Test: random data with different seeds
///
/// Verify multiple random distributions can be handled correctly
#[test]
fn test_multiple_random_seeds() {
    for seed in [1, 42, 100, 9999, 123456] {
        let mut tree = create_test_tree();
        let keys = get_random_keys(500, seed);

        for (i, key) in keys.iter().enumerate() {
            let value = format!("seed{}_{}", seed, i).into_bytes();
            tree.insert(key, value).unwrap();
        }

        for key in &keys {
            assert!(
                tree.lookup(key).unwrap().is_some(),
                "Failed for seed {}",
                seed
            );
        }
    }
}

/// Test: random lookup of nonexistent keys
#[test]
fn test_random_lookup_nonexistent() {
    let mut tree = create_test_tree();

    // Insert a batch of keys
    let inserted_keys = get_random_keys(100, 11111);
    for (i, key) in inserted_keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }

    // Query another batch of random keys (likely nonexistent)
    let query_keys = get_random_keys(100, 22222);
    for key in &query_keys {
        let result = tree.lookup(key);
        assert!(result.is_ok());
        // Don't assert is_some, may coincidentally exist
    }
}

/// Test: mixed random and sequential insert
#[test]
fn test_mixed_random_sequential() {
    let mut tree = create_test_tree();

    let random_keys = get_random_keys(500, 33333);
    let sequential_keys: Vec<[u8; 32]> = (0..500)
        .map(|i| {
            let mut key = [0u8; 32];
            key[0] = ((i >> 8) & 0xFF) as u8;
            key[1] = (i & 0xFF) as u8;
            key
        })
        .collect();

    // Alternating insert
    for i in 0..500 {
        tree.insert(&random_keys[i], b"random".to_vec()).unwrap();
        tree.insert(&sequential_keys[i], b"sequential".to_vec())
            .unwrap();
    }

    // Verify
    for key in &random_keys {
        assert!(tree.lookup(key).unwrap().is_some());
    }
    for key in &sequential_keys {
        assert!(tree.lookup(key).unwrap().is_some());
    }
}

/// Analysis test: collect span (discriminative bits) distribution
///
/// This test is for analyzing SIMD optimization potential:
/// - span <= 8: can use u8 partial keys (single AVX2, C++ version efficiency)
/// - span 9-16: can use u16 partial keys (two AVX2 calls)
/// - span 17-31: requires u32 partial keys (four AVX2 calls, current implementation)
#[test]
fn test_span_distribution_analysis() {
    // Test multiple scales
    for (num_keys, seed) in [(1000, 11111), (10000, 22222), (100000, 33333)] {
        let mut tree = create_test_tree();
        let keys = get_random_keys(num_keys, seed);

        for (i, key) in keys.iter().enumerate() {
            tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
        }

        let span_dist = tree.collect_span_distribution().unwrap();

        // Count nodes in each range
        let span_1_8: u64 = span_dist[1..=8].iter().sum();
        let span_9_16: u64 = span_dist[9..=16].iter().sum();
        let span_17_31: u64 = span_dist[17..=31].iter().sum();
        let total: u64 = span_dist.iter().sum();

        println!("\n=== Span Distribution for {} keys ===", num_keys);
        println!("Total internal nodes: {}", total);
        println!();

        // Print detailed distribution
        for (span, count) in span_dist.iter().enumerate() {
            if *count > 0 {
                let pct = (*count as f64 / total as f64) * 100.0;
                println!("  span {:>2}: {:>6} nodes ({:>5.1}%)", span, count, pct);
            }
        }

        println!();
        println!("Summary:");
        println!(
            "  span 1-8  (u8,  1x AVX2): {:>6} ({:>5.1}%)",
            span_1_8,
            (span_1_8 as f64 / total as f64) * 100.0
        );
        println!(
            "  span 9-16 (u16, 2x AVX2): {:>6} ({:>5.1}%)",
            span_9_16,
            (span_9_16 as f64 / total as f64) * 100.0
        );
        println!(
            "  span 17-31(u32, 4x AVX2): {:>6} ({:>5.1}%)",
            span_17_31,
            (span_17_31 as f64 / total as f64) * 100.0
        );
        println!("==========================================");
    }
}
