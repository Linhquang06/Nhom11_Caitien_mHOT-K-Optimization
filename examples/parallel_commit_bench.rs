//! Adaptive Parallel Commit Performance Test
//!
//! Run: cargo run --example parallel_commit_bench --release -p persistent-hot --features rayon
//!
//! Tests commit performance under different pending node counts,
//! verifying whether the THRESHOLD (500) mechanism works correctly:
//! - < 500 nodes: Takes serial path
//! - >= 500 nodes: Takes parallel path

use std::sync::Arc;
use std::time::{Duration, Instant};

use persistent_hot::tree::{HashingMode, HOTTree};

/// Test configuration
const PENDING_COUNTS: &[usize] = &[100, 300, 500, 1000, 5000, 10000, 20000];
const ITERATIONS: usize = 5;

fn main() {
    println!("=== Adaptive Parallel Commit Performance Test ===");
    println!("THRESHOLD = 500 (< 500 takes serial path, >= 500 takes parallel path)\n");

    for &count in PENDING_COUNTS {
        let mode_hint = if count < 500 { "Serial" } else { "Parallel" };
        println!("--- {} pending nodes (expected: {}) ---", count, mode_hint);

        let mut times: Vec<Duration> = Vec::with_capacity(ITERATIONS);

        for _ in 0..ITERATIONS {
            let mut tree = create_test_tree();
            tree.setup_pending_for_benchmark(count);
            let start = Instant::now();
            let _ = tree.commit_pending();
            times.push(start.elapsed());
        }

        // Calculate average time
        let avg = times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128;
        let min = times.iter().map(|d| d.as_micros()).min().unwrap();
        let max = times.iter().map(|d| d.as_micros()).max().unwrap();

        println!("  Avg: {} us, Min: {} us, Max: {} us", avg, min, max);
    }

    println!("\nTest completed");
}

fn create_test_tree() -> HOTTree {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}
