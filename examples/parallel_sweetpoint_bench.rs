//! Parallel Commit Sweet Point Discovery Test
//!
//! Run:
//!   cargo run --example parallel_sweetpoint_bench --release -p persistent-hot --features parallel-commit
//!
//! Test objectives:
//! 1. Compare forced serial vs forced parallel performance at different node counts
//! 2. Test Blake3 and Keccak256 separately
//! 3. Find the true sweet point (threshold where parallelism starts yielding benefits)

use std::time::{Duration, Instant};

use persistent_hot::hash::{Blake3Hasher, Hasher, Keccak256Hasher};
use persistent_hot::node::PersistentHOTNode;
use rustc_hash::FxHashMap;

#[cfg(feature = "parallel-commit")]
use rayon::prelude::*;

/// Test configuration
const PENDING_COUNTS: &[usize] = &[50, 100, 200, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 5000];
const ITERATIONS: usize = 10;
const WARMUP: usize = 3;

fn main() {
    println!("=== Parallel Commit Sweet Point Discovery Test ===\n");

    println!(">>> Blake3 Test <<<");
    run_benchmark::<Blake3Hasher>();

    println!("\n>>> Keccak256 Test <<<");
    run_benchmark::<Keccak256Hasher>();

    println!("\nTest completed");
}

fn run_benchmark<H: Hasher>() {
    println!("\n{:>6} | {:>10} | {:>10} | {:>8} | {:>10}",
             "Nodes", "Serial(us)", "Parallel(us)", "Speedup", "Winner");
    println!("{}", "-".repeat(60));

    for &count in PENDING_COUNTS {
        // Warmup
        for _ in 0..WARMUP {
            let _ = bench_serial::<H>(count);
            let _ = bench_parallel::<H>(count);
        }

        // Test serial
        let serial_times: Vec<u128> = (0..ITERATIONS)
            .map(|_| bench_serial::<H>(count).as_micros())
            .collect();
        let serial_avg = serial_times.iter().sum::<u128>() / ITERATIONS as u128;

        // Test parallel
        let parallel_times: Vec<u128> = (0..ITERATIONS)
            .map(|_| bench_parallel::<H>(count).as_micros())
            .collect();
        let parallel_avg = parallel_times.iter().sum::<u128>() / ITERATIONS as u128;

        // Calculate speedup
        let speedup = serial_avg as f64 / parallel_avg as f64;
        let winner = if speedup > 1.05 {
            "Parallel"
        } else if speedup < 0.95 {
            "Serial"
        } else {
            "~Equal"
        };

        println!("{:>6} | {:>10} | {:>10} | {:>8.2}x | {:>10}",
                 count, serial_avg, parallel_avg, speedup, winner);
    }
}

/// Serial hash computation (simulates non-rayon path)
fn bench_serial<H: Hasher>(count: usize) -> Duration {
    let pending = create_pending_nodes(count);
    let version = 1u64;

    let start = Instant::now();

    // Serial processing
    let _results: Vec<_> = pending
        .into_iter()
        .map(|(tid, node)| {
            let (node_id, bytes) = node.compute_node_id_with_bytes::<H>(version);
            (tid, node_id, bytes)
        })
        .collect();

    start.elapsed()
}

/// Parallel hash computation (using rayon)
#[cfg(feature = "parallel-commit")]
fn bench_parallel<H: Hasher>(count: usize) -> Duration {
    let pending = create_pending_nodes(count);
    let version = 1u64;

    let start = Instant::now();

    // Parallel processing
    let pending_vec: Vec<_> = pending.into_iter().collect();
    let _results: Vec<_> = pending_vec
        .into_par_iter()
        .map(|(tid, node)| {
            let (node_id, bytes) = node.compute_node_id_with_bytes::<H>(version);
            (tid, node_id, bytes)
        })
        .collect();

    start.elapsed()
}

#[cfg(not(feature = "parallel-commit"))]
fn bench_parallel<H: Hasher>(count: usize) -> Duration {
    // Fall back to serial when rayon is not available
    bench_serial::<H>(count)
}

/// Create pending nodes for testing (all at the same level, simulating single-level parallel processing)
fn create_pending_nodes(count: usize) -> FxHashMap<u64, PersistentHOTNode> {
    let mut pending = FxHashMap::default();

    // All nodes at height 1, simulating single-level parallel processing
    for tid in 1..=count as u64 {
        pending.insert(tid, PersistentHOTNode::empty(1));
    }

    pending
}
