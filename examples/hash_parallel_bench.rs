//! Blake3 vs Keccak256 Serial/Parallel Performance Comparison
//!
//! Run: cargo run --example hash_parallel_bench --release -p persistent-hot --features parallel-commit

use std::time::Instant;

use persistent_hot::{Blake3Hasher, Hasher, Keccak256Hasher};

#[cfg(feature = "parallel-commit")]
use rayon::prelude::*;

/// Test configuration
const DATA_SIZES: &[usize] = &[64, 256, 1024]; // Size of each data block (bytes)
const HASH_COUNTS: &[usize] = &[1000, 10000, 50000, 100000]; // Number of hash operations
const ITERATIONS: usize = 3;

fn main() {
    println!("=== Blake3 vs Keccak256 Serial/Parallel Performance Comparison ===\n");

    // 1. First test single hash time
    println!("## 1. Single Hash Baseline (average of 1000 runs)\n");
    bench_single_hash();

    // 2. Serial vs Parallel comparison
    println!("\n## 2. Serial vs Parallel Comparison\n");
    for &data_size in DATA_SIZES {
        println!("### Data Block Size: {} bytes\n", data_size);
        println!(
            "| Hash Count | Blake3 Serial | Blake3 Parallel | B3 Speedup | Keccak Serial | Keccak Parallel | K256 Speedup |"
        );
        println!("|----------|-------------|-------------|--------|-------------|-------------|----------|");

        for &count in HASH_COUNTS {
            let (b3_seq, b3_par) = bench_hash::<Blake3Hasher>(data_size, count);
            let (k_seq, k_par) = bench_hash::<Keccak256Hasher>(data_size, count);

            let b3_speedup = b3_seq as f64 / b3_par as f64;
            let k_speedup = k_seq as f64 / k_par as f64;

            println!(
                "| {:>8} | {:>8} us | {:>8} us | {:>5.2}x | {:>8} us | {:>8} us | {:>7.2}x |",
                count, b3_seq, b3_par, b3_speedup, k_seq, k_par, k_speedup
            );
        }
        println!();
    }

    println!("Test completed");
}

/// Single hash baseline test
fn bench_single_hash() {
    let data_64 = vec![0u8; 64];
    let data_256 = vec![0u8; 256];
    let data_1024 = vec![0u8; 1024];

    let count = 1000;

    // Blake3
    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Blake3Hasher::hash(&data_64));
    }
    let b3_64 = start.elapsed().as_nanos() / count;

    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Blake3Hasher::hash(&data_256));
    }
    let b3_256 = start.elapsed().as_nanos() / count;

    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Blake3Hasher::hash(&data_1024));
    }
    let b3_1024 = start.elapsed().as_nanos() / count;

    // Keccak256
    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Keccak256Hasher::hash(&data_64));
    }
    let k_64 = start.elapsed().as_nanos() / count;

    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Keccak256Hasher::hash(&data_256));
    }
    let k_256 = start.elapsed().as_nanos() / count;

    let start = Instant::now();
    for _ in 0..count {
        std::hint::black_box(Keccak256Hasher::hash(&data_1024));
    }
    let k_1024 = start.elapsed().as_nanos() / count;

    println!("| Data Size | Blake3 | Keccak256 | Keccak/Blake3 |");
    println!("|----------|--------|-----------|---------------|");
    println!(
        "| 64 bytes | {:>4} ns | {:>7} ns | {:>12.1}x |",
        b3_64,
        k_64,
        k_64 as f64 / b3_64 as f64
    );
    println!(
        "| 256 bytes | {:>4} ns | {:>7} ns | {:>12.1}x |",
        b3_256,
        k_256,
        k_256 as f64 / b3_256 as f64
    );
    println!(
        "| 1024 bytes | {:>4} ns | {:>7} ns | {:>12.1}x |",
        b3_1024,
        k_1024,
        k_1024 as f64 / b3_1024 as f64
    );
}

/// Serial/Parallel hash test
fn bench_hash<H: Hasher + Sync>(data_size: usize, count: usize) -> (u128, u128) {
    // Prepare data
    let data_blocks: Vec<Vec<u8>> = (0..count)
        .map(|i| {
            let mut block = vec![0u8; data_size];
            block[0..8].copy_from_slice(&(i as u64).to_le_bytes());
            block
        })
        .collect();

    // Serial test
    let mut seq_times = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let _results: Vec<_> = data_blocks
            .iter()
            .map(|data| H::hash(data))
            .collect();
        seq_times.push(start.elapsed());
    }
    let seq_avg = seq_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128;

    // Parallel test
    #[cfg(feature = "parallel-commit")]
    let par_avg = {
        let mut par_times = Vec::with_capacity(ITERATIONS);
        for _ in 0..ITERATIONS {
            let start = Instant::now();
            let _results: Vec<_> = data_blocks
                .par_iter()
                .map(|data| H::hash(data))
                .collect();
            par_times.push(start.elapsed());
        }
        par_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128
    };

    #[cfg(not(feature = "rayon"))]
    let par_avg = seq_avg;

    (seq_avg, par_avg)
}
