//! Immediate vs Deferred Hashing Mode Performance Comparison
//!
//! Run: cargo run --example hashing_mode_bench --release -p persistent-hot --features immediate
//!
//! Tests end-to-end latency: Total time from insert to queryable
//! - Immediate: Computes hash immediately on insert (requires `immediate` feature)
//! - Deferred: Batch computes hashes during commit_pending() after inserts
//!
//! Note: This benchmark requires the `immediate` feature to be enabled

#[cfg(not(feature = "immediate"))]
fn main() {
    eprintln!("This benchmark requires the 'immediate' feature.");
    eprintln!("Run with: cargo run --example hashing_mode_bench --release -p persistent-hot --features immediate");
}

#[cfg(feature = "immediate")]
use std::sync::Arc;
#[cfg(feature = "immediate")]
use std::time::{Duration, Instant};

#[cfg(feature = "immediate")]
use persistent_hot::tree::{HashingMode, HOTTree};

/// Test scale
#[cfg(feature = "immediate")]
const KEY_COUNTS: &[usize] = &[1_000, 5_000, 10_000, 50_000, 100_000];

/// Number of iterations for each scale
#[cfg(feature = "immediate")]
const ITERATIONS: usize = 3;

/// Value size (bytes)
#[cfg(feature = "immediate")]
const VALUE_SIZE: usize = 64;

/// Generate test data
#[cfg(feature = "immediate")]
fn generate_test_data(count: usize) -> Vec<([u8; 32], Vec<u8>)> {
    (0..count)
        .map(|i| {
            // Use deterministic pseudo-random generation to ensure reproducibility
            let mut key = [0u8; 32];
            let seed = i as u64;
            key[0..8].copy_from_slice(&seed.to_le_bytes());
            key[8..16].copy_from_slice(&(seed.wrapping_mul(0x517cc1b727220a95)).to_le_bytes());
            key[16..24].copy_from_slice(&(seed.wrapping_mul(0x5851f42d4c957f2d)).to_le_bytes());
            key[24..32].copy_from_slice(&(seed.wrapping_mul(0xc0b2f6e2e9a5c9f3)).to_le_bytes());

            let value = vec![(i & 0xFF) as u8; VALUE_SIZE];
            (key, value)
        })
        .collect()
}

/// Run single benchmark
#[cfg(feature = "immediate")]
fn run_benchmark(
    mode: HashingMode,
    test_data: &[([u8; 32], Vec<u8>)],
) -> Duration {
    let db = Arc::new(kvdb_memorydb::create(1));
    let mut tree: HOTTree = HOTTree::with_mode(db, 0, mode);

    let start = Instant::now();

    // Insert all data
    for (key, value) in test_data {
        tree.insert(key, value.clone()).unwrap();
    }

    // Deferred mode requires commit
    if matches!(mode, HashingMode::Deferred) {
        tree.commit_pending().unwrap();
    }

    start.elapsed()
}

/// Run multiple times and return average duration
#[cfg(feature = "immediate")]
fn benchmark_with_iterations(
    mode: HashingMode,
    test_data: &[([u8; 32], Vec<u8>)],
    iterations: usize,
) -> Duration {
    let mut times = Vec::with_capacity(iterations);

    for _ in 0..iterations {
        times.push(run_benchmark(mode, test_data));
    }

    // Return average
    let total_nanos: u128 = times.iter().map(|d| d.as_nanos()).sum();
    Duration::from_nanos((total_nanos / iterations as u128) as u64)
}

#[cfg(feature = "immediate")]
fn main() {
    println!("=== Immediate vs Deferred Hashing Mode Performance Comparison ===\n");
    println!("Config: {} iterations, value size = {} bytes\n", ITERATIONS, VALUE_SIZE);

    // Print header
    println!(
        "{:>10} | {:>15} | {:>15} | {:>10}",
        "Keys", "Immediate (ms)", "Deferred (ms)", "Speedup"
    );
    println!("{}", "-".repeat(58));

    for &count in KEY_COUNTS {
        // Pre-generate test data
        let test_data = generate_test_data(count);

        // Run benchmark
        let imm_time = benchmark_with_iterations(HashingMode::Immediate, &test_data, ITERATIONS);
        let def_time = benchmark_with_iterations(HashingMode::Deferred, &test_data, ITERATIONS);

        // Calculate speedup
        let imm_ms = imm_time.as_secs_f64() * 1000.0;
        let def_ms = def_time.as_secs_f64() * 1000.0;
        let speedup = imm_ms / def_ms;

        // Output result row
        println!(
            "{:>10} | {:>15.2} | {:>15.2} | {:>9.2}x",
            format_count(count),
            imm_ms,
            def_ms,
            speedup
        );
    }

    println!("\nTest completed");
    println!("\nNotes:");
    println!("  - Immediate: Computes hash and persists immediately after each insert");
    println!("  - Deferred: Batch computes during commit_pending() after bulk inserts");
    println!("  - Speedup > 1.0 means Deferred is faster");
}

/// Format number (add thousand separators)
#[cfg(feature = "immediate")]
fn format_count(n: usize) -> String {
    if n >= 1000 {
        format!("{}K", n / 1000)
    } else {
        n.to_string()
    }
}
