//! Comprehensive K=64 + AVX-512 + Max-Core CPU Benchmark
//!
//! Run:
//!   cargo run --example k64_avx512_multicore_bench --release -p persistent-hot --features k64,parallel-commit

use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use persistent_hot::config::{mask_for_len, Mask, PKey, K};
use persistent_hot::hash::{Blake3Hasher, Hasher, Keccak256Hasher};
use persistent_hot::key_distribution::{generate_keys, KeyDistribution};
use persistent_hot::node::{NodeId, PersistentHOTNode};
use persistent_hot::proof::HOTProof;
use persistent_hot::simd::{
    find_insert_position_scalar, simd_backend_name, simd_find_insert_position, simd_search,
    simd_search_scalar,
};
use persistent_hot::tree::{HOTTree, HashingMode};

#[cfg(feature = "parallel-commit")]
use rayon::prelude::*;

fn max_cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn verify_avx512_vs_scalar() {
    let mut keys = [0 as PKey; K];
    for (i, slot) in keys.iter_mut().enumerate() {
        *slot = if i == 0 {
            0
        } else {
            ((i as PKey) << 1) | (((i as PKey) & 1) << (PKey::BITS - 1))
        };
    }

    for len in 1..=K {
        let mask = mask_for_len(len);
        for probe_idx in [0, len / 2, len - 1] {
            let dense = keys[probe_idx];
            assert_eq!(
                simd_search(&keys, dense, mask),
                simd_search_scalar(&keys, dense, mask),
                "simd_search mismatch at len={}",
                len
            );
        }
        assert_eq!(
            simd_search(&keys, !0 as PKey, mask),
            simd_search_scalar(&keys, !0 as PKey, mask)
        );
    }

    let mut sorted_keys = [0 as PKey; K];
    for (i, slot) in sorted_keys.iter_mut().enumerate() {
        *slot = (i as PKey) * 100 + 10;
    }
    for len in 1..=K {
        for probe in [0 as PKey, sorted_keys[len / 2], sorted_keys[len - 1], !0 as PKey] {
            assert_eq!(
                simd_find_insert_position(&sorted_keys, probe, len as u8),
                find_insert_position_scalar(&sorted_keys, probe, len as u8),
                "simd_find_insert_position mismatch at len={}",
                len
            );
        }
    }
}

fn bench_simd_single_and_multicore(max_threads: usize) {
    println!("=== [1] AVX-512 vs Scalar Microbenchmark (K = {}, PKey = {} bits) ===", K, PKey::BITS);
    println!(
        "{:>5} | {:>12} | {:>12} | {:>8} | {:>13} | {:>13} | {:>8}",
        "len",
        "Search SIMD",
        "Search Scal",
        "Speedup",
        "InsPos SIMD",
        "InsPos Scal",
        "Speedup"
    );
    println!("{}", "-".repeat(86));

    let iters: usize = 2_000_000;
    for len in [1usize, 4, 8, 16, 24, 32, 48, 64]
        .into_iter()
        .filter(|&l| l <= K)
    {
        let mut keys = [0 as PKey; K];
        for (i, slot) in keys.iter_mut().take(len).enumerate() {
            *slot = (i as PKey) * 3;
        }
        let mask: Mask = mask_for_len(len);
        let dense = ((len - 1) * 3) as PKey;
        let ins_key = ((len / 2) * 3 + 1) as PKey;

        // Warmup
        for _ in 0..10_000 {
            black_box(simd_search(black_box(&keys), black_box(dense), black_box(mask)));
            black_box(simd_search_scalar(
                black_box(&keys),
                black_box(dense),
                black_box(mask),
            ));
        }

        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            acc = acc.wrapping_add(simd_search(
                black_box(&keys),
                black_box(dense),
                black_box(mask),
            ));
        }
        black_box(acc);
        let simd_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        let mut acc_s = 0usize;
        for _ in 0..iters {
            acc_s = acc_s.wrapping_add(simd_search_scalar(
                black_box(&keys),
                black_box(dense),
                black_box(mask),
            ));
        }
        black_box(acc_s);
        let scalar_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

        let t2 = Instant::now();
        let mut acc_i = 0usize;
        for _ in 0..iters {
            acc_i = acc_i.wrapping_add(simd_find_insert_position(
                black_box(&keys),
                black_box(ins_key),
                black_box(len as u8),
            ));
        }
        black_box(acc_i);
        let ins_simd_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

        let t3 = Instant::now();
        let mut acc_is = 0usize;
        for _ in 0..iters {
            acc_is = acc_is.wrapping_add(find_insert_position_scalar(
                black_box(&keys),
                black_box(ins_key),
                black_box(len as u8),
            ));
        }
        black_box(acc_is);
        let ins_scalar_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

        println!(
            "{:>5} | {:>9.2} ns | {:>9.2} ns | {:>7.2}x | {:>10.2} ns | {:>10.2} ns | {:>7.2}x",
            len,
            simd_ns,
            scalar_ns,
            scalar_ns / simd_ns,
            ins_simd_ns,
            ins_scalar_ns,
            ins_scalar_ns / ins_simd_ns
        );
    }

    #[cfg(feature = "parallel-commit")]
    {
        println!(
            "\n=== [2] All-Core ({} threads) Batch simd_search Throughput (len = {}) ===",
            max_threads, K
        );
        let mut keys = [0 as PKey; K];
        for (i, slot) in keys.iter_mut().enumerate() {
            *slot = (i as PKey) * 5;
        }
        let mask = mask_for_len(K);
        let queries: Vec<PKey> = (0..1_000_000usize)
            .map(|i| keys[i % K])
            .collect();

        let simd_1t = Instant::now();
        let sum_1t: usize = queries
            .iter()
            .map(|&q| simd_search(black_box(&keys), black_box(q), black_box(mask)))
            .sum();
        let d_1t = simd_1t.elapsed();
        black_box(sum_1t);

        let scalar_1t = Instant::now();
        let sum_s1t: usize = queries
            .iter()
            .map(|&q| simd_search_scalar(black_box(&keys), black_box(q), black_box(mask)))
            .sum();
        let d_s1t = scalar_1t.elapsed();
        black_box(sum_s1t);

        let simd_mt = Instant::now();
        let sum_mt: usize = queries
            .par_iter()
            .map(|&q| simd_search(black_box(&keys), black_box(q), black_box(mask)))
            .sum();
        let d_mt = simd_mt.elapsed();
        black_box(sum_mt);

        let scalar_mt = Instant::now();
        let sum_smt: usize = queries
            .par_iter()
            .map(|&q| simd_search_scalar(black_box(&keys), black_box(q), black_box(mask)))
            .sum();
        let d_smt = scalar_mt.elapsed();
        black_box(sum_smt);

        assert_eq!(sum_1t, sum_mt);
        assert_eq!(sum_1t, sum_s1t);
        assert_eq!(sum_1t, sum_smt);

        let qf = queries.len() as f64;
        println!(
            "  Scalar  ( 1 thread ): {:>8.2} ms ({:>8.2} M ops/s)",
            d_s1t.as_secs_f64() * 1000.0,
            qf / d_s1t.as_secs_f64() / 1e6
        );
        println!(
            "  AVX-512 ( 1 thread ): {:>8.2} ms ({:>8.2} M ops/s) -> {:.2}x vs Scalar 1T",
            d_1t.as_secs_f64() * 1000.0,
            qf / d_1t.as_secs_f64() / 1e6,
            d_s1t.as_secs_f64() / d_1t.as_secs_f64()
        );
        println!(
            "  Scalar  ({:>2} threads): {:>8.2} ms ({:>8.2} M ops/s)",
            max_threads,
            d_smt.as_secs_f64() * 1000.0,
            qf / d_smt.as_secs_f64() / 1e6
        );
        println!(
            "  AVX-512 ({:>2} threads): {:>8.2} ms ({:>8.2} M ops/s) -> {:.2}x vs Scalar 1T | {:.2}x vs AVX-512 1T",
            max_threads,
            d_mt.as_secs_f64() * 1000.0,
            qf / d_mt.as_secs_f64() / 1e6,
            d_s1t.as_secs_f64() / d_mt.as_secs_f64(),
            d_1t.as_secs_f64() / d_mt.as_secs_f64()
        );
    }
}

fn thread_counts(max_threads: usize) -> Vec<usize> {
    let mut counts = Vec::new();
    let mut t = 1;
    while t < max_threads {
        counts.push(t);
        t *= 2;
    }
    counts.push(max_threads);
    counts
}

fn bench_tree_multicore<H: Hasher + Sync + Send + 'static>(
    algo_name: &str,
    keys: &[[u8; 32]],
    max_threads: usize,
) {
    println!(
        "\n=== [3] HOTTree K={} + {} + {} Multi-Core Commit & Verify ({} keys) ===",
        K,
        simd_backend_name(),
        algo_name,
        keys.len()
    );

    let mut insert_time = Duration::ZERO;
    let mut expected_root: Option<NodeId> = None;
    let mut baseline_commit_ms = 0.0f64;

    println!(
        "{:>7} | {:>12} | {:>13} | {:>14} | {:>8} | {:>15}",
        "Threads", "Insert (ms)", "Commit (ms)", "Commit (ops/s)", "Speedup", "RootPrefix"
    );
    println!("{}", "-".repeat(82));

    for threads in thread_counts(max_threads) {
        let db = Arc::new(kvdb_memorydb::create(1));
        let mut tree: HOTTree<H> = HOTTree::with_mode(db, 0, HashingMode::Deferred);

        let t_ins = Instant::now();
        for (i, k) in keys.iter().enumerate() {
            let mut val = [0u8; 32];
            val[..8].copy_from_slice(&(i as u64).to_le_bytes());
            tree.insert(k, val.to_vec()).unwrap();
        }
        insert_time = t_ins.elapsed();

        #[cfg(feature = "parallel-commit")]
        let (commit_elapsed, root_id) = {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let t0 = Instant::now();
                let rid = tree.commit_pending().unwrap();
                (t0.elapsed(), rid)
            })
        };

        #[cfg(not(feature = "parallel-commit"))]
        let (commit_elapsed, root_id) = {
            let _ = threads;
            let t0 = Instant::now();
            let rid = tree.commit_pending().unwrap();
            (t0.elapsed(), rid)
        };

        let rid = root_id.expect("root_id should exist");
        if let Some(prev) = expected_root {
            assert_eq!(
                prev, rid,
                "State root determinism violated across thread counts!"
            );
        } else {
            expected_root = Some(rid);
        }

        let commit_ms = commit_elapsed.as_secs_f64() * 1000.0;
        if threads == 1 {
            baseline_commit_ms = commit_ms;
        }
        let commit_ops = keys.len() as f64 / commit_elapsed.as_secs_f64();
        let speedup = baseline_commit_ms / commit_ms;

        println!(
            "{:>7} | {:>12.2} | {:>13.2} | {:>14.0} | {:>7.2}x | {}",
            threads,
            insert_time.as_secs_f64() * 1000.0,
            commit_ms,
            commit_ops,
            speedup,
            hex::encode(&rid.content_hash()[..8])
        );

        if threads == max_threads {
            // Tree depth & height analysis on max-core run
            let depths = tree.collect_leaf_depths().unwrap();
            let total_leaves: u64 = depths.iter().sum();
            let max_depth = depths
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 0)
                .map(|(d, _)| d)
                .max()
                .unwrap_or(0);
            let avg_depth = depths
                .iter()
                .enumerate()
                .map(|(d, &c)| d as f64 * c as f64)
                .sum::<f64>()
                / total_leaves.max(1) as f64;
            println!(
                "  Tree stats (K={}): leaves={}, max_depth={}, avg_depth={:.3}, insert_throughput={:.0} ops/s",
                K,
                total_leaves,
                max_depth,
                avg_depth,
                keys.len() as f64 / insert_time.as_secs_f64()
            );

            // Generate sample proofs and verify parallel multi-core proof verification
            let sample_count = 4000.min(keys.len());
            let proofs: Vec<HOTProof> = keys
                .iter()
                .take(sample_count)
                .map(|k| tree.prove(k).unwrap().unwrap())
                .collect();

            let avg_proof_bytes: f64 =
                proofs.iter().map(|p| p.calc_size() as f64).sum::<f64>() / proofs.len() as f64;

            let t_v1 = Instant::now();
            let ok_1 = proofs.iter().all(|p| p.verify::<H>(&rid));
            let v1_elapsed = t_v1.elapsed();
            assert!(ok_1);

            #[cfg(feature = "parallel-commit")]
            {
                let t_vm = Instant::now();
                let ok_m = proofs.par_iter().all(|p| p.verify::<H>(&rid));
                let vm_elapsed = t_vm.elapsed();
                assert!(ok_m);
                println!(
                    "  Proofs ({} samples, avg {:.1} B): verify 1T = {:.2} ms ({:.0} proofs/s) | {}T = {:.2} ms ({:.0} proofs/s, {:.2}x)",
                    sample_count,
                    avg_proof_bytes,
                    v1_elapsed.as_secs_f64() * 1000.0,
                    sample_count as f64 / v1_elapsed.as_secs_f64(),
                    max_threads,
                    vm_elapsed.as_secs_f64() * 1000.0,
                    sample_count as f64 / vm_elapsed.as_secs_f64(),
                    v1_elapsed.as_secs_f64() / vm_elapsed.as_secs_f64(),
                );
            }
        }
    }
    let _ = insert_time;
}

fn main() {
    let max_threads = max_cpu_threads();

    #[cfg(feature = "parallel-commit")]
    {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(max_threads)
            .build_global();
    }

    println!("==================================================================================");
    println!("  mHOT K={} + {} + Multi-Core CPU Benchmark", K, simd_backend_name());
    println!("==================================================================================");
    println!("Fanout K                  : {}", K);
    println!("Partial Key (PKey)        : {} bits ({} bytes)", PKey::BITS, std::mem::size_of::<PKey>());
    println!("Used Mask                 : {} bits", Mask::BITS);
    println!("PersistentHOTNode size    : {} bytes", std::mem::size_of::<PersistentHOTNode>());
    println!("SIMD backend              : {}", simd_backend_name());
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU ISA detected          : avx512f={}, avx512dq={}, avx512bw={}, avx512vl={}, avx2={}, bmi2={}",
        std::is_x86_feature_detected!("avx512f"),
        std::is_x86_feature_detected!("avx512dq"),
        std::is_x86_feature_detected!("avx512bw"),
        std::is_x86_feature_detected!("avx512vl"),
        std::is_x86_feature_detected!("avx2"),
        std::is_x86_feature_detected!("bmi2")
    );
    println!("Logical CPU threads (max) : {}", max_threads);
    #[cfg(feature = "parallel-commit")]
    println!("Rayon active threads      : {}", rayon::current_num_threads());
    println!("==================================================================================\n");

    verify_avx512_vs_scalar();
    println!("[OK] Differential verification passed: {} matches Scalar across all len=1..={}\n", simd_backend_name(), K);

    bench_simd_single_and_multicore(max_threads);

    let keys_100k = generate_keys(100_000, &KeyDistribution::Uniform256, 20260412);
    bench_tree_multicore::<Blake3Hasher>("Blake3", &keys_100k, max_threads);
    bench_tree_multicore::<Keccak256Hasher>("Keccak256", &keys_100k, max_threads);

    let keys_250k = generate_keys(250_000, &KeyDistribution::Uniform256, 20260413);
    bench_tree_multicore::<Blake3Hasher>("Blake3", &keys_250k, max_threads);

    println!("\nBenchmark completed successfully.");
}
