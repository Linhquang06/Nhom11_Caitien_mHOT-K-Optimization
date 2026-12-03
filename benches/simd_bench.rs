//! SIMD Search Performance Benchmark

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use persistent_hot::simd_search;
use persistent_hot::simd_find_insert_position;

/// Generate test data: valid sparse partial keys array
fn generate_sparse_keys(len: u8) -> [u32; 32] {
    let mut keys = [0u32; 32];
    for i in 0..len as usize {
        // Generate increasing sparse keys (simulating real-world scenario)
        keys[i] = i as u32;
    }
    keys
}

/// Benchmark: Search performance with different len values
fn bench_simd_search(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_search");

    for len in [1u8, 4, 8, 12, 16, 20, 24, 28, 32] {
        let sparse_keys = generate_sparse_keys(len);
        let dense_key = (len / 2) as u32; // Search middle position

        group.bench_with_input(
            BenchmarkId::new("len", len),
            &(sparse_keys, dense_key, len),
            |b, (keys, dense, l)| {
                b.iter(|| simd_search(black_box(keys), black_box(*dense), black_box(*l as u32)))
            },
        );
    }

    group.finish();
}

/// Benchmark: find_insert_position with different len values
fn bench_simd_find_insert_position(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_find_insert_position");

    for len in [1u8, 4, 8, 12, 16, 20, 24, 28, 32] {
        let sparse_keys = generate_sparse_keys(len);
        let sparse_key = (len / 2) as u32;

        group.bench_with_input(
            BenchmarkId::new("len", len),
            &(sparse_keys, sparse_key, len),
            |b, (keys, key, l)| {
                b.iter(|| simd_find_insert_position(black_box(keys), black_box(*key), black_box(*l)))
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_simd_search, bench_simd_find_insert_position);
criterion_main!(benches);
