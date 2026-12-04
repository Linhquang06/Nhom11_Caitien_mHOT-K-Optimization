//! SIMD Search Performance Benchmark (supports K=16, K=32, K=64)

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use persistent_hot::config::{mask_for_len, Mask, PKey, K};
use persistent_hot::simd::{
    find_insert_position_scalar, simd_backend_name, simd_find_insert_position, simd_search,
    simd_search_scalar,
};

/// Generate test data: valid sparse partial keys array
fn generate_sparse_keys(len: usize) -> [PKey; K] {
    let mut keys = [0 as PKey; K];
    for (i, slot) in keys.iter_mut().take(len).enumerate() {
        *slot = i as PKey;
    }
    keys
}

/// Benchmark: Search performance (SIMD vs Scalar) with different len values
fn bench_simd_search(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("simd_search_k{}_{}", K, simd_backend_name()));

    for len in [1usize, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]
        .into_iter()
        .filter(|&l| l <= K)
    {
        let sparse_keys = generate_sparse_keys(len);
        let dense_key = (len / 2) as PKey;
        let mask: Mask = mask_for_len(len);

        group.bench_with_input(
            BenchmarkId::new("simd", len),
            &(sparse_keys, dense_key, mask),
            |b, (keys, dense, m)| {
                b.iter(|| simd_search(black_box(keys), black_box(*dense), black_box(*m)))
            },
        );

        group.bench_with_input(
            BenchmarkId::new("scalar", len),
            &(sparse_keys, dense_key, mask),
            |b, (keys, dense, m)| {
                b.iter(|| simd_search_scalar(black_box(keys), black_box(*dense), black_box(*m)))
            },
        );
    }

    group.finish();
}

/// Benchmark: find_insert_position (SIMD vs Scalar) with different len values
fn bench_simd_find_insert_position(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!(
        "simd_find_insert_position_k{}_{}",
        K,
        simd_backend_name()
    ));

    for len in [1usize, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]
        .into_iter()
        .filter(|&l| l <= K)
    {
        let sparse_keys = generate_sparse_keys(len);
        let sparse_key = (len / 2) as PKey;

        group.bench_with_input(
            BenchmarkId::new("simd", len),
            &(sparse_keys, sparse_key, len as u8),
            |b, (keys, key, l)| {
                b.iter(|| {
                    simd_find_insert_position(black_box(keys), black_box(*key), black_box(*l))
                })
            },
        );

        group.bench_with_input(
            BenchmarkId::new("scalar", len),
            &(sparse_keys, sparse_key, len as u8),
            |b, (keys, key, l)| {
                b.iter(|| {
                    find_insert_position_scalar(black_box(keys), black_box(*key), black_box(*l))
                })
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_simd_search, bench_simd_find_insert_position);
criterion_main!(benches);
