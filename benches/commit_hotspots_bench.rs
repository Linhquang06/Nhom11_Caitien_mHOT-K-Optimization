use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, Criterion, Throughput,
};
use kvdb_memorydb::create;
use persistent_hot::{Blake3Hasher, HOTTree, HashingMode};
use std::sync::Arc;

fn bench_commit_hotspots(c: &mut Criterion) {
    let mut group = c.benchmark_group("commit_hotspots");

    for size in [10_000u32, 50_000, 100_000, 500_000, 1_000_000] {
        group.throughput(Throughput::Elements(size as u64));

        let keys: Vec<[u8; 32]> = (0..size)
            .map(|i| {
                let mut key = [0u8; 32];
                key[0..4].copy_from_slice(&i.to_be_bytes());
                key
            })
            .collect();

        group.bench_function(format!("commit_only_{}", size), |b| {
            b.iter_batched(
                || {
                    let db = Arc::new(create(1));
                    let mut tree = HOTTree::<Blake3Hasher>::with_mode(
                        db,
                        0,
                        HashingMode::Deferred,
                    );

                    for key in &keys {
                        tree.insert(key, vec![0u8; 32]).unwrap();
                    }

                    tree
                },
                |mut tree| {
                    tree.commit(1).unwrap();
                    black_box(tree);
                },
                BatchSize::LargeInput,
            )
        });
    }

    group.finish();
}

criterion_group!(benches, bench_commit_hotspots);
criterion_main!(benches);
