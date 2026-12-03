//! Cache implementation benchmark for HOT tree NodeId access patterns
//!
//! Compares 6 cache implementations + RocksDB:
//! 1. lru::LruCache - Current implementation
//! 2. hashlink::LruCache + FxHasher - Faster LRU
//! 3. sieve_cache::SieveCache - SIEVE algorithm (2023)
//! 4. caches::lru::AdaptiveCache - ARC algorithm
//! 5. wtinylfu::WTinyLfuCache - W-TinyLFU algorithm
//! 6. arc_cache::ArcCache - Another ARC implementation
//! 7. RocksDB - Baseline disk-backed KV store

use caches::Cache; // Required for AdaptiveCache methods
use cfx_kvdb_rocksdb::{CompactionProfile, Database, DatabaseConfig};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use kvdb::{DBOp, DBTransaction};
use rand::prelude::*;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;
use std::path::Path;
use std::sync::Arc;
use tempdir::TempDir;

/// NodeId = 40 bytes (32-byte hash + 8-byte version)
type NodeId = [u8; 40];

/// Simulated node data (256 bytes typical node size)
type NodeData = [u8; 256];

const CACHE_CAPACITY: usize = 100_000;
const NUM_OPERATIONS: usize = 100_000;

/// Generate a NodeId from an index
fn make_node_id(index: u64) -> NodeId {
    let mut id = [0u8; 40];
    id[0..8].copy_from_slice(&index.to_le_bytes());
    for i in 8..40 {
        id[i] = ((index >> ((i - 8) % 8 * 8)) & 0xff) as u8;
    }
    id
}

/// Generate node data
fn make_node_data(index: u64) -> NodeData {
    let mut data = [0u8; 256];
    for i in 0..256 {
        data[i] = ((index + i as u64) & 0xff) as u8;
    }
    data
}

/// Generate Zipf-distributed indices (20% keys get 80% accesses)
fn generate_zipf_indices(count: usize, max_key: u64, rng: &mut impl Rng) -> Vec<u64> {
    let mut indices = Vec::with_capacity(count);
    let hot_keys = (max_key as f64 * 0.2) as u64;

    for _ in 0..count {
        if rng.gen::<f64>() < 0.8 {
            indices.push(rng.gen_range(0..hot_keys.max(1)));
        } else {
            indices.push(rng.gen_range(hot_keys..max_key));
        }
    }
    indices
}

/// Open a RocksDB database
fn open_rocksdb(path: &str) -> Database {
    let mut config = DatabaseConfig::with_columns(1);
    config.memory_budget = Some(256); // 256 MB block cache
    config.compaction = CompactionProfile::auto(Path::new(path));
    config.disable_wal = false;
    Database::open(&config, path).unwrap()
}

/// RocksDB wrapper that holds both DB and TempDir (to prevent cleanup)
struct RocksDbBench {
    db: Arc<Database>,
    _tempdir: TempDir,
}

impl RocksDbBench {
    fn new() -> Self {
        let tempdir = TempDir::new("cache_bench_rocksdb").unwrap();
        let db = Arc::new(open_rocksdb(tempdir.path().to_str().unwrap()));
        Self { db, _tempdir: tempdir }
    }

    fn insert(&self, key: &[u8], value: &[u8]) {
        let mut tx = DBTransaction::new();
        tx.ops.push(DBOp::Insert {
            col: 0,
            key: key.to_vec().into(),
            value: value.to_vec(),
        });
        self.db.write_buffered(tx);
    }

    fn flush(&self) {
        self.db.flush().unwrap();
    }

    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.db.get(0, key).unwrap()
    }
}

// ============================================================================
// Benchmark: Sequential Insert
// ============================================================================

fn bench_sequential_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("sequential_insert");
    group.throughput(Throughput::Elements(NUM_OPERATIONS as u64));

    // 1. lru::LruCache
    group.bench_function("lru", |b| {
        b.iter(|| {
            let mut cache = lru::LruCache::<NodeId, NodeData>::new(CACHE_CAPACITY);
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.put(key, value);
            }
            black_box(&cache);
        });
    });

    // 2. hashlink::LruCache + FxHasher
    group.bench_function("hashlink_fx", |b| {
        b.iter(|| {
            let mut cache = hashlink::LruCache::<NodeId, NodeData, BuildHasherDefault<FxHasher>>::with_hasher(
                CACHE_CAPACITY,
                BuildHasherDefault::<FxHasher>::default(),
            );
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.insert(key, value);
            }
            black_box(&cache);
        });
    });

    // 3. sieve_cache::SieveCache
    group.bench_function("sieve", |b| {
        b.iter(|| {
            let mut cache = sieve_cache::SieveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                .expect("Failed to create SieveCache");
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.insert(key, value);
            }
            black_box(&cache);
        });
    });

    // 4. caches::lru::AdaptiveCache (ARC)
    group.bench_function("arc_caches", |b| {
        b.iter(|| {
            let mut cache = caches::lru::AdaptiveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                .expect("Failed to create AdaptiveCache");
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.put(key, value);
            }
            black_box(&cache);
        });
    });

    // 5. wtinylfu::WTinyLfuCache
    group.bench_function("wtinylfu", |b| {
        b.iter(|| {
            let mut cache = wtinylfu::WTinyLfuCache::<NodeId, NodeData>::new(
                CACHE_CAPACITY,
                CACHE_CAPACITY * 4,
            );
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.put(key, value);
            }
            black_box(&cache);
        });
    });

    // 6. arc_cache::ArcCache
    group.bench_function("arc_cache", |b| {
        b.iter(|| {
            let mut cache = arc_cache::ArcCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                .expect("Failed to create ArcCache");
            for i in 0..NUM_OPERATIONS as u64 {
                let key = make_node_id(i);
                let value = make_node_data(i);
                cache.insert(key, value);
            }
            black_box(&cache);
        });
    });

    group.finish();
}

// ============================================================================
// Benchmark: Random Get with Zipf distribution (hot spot pattern)
// ============================================================================

fn bench_zipf_get(c: &mut Criterion) {
    let mut group = c.benchmark_group("zipf_get");
    group.throughput(Throughput::Elements(NUM_OPERATIONS as u64));

    let mut rng = StdRng::seed_from_u64(42);
    let access_indices = generate_zipf_indices(NUM_OPERATIONS, CACHE_CAPACITY as u64, &mut rng);

    let keys: Vec<NodeId> = (0..CACHE_CAPACITY as u64).map(make_node_id).collect();
    let values: Vec<NodeData> = (0..CACHE_CAPACITY as u64).map(make_node_data).collect();

    // 1. lru::LruCache
    group.bench_function("lru", |b| {
        let mut cache = lru::LruCache::<NodeId, NodeData>::new(CACHE_CAPACITY);
        for i in 0..CACHE_CAPACITY {
            cache.put(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get(&keys[idx as usize]));
            }
        });
    });

    // 2. hashlink::LruCache + FxHasher
    group.bench_function("hashlink_fx", |b| {
        let mut cache = hashlink::LruCache::<NodeId, NodeData, BuildHasherDefault<FxHasher>>::with_hasher(
            CACHE_CAPACITY,
            BuildHasherDefault::<FxHasher>::default(),
        );
        for i in 0..CACHE_CAPACITY {
            cache.insert(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get(&keys[idx as usize]));
            }
        });
    });

    // 3. sieve_cache::SieveCache
    group.bench_function("sieve", |b| {
        let mut cache = sieve_cache::SieveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
            .expect("Failed to create SieveCache");
        for i in 0..CACHE_CAPACITY {
            cache.insert(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get(&keys[idx as usize]));
            }
        });
    });

    // 4. caches::lru::AdaptiveCache (ARC)
    group.bench_function("arc_caches", |b| {
        let mut cache = caches::lru::AdaptiveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
            .expect("Failed to create AdaptiveCache");
        for i in 0..CACHE_CAPACITY {
            cache.put(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get(&keys[idx as usize]));
            }
        });
    });

    // 5. wtinylfu::WTinyLfuCache
    group.bench_function("wtinylfu", |b| {
        let mut cache = wtinylfu::WTinyLfuCache::<NodeId, NodeData>::new(
            CACHE_CAPACITY,
            CACHE_CAPACITY * 4,
        );
        for i in 0..CACHE_CAPACITY {
            cache.put(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get(&keys[idx as usize]));
            }
        });
    });

    // 6. arc_cache::ArcCache
    group.bench_function("arc_cache", |b| {
        let mut cache = arc_cache::ArcCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
            .expect("Failed to create ArcCache");
        for i in 0..CACHE_CAPACITY {
            cache.insert(keys[i], values[i]);
        }
        b.iter(|| {
            for &idx in &access_indices {
                black_box(cache.get_mut(&keys[idx as usize]));
            }
        });
    });

    // 7. RocksDB (MemTable + Block Cache)
    group.bench_function("rocksdb", |b| {
        let rocksdb = RocksDbBench::new();
        // Insert all keys
        for i in 0..CACHE_CAPACITY {
            rocksdb.insert(&keys[i], &values[i]);
        }
        rocksdb.flush(); // Ensure data is in SST/block cache
        b.iter(|| {
            for &idx in &access_indices {
                black_box(rocksdb.get(&keys[idx as usize]));
            }
        });
    });

    group.finish();
}

// ============================================================================
// Benchmark: Mixed workload (80% read, 20% write)
// ============================================================================

fn bench_mixed_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixed_80r_20w");
    group.throughput(Throughput::Elements(NUM_OPERATIONS as u64));

    let mut rng = StdRng::seed_from_u64(123);

    let mut operations: Vec<(bool, u64)> = Vec::with_capacity(NUM_OPERATIONS);
    for _ in 0..NUM_OPERATIONS {
        let is_read = rng.gen::<f64>() < 0.8;
        let idx = if rng.gen::<f64>() < 0.8 {
            rng.gen_range(0..(CACHE_CAPACITY as u64 / 5).max(1))
        } else {
            rng.gen_range(0..CACHE_CAPACITY as u64)
        };
        operations.push((is_read, idx));
    }

    let keys: Vec<NodeId> = (0..CACHE_CAPACITY as u64).map(make_node_id).collect();
    let values: Vec<NodeData> = (0..CACHE_CAPACITY as u64).map(make_node_data).collect();

    // 1. lru::LruCache
    group.bench_function("lru", |b| {
        b.iter_batched(
            || {
                let mut cache = lru::LruCache::<NodeId, NodeData>::new(CACHE_CAPACITY);
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.put(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get(&keys[idx as usize]));
                    } else {
                        cache.put(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // 2. hashlink::LruCache + FxHasher
    group.bench_function("hashlink_fx", |b| {
        b.iter_batched(
            || {
                let mut cache = hashlink::LruCache::<NodeId, NodeData, BuildHasherDefault<FxHasher>>::with_hasher(
                    CACHE_CAPACITY,
                    BuildHasherDefault::<FxHasher>::default(),
                );
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.insert(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get(&keys[idx as usize]));
                    } else {
                        cache.insert(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // 3. sieve_cache::SieveCache
    group.bench_function("sieve", |b| {
        b.iter_batched(
            || {
                let mut cache = sieve_cache::SieveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                    .expect("Failed to create SieveCache");
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.insert(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get(&keys[idx as usize]));
                    } else {
                        cache.insert(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // 4. caches::lru::AdaptiveCache (ARC)
    group.bench_function("arc_caches", |b| {
        b.iter_batched(
            || {
                let mut cache = caches::lru::AdaptiveCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                    .expect("Failed to create AdaptiveCache");
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.put(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get(&keys[idx as usize]));
                    } else {
                        cache.put(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // 5. wtinylfu::WTinyLfuCache
    group.bench_function("wtinylfu", |b| {
        b.iter_batched(
            || {
                let mut cache = wtinylfu::WTinyLfuCache::<NodeId, NodeData>::new(
                    CACHE_CAPACITY,
                    CACHE_CAPACITY * 4,
                );
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.put(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get(&keys[idx as usize]));
                    } else {
                        cache.put(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // 6. arc_cache::ArcCache
    group.bench_function("arc_cache", |b| {
        b.iter_batched(
            || {
                let mut cache = arc_cache::ArcCache::<NodeId, NodeData>::new(CACHE_CAPACITY)
                    .expect("Failed to create ArcCache");
                for i in 0..CACHE_CAPACITY / 2 {
                    cache.insert(keys[i], values[i]);
                }
                cache
            },
            |mut cache| {
                for &(is_read, idx) in &operations {
                    if is_read {
                        black_box(cache.get_mut(&keys[idx as usize]));
                    } else {
                        cache.insert(keys[idx as usize], values[idx as usize]);
                    }
                }
            },
            criterion::BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_sequential_insert,
    bench_zipf_get,
    bench_mixed_workload,
);
criterion_main!(benches);
