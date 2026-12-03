# Cache Benchmark Results (2026-01-24)

## Environment
- **Toolchain**: nightly-2023-01-20 (rustc 1.68)
- **Platform**: Linux 6.14.0-1018-aws
- **Cache Capacity**: 100,000 entries
- **Operations**: 100,000 per benchmark
- **NodeId Size**: 40 bytes (32-byte hash + 8-byte version)
- **NodeData Size**: 256 bytes

## Cache Implementations Tested
1. **lru 0.7** - Current implementation (baseline)
2. **hashlink 0.7 + FxHasher** - Faster LRU with FxHash
3. **sieve-cache 1.1** - SIEVE algorithm (2023, NSDI'24)
4. **caches 0.2 (AdaptiveCache)** - ARC algorithm
5. **wtinylfu 0.2** - W-TinyLFU algorithm
6. **arc-cache 0.2** - Another ARC implementation

## Results Summary

### Sequential Insert (100k operations)

| Cache | Time (ms) | Throughput (Melem/s) | vs LRU |
|-------|-----------|---------------------|--------|
| **sieve** | 8.09 | 12.36 | **+95% faster** |
| hashlink_fx | 12.42 | 8.05 | +27% faster |
| lru (baseline) | 15.81 | 6.32 | - |
| arc_caches | 20.94 | 4.78 | -24% slower |
| arc_cache | 22.68 | 4.41 | -30% slower |
| wtinylfu | 41.94 | 2.38 | -62% slower |

### Zipf Get (hotspot access: 20% keys account for 80% accesses)

| Cache | Time (ms) | Throughput (Melem/s) | vs LRU |
|-------|-----------|---------------------|--------|
| **hashlink_fx** | 4.45 | 22.49 | **+23% faster** |
| lru (baseline) | 5.47 | 18.27 | - |
| sieve | 6.27 | 15.96 | -13% slower |
| arc_caches | 14.84 | 6.74 | -63% slower |
| arc_cache | 15.86 | 6.31 | -65% slower |
| wtinylfu | 35.40 | 2.82 | -85% slower |

### Mixed Workload (80% read, 20% write)

| Cache | Time (ms) | Throughput (Melem/s) | vs LRU |
|-------|-----------|---------------------|--------|
| **hashlink_fx** | 6.93 | 14.44 | **+50% faster** |
| sieve | 7.54 | 13.27 | +38% faster |
| lru (baseline) | 10.39 | 9.62 | - |
| arc_caches | 20.16 | 4.96 | -48% slower |
| arc_cache | 24.80 | 4.03 | -58% slower |
| wtinylfu | 41.88 | 2.39 | -75% slower |

## Analysis

### Top Performers

1. **hashlink + FxHasher**: Best overall performance
   - Sequential Insert: +27% faster than lru
   - Zipf Get: +23% faster than lru
   - Mixed Workload: +50% faster than lru
   - **Recommended for HOT tree node cache**

2. **sieve-cache**: Strongest insert performance
   - Sequential Insert: +95% faster than lru (fastest)
   - Zipf Get: -13% slower than lru
   - Mixed Workload: +38% faster than lru
   - Suitable for write-heavy, read-light scenarios

### Underperformers

3. **ARC implementations (caches, arc-cache)**:
   - Overhead approximately 2-3x LRU
   - Not suitable for high-frequency single-threaded access

4. **wtinylfu**:
   - Overhead approximately 4-6x LRU
   - Count-Min Sketch maintenance cost too high

## Recommendation

For HOT tree's node cache, **hashlink 0.7 + FxHasher** is the best choice:

1. **API compatible**: Almost identical to lru::LruCache
2. **All-scenario optimization**: Significant improvements in insert, read, and mixed workloads
3. **Memory efficient**: No extra metadata overhead (vs ARC/TinyLFU)
4. **MSRV compatible**: 1.36 (well below project's required 1.68)

### Migration Path

```rust
// Before
use lru::LruCache;
let cache = LruCache::new(capacity);

// After
use hashlink::LruCache;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;

type FxBuildHasher = BuildHasherDefault<FxHasher>;
let cache = LruCache::<K, V, FxBuildHasher>::with_hasher(
    capacity,
    FxBuildHasher::default(),
);
```

### Expected Impact

- perf analysis shows LRU cache accounts for ~7.52% CPU
- Expected to save 2-3% overall CPU time after replacement
- May be more significant in commit-heavy scenarios (due to 27% insert improvement)
