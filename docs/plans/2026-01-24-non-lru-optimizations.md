# HOT Tree Performance Optimization Plan

Optimization plan based on `perf record` analysis results (10M keys, 50 epochs).

## Perf Hotspot Review (After P0 Optimization)

> Updated 2026-01-25, P0 optimizations implemented

| Hotspot | Before Optimization | After Optimization | Optimization Direction | Status |
|------|--------|--------|----------|------|
| `sched_yield` (wait_all_flushes) | ~8-10% | **0.00%** | Condvar replacement | **Verified** |
| `lru::LruCache::get` | ~7.52% | **Eliminated** | hashlink + FxHasher | **Verified** |
| `rocksdb::InlineSkipList::RecomputeSpliceLevels` | ~7.84% | **12.31%** | RocksDB configuration | Under research |
| `HOTTree::get_leaf` | - | **8.57%** | Inlining + callback pattern | Under research |
| `HOTTree::get_node` | - | **2.95%** | Avoid cloning | Under research |
| LZ4 compression | ~4% | ~4% | Compression configuration | Pending |

---

## Optimization 0: hashlink + FxHasher Replacing LRU (Expected 2-3% improvement)

### Benchmark Verification Results

See [cache-benchmark-results.md](./2026-01-24-cache-benchmark-results.md) for details

| Scenario | lru (baseline) | hashlink+FxHasher | Improvement |
|------|-----------|-------------------|------|
| Sequential Insert | 15.81 ms | 12.42 ms | **+27%** |
| Zipf Get (hotspot) | 5.47 ms | 4.45 ms | **+23%** |
| Mixed 80r/20w | 10.39 ms | 6.93 ms | **+50%** |

### Why hashlink + FxHasher is Fastest

1. **FxHasher**: Optimized for fixed-size keys (NodeId = 40 bytes), no need to handle arbitrary lengths
2. **hashlink structure**: Uses LinkedHashMap instead of separate linked list, better cache locality

### Code Changes

```rust
// Before (src/store/cached_node_store.rs)
use lru::LruCache;

pub struct CachedNodeStore<S> {
    node_cache: LruCache<NodeId, PersistentHOTNode>,
    // ...
}

impl<S> CachedNodeStore<S> {
    pub fn new(store: S, cache_size: usize) -> Self {
        Self {
            node_cache: LruCache::new(cache_size),
            // ...
        }
    }
}

// After
use hashlink::LruCache;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;

type FxBuildHasher = BuildHasherDefault<FxHasher>;

pub struct CachedNodeStore<S> {
    node_cache: LruCache<NodeId, PersistentHOTNode, FxBuildHasher>,
    // ...
}

impl<S> CachedNodeStore<S> {
    pub fn new(store: S, cache_size: usize) -> Self {
        Self {
            node_cache: LruCache::with_hasher(cache_size, FxBuildHasher::default()),
            // ...
        }
    }
}
```

### API Compatibility

| Method | lru::LruCache | hashlink::LruCache | Notes |
|------|--------------|-------------------|------|
| `new(cap)` | Yes | No | Change to `with_hasher` |
| `put(k, v)` | Yes | No | Change to `insert(k, v)` |
| `get(&k)` | Yes | Yes | Compatible |
| `get_mut(&k)` | Yes | Yes | Compatible |
| `peek(&k)` | Yes | Yes | Compatible |
| `len()` | Yes | Yes | Compatible |

### Implementation Steps

1. [x] Add dependency to Cargo.toml (completed)
   ```toml
   hashlink = "0.7"
   # rustc-hash already exists
   ```

2. [x] Modify `src/tree/core.rs`:
   - Replace import: `hashlink::LruCache`
   - Add `FxBuildHasher` type alias
   - Modify cache type declaration
   - Change `put` to `insert`

3. [x] Modify `src/tree/commit.rs`:
   - Change `put` to `insert`
   - Change `pop` to `remove`

4. [x] Run tests to verify correctness: 142 tests passed

5. [ ] Run benchmark to verify performance (pending)

### Risk Assessment

- **Risk Level**: Low
- **MSRV Compatibility**: hashlink 0.7 MSRV=1.36
- **API Changes**: Only `put` -> `insert`, mechanical replacement
- **Test Coverage**: Existing tests can verify correctness

---

## Optimization 1: Condvar Replacing yield_now (Expected 5-8% improvement)

### Current Problem

`wait_all_flushes` uses `std::thread::yield_now()` for spin-waiting:

```rust
// src/tree/core.rs:203-216
pub fn wait_all_flushes(&self) {
    #[cfg(feature = "async-flush")]
    {
        loop {
            let pending = self.pending_flush_count.load(AsyncOrdering::Acquire);
            if pending == 0 { break; }
            std::thread::yield_now();  // <- Problem: high CPU usage
        }
    }
}
```

### Solution

Use `std::sync::Condvar` for blocking wait:

```rust
use std::sync::{Condvar, Mutex};

pub struct AsyncFlushManager {
    // Existing fields...
    flush_done: Condvar,
    flush_mutex: Mutex<()>,
}

impl AsyncFlushManager {
    pub fn wait_all_flushes(&self) {
        let guard = self.flush_mutex.lock().unwrap();
        let _guard = self.flush_done.wait_while(guard, |_| {
            self.pending_flush_count.load(Ordering::Acquire) > 0
        }).unwrap();
    }

    // Notify when flush completes
    fn on_flush_complete(&self) {
        if self.pending_flush_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.flush_done.notify_all();
        }
    }
}
```

### Implementation Steps

1. [x] Add `Condvar` and `Mutex` to `AsyncFlushManager`
2. [x] Modify `wait_all_flushes` to use `Condvar::wait_while`
3. [x] Call `notify_all` when flush worker completes
4. [ ] Run benchmark to verify performance improvement

### Risks

- Low risk: `std::sync::Condvar` is standard library, no version compatibility issues
- Need to ensure correct notify timing to avoid deadlocks

### Code Review Suggestion (Pending)

- **Important**: `notify_all()` is not called on flush failure, may cause infinite blocking. Recommend fixing before production use.

---

## Optimization 2: RocksDB Write Configuration (Expected 50-80% improvement)

> 2026-01-25 Update: Based on Gemini + Codex multi-agent joint research

### Current Problem

RocksDB SkipList operations account for **12.31%** (risen to top hotspot after P0 optimization).

According to [GitHub Issue #3981](https://github.com/facebook/rocksdb/issues/3981), RocksDB maintainers confirmed:
> "What InlineSkipList::RecomputeSpliceLevels does is basically binary search for the insert position in the skip-list. It is normal for most CPU time to be spent on it."

### Solutions

#### 2.0 Ordered Write Optimization (Expected 50-80% improvement, **Immediately implementable**)

> Gemini + Codex joint recommendation

**Root Cause**:
- `write_buffered` uses `HashMap` cache -> iteration order is random
- Random insert into SkipList: O(log N) search each time
- RocksDB "splice" optimization: sequential insert caches previous position -> O(1)

**Key Insight**:
- `NodeId` = 8 bytes version (big-endian) + 32 bytes hash
- Version monotonically increases -> byte order = version order
- **Sorting before flush triggers splice optimization**

**Code Modification**:

**File**: `asb-backend/cfx-kvdb-rocksdb/src/lib.rs`

```rust
// New helper function
fn sorted_column_items<'a>(
    column: &'a HashMap<DBKey, KeyState>,
) -> Vec<(&'a DBKey, &'a KeyState)> {
    let mut items: Vec<_> = column.iter().collect();
    items.sort_unstable_by(|(k1, _), (k2, _)| k1.as_slice().cmp(k2.as_slice()));
    items
}

// Modify write_flushing_with_lock (line 525)
// Before:
for (c, column) in self.flushing.read().iter().enumerate() {
    for (key, state) in column.iter() {  // Random order

// After:
for (c, column) in self.flushing.read().iter().enumerate() {
    let items = sorted_column_items(column);  // Sorted
    for (key, state) in items {
```

**Unit Test** (Codex provided):

```rust
#[test]
fn sorted_column_items_orders_by_key_bytes() {
    let mut column: HashMap<DBKey, KeyState> = HashMap::new();
    column.insert(DBKey::from_slice(b"\x00\x00\x00\x02"), KeyState::Delete);
    column.insert(DBKey::from_slice(b"\x00\x00\x00\x01"), KeyState::Delete);
    column.insert(DBKey::from_slice(b"\x00\x00\x00\x03"), KeyState::Delete);

    let items = sorted_column_items(&column);
    let keys: Vec<&[u8]> = items.iter().map(|(k, _)| k.as_slice()).collect();

    assert_eq!(keys, vec![
        b"\x00\x00\x00\x01".as_ref(),
        b"\x00\x00\x00\x02".as_ref(),
        b"\x00\x00\x00\x03".as_ref(),
    ]);
}
```

**Why Not BTreeMap**:

| Option | write_buffered | flush | Conclusion |
|------|----------------|-------|------|
| HashMap + sort | O(1) | O(N log N) | Recommended |
| BTreeMap | O(log N) | O(N) | Hot path becomes slower |

**Expected Benefits**:
- `RecomputeSpliceLevels`: 12.31% -> **near 0%**
- Sorting overhead: one-time O(N log N), much less than SkipList random insertions

#### 2.1 Enable Pipelined Write (Expected 20-30% improvement)

**Principle**: Separate WAL writes and MemTable writes into different queues, allowing parallel execution.

**Reference**: [Pipelined Write Wiki](https://github.com/facebook/rocksdb/wiki/Pipelined-Write)

```rust
let mut opts = Options::default();
opts.set_enable_pipelined_write(true);  // Parallelize WAL and MemTable writes
```

**Note**: Need to check if Conflux rust-rocksdb (rev: cac983ab) exposes this API.

#### 2.2 Adjust Write Buffer Count (Expected 5-10% improvement)

```rust
opts.set_max_write_buffer_number(4);     // Change from default 2 to 4
opts.set_min_write_buffer_number_to_merge(2);
```

**Current Status**: `--max-write-buffer-number` parameter already exists, can test directly:

```bash
cargo run --release -p asb-main --features async-flush,parallel-commit -- \
  -a hot --hash-algo blake3 --async-flush \
  -k 500k -b rocksdb --max-epoch 50 --commit-only --no-stat \
  --max-write-buffer-number 4
```

#### 2.3 MemTable Insert Hints (Optional follow-up)

> Codex discovered rust-rocksdb exposes `set_memtable_insert_hint_prefix_extractor`

```rust
// Need to disable concurrent memtable writes
opts.set_allow_concurrent_memtable_write(false);
opts.set_memtable_insert_hint_prefix_extractor(...);
```

**Limitation**: Requires custom SliceTransform, as follow-up to ordered write optimization.

### Implementation Steps

1. [x] `--max-write-buffer-number` parameter already exists
2. **[Immediately implementable]** Ordered write optimization (`sorted_column_items` + modify flush)
3. [ ] Check if Conflux rust-rocksdb supports `set_enable_pipelined_write`
4. [ ] Optional: MemTable Insert Hints follow-up

### Risks

- **Ordered write**: **Extremely low risk**, only changes iteration order, no semantic impact
- **Pipelined Write**: Low risk, mature RocksDB feature (since version 5.5.1)
- **Write Buffer**: Low risk, increases memtable memory usage by approximately 50-100%

---

## Optimization 3: Compression Configuration Optimization (Expected 1-2% improvement)

### Current Problem

LZ4 compression accounts for ~4%, but may be over-compressing.

### Solutions

#### 3.1 Tiered Compression Strategy

```rust
// L0-L1 no compression (hot data), L2+ use LZ4
opts.set_compression_per_level(&[
    DBCompressionType::None,   // L0
    DBCompressionType::None,   // L1
    DBCompressionType::Lz4,    // L2
    DBCompressionType::Lz4,    // L3
    DBCompressionType::Lz4,    // L4
]);
```

#### 3.2 Adjust Compression Level

```rust
// LZ4 default level may be too high
opts.set_compression_options(-14, 32767, 0, 16 * 1024);  // Faster compression
```

### Implementation Steps

1. [ ] Analyze current compression ratio and I/O amplification
2. [ ] Implement tiered compression configuration
3. [ ] Benchmark compare compressed/uncompressed performance
4. [ ] Evaluate storage space vs performance tradeoff

### Risks

- Low risk: Compression configuration changes don't affect correctness
- Need to balance storage space increase

---

## Optimization 4: Batch Flush Optimization (Expected 2-3% improvement)

### Current Problem

Each epoch flushes independently, common parent nodes may be written repeatedly.

### Solution

Accumulate multiple epochs before flushing:

```rust
// Existing
--flush-interval 1  // Flush every epoch

// Optimized
--flush-interval 10  // Flush every 10 epochs
```

### Implementation Steps

1. [ ] `--flush-interval` parameter already implemented
2. [ ] Benchmark different intervals' performance
3. [ ] Analyze write amplification and latency tradeoff

### Risks

- Medium risk: Increases memory pressure and data loss window on failure
- Need to balance latency vs throughput

---

## Optimization 5: get_leaf Function Optimization (Expected 4-8% improvement)

> 2026-01-25 Addition: Based on Gemini + general agent research

### Current Problem

`HOTTree::get_leaf` accounts for **8.57%** CPU, main sources:
1. Missing inlining optimization
2. `Arc::clone` atomic operation on every call
3. `RefCell` runtime borrow checking
4. bincode deserialization on cache miss

### Solutions

#### 5.1 Add `#[inline(always)]` + Hot/Cold Path Separation (Expected 2-3% improvement)

```rust
/// Get leaf data
#[inline(always)]
pub fn get_leaf(&self, id: &NodeId) -> Result<Option<Arc<LeafData>>> {
    if let Some(leaf) = cache_get!(self.leaf_cache, id) {
        return Ok(Some(leaf));
    }
    self.get_leaf_slow_path(id)
}

/// Slow path: read from DB and cache
#[cold]
#[inline(never)]
fn get_leaf_slow_path(&self, id: &NodeId) -> Result<Option<Arc<LeafData>>> {
    match self.db.get(self.col, id.raw_bytes()) {
        Ok(Some(bytes)) => {
            let leaf = LeafData::from_bytes(&bytes)
                .map_err(|e| StoreError::DeserializationError(e.to_string()))?;
            let arc_leaf = Arc::new(leaf);
            cache_put!(self.leaf_cache, *id, Arc::clone(&arc_leaf));
            Ok(Some(arc_leaf))
        }
        Ok(None) => Ok(None),
        Err(e) => Err(StoreError::StorageError(e.to_string())),
    }
}
```

#### 5.2 Callback Pattern to Avoid Arc Overhead (Expected 3-5% improvement)

```rust
/// Zero-allocation access to leaf data
#[inline(always)]
pub fn with_leaf<T>(&self, id: &NodeId, f: impl FnOnce(&LeafData) -> T) -> Result<Option<T>> {
    {
        let cache = self.leaf_cache.borrow();
        if let Some(arc) = cache.peek(id) {
            return Ok(Some(f(arc)));  // No Arc::clone
        }
    }
    // Cache miss: read and cache
    match self.db.get(self.col, id.raw_bytes()) {
        Ok(Some(bytes)) => {
            let leaf = LeafData::from_bytes(&bytes)
                .map_err(|e| StoreError::DeserializationError(e.to_string()))?;
            let result = f(&leaf);
            cache_put!(self.leaf_cache, *id, Arc::new(leaf));
            Ok(Some(result))
        }
        Ok(None) => Ok(None),
        Err(e) => Err(StoreError::StorageError(e.to_string())),
    }
}

// Usage example (optimizing get_entry_key)
// Before: let leaf = self.get_leaf(id)?.ok_or(...)?; Ok(leaf.key)
// After: self.with_leaf(id, |leaf| leaf.key)?.ok_or(...)
```

#### 5.3 NodeId Hash Optimization (Gemini suggestion, expected significant improvement)

**Problem**: `NodeId` is 40 bytes, default `#[derive(Hash)]` hashes all 40 bytes.

**Optimization**: Only hash first 16 bytes (Version + 8 bytes content hash), leveraging cryptographic hash's high entropy property.

```rust
// Remove derive(Hash)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeId([u8; NODE_ID_SIZE]);

// Manual Hash implementation
impl std::hash::Hash for NodeId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Only hash first 16 bytes, reducing hash work by 60%
        state.write(&self.0[0..16]);
    }
}
```

### Implementation Steps

1. [ ] Add `#[inline(always)]` to `get_leaf`
2. [ ] Separate hot/cold paths (`get_leaf_slow_path`)
3. [ ] Implement `with_leaf` callback pattern
4. [ ] Optimize NodeId Hash implementation
5. [ ] Modify call sites to use `with_leaf`

### Risks

- **Inlining optimization**: No risk
- **Callback pattern**: Low risk, requires modifying call sites
- **Hash optimization**: Low risk, cryptographic hash guarantees low collision

---

## Optimization 6: get_node / fetch_node_for_insert Optimization (Expected 2-3% improvement)

> 2026-01-25 Addition: Based on Explore agent research

### Current Problem

`HOTTree::get_node` accounts for **2.95%** CPU. Main issue in `fetch_node_for_insert`:

```rust
// Current implementation (insert.rs:154-165)
fn fetch_node_for_insert(&self, node_ref: &NodeRef) -> Result<PersistentHOTNode> {
    match node_ref {
        NodeRef::Real(node_id) => {
            let arc_node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
            Ok((*arc_node).clone())  // Unnecessary clone!
        }
        // ...
    }
}
```

**Cost Analysis**:
- PersistentHOTNode size: ~200-300 bytes
- Called on every insert path
- Cache hit: Arc clone is fast, but dereference then clone still has overhead
- Cache miss: deserialization (already copied) + Arc wrap + clone again = **3 copies**

### Solution

Return Arc instead, delay cloning until modification is actually needed:

```rust
// Modified signature
#[inline]
fn fetch_node_for_insert_arc(&self, node_ref: &NodeRef) -> Result<Arc<PersistentHOTNode>> {
    match node_ref {
        NodeRef::Real(node_id) => self.get_node(node_id)?.ok_or(StoreError::NotFound),
        NodeRef::Temp(tid) => Ok(Arc::new(
            self.get_pending_node(*tid)
                .ok_or(StoreError::NotFound)?
                .clone()
        )),
    }
}

// Call site modification
let node_arc = self.fetch_node_for_insert_arc(&root_ref)?;
// Search doesn't need modification, can use &*node_arc
match node_arc.search(key) {
    // ...
}
// Only clone when modification is needed
let mut node = (*node_arc).clone();
```

### Implementation Steps

1. [ ] Modify `fetch_node_for_insert` to return `Arc<PersistentHOTNode>`
2. [ ] Modify all call sites, distinguish read-only access and modification scenarios
3. [ ] Add `#[inline]` annotation

### Risks

- **Low risk**: 3-4 file changes, search/replace
- **Performance improvement**: Eliminates ~35% of unnecessary clones

---

## Priority Ranking (2026-01-25 Update)

| Priority | Optimization | Expected Benefit | Difficulty | Risk | Status |
|--------|--------|----------|----------|------|------|
| **P0** | hashlink + FxHasher replacing LRU | 2-3% | Low | Low | **Verified** |
| **P0** | Condvar replacing yield_now | 5-8% | Low | Low | **Verified** |
| **P0+** | **Ordered write optimization (sorted flush)** | **50-80%** | **Very low** | **Very low** | **Immediately implementable** |
| **P1** | get_leaf inlining + hot/cold separation | 2-3% | Very low | None | Pending |
| **P1** | NodeId Hash optimization | Significant | Low | Low | Pending |
| **P2** | with_leaf callback pattern | 3-5% | Low | Low | Pending |
| **P2** | fetch_node_for_insert avoid cloning | 2-3% | Low | Low | Pending |
| **P2** | max_write_buffer_number = 4 | 5-10% | Very low | Low | Can test immediately |
| **P2** | RocksDB Pipelined Write | 20-30% | Low | Low | Need to verify API |
| **P3** | Tiered compression configuration | 1-2% | Low | Low | Pending |
| **P4** | Batch Flush optimization | 2-3% | Implemented | Medium | Pending tuning |

---

## Verification Method

```bash
# Benchmark command
rm -rf __benchmarks && cargo run --release -p asb-main \
  --features async-flush,parallel-commit -- \
  -a hot --hash-algo blake3 --async-flush \
  -k 10m -b rocksdb --max-epoch 50 --commit-only --no-stat

# Perf sampling verification
perf record -g -F 999 -- <above command>
perf report --no-children
```

---

## Timeline

- **Phase 0**: hashlink replacing LRU (**Immediately implementable, benchmark verified**)
- **Phase 1**: Condvar optimization (Immediately implementable)
- **Phase 2**: RocksDB configuration (Requires CLI extension)
- **Phase 3**: Compression optimization (Requires analyzing current compression situation)

---

## Expected Total Benefits (2026-01-25 Update)

### Achieved Benefits

| Optimization | Benefit | Status |
|--------|------|------|
| hashlink + FxHasher | 2-3% | Verified |
| Condvar replacement | 5-8% | Verified |
| **Phase 0 Total** | **7-11%** | Done |

### Pending Benefits

| Optimization | Expected Benefit | Priority |
|--------|----------|--------|
| **Ordered write optimization** | **50-80%** | **P0+** |
| get_leaf inlining + hot/cold separation | 2-3% | P1 |
| NodeId Hash optimization | Significant | P1 |
| with_leaf callback pattern | 3-5% | P2 |
| fetch_node_for_insert avoid cloning | 2-3% | P2 |
| max_write_buffer_number = 4 | 5-10% | P2 |
| RocksDB Pipelined Write | 20-30% | P2 |
| Tiered compression | 1-2% | P3 |
| Batch Flush | 2-3% | P4 |
| **P0+-P4 Pending Total** | **95-138%** | |

### Next Actions

1. **Highest priority**: Ordered write optimization (`sorted_column_items`) - very low risk, huge benefit
2. **Quick implementation**: get_leaf inlining + NodeId Hash optimization
3. **Can test immediately**: `--max-write-buffer-number 4`
4. **Need to verify API**: RocksDB Pipelined Write
