# persistent-hot Optimization Plan

> Generated: 2026-01-24
> **Last Updated: 2026-01-24 (revised after multiple rounds of sub-agent review and exploration)**
> Analysis Sources: Claude Explore Agent (x2), Gemini, Codex + 8x Review/Explore Agents

---

## Executive Summary

Based on multi-dimensional analysis and review revisions of the `persistent-hot` codebase, the following key optimization opportunities were identified:

| Category | Potential Benefit | Implementation Difficulty | Priority |
|------|---------|---------|--------|
| **Cache Clone Elimination (Arc)** | 30-50% | High | **P0** |
| **Database I/O Optimization** | 5-10% | Low | P1 |
| **Memory Efficiency Optimization** | 5-10% | Medium | P1 |
| **Code Quality Refactoring** | Maintainability | Medium | P1 |

**Core Bottleneck**: commit operations account for approximately **80%** of time (hash computation 40-50% + RocksDB I/O 30-40%)

> **Key Finding**: Cache Clone is the biggest bottleneck (accounting for 60-70% of cache operation cost), Arc optimization has the highest expected benefit

---

## Review Revision Summary

| Original Plan Item | Original Estimate | Revised Estimate | Reason |
|---------|--------|---------|------|
| write_buffered merging | 5-10% | **1-3%** | Just memory HashMap operations |
| Lookup returning Cow | Feasible | **Not feasible for Real nodes** | Lifetime issues |
| P0 Database I/O total benefit | 15-25% | **5-10%** | Bottleneck is flush + hashing |

---

## Part 1: Cache Clone Elimination (P0) NEW

> **Experimental Verification**: unbounded-cache (FxHashMap) is 10-12% faster than LRU, but will exhaust memory in production. Arc is the correct approach.

### 1.1 Arc Cache Optimization

**Root Cause**: Every `cache_get!` calls `.cloned()` causing deep copy

```rust
// Current problem (core.rs macro)
$cache.borrow_mut().get($key).cloned()  // Internal node ~2KB, leaf ~256B
```

**Data Structure Sizes**:
- Internal node `PersistentHOTNode`: ~2KB (32 children + 32 partial keys)
- Leaf node `LeafData`: ~256B (32B key + ~200B value)

**Optimization Approach**:
```rust
// Modify cache types
pub node_cache: RefCell<LruCache<NodeId, Arc<PersistentHOTNode>>>,
pub leaf_cache: RefCell<LruCache<NodeId, Arc<LeafData>>>,

// get_node returns Arc (only increments reference count, ~10ns)
pub fn get_node(&self, id: &NodeId) -> Result<Option<Arc<PersistentHOTNode>>> {
    if let Some(node) = cache_get!(self.node_cache, id) {
        return Ok(Some(node)); // Arc clone, no data copy
    }
    let node = Arc::new(PersistentHOTNode::from_bytes(&bytes)?);
    cache_put!(self.node_cache, *id, Arc::clone(&node));
    Ok(Some(node))
}
```

**Expected Benefits**:
- High-frequency queries: **30-50%** time reduction
- Memory allocation pressure: 30-40% reduction

**Experimental Data** (unbounded-cache comparison, only eliminating LRU overhead):
| Metric | LRU | FxHashMap | Difference |
|------|-----|-----------|------|
| Average epoch | 152ms | 136ms | **-10.5%** |
| Peak throughput | 386k ops/s | 476k ops/s | **+23.3%** |

> unbounded-cache only eliminates LRU linked list overhead, **Clone overhead still exists**. Arc can eliminate both simultaneously.

**Refactoring Scope**:
- `src/tree/core.rs`: cache types + get_node/get_leaf signatures
- `src/tree/lookup.rs`: all get_node calls
- `src/tree/insert.rs`: node modification logic (needs `Arc::make_mut`)
- `src/tree/commit.rs`: node processing
- `src/tree/helpers.rs`: helper methods
- Estimated 40+ functions need updating

---

## Part 2: Database I/O Optimization (P1)

> Review Correction: Total benefit revised from 15-25% down to **5-10%**

### 2.1 Merge write_buffered Calls

**Location**: `src/tree/commit.rs:276-281`

**Optimization Approach**:
```rust
let total_capacity = leaf_ops.len() + node_ops.len();
let mut all_ops = Vec::with_capacity(total_capacity);
all_ops.extend(leaf_ops);
all_ops.extend(node_ops);
if !all_ops.is_empty() {
    self.db.write_buffered(DBTransaction { ops: all_ops });
}
```

**Expected Benefit**: ~~5-10%~~ -> **1-3%** (just memory HashMap operations)

---

### 2.2 Skip Flush for Empty Commits

**Location**: `src/tree/commit.rs:146, 311`

**Optimization Approach**:
```rust
fn commit_deferred_write_buffer(&mut self) -> Result<(Option<NodeId>, bool)> {
    // ... returns (result, did_write)
}

fn commit_deferred(&mut self) -> Result<Option<NodeId>> {
    let (result, did_write) = self.commit_deferred_write_buffer()?;
    self.unflushed_epochs += 1;
    if did_write && (self.flush_interval == 0 || self.unflushed_epochs >= self.flush_interval) {
        self.db.flush()?;
        self.unflushed_epochs = 0;
    }
    Ok(result)
}
```

**Expected Benefit**: Avoids unnecessary I/O for empty epochs

---

## Part 3: Memory Efficiency Optimization (P1)

### 3.1 Arena Remove Option

**Location**: `src/tree/arena.rs`

**Key Finding**: `take()` is only used in tests (arena.rs:246, 296), can be safely removed

**Optimization Approach**:
```rust
pub struct PendingArena<T> {
    slots: Vec<T>,  // Direct storage, no Option
}

impl<T> PendingArena<T> {
    pub fn update(&mut self, index: usize, value: T) {
        debug_assert!(index < self.slots.len());
        self.slots[index] = value;  // Direct assignment
    }

    pub fn drain(&mut self) -> impl Iterator<Item = (usize, T)> + '_ {
        self.slots.drain(..).enumerate()  // No filter_map
    }
}
```

**Expected Benefit**: Eliminates Option overhead, better cache locality

---

### 3.2 Vec Pre-allocation

**Location**: `src/node/split.rs:75-76`, `src/tree/commit.rs:153-154`

**Optimization Approach**: Use `Vec::with_capacity()`

**Expected Benefit**: 2-5%

---

### 3.3 Lookup Returning Cow

> **Review Conclusion: Not feasible for Real nodes**

**Problem**: `get_leaf()` returns owned `LeafData`, cannot return `Cow::Borrowed`

**Lifetime Trap**:
```rust
fn lookup<'a>(&'a self, key: &[u8; 32]) -> Result<Option<Cow<'a, [u8]>>> {
    let leaf = self.get_leaf(&id)?;  // Temporary variable
    // Error: cannot return Cow::Borrowed(&leaf.value)
}
```

**Conclusion**:
- Not feasible for Real nodes
- Temp nodes can be optimized (1-2% benefit)
- **Recommendation**: Don't implement, Arc approach solves this together

---

### 3.4 Analysis Recursive Backtracking Pattern

**Location**: `src/tree/analysis.rs:398`

**Optimization Approach**: Use `&mut Vec` + push/pop backtracking

**Expected Benefit**: Eliminates GC pressure

---

## Part 4: Code Quality Refactoring (P1)

### 4.1 lookup.rs DRY Violation NEW

> Review New Finding: Omitted from original plan

**Location**: `src/tree/lookup.rs:70-107` vs `114-147`

**Problem**: `lookup_internal()` and `lookup_in_node()` are almost identical

**Recommendation**: Extract common logic, elevate priority to P0

---

### 4.2 get_node_by_ref() Already Exists

> Review Finding: Duplicate proposal in plan

**Location**: `src/tree/commit.rs:418-423`

**Recommendation**: Reuse existing method, don't re-implement

---

### 4.3 Decompose Long Functions

**Location**:
- `insert_with_stack_deferred`: Actually ~140 lines (not 200+)
- `commit_deferred_write_buffer`: Actually ~190 lines

**Recommendation**: Still recommend decomposition, but scale is smaller than expected

---

## Implementation Roadmap

### Phase 1: High-Benefit Optimizations (Focus)

| Task | File | Expected Benefit | Complexity |
|------|------|---------|--------|
| **Arc Cache Optimization** | Global | **30-50%** | High |
| lookup.rs DRY Fix | lookup.rs | Maintainability | Low |
| Vec Pre-allocation | split.rs, commit.rs | 2-5% | Low |

### Phase 2: Medium-Benefit Optimizations

| Task | File | Expected Benefit | Complexity |
|------|------|---------|--------|
| Arena Remove Option | arena.rs | Effective | Low |
| Merge write_buffered | commit.rs | 1-3% | Low |

### Phase 3: Code Quality

| Task | File | Expected Benefit |
|------|------|---------|
| Skip Flush for Empty Commits | commit.rs | Avoids unnecessary I/O |
| Decompose Long Functions | insert.rs, commit.rs | Maintainability |

---

## Testing Strategy

### Performance Benchmarks
```bash
# Benchmark command
CXXFLAGS="-include cstdint -Wno-error=array-bounds" \
cargo run --release -p asb-main --features async-flush,parallel-commit -- \
  -a hot --hash-algo blake3 --async-flush \
  -k 100k -b rocksdb --max-epoch 100 --commit-only --no-stat

# unbounded-cache comparison (for testing only, not for production)
cargo run --release -p asb-main --features async-flush,parallel-commit,unbounded-cache -- \
  -a hot --hash-algo blake3 --async-flush \
  -k 100k -b rocksdb --max-epoch 100 --commit-only --no-stat
```

### Revised Comparison Matrix

| Configuration | Baseline | After Phase 1 | After Phase 2 |
|------|------|-----------|-----------|
| 100k async | ~152ms | ~100-110ms | ~95-105ms |
| Peak throughput | ~386k ops/s | ~550-600k ops/s | ~570-620k ops/s |

> Estimated based on Arc optimization 30-50% + other 5-10%

---

## Risks and Mitigations

| Risk | Mitigation |
|------|---------|
| Arc refactoring has large scope | Incremental refactoring, optimize hot paths first |
| MSRV constraint (nightly-2023-01-20) | New dependencies need compatibility verification |
| unbounded-cache memory explosion | Use only for testing, production uses Arc approach |

---

## Appendix: Analysis Sources

### Initial Analysis
1. **Explore Agent (Architecture)**: Overall architecture, data flow, hotspot function analysis
2. **Explore Agent (Quality)**: Code quality issues, DRY violations, complexity analysis
3. **Gemini**: Memory efficiency, clone patterns, Cow optimization suggestions
4. **Codex**: Database layer optimization, batch writes, cache strategies

### Review Revisions
5. **Review Agent (Database I/O)**: write_buffered benefit revised down, temp_to_real node discontinuity issue
6. **Review Agent (Memory Efficiency)**: Cow not feasible for Real nodes, Arena take() only used in tests
7. **Review Agent (Code Quality)**: lookup.rs DRY violation, get_node_by_ref() already exists
8. **Review Agent (Overall Architecture)**: Benefit estimate corrections, priority adjustments

### Additional Exploration
9. **Explore Agent (LRU Cache)**: Clone is the main bottleneck, Arc optimization has highest benefit
10. **Bash Agent (Experiments)**: unbounded-cache benchmark verification, confirmed 10-12% improvement

### Excluded Optimizations (decided not to implement after exploration)
- **Batch Path Collection**: High complexity, conflicts with existing overflow handling
- **Hash/Serialization Caching**: Limited benefit, node content changes frequently causing low cache hit rate
- **temp_to_real Vec Replacement**: Node TempIds are non-contiguous after height-based layering, only leaves are feasible but limited benefit
- **Serialization Buffer Reuse**: thread-local buffer has high complexity, limited benefit
