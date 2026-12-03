//! HOTTree commit related logic
//!
//! Contains deferred hashing commit, version management, and other features.

use std::sync::Arc;

use kvdb::{DBOp, DBTransaction};

#[cfg(feature = "parallel-commit")]
use rayon::prelude::*;

use crate::hash::Hasher;
use crate::node::{LeafData, NodeId, NodeRef, PersistentHOTNode, LEAF_FLAG};
use crate::store::{Result, StoreError};

use super::arena::PendingArena;
use super::core::{CommitCachePolicy, HOTTree, HashingMode};

// ============================================================================
// Commit helper types
// ============================================================================

/// Commit context, used to pass state between helper methods
struct CommitContext {
    /// Temp -> Real mapping (leaf nodes)
    ///
    /// Uses vector indexing instead of HashMap lookup, index is TempId & !LEAF_FLAG
    temp_to_real_leaf: Vec<Option<NodeId>>,
    /// Temp -> Real mapping (internal nodes)
    ///
    /// Uses vector indexing instead of HashMap lookup, index is TempId
    temp_to_real_node: Vec<Option<NodeId>>,
    /// Leaf DB operations
    leaf_ops: Vec<DBOp>,
    /// Node DB operations
    node_ops: Vec<DBOp>,
    /// Current version
    version: u64,
    /// DB column number
    col: u32,
}

impl CommitContext {
    /// Resolve TempId to Real NodeId
    ///
    /// Distinguishes between leaf and internal nodes based on LEAF_FLAG, uses vector indexing for direct access.
    #[inline]
    fn resolve_temp_to_real(&self, tid: u64) -> Option<NodeId> {
        if (tid & LEAF_FLAG) != 0 {
            let idx = (tid & !LEAF_FLAG) as usize;
            self.temp_to_real_leaf.get(idx).copied().flatten()
        } else {
            let idx = tid as usize;
            self.temp_to_real_node.get(idx).copied().flatten()
        }
    }
}

/// Merge leaf and node DB operations, reusing leaf_ops buffer
///
/// Uses `append` to move node_ops' underlying storage, avoiding element-by-element copying.
/// Maintains order with leaf_ops first, node_ops second.
#[inline]
fn merge_ops(mut leaf_ops: Vec<DBOp>, mut node_ops: Vec<DBOp>) -> Vec<DBOp> {
    leaf_ops.append(&mut node_ops);
    leaf_ops
}

/// Commit precondition check result
enum CommitPreconditionResult {
    /// Early return, no further processing needed
    EarlyReturn((Option<NodeId>, bool)),
    /// Continue processing, return root_tid
    Continue(u64),
}

// ============================================================================
// Conditional compilation helper macros (kept in sync with core.rs)
// ============================================================================

/// Conditional parallel map (serial path with pre-allocation optimization)
macro_rules! maybe_parallel_map_cap {
    ($iter:expr, $threshold:expr, $f:expr) => {{
        #[cfg(feature = "parallel-commit")]
        {
            let vec = $iter;
            let len = vec.len();
            if len >= $threshold {
                // Parallel path: rayon internal allocation optimization
                vec.into_par_iter().map($f).collect::<Vec<_>>()
            } else {
                // Serial path: pre-allocate exact capacity
                let mut result = Vec::with_capacity(len);
                result.extend(vec.into_iter().map($f));
                result
            }
        }
        #[cfg(not(feature = "parallel-commit"))]
        {
            let _ = $threshold;
            let vec = $iter;
            let mut result = Vec::with_capacity(vec.len());
            result.extend(vec.into_iter().map($f));
            result
        }
    }};
}

/// Cache removal (using RefCell wrapper)
macro_rules! cache_remove {
    ($cache:expr, $key:expr) => {
        $cache.borrow_mut().remove($key)
    };
}

impl<H: Hasher> HOTTree<H> {
    // ========== Public Commit API ==========

    /// Commit pending nodes and return root node ID
    ///
    /// Executes different operations based on hashing mode:
    /// - `Immediate`: Directly returns current `root_id` (no-op)
    /// - `Deferred`: Batch computes hashes and persists all pending nodes (adaptive parallelism)
    ///
    /// # Returns
    ///
    /// - `Ok(Some(root_id))`: Success, returns root node ID
    /// - `Ok(None)`: Empty tree
    /// - `Err(_)`: Storage error
    pub fn commit_pending(&mut self) -> Result<Option<NodeId>> {
        #[cfg(feature = "immediate")]
        if self.mode() == HashingMode::Immediate {
            return Ok(self.root_id);
        }
        self.commit_deferred()
    }

    /// Commit current epoch, increment version
    ///
    /// # Semantics
    ///
    /// - After commit(N), version becomes N + 1
    /// - Does not require strictly consecutive epochs (compatible with benchmark framework)
    /// - **Deferred mode**: Automatically calls `commit_pending()` to persist all pending nodes
    /// - **Immediate mode**: Only updates version (nodes already persisted during insertion)
    ///
    /// # Returns
    ///
    /// - `Ok(())`: Commit successful
    /// - `Err(_)`: Storage error (only Deferred mode may return)
    pub fn commit(&mut self, epoch: u64) -> Result<()> {
        // Deferred mode: commit all pending nodes first
        if matches!(self.mode(), HashingMode::Deferred) {
            self.commit_pending()?;
        }

        self.version = epoch + 1;
        Ok(())
    }

    // ========== Internal Commit Implementation ==========

    /// Deferred commit common logic: process pending nodes and write to write buffer
    ///
    /// Processing order:
    /// 1. Process leaves first (fully parallel, no dependencies)
    /// 2. Then process internal nodes by height from low to high
    /// 3. Batch write to db (write_buffered)
    /// 4. Update root_id/root_ref, clean up cache
    ///
    /// **Does not execute flush**, caller decides flush strategy.
    ///
    /// # Returns
    ///
    /// - `Ok((root_id, did_write))`: Success, returns root node ID and whether actual write occurred
    fn commit_deferred_write_buffer(&mut self) -> Result<(Option<NodeId>, bool)> {
        // Step 1: Check preconditions, get root_tid
        let root_tid = match self.check_commit_preconditions()? {
            CommitPreconditionResult::EarlyReturn(result) => return Ok(result),
            CommitPreconditionResult::Continue(tid) => tid,
        };

        // Step 2: Initialize context
        let leaves_count = self.pending_leaves.len();
        let nodes_count = self.pending_nodes.len();
        let mut ctx = CommitContext {
            temp_to_real_leaf: vec![None; leaves_count],
            temp_to_real_node: vec![None; nodes_count],
            leaf_ops: Vec::with_capacity(leaves_count),
            node_ops: Vec::with_capacity(nodes_count),
            version: self.version,
            col: self.col,
        };

        // Step 3: Process leaf nodes
        self.process_pending_leaves(&mut ctx)?;

        // Step 4: Process internal nodes
        self.process_pending_internal_nodes(&mut ctx)?;

        // Step 5: Write to DB and update state
        self.finalize_commit(ctx, root_tid)
    }

    /// Check commit preconditions
    ///
    /// Returns `EarlyReturn` to indicate direct return, `Continue` to indicate continued processing needed
    fn check_commit_preconditions(&self) -> Result<CommitPreconditionResult> {
        // Assert: root_ref and pending_nodes state synchronized
        debug_assert!(
            match &self.root_ref {
                Some(NodeRef::Temp(tid)) => {
                    self.is_temp_node(*tid) && self.pending_nodes.contains((*tid) as usize)
                }
                _ => true,
            },
            "root_ref Temp({:?}) not found in pending_nodes",
            self.root_ref
        );

        // If root_ref is None or Real, return directly
        match self.root_ref {
            None => {
                debug_assert!(
                    self.pending_nodes.is_empty() && self.pending_leaves.is_empty(),
                    "root_ref is None but pending_nodes/pending_leaves not empty"
                );
                Ok(CommitPreconditionResult::EarlyReturn((self.root_id, false)))
            }
            Some(NodeRef::Real(id)) => {
                debug_assert!(
                    self.pending_nodes.is_empty() && self.pending_leaves.is_empty(),
                    "root_ref is Real but pending_nodes/pending_leaves not empty"
                );
                Ok(CommitPreconditionResult::EarlyReturn((Some(id), false)))
            }
            Some(NodeRef::Temp(tid)) => {
                // If no pending data, return directly
                if self.pending_nodes.is_empty() && self.pending_leaves.is_empty() {
                    Ok(CommitPreconditionResult::EarlyReturn((self.root_id, false)))
                } else {
                    Ok(CommitPreconditionResult::Continue(tid))
                }
            }
        }
    }

    /// Process pending leaf nodes
    fn process_pending_leaves(&mut self, ctx: &mut CommitContext) -> Result<()> {
        if self.pending_leaves.is_empty() {
            return Ok(());
        }

        let parallel_threshold = H::PARALLEL_THRESHOLD;

        // Arena drain returns (usize, LeafData), need to convert to (u64, LeafData) with LEAF_FLAG
        // Pre-allocate exact capacity to avoid realloc
        let leaves_count = self.pending_leaves.len();
        let mut leaf_entries: Vec<(u64, LeafData)> = Vec::with_capacity(leaves_count);
        leaf_entries.extend(
            self.pending_leaves
                .drain()
                .map(|(index, leaf)| (LEAF_FLAG | (index as u64), leaf)),
        );

        let leaf_results: Vec<(u64, NodeId, LeafData, Vec<u8>)> = maybe_parallel_map_cap!(
            leaf_entries,
            parallel_threshold,
            |(tid, leaf): (u64, LeafData)| {
                let (leaf_id, bytes) = leaf.compute_node_id_with_bytes::<H>(ctx.version);
                (tid, leaf_id, leaf, bytes)
            }
        );

        // Collect cache items
        let mut leaf_cache_batch: Vec<(NodeId, LeafData)> = Vec::with_capacity(leaf_results.len());

        for (tid, leaf_id, leaf, bytes) in leaf_results {
            #[cfg(feature = "node-stats")]
            self.stats.record_leaf();

            ctx.leaf_ops.push(DBOp::Insert {
                col: ctx.col,
                key: leaf_id.raw_bytes().to_vec().into(),
                value: bytes,
            });
            leaf_cache_batch.push((leaf_id, leaf));
            // Leaf TempId encoding: LEAF_FLAG | index
            let idx = (tid & !LEAF_FLAG) as usize;
            ctx.temp_to_real_leaf[idx] = Some(leaf_id);
        }

        // Batch write leaf cache
        self.batch_update_leaf_cache(leaf_cache_batch);
        Ok(())
    }

    /// Process pending internal nodes (layered by height)
    fn process_pending_internal_nodes(&mut self, ctx: &mut CommitContext) -> Result<()> {
        if self.pending_nodes.is_empty() {
            return Ok(());
        }

        let parallel_threshold = H::PARALLEL_THRESHOLD;
        let nodes_count = self.pending_nodes.len();
        let mut node_cache_batch: Vec<(NodeId, PersistentHOTNode)> =
            Vec::with_capacity(nodes_count);

        let layers = Self::drain_pending_nodes_by_height(&mut self.pending_nodes);

        for layer_nodes in layers {
            if layer_nodes.is_empty() {
                continue;
            }

            self.process_node_layer(
                layer_nodes,
                ctx,
                &mut node_cache_batch,
                parallel_threshold,
            );
        }

        // Batch write node cache
        self.batch_update_node_cache(node_cache_batch);
        Ok(())
    }

    /// Process single layer of internal nodes
    fn process_node_layer(
        &mut self,
        layer_nodes: Vec<(u64, PersistentHOTNode)>,
        ctx: &mut CommitContext,
        node_cache_batch: &mut Vec<(NodeId, PersistentHOTNode)>,
        parallel_threshold: usize,
    ) {
        let temp_to_real_leaf = &ctx.temp_to_real_leaf;
        let temp_to_real_node = &ctx.temp_to_real_node;
        let version = ctx.version;

        // Inline resolve function for closure use
        let resolve = |tid: u64| -> Option<NodeId> {
            if (tid & LEAF_FLAG) != 0 {
                let idx = (tid & !LEAF_FLAG) as usize;
                temp_to_real_leaf.get(idx).copied().flatten()
            } else {
                let idx = tid as usize;
                temp_to_real_node.get(idx).copied().flatten()
            }
        };

        let process_node =
            |(tid, mut node): (u64, PersistentHOTNode)| -> (u64, NodeId, PersistentHOTNode, Vec<u8>) {
                // Replace child node Temp references with Real (only traverse used slots)
                // Relies on HOT dense packing invariant: valid entries always at [0..len).
                let len = node.len();
                for i in 0..len {
                    if let NodeRef::Temp(ctid) = node.children[i] {
                        let real = resolve(ctid);
                        debug_assert!(real.is_some(), "missing temp mapping for used entry {ctid}");
                        if let Some(real_id) = real {
                            node.children[i] = NodeRef::Real(real_id);
                        }
                    }
                }
                let (node_id, bytes) = node.compute_node_id_with_bytes::<H>(version);
                (tid, node_id, node, bytes)
            };

        let results: Vec<(u64, NodeId, PersistentHOTNode, Vec<u8>)> =
            maybe_parallel_map_cap!(layer_nodes, parallel_threshold, process_node);

        for (tid, node_id, node, bytes) in results {
            #[cfg(feature = "node-stats")]
            {
                let is_lol = Self::is_lol_candidate(&node);
                self.stats
                    .record_internal_node(bytes.len(), node.height, node.len(), is_lol);
            }

            ctx.node_ops.push(DBOp::Insert {
                col: ctx.col,
                key: node_id.raw_bytes().to_vec().into(),
                value: bytes,
            });
            node_cache_batch.push((node_id, node));
            // Internal node TempId without LEAF_FLAG
            let idx = tid as usize;
            ctx.temp_to_real_node[idx] = Some(node_id);
        }
    }

    /// Batch update leaf cache (only All policy caches leaves)
    #[inline]
    fn batch_update_leaf_cache(&self, batch: Vec<(NodeId, LeafData)>) {
        if batch.is_empty() || !matches!(self.commit_cache_policy, CommitCachePolicy::All) {
            return;
        }
        let mut cache = self.leaf_cache.borrow_mut();
        for (id, leaf) in batch {
            cache.insert(id, Arc::new(leaf));
        }
    }

    /// Batch update node cache (filtered by policy)
    #[inline]
    fn batch_update_node_cache(&self, batch: Vec<(NodeId, PersistentHOTNode)>) {
        if batch.is_empty() || matches!(self.commit_cache_policy, CommitCachePolicy::None) {
            return;
        }

        let to_cache: Vec<_> = match self.commit_cache_policy {
            CommitCachePolicy::MinHeight(min) => {
                batch.into_iter().filter(|(_, n)| n.height >= min).collect()
            }
            _ => batch,
        };

        if to_cache.is_empty() {
            return;
        }

        let mut cache = self.node_cache.borrow_mut();
        for (id, node) in to_cache {
            cache.insert(id, Arc::new(node));
        }
    }

    /// Finalize commit: write to DB, update state, clean up cache
    fn finalize_commit(
        &mut self,
        ctx: CommitContext,
        root_tid: u64,
    ) -> Result<(Option<NodeId>, bool)> {
        // Resolve root_id first (before moving ctx fields)
        let final_root_id = ctx.resolve_temp_to_real(root_tid);

        // Merge and batch write to db (no flush)
        // Uses merge_ops to reuse leaf_ops buffer, avoiding new allocation
        let did_write = !ctx.leaf_ops.is_empty() || !ctx.node_ops.is_empty();
        if did_write {
            let all_ops = merge_ops(ctx.leaf_ops, ctx.node_ops);
            self.db.write_buffered(DBTransaction { ops: all_ops });
        }

        // Update root_id
        self.root_id = final_root_id;

        // Update root_ref to Real
        self.root_ref = final_root_id.map(NodeRef::Real);

        // Clean up replaced old node cache
        self.cleanup_replaced_cache();

        // Verify pending_nodes drained empty, clean up real_to_temp
        debug_assert!(
            self.pending_nodes.is_empty(),
            "pending_nodes should be empty after drain"
        );
        self.real_to_temp.clear();

        Ok((self.root_id, did_write))
    }

    /// Clean up replaced old node cache
    #[inline]
    fn cleanup_replaced_cache(&mut self) {
        for old_id in self.real_to_temp.keys() {
            if old_id.is_internal() {
                cache_remove!(self.node_cache, old_id);
            } else {
                cache_remove!(self.leaf_cache, old_id);
            }
        }
    }

    /// Synchronous deferred commit implementation
    ///
    /// Calls `commit_deferred_write_buffer()` to process pending nodes,
    /// then executes flush based on configuration. Skips flush for empty commits (no actual writes).
    fn commit_deferred(&mut self) -> Result<Option<NodeId>> {
        let (result, did_write) = self.commit_deferred_write_buffer()?;

        // Skip flush for empty commits
        if !did_write {
            return Ok(result);
        }

        // Decide whether to execute flush based on flush_interval
        #[cfg(feature = "async-flush")]
        {
            self.unflushed_epochs += 1;
            if self.flush_interval == 0 || self.unflushed_epochs >= self.flush_interval {
                self.db
                    .flush()
                    .map_err(|e| StoreError::StorageError(e.to_string()))?;
                self.unflushed_epochs = 0;
            }
        }
        #[cfg(not(feature = "async-flush"))]
        {
            self.db
                .flush()
                .map_err(|e| StoreError::StorageError(e.to_string()))?;
        }

        Ok(result)
    }

    // ========== Commit Helper Methods ==========

    /// Group pending_nodes by height
    ///
    /// Returns `Vec<Vec<u64>>` where `result[h]` contains all TempIds with height=h.
    /// Used for parallel commit: nodes in same layer have no dependencies, can be processed in parallel.
    pub fn group_pending_by_height(&self) -> Vec<Vec<u64>> {
        if self.pending_nodes.is_empty() {
            return Vec::new();
        }

        let max_height = self.pending_nodes.values().map(|n| n.height).max().unwrap_or(0);
        let mut layers: Vec<Vec<u64>> = vec![Vec::new(); (max_height + 1) as usize];

        for (index, node) in self.pending_nodes.iter() {
            // TempId without LEAF_FLAG (internal nodes)
            layers[node.height as usize].push(index as u64);
        }

        layers
    }

    /// Drain pending_nodes Arena into buckets grouped by height (two-pass with pre-allocation)
    fn drain_pending_nodes_by_height(
        pending_nodes: &mut PendingArena<PersistentHOTNode>,
    ) -> Vec<Vec<(u64, PersistentHOTNode)>> {
        if pending_nodes.is_empty() {
            return Vec::new();
        }

        // First pass: count nodes at each layer (stack array avoids heap allocation)
        // Invariant: max height < 64 (bounded by HOT design in this repo)
        let mut height_counts: [usize; 64] = [0; 64];
        let mut max_height = 0u8;
        for node in pending_nodes.values() {
            let h = node.height as usize;
            height_counts[h] += 1;
            max_height = max_height.max(node.height);
        }

        // Pre-allocate Vec for each layer (exact capacity)
        let mut layers: Vec<Vec<(u64, PersistentHOTNode)>> = (0..=max_height as usize)
            .map(|h| Vec::with_capacity(height_counts[h]))
            .collect();

        // Second pass: allocate nodes (zero realloc)
        for (index, node) in pending_nodes.drain() {
            layers[node.height as usize].push((index as u64, node));
        }

        layers
    }

    /// Create multi-layer pending nodes for benchmark
    ///
    /// Creates specified number of pending nodes, distributed to different layers by ratio:
    /// - height 1: 60%
    /// - height 2: 30%
    /// - height 3: 10%
    ///
    /// Returns root node's TempId.
    #[doc(hidden)]
    pub fn setup_pending_for_benchmark(&mut self, count: usize) -> u64 {
        let h1_count = count * 6 / 10;
        let h2_count = count * 3 / 10;
        let h3_count = count - h1_count - h2_count;

        let mut root_tid = 0u64;

        for _ in 0..h1_count {
            let node = PersistentHOTNode::empty(1);
            root_tid = self.alloc_node(node);
        }

        for _ in 0..h2_count {
            let node = PersistentHOTNode::empty(2);
            root_tid = self.alloc_node(node);
        }

        for _ in 0..h3_count {
            let node = PersistentHOTNode::empty(3);
            root_tid = self.alloc_node(node);
        }

        self.root_ref = Some(NodeRef::Temp(root_tid));

        root_tid
    }

    /// Get node by NodeRef
    ///
    /// - `Real(NodeId)`: Read from db
    /// - `Temp(u64)`: Read from pending_nodes
    #[allow(dead_code)]
    pub fn get_node_by_ref(&self, node_ref: &NodeRef) -> Result<Option<Arc<PersistentHOTNode>>> {
        match node_ref {
            NodeRef::Real(node_id) => self.get_node(node_id),
            NodeRef::Temp(tid) => Ok(self.get_pending_node(*tid).map(|n| Arc::new(n.clone()))),
        }
    }

    /// Ensure node is in pending_nodes, return its TempId
    ///
    /// - If `node_ref` is `Temp(tid)`, directly return `tid`
    /// - If `node_ref` is `Real(id)`:
    ///   - Check if `real_to_temp` already has mapping
    ///   - If not, read node from store, allocate new TempId, store in pending_nodes
    pub fn ensure_pending(&mut self, node_ref: &NodeRef) -> Result<u64> {
        match node_ref {
            NodeRef::Temp(tid) => Ok(*tid),
            NodeRef::Real(node_id) => {
                if let Some(&tid) = self.real_to_temp.get(node_id) {
                    return Ok(tid);
                }

                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                let tid = self.alloc_node((*node).clone());
                self.real_to_temp.insert(*node_id, tid);

                #[cfg(feature = "metrics")]
                self.copy_count
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                Ok(tid)
            }
        }
    }

    // ========== Node Statistics Helper Methods ==========

    /// Detect whether node meets LOL (Leaf Optimized Layout) dense region conditions
    ///
    /// Conditions:
    /// 1. height == 1 (all leaf nodes)
    /// 2. Number of entries is power of 2
    /// 3. Discriminative bits are consecutive
    ///
    /// Dense region definition from paper: 2^k consecutive keys, sharing common prefix,
    /// covering all combinations of next k bits, forming perfect binary tree structure.
    #[cfg(feature = "node-stats")]
    fn is_lol_candidate(node: &PersistentHOTNode) -> bool {
        // Condition 1: Must be node containing only leaves
        if node.height != 1 {
            return false;
        }

        // Condition 2: Number of entries must be power of 2
        let len = node.len();
        if len < 2 || !len.is_power_of_two() {
            return false;
        }

        // Condition 3: Discriminative bits must be consecutive
        let bits = node.discriminative_bits();
        if bits.len() < 2 {
            // Single bit or no bits also satisfy consecutiveness
            return true;
        }

        for i in 1..bits.len() {
            if bits[i] != bits[i - 1] + 1 {
                return false;
            }
        }

        true
    }

    // ========== Flush Control Methods ==========

    /// Force flush execution, regardless of flush_interval setting
    ///
    /// Used to ensure data persistence before program exit, or force sync after critical operations.
    ///
    /// # Returns
    ///
    /// - `Ok(())`: Flush successful
    /// - `Err(_)`: Flush failed
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Before program exit
    /// tree.force_flush()?;
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn force_flush(&mut self) -> Result<()> {
        self.db
            .flush()
            .map_err(|e| StoreError::StorageError(e.to_string()))?;
        self.unflushed_epochs = 0;
        Ok(())
    }

    /// Force flush execution (compatibility interface for non async-flush mode)
    ///
    /// In non async-flush mode, every commit already auto-flushes,
    /// This method is only provided for API compatibility, actually a no-op.
    #[cfg(not(feature = "async-flush"))]
    pub fn force_flush(&mut self) -> Result<()> {
        // Non async-flush mode flushes on every commit, no additional operations needed
        Ok(())
    }

    // ========== Async Flush Methods ==========

    /// Enable async flush
    ///
    /// Initializes background flush thread. Must be called before using commit_async.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let mut tree = HOTTree::with_mode(db, 0, HashingMode::Deferred)
    ///     .with_flush_interval(10);
    /// tree.enable_async_flush();
    ///
    /// for epoch in 0..100 {
    ///     // ... insert data ...
    ///     tree.commit_async(epoch)?;
    /// }
    ///
    /// // Wait for all flushes to complete before program exit
    /// tree.wait_all_flushes()?;
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn enable_async_flush(&mut self) {
        if self.async_flush_manager.is_none() {
            self.async_flush_manager = Some(super::core::AsyncFlushManager::new(self.db.clone()));
        }
    }

    /// Async commit (does not wait for flush)
    ///
    /// Similar to commit(), but flush operations execute asynchronously in background thread.
    /// Call returns immediately, does not wait for flush completion.
    ///
    /// # Preconditions
    ///
    /// Must call `enable_async_flush()` first to enable async flush.
    ///
    /// # Consistency Guarantees
    ///
    /// - Data written to write buffer, subsequent reads visible
    /// - Flush proceeds asynchronously in background
    /// - To wait for flush completion, call `wait_all_flushes()`
    ///
    /// # Returns
    ///
    /// - `Ok(())`: Commit successful (flush request submitted to queue)
    /// - `Err(_)`: Storage error or async flush not enabled
    ///
    /// # Example
    ///
    /// ```ignore
    /// tree.enable_async_flush();
    /// tree.commit_async(epoch)?; // Returns immediately
    /// // ... continue processing next epoch ...
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn commit_async(&mut self, epoch: u64) -> Result<()> {
        // Deferred mode: commit all pending nodes first (write to write buffer)
        let did_write = if matches!(self.mode(), HashingMode::Deferred) {
            let (_result, did_write) = self.commit_deferred_async()?;
            did_write
        } else {
            false
        };

        // Update version
        self.version = epoch + 1;

        // Skip flush for empty commits
        if !did_write {
            return Ok(());
        }

        // Submit async flush request
        if let Some(ref manager) = self.async_flush_manager {
            self.unflushed_epochs += 1;
            if self.flush_interval == 0 || self.unflushed_epochs >= self.flush_interval {
                if !manager.submit_flush(epoch) {
                    return Err(StoreError::StorageError(
                        "Failed to submit async flush: channel closed".to_string(),
                    ));
                }
                self.unflushed_epochs = 0;
            }
        } else {
            return Err(StoreError::InvalidState(
                "Async flush not enabled. Call enable_async_flush() first.".to_string(),
            ));
        }

        Ok(())
    }

    /// Internal method: deferred commit (does not execute flush)
    ///
    /// Reuses common logic from `commit_deferred_write_buffer()`.
    /// Used in commit_async to write data to write buffer.
    ///
    /// Returns `(root_id, did_write)` tuple.
    #[cfg(feature = "async-flush")]
    #[inline]
    fn commit_deferred_async(&mut self) -> Result<(Option<NodeId>, bool)> {
        self.commit_deferred_write_buffer()
    }

    /// Wait for all pending flushes to complete
    ///
    /// Blocks until all committed flush requests complete.
    /// Used to ensure data persistence before program exit.
    ///
    /// # Returns
    ///
    /// - `Ok(())`: All flushes completed
    /// - `Err(_)`: Async flush not enabled
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Before program exit
    /// tree.wait_all_flushes()?;
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn wait_all_flushes(&self) -> Result<()> {
        if let Some(ref manager) = self.async_flush_manager {
            // Use current version as wait target
            let current_epoch = if self.version > 0 { self.version - 1 } else { 0 };
            manager.wait_all_flushes(current_epoch);
            Ok(())
        } else {
            Err(StoreError::InvalidState(
                "Async flush not enabled. Call enable_async_flush() first.".to_string(),
            ))
        }
    }

    /// Synchronous commit (waits for flush completion)
    ///
    /// Same behavior as commit(). This method provided for clear contrast with commit_async().
    ///
    /// # Returns
    ///
    /// - `Ok(())`: Commit successful
    /// - `Err(_)`: Storage error
    #[cfg(feature = "async-flush")]
    pub fn commit_sync(&mut self, epoch: u64) -> Result<()> {
        self.commit(epoch)
    }

    /// Get the last successfully flushed epoch
    ///
    /// Returns the epoch of the last successfully completed flush by background thread.
    /// Returns None if async flush not enabled.
    #[cfg(feature = "async-flush")]
    pub fn last_flushed_epoch(&self) -> Option<u64> {
        self.async_flush_manager
            .as_ref()
            .map(|m| m.last_flushed_epoch())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Blake3Hasher;
    use crate::node::{NodeId, PersistentHOTNode};

    #[test]
    fn resolve_temp_to_real_maps_leaf_and_node() {
        let leaf_id = NodeId::leaf(1, &[1u8; 32]);
        let node_id = NodeId::internal(1, &[2u8; 32]);

        let mut ctx = CommitContext {
            temp_to_real_leaf: vec![None; 1],
            temp_to_real_node: vec![None; 2],
            leaf_ops: Vec::new(),
            node_ops: Vec::new(),
            version: 1,
            col: 0,
        };

        ctx.temp_to_real_leaf[0] = Some(leaf_id);
        ctx.temp_to_real_node[1] = Some(node_id);

        assert_eq!(ctx.resolve_temp_to_real(LEAF_FLAG | 0), Some(leaf_id));
        assert_eq!(ctx.resolve_temp_to_real(1), Some(node_id));
    }

    #[test]
    fn process_node_layer_skips_unused_slots() {
        let db = Arc::new(kvdb_memorydb::create(1));
        let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);

        let leaf_id_used = NodeId::leaf(1, &[3u8; 32]);
        let leaf_id_unused = NodeId::leaf(1, &[4u8; 32]);

        // Create node with only one entry
        let mut node = PersistentHOTNode::empty(1);
        node.push_entry(0, NodeRef::Temp(LEAF_FLAG | 0));
        // Unused slot contains valid temp id, must remain unchanged
        node.children[1] = NodeRef::Temp(LEAF_FLAG | 1);

        let mut ctx = CommitContext {
            temp_to_real_leaf: vec![Some(leaf_id_used), Some(leaf_id_unused)],
            temp_to_real_node: vec![None; 1],
            leaf_ops: Vec::new(),
            node_ops: Vec::new(),
            version: 1,
            col: 0,
        };

        let mut batch = Vec::new();
        tree.process_node_layer(vec![(0, node)], &mut ctx, &mut batch, usize::MAX);

        // batch contains (NodeId, PersistentHOTNode)
        let processed = &batch[0].1;
        // Used slot should be resolved to Real
        assert!(matches!(processed.children[0], NodeRef::Real(_)));
        // Unused slot should remain Temp
        assert!(matches!(processed.children[1], NodeRef::Temp(_)));
    }

    #[test]
    fn merge_ops_keeps_leaf_then_node_order() {
        let leaf = DBOp::Insert {
            col: 0,
            key: vec![1u8].into(),
            value: vec![10u8],
        };
        let node = DBOp::Insert {
            col: 0,
            key: vec![2u8].into(),
            value: vec![20u8],
        };

        let merged = merge_ops(vec![leaf], vec![node]);

        assert_eq!(merged.len(), 2);
        if let DBOp::Insert { key, .. } = &merged[0] {
            assert_eq!(key.as_slice(), &[1u8]);
        } else {
            panic!("expected insert");
        }
        if let DBOp::Insert { key, .. } = &merged[1] {
            assert_eq!(key.as_slice(), &[2u8]);
        } else {
            panic!("expected insert");
        }
    }
}
