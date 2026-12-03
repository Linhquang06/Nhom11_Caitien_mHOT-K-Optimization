//! HOTTree core structure

use std::cell::RefCell;
use std::marker::PhantomData;
#[cfg(feature = "metrics")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "async-flush")]
use std::sync::atomic::{AtomicU64 as AsyncAtomicU64, Ordering as AsyncOrdering};
use std::sync::Arc;
#[cfg(feature = "async-flush")]
use std::sync::mpsc;
#[cfg(feature = "async-flush")]
use std::sync::{Condvar, Mutex};
#[cfg(feature = "async-flush")]
use std::thread::{self, JoinHandle};

#[cfg(not(feature = "unbounded-cache"))]
use std::hash::BuildHasherDefault;

use kvdb::{DBOp, DBTransaction, KeyValueDB};
#[cfg(not(feature = "unbounded-cache"))]
use hashlink::LruCache;
use rustc_hash::FxHashMap;
#[cfg(not(feature = "unbounded-cache"))]
use rustc_hash::FxHasher;

/// High-performance Hasher type alias (for LRU cache)
#[cfg(not(feature = "unbounded-cache"))]
type FxBuildHasher = BuildHasherDefault<FxHasher>;

use crate::hash::{Blake3Hasher, Hasher};
use crate::node::{LeafData, NodeId, NodeRef, PersistentHOTNode, INVALID_TEMP_ID, LEAF_FLAG};

use super::arena::{PendingArena, DEFAULT_LEAF_CAPACITY, DEFAULT_NODE_CAPACITY};
use crate::store::{Result, StoreError};

// ============================================================================
// Conditional Compilation Helper Macros
// ============================================================================

/// Cache read: use RefCell + get() to update LRU order
///
/// LRU cache needs to use get() instead of peek() to update access order,
/// otherwise hot nodes may be incorrectly evicted. Using RefCell allows LRU updates in &self methods.
///
/// Returns `Option<Arc<T>>`, using Arc::clone to avoid deep copy.
macro_rules! cache_get {
    ($cache:expr, $key:expr) => {{
        #[cfg(not(feature = "unbounded-cache"))]
        {
            $cache.borrow_mut().get($key).map(|v| Arc::clone(v))
        }
        #[cfg(feature = "unbounded-cache")]
        {
            $cache.borrow().get($key).map(|v| Arc::clone(v))
        }
    }};
}

/// Cache write: wrapped with RefCell
///
/// Value should be `Arc<T>` type.
macro_rules! cache_put {
    ($cache:expr, $key:expr, $value:expr) => {{
        #[cfg(not(feature = "unbounded-cache"))]
        {
            $cache.borrow_mut().insert($key, $value);
        }
        #[cfg(feature = "unbounded-cache")]
        {
            $cache.borrow_mut().insert($key, $value);
        }
    }};
}

// ============================================================================
// Hashing Mode
// ============================================================================

/// Hashing mode
///
/// Controls how HOTTree handles node hash computation during insertion:
/// - `Immediate`: compute hash and persist immediately after each insertion (requires `immediate` feature)
/// - `Deferred`: batch compute during `commit_pending()` (default)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HashingMode {
    /// Immediate hashing: compute hash and persist immediately after each insert
    ///
    /// Suitable for:
    /// - Single insertions
    /// - Scenarios requiring immediate root hash
    /// - Simple use cases
    ///
    /// Requires `immediate` feature.
    #[cfg(feature = "immediate")]
    Immediate,

    /// Deferred hashing: batch compute during commit_pending()
    ///
    /// Suitable for:
    /// - Batch insertions (significantly reduces redundant hash computations)
    /// - Scenarios optimizing throughput
    /// - Benchmark comparison tests
    #[default]
    Deferred,
}

// ============================================================================
// Commit Cache Policy
// ============================================================================

/// Commit cache policy
///
/// Controls whether nodes are written to LRU cache during commit.
/// Skipping cache updates can reduce overhead from LRU eviction under certain workloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CommitCachePolicy {
    /// Cache all nodes (default)
    ///
    /// Suitable for:
    /// - Mixed read-write workloads
    /// - Scenarios with frequent access to recently committed data
    #[default]
    All,

    /// Only cache internal nodes, skip leaves
    ///
    /// Suitable for:
    /// - Scenarios with high internal node access frequency and sparse leaf access
    /// - Reducing LRU eviction caused by leaf nodes
    NodesOnly,

    /// Do not cache any nodes
    ///
    /// Suitable for:
    /// - Write-only workloads (e.g., batch import)
    /// - Minimizing memory usage
    None,

    /// Only cache nodes with height >= min_height
    ///
    /// Suitable for:
    /// - Deep trees with frequent upper-level node access
    MinHeight(u8),
}

// ============================================================================
// Async Flush Manager (feature: async-flush)
// ============================================================================

/// Async Flush Manager
///
/// Moves flush operations to a background thread, not blocking the next epoch processing.
///
/// # Consistency Guarantees
///
/// - Data for each epoch is written to write buffer before flush
/// - Subsequent epochs can read data from write buffer
/// - Crash recovery starts from `last_flushed_epoch`
#[cfg(feature = "async-flush")]
pub struct AsyncFlushManager {
    /// Background thread handle
    flush_thread: Option<JoinHandle<()>>,
    /// Flush request sender
    flush_tx: mpsc::Sender<FlushRequest>,
    /// Last successfully flushed epoch
    last_flushed_epoch: Arc<AsyncAtomicU64>,
    /// Shutdown flag
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    /// Condvar for flush completion notification
    flush_done: Arc<Condvar>,
    /// Mutex for Condvar
    flush_mutex: Arc<Mutex<()>>,
}

/// Flush request
#[cfg(feature = "async-flush")]
struct FlushRequest {
    /// Epoch to flush
    epoch: u64,
}

#[cfg(feature = "async-flush")]
impl AsyncFlushManager {
    /// Create a new AsyncFlushManager
    ///
    /// # Parameters
    ///
    /// - `db`: database reference for background flush
    pub fn new(db: Arc<dyn KeyValueDB>) -> Self {
        let (flush_tx, flush_rx) = mpsc::channel::<FlushRequest>();
        let last_flushed_epoch = Arc::new(AsyncAtomicU64::new(0));
        let last_flushed_epoch_clone = Arc::clone(&last_flushed_epoch);
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown);
        let flush_done = Arc::new(Condvar::new());
        let flush_done_clone = Arc::clone(&flush_done);
        let flush_mutex = Arc::new(Mutex::new(()));

        let flush_thread = thread::spawn(move || {
            // Background flush thread
            while let Ok(request) = flush_rx.recv() {
                // Check shutdown flag
                if shutdown_clone.load(AsyncOrdering::Relaxed) {
                    break;
                }

                // Coalesce: drain all pending requests, keep max epoch
                //
                // Design notes:
                // - Taking max for out-of-order epoch arrivals is correct because RocksDB flush persists all written data
                // - When last_flushed=100, epoch 50's data must already be flushed (50 < 100)
                // - shutdown race has minimal impact in benchmark scenarios (only called at program exit)
                let mut max_epoch = request.epoch;
                while let Ok(next_request) = flush_rx.try_recv() {
                    max_epoch = max_epoch.max(next_request.epoch);
                }

                // Single flush covers all coalesced epochs
                if let Err(e) = db.flush() {
                    eprintln!("[AsyncFlushManager] Flush failed for epoch {}: {}", max_epoch, e);
                    // Continue processing, don't interrupt thread
                } else {
                    // Update last successfully flushed epoch (use coalesced max)
                    last_flushed_epoch_clone.store(max_epoch, AsyncOrdering::Release);
                    // Notify waiting threads
                    flush_done_clone.notify_all();
                }
            }
        });

        Self {
            flush_thread: Some(flush_thread),
            flush_tx,
            last_flushed_epoch,
            shutdown,
            flush_done,
            flush_mutex,
        }
    }

    /// Submit async flush request
    ///
    /// Send flush request to background thread queue, returns immediately.
    ///
    /// # Returns
    ///
    /// - `true`: request submitted successfully
    /// - `false`: send failed (channel closed)
    pub fn submit_flush(&self, epoch: u64) -> bool {
        self.flush_tx.send(FlushRequest { epoch }).is_ok()
    }

    /// Get the last successfully flushed epoch
    pub fn last_flushed_epoch(&self) -> u64 {
        self.last_flushed_epoch.load(AsyncOrdering::Acquire)
    }

    /// Wait for all pending flushes to complete
    ///
    /// Implemented by sending a sentinel request and waiting for its completion.
    /// Since the channel is FIFO, when the sentinel request is processed,
    /// all previous requests are complete.
    ///
    /// Uses Condvar wait instead of yield_now spinning to reduce CPU usage.
    pub fn wait_all_flushes(&self, current_epoch: u64) {
        // Send current epoch as sentinel
        let _ = self.flush_tx.send(FlushRequest { epoch: current_epoch });

        // Fast path: if already complete, return directly
        if self.last_flushed_epoch.load(AsyncOrdering::Acquire) >= current_epoch {
            return;
        }

        // Use Condvar to wait until last_flushed_epoch >= current_epoch
        let guard = self.flush_mutex.lock().unwrap();
        let _guard = self.flush_done.wait_while(guard, |_| {
            self.last_flushed_epoch.load(AsyncOrdering::Acquire) < current_epoch
        }).unwrap();
    }

    /// Shutdown the flush manager
    ///
    /// Set shutdown flag and wait for background thread to exit.
    pub fn shutdown(&mut self) {
        self.shutdown.store(true, AsyncOrdering::Release);
        // Send an empty request to wake up the thread
        let _ = self.flush_tx.send(FlushRequest { epoch: u64::MAX });
        if let Some(handle) = self.flush_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(feature = "async-flush")]
impl Drop for AsyncFlushManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// Nurgle Analysis Types
// ============================================================================

/// Nurgle attack analysis: path node information
///
/// Stores a reference to the node (not a copy), aligned with C++ design.
/// Use `tree.get_node()` or `tree.get_pending_node()` to access node data.
#[derive(Debug, Clone, Copy)]
pub struct PathNodeInfo {
    /// Node reference (Real or Temp)
    pub node_ref: NodeRef,
    /// Matched entry index from search (corresponds to C++ mEntryIndex)
    pub matched_index: usize,
}

// ============================================================================
// Insert Stack
// ============================================================================

/// Insert stack entry
///
/// Used to track the path from root to current node, supporting Parent Pull Up operations.
/// During overflow handling, updates need to propagate upward along the path.
///
/// # Deferred Hashing Support
///
/// `node_ref` can be `Real(NodeId)` or `Temp(u64)`:
/// - Immediate hashing path: all nodes are `Real`
/// - Deferred hashing path: modified nodes become `Temp`
///
/// # Optimization (PHOT-PERF-05)
///
/// Does not store complete node, only keeps ref + child_index + msb_index.
/// Node data is re-fetched via `node_ref` when needed, avoiding large clones on the stack.
#[derive(Debug, Clone, Copy)]
pub struct InsertStackEntry {
    /// Current node reference (supports Real and Temp)
    pub node_ref: NodeRef,
    /// Selected child index (for updating parent node during overflow)
    pub child_index: usize,
    /// First discriminative bit index of this node (for two-phase insert)
    ///
    /// Corresponds to C++ `mMostSignificantDiscriminativeBitIndex`.
    /// Value of `u16::MAX` indicates node has no discriminative bits (span == 0).
    pub most_significant_bit_index: u16,
}

// ============================================================================
// HOT Tree
// ============================================================================

/// Height Optimized Trie
///
/// # Type Parameters
///
/// - `H`: Hash algorithm, defaults to Blake3
///
/// # Storage Layer
///
/// The tree uses `CachedNodeStore` as storage layer, persisted through `kvdb::KeyValueDB`.
///
/// # Version Management
///
/// `version` is managed internally by the tree, starts at 0.
/// Increments to `epoch + 1` after each `commit(epoch)`.
/// All insertions within the same epoch share the same version.
///
/// # Deferred Hashing Support
///
/// Deferred hashing is supported through `pending`, `real_to_temp`, `next_temp_id`:
/// - `pending`: Stores uncommitted nodes (TempId -> Node)
/// - `real_to_temp`: Maps committed nodes to their modified TempId
/// - `next_temp_id`: Next available temporary ID
pub struct HOTTree<H: Hasher = Blake3Hasher> {
    /// Hashing mode (determined at creation, immutable)
    mode: HashingMode,
    /// kvdb backend (RocksDB, MDBX, in-memory, etc.)
    pub db: Arc<dyn KeyValueDB>,
    /// Column family for storing nodes (type bit in NodeId distinguishes leaf/internal)
    pub col: u32,
    /// Node cache (read cache, using RefCell to support LRU updates in &self methods)
    /// Value type is Arc<PersistentHOTNode> to avoid deep copy
    #[cfg(not(feature = "unbounded-cache"))]
    pub node_cache: RefCell<LruCache<NodeId, Arc<PersistentHOTNode>, FxBuildHasher>>,
    #[cfg(feature = "unbounded-cache")]
    pub node_cache: RefCell<FxHashMap<NodeId, Arc<PersistentHOTNode>>>,
    /// Leaf cache (read cache, using RefCell to support LRU updates in &self methods)
    /// Value type is Arc<LeafData> to avoid deep copy
    #[cfg(not(feature = "unbounded-cache"))]
    pub leaf_cache: RefCell<LruCache<NodeId, Arc<LeafData>, FxBuildHasher>>,
    #[cfg(feature = "unbounded-cache")]
    pub leaf_cache: RefCell<FxHashMap<NodeId, Arc<LeafData>>>,
    /// Committed root node ID (used for immediate hashing path)
    pub root_id: Option<NodeId>,
    pub _marker: PhantomData<H>,
    /// Current pending epoch (i.e., version for next insert)
    pub version: u64,

    // ===== Deferred Hashing Support (Arena Optimization) =====
    /// Pending internal node Arena (capacity 10k)
    ///
    /// Stores uncommitted internal nodes. Processed by height during commit.
    /// TempId encoding: index (without LEAF_FLAG)
    pub pending_nodes: PendingArena<PersistentHOTNode>,

    /// Pending leaf node Arena (capacity 100k)
    ///
    /// Stores uncommitted leaf nodes. Fully parallelized during commit (leaves have no dependencies).
    /// TempId encoding: LEAF_FLAG | index
    pub pending_leaves: PendingArena<LeafData>,

    /// Real to Temp mapping: NodeId -> TempId
    ///
    /// When a committed node is modified, records its corresponding TempId.
    /// Used to avoid duplicate copying of the same node across multiple paths.
    pub real_to_temp: FxHashMap<NodeId, u64>,

    /// Current root node reference (used for deferred hashing path)
    ///
    /// Can be Real (committed) or Temp (in pending).
    /// Resolved to actual NodeId and updates root_id during commit_deferred.
    pub root_ref: Option<NodeRef>,

    // ===== Commit Cache Policy =====
    /// Cache update policy during commit
    ///
    /// Controls whether nodes are written to LRU cache after commit.
    /// Defaults to `All`, configurable via `with_commit_cache_policy()`.
    pub commit_cache_policy: CommitCachePolicy,

    // ===== Performance Metrics (Optional) =====
    /// Node copy count (available when metrics feature is enabled)
    ///
    /// Counts the number of first-time node copies in ensure_pending.
    /// Used to verify in-place modification optimization effectiveness.
    #[cfg(feature = "metrics")]
    copy_count: AtomicU64,

    // ===== Node Statistics (Optional) =====
    /// Node statistics collector (available when node-stats feature is enabled)
    ///
    /// Used to analyze feasibility of node packing and LOL optimization.
    #[cfg(feature = "node-stats")]
    pub stats: crate::stats::NodeStats,

    // ===== Async Flush Support =====
    /// Flush interval: flush once every N epochs
    ///
    /// - 0 = flush on every commit (default behavior, safest)
    /// - N > 0 = flush once every N epochs (reduces IO, increases data loss risk)
    #[cfg(feature = "async-flush")]
    pub flush_interval: usize,

    /// Current accumulated unflushed epoch count
    ///
    /// Incremented after each commit, reset to 0 after flush.
    #[cfg(feature = "async-flush")]
    pub unflushed_epochs: usize,

    /// Async Flush Manager
    ///
    /// Manages background flush thread, provides async flush functionality.
    /// Wrapped in Option to support lazy initialization.
    #[cfg(feature = "async-flush")]
    pub async_flush_manager: Option<AsyncFlushManager>,

    /// Async commit mode
    ///
    /// Controls whether AuthDB::commit uses async flush:
    /// - `false` (default): Use synchronous commit, wait for flush completion on each commit
    /// - `true`: Use async commit, flush executes in background thread
    ///
    /// Note: Only effective when async_flush_manager is initialized.
    #[cfg(feature = "async-flush")]
    pub async_commit_mode: bool,
}

impl<H: Hasher> HOTTree<H> {
    /// Create empty tree (immediate hashing mode)
    ///
    /// # Parameters
    ///
    /// - `db`: kvdb backend (RocksDB, MDBX, in-memory, etc.)
    /// - `col`: Column family for storing nodes (NodeId type bit distinguishes leaf/internal)
    ///
    /// Initial version is 0, uses `HashingMode::Immediate`.
    ///
    /// Requires `immediate` feature enabled. For Deferred mode, use `with_mode()`.
    #[cfg(feature = "immediate")]
    pub fn new(db: Arc<dyn KeyValueDB>, col: u32) -> Self {
        Self::with_mode(db, col, HashingMode::Immediate)
    }

    /// Create empty tree (specify hashing mode)
    ///
    /// # Parameters
    ///
    /// - `db`: kvdb backend (RocksDB, MDBX, in-memory, etc.)
    /// - `col`: Column family for storing nodes (NodeId type bit distinguishes leaf/internal)
    /// - `mode`: Hashing mode (Immediate or Deferred)
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// # let db = Arc::new(kvdb_memorydb::create(1));
    /// // Immediate hashing (default)
    /// #[cfg(feature = "immediate")]
    /// {
    ///     let tree = HOTTree::<Blake3Hasher>::new(db.clone(), 0);
    ///     let _ = tree;
    /// }
    ///
    /// // Deferred hashing (batch optimization)
    /// let tree = HOTTree::<Blake3Hasher>::with_mode(
    ///     db.clone(),
    ///     0,
    ///     HashingMode::Deferred,
    /// );
    /// # let _ = tree;
    /// ```
    pub fn with_mode(
        db: Arc<dyn KeyValueDB>,
        col: u32,
        mode: HashingMode,
    ) -> Self {
        Self {
            mode,
            db,
            col,
            #[cfg(not(feature = "unbounded-cache"))]
            node_cache: {
                // LRU cache capacity: 2GB memory budget
                // Each internal node ~2KB → 2GB / 2KB ≈ 1M nodes
                const NODE_CACHE_CAP: usize = 1_000_000;
                RefCell::new(LruCache::with_hasher(NODE_CACHE_CAP, FxBuildHasher::default()))
            },
            #[cfg(feature = "unbounded-cache")]
            node_cache: RefCell::new(FxHashMap::default()),
            #[cfg(not(feature = "unbounded-cache"))]
            leaf_cache: {
                // Each leaf node ~256B → 2GB / 256B ≈ 8M leaves
                const LEAF_CACHE_CAP: usize = 8_000_000;
                RefCell::new(LruCache::with_hasher(LEAF_CACHE_CAP, FxBuildHasher::default()))
            },
            #[cfg(feature = "unbounded-cache")]
            leaf_cache: RefCell::new(FxHashMap::default()),
            root_id: None,
            _marker: PhantomData,
            version: 0,
            // Deferred hashing support (Arena optimization)
            pending_nodes: PendingArena::with_capacity(DEFAULT_NODE_CAPACITY),
            pending_leaves: PendingArena::with_capacity(DEFAULT_LEAF_CAPACITY),
            real_to_temp: FxHashMap::default(),
            root_ref: None,
            // Commit cache policy
            commit_cache_policy: CommitCachePolicy::All,
            // Performance metrics
            #[cfg(feature = "metrics")]
            copy_count: AtomicU64::new(0),
            // Node statistics
            #[cfg(feature = "node-stats")]
            stats: crate::stats::NodeStats::new(),
            // Async Flush support
            #[cfg(feature = "async-flush")]
            flush_interval: 0, // Default: flush on every commit
            #[cfg(feature = "async-flush")]
            unflushed_epochs: 0,
            #[cfg(feature = "async-flush")]
            async_flush_manager: None, // Lazy initialization, requires calling enable_async_flush()
            #[cfg(feature = "async-flush")]
            async_commit_mode: false, // Default: use synchronous commit
        }
    }

    /// Set commit cache policy (Builder pattern)
    ///
    /// # Parameters
    ///
    /// - `policy`: Cache policy
    ///   - `All`: Cache all nodes (default)
    ///   - `NodesOnly`: Only cache internal nodes
    ///   - `None`: Do not cache any nodes
    ///   - `MinHeight(h)`: Only cache nodes with height >= h
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let tree = HOTTree::with_mode(db, 0, HashingMode::Deferred)
    ///     .with_commit_cache_policy(CommitCachePolicy::None); // Pure write workload
    /// ```
    pub fn with_commit_cache_policy(mut self, policy: CommitCachePolicy) -> Self {
        self.commit_cache_policy = policy;
        self
    }

    /// Set commit cache policy
    ///
    /// Can switch cache policy at runtime.
    pub fn set_commit_cache_policy(&mut self, policy: CommitCachePolicy) {
        self.commit_cache_policy = policy;
    }

    /// Get current commit cache policy
    #[inline]
    pub fn commit_cache_policy(&self) -> CommitCachePolicy {
        self.commit_cache_policy
    }

    /// Set flush interval (Builder pattern)
    ///
    /// # Parameters
    ///
    /// - `interval`: Flush once every N epochs
    ///   - 0 = flush on every commit (default, safest)
    ///   - N > 0 = flush once every N epochs
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let tree = HOTTree::with_mode(db, 0, HashingMode::Deferred)
    ///     .with_flush_interval(10); // Flush once every 10 epochs
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn with_flush_interval(mut self, interval: usize) -> Self {
        self.flush_interval = interval;
        self
    }

    /// Enable async commit mode (Builder pattern)
    ///
    /// When enabled, commit method through AuthDB trait will use async flush.
    /// AsyncFlushManager will be automatically initialized.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// let tree = HOTTree::with_mode(db, 0, HashingMode::Deferred)
    ///     .with_flush_interval(10)
    ///     .with_async_commit_mode(); // Enable async commit
    /// ```
    #[cfg(feature = "async-flush")]
    pub fn with_async_commit_mode(mut self) -> Self {
        self.async_commit_mode = true;
        // Automatically enable async flush manager
        if self.async_flush_manager.is_none() {
            self.async_flush_manager = Some(AsyncFlushManager::new(self.db.clone()));
        }
        self
    }

    /// Set async commit mode
    ///
    /// Can switch between sync/async commit modes at runtime.
    /// If async mode is enabled and AsyncFlushManager is not initialized, it will be auto-initialized.
    ///
    /// # Parameters
    ///
    /// - `enabled`: true to enable async commit, false to use synchronous commit
    #[cfg(feature = "async-flush")]
    pub fn set_async_commit_mode(&mut self, enabled: bool) {
        self.async_commit_mode = enabled;
        if enabled && self.async_flush_manager.is_none() {
            self.async_flush_manager = Some(AsyncFlushManager::new(self.db.clone()));
        }
    }

    /// Get current async commit mode status
    #[cfg(feature = "async-flush")]
    #[inline]
    pub fn async_commit_mode(&self) -> bool {
        self.async_commit_mode
    }

    /// Get current hashing mode
    #[inline]
    pub fn mode(&self) -> HashingMode {
        self.mode
    }

    // NOTE: with_root not supported yet, recovery functionality reserved for future implementation
    // NOTE: commit related methods moved to commit.rs

    // ========== Node Storage Methods ==========

    /// Get internal node
    ///
    /// First checks node_cache, on miss reads from db and populates cache.
    /// Returns Arc<PersistentHOTNode> to avoid deep copy.
    pub fn get_node(&self, id: &NodeId) -> Result<Option<Arc<PersistentHOTNode>>> {
        if let Some(node) = cache_get!(self.node_cache, id) {
            return Ok(Some(node));
        }
        match self.db.get(self.col, id.raw_bytes()) {
            Ok(Some(bytes)) => {
                let node = PersistentHOTNode::from_bytes(&bytes)
                    .map_err(|e| StoreError::DeserializationError(e.to_string()))?;
                // Wrap in Arc and populate cache
                let arc_node = Arc::new(node);
                cache_put!(self.node_cache, *id, Arc::clone(&arc_node));
                Ok(Some(arc_node))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(StoreError::StorageError(e.to_string())),
        }
    }

    /// Get leaf data
    ///
    /// First checks leaf_cache, on miss reads from db and populates cache.
    /// Returns Arc<LeafData> to avoid deep copy.
    pub fn get_leaf(&self, id: &NodeId) -> Result<Option<Arc<LeafData>>> {
        if let Some(leaf) = cache_get!(self.leaf_cache, id) {
            return Ok(Some(leaf));
        }
        match self.db.get(self.col, id.raw_bytes()) {
            Ok(Some(bytes)) => {
                let leaf = LeafData::from_bytes(&bytes)
                    .map_err(|e| StoreError::DeserializationError(e.to_string()))?;
                // Wrap in Arc and populate cache
                let arc_leaf = Arc::new(leaf);
                cache_put!(self.leaf_cache, *id, Arc::clone(&arc_leaf));
                Ok(Some(arc_leaf))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(StoreError::StorageError(e.to_string())),
        }
    }

    /// Store internal node (used by Immediate mode)
    ///
    /// Directly writes to db and updates node_cache. Takes ownership to avoid cloning.
    pub fn put_node(&mut self, id: &NodeId, node: PersistentHOTNode) -> Result<()> {
        let bytes = node
            .to_bytes()
            .map_err(|e| StoreError::SerializationError(e.to_string()))?;
        self.db
            .write(DBTransaction {
                ops: vec![DBOp::Insert {
                    col: self.col,
                    key: id.raw_bytes().to_vec().into(),
                    value: bytes,
                }],
            })
            .map_err(|e| StoreError::StorageError(e.to_string()))?;
        cache_put!(self.node_cache, *id, Arc::new(node));  // Wrap in Arc and store in cache
        Ok(())
    }

    /// Store leaf data (used by Immediate mode)
    ///
    /// Directly writes to db and updates leaf_cache. Takes ownership to avoid cloning.
    pub fn put_leaf(&mut self, id: &NodeId, leaf: LeafData) -> Result<()> {
        let bytes = leaf
            .to_bytes()
            .map_err(|e| StoreError::SerializationError(e.to_string()))?;
        self.db
            .write(DBTransaction {
                ops: vec![DBOp::Insert {
                    col: self.col,
                    key: id.raw_bytes().to_vec().into(),
                    value: bytes,
                }],
            })
            .map_err(|e| StoreError::StorageError(e.to_string()))?;
        cache_put!(self.leaf_cache, *id, Arc::new(leaf));  // Wrap in Arc and store in cache
        Ok(())
    }

    /// Get underlying database reference
    #[inline]
    pub fn backend(&self) -> &dyn KeyValueDB {
        &*self.db
    }

    /// Get current root node ID
    ///
    /// Note: In deferred hashing mode, root_id may not be the latest state.
    /// Use `commit_deferred()` to get the final root node ID.
    #[inline]
    pub fn root_id(&self) -> Option<&NodeId> {
        self.root_id.as_ref()
    }

    // ========== Deferred Hashing Helper Methods (Arena Optimization) ==========
    // NOTE: commit/commit_pending/commit_deferred moved to commit.rs
    // NOTE: group_pending_by_height/ensure_pending/get_node_by_ref moved to commit.rs
    // NOTE: setup_pending_for_benchmark moved to commit.rs

    /// Allocate new internal node, returns TempId
    ///
    /// Stores node into pending_nodes Arena, returns TempId without LEAF_FLAG.
    #[inline]
    pub fn alloc_node(&mut self, node: PersistentHOTNode) -> u64 {
        self.pending_nodes.alloc(node) as u64
    }

    /// Allocate new leaf node, returns TempId
    ///
    /// Stores leaf into pending_leaves Arena, returns TempId with LEAF_FLAG.
    #[inline]
    pub fn alloc_leaf(&mut self, leaf: LeafData) -> u64 {
        LEAF_FLAG | (self.pending_leaves.alloc(leaf) as u64)
    }

    /// Get pending internal node
    #[inline]
    pub fn get_pending_node(&self, tid: u64) -> Option<&PersistentHOTNode> {
        debug_assert!((tid & LEAF_FLAG) == 0, "TempId has LEAF_FLAG, use get_pending_leaf");
        self.pending_nodes.get(tid as usize)
    }

    /// Get pending internal node (mutable)
    #[inline]
    pub fn get_pending_node_mut(&mut self, tid: u64) -> Option<&mut PersistentHOTNode> {
        debug_assert!((tid & LEAF_FLAG) == 0, "TempId has LEAF_FLAG, use get_pending_leaf_mut");
        self.pending_nodes.get_mut(tid as usize)
    }

    /// Get pending leaf
    #[inline]
    pub fn get_pending_leaf(&self, tid: u64) -> Option<&LeafData> {
        debug_assert!((tid & LEAF_FLAG) != 0, "TempId lacks LEAF_FLAG, use get_pending_node");
        self.pending_leaves.get((tid & !LEAF_FLAG) as usize)
    }

    /// Get pending leaf (mutable)
    #[inline]
    pub fn get_pending_leaf_mut(&mut self, tid: u64) -> Option<&mut LeafData> {
        debug_assert!((tid & LEAF_FLAG) != 0, "TempId lacks LEAF_FLAG, use get_pending_node_mut");
        self.pending_leaves.get_mut((tid & !LEAF_FLAG) as usize)
    }

    /// Check if TempId is a leaf
    ///
    /// Note: INVALID_TEMP_ID (u64::MAX) is not a valid leaf, returns false
    #[inline]
    pub fn is_temp_leaf(&self, tid: u64) -> bool {
        tid != INVALID_TEMP_ID && (tid & LEAF_FLAG) != 0
    }

    /// Check if TempId is an internal node
    ///
    /// Note: INVALID_TEMP_ID (u64::MAX) is not a valid internal node, returns false
    #[inline]
    pub fn is_temp_node(&self, tid: u64) -> bool {
        tid != INVALID_TEMP_ID && (tid & LEAF_FLAG) == 0
    }

    /// Update internal node at specified index (used for in-place modification)
    #[inline]
    pub fn update_pending_node(&mut self, tid: u64, node: PersistentHOTNode) {
        debug_assert!((tid & LEAF_FLAG) == 0, "TempId has LEAF_FLAG");
        self.pending_nodes.insert(tid as usize, node);
    }

    // ========== Performance Metrics ==========

    /// Get node copy count
    ///
    /// Returns cumulative count of first-time node copies in ensure_pending.
    /// Used to verify in-place modification optimization effectiveness.
    #[cfg(feature = "metrics")]
    pub fn copy_count(&self) -> u64 {
        self.copy_count.load(Ordering::Relaxed)
    }

    /// Reset node copy count
    #[cfg(feature = "metrics")]
    pub fn reset_copy_count(&self) {
        self.copy_count.store(0, Ordering::Relaxed);
    }

    // ========== Node Statistics ==========

    /// Print node statistics report
    ///
    /// Outputs node size distribution, height distribution, packing estimate and LOL estimate.
    /// Requires `node-stats` feature enabled.
    #[cfg(feature = "node-stats")]
    pub fn print_stats_report(&self) {
        self.stats.print_report();
    }

    /// Get packing estimate
    ///
    /// Returns packing estimate by height into 4KB blocks.
    #[cfg(feature = "node-stats")]
    pub fn packing_estimate(&self) -> crate::stats::PackingEstimate {
        self.stats.compute_packing_estimate()
    }

    /// Get LOL estimate
    ///
    /// Returns statistics for dense region candidate nodes.
    #[cfg(feature = "node-stats")]
    pub fn lol_estimate(&self) -> crate::stats::LolEstimate {
        self.stats.compute_lol_estimate()
    }

    /// Reset node statistics
    #[cfg(feature = "node-stats")]
    pub fn reset_stats(&self) {
        self.stats.reset();
    }

    // ========== Flush Interval Getter ==========

    /// Get current flush interval setting
    ///
    /// Return value meaning:
    /// - 0 = flush on every commit (default behavior)
    /// - N > 0 = flush once every N epochs
    #[cfg(feature = "async-flush")]
    #[inline]
    pub fn flush_interval(&self) -> usize {
        self.flush_interval
    }

    /// Get current unflushed epoch count
    ///
    /// Returns the number of commits accumulated since last flush.
    /// When this value reaches flush_interval, the next commit will trigger a flush.
    #[cfg(feature = "async-flush")]
    #[inline]
    pub fn unflushed_epochs(&self) -> usize {
        self.unflushed_epochs
    }

    // ========== Pending State Management (for experiments) ==========

    /// Clear all pending state, restore to post-commit state
    ///
    /// Used in experiments to restore tree state after testing a single operation.
    ///
    /// Cleared contents include:
    /// - `pending_nodes`: Uncommitted internal nodes in Arena
    /// - `pending_leaves`: Uncommitted leaf nodes in Arena
    /// - `real_to_temp`: Real to Temp mapping
    /// - `root_ref`: Reset to Real reference corresponding to `root_id`
    ///
    /// # Note
    ///
    /// This method does not affect data already committed to the database, only clears in-memory pending state.
    pub fn clear_pending_state(&mut self) {
        self.pending_nodes.clear();
        self.pending_leaves.clear();
        self.real_to_temp.clear();
        // Restore root_ref to original Real reference (if any)
        self.root_ref = self.root_id.map(NodeRef::Real);
    }

    /// Save current root_ref for later restoration
    ///
    /// Returns current root_ref, can be restored later using `restore_root_ref()`.
    #[inline]
    pub fn save_root_ref(&self) -> Option<NodeRef> {
        self.root_ref
    }

    /// Restore root_ref to saved state
    #[inline]
    pub fn restore_root_ref(&mut self, saved: Option<NodeRef>) {
        self.root_ref = saved;
    }
}
