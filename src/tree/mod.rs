//! HOTTree Module
//!
//! Provides tree-level lookup/insert/delete operations,
//! based on `PersistentHOTNode` nodes and `CachedNodeStore` storage layer.

mod analysis;
mod arena;
mod commit;
mod core;
mod helpers;
mod insert;
mod iter;
mod lookup;
mod lower_bound;
mod overflow;
mod prove;
mod prove_lower_bound;
mod prove_multi;
mod prove_non_membership;
mod prove_range;

pub use self::arena::{PendingArena, DEFAULT_LEAF_CAPACITY, DEFAULT_NODE_CAPACITY};

// Immediate mode specific modules (conditional compilation)
#[cfg(feature = "immediate")]
mod helpers_immediate;
#[cfg(feature = "immediate")]
mod insert_immediate;
#[cfg(feature = "immediate")]
mod overflow_immediate;

// Re-export public API
pub use self::analysis::{LeafPathInfo, StructureAnalysisResult};
pub use self::core::{CommitCachePolicy, HOTTree, HashingMode, InsertStackEntry, PathNodeInfo};
pub use self::iter::{HOTIterator, IterStackEntry};
#[cfg(feature = "async-flush")]
pub use self::core::AsyncFlushManager;
