//! HOT node module
//!
//! Contains PersistentHOTNode and its related types and operations.

mod bitmask;
mod core;
mod insert;
mod search;
mod serde_compact;
mod split;
mod types;
mod utils;

// Re-export public API
pub use self::core::PersistentHOTNode;
pub use split::SplitChild;
pub use types::{
    bincode_config, make_raw_id, BiNode, InsertInformation, LeafData, NodeId, NodeRef,
    SearchResult, INVALID_TEMP_ID, LEAF_FLAG, NODE_ID_SIZE,
};
pub use utils::{extract_bit, find_first_differing_bit};
