#![cfg_attr(
    all(needs_stdsimd_avx512, target_arch = "x86_64", target_feature = "avx512f"),
    feature(stdsimd, avx512_target_feature)
)]
#![cfg_attr(
    all(needs_stdarch_avx512, target_arch = "x86_64", target_feature = "avx512f"),
    feature(stdarch_x86_avx512, avx512_target_feature)
)]

#![cfg_attr(
    all(needs_avx512_feature, target_arch = "x86_64"),
    feature(stdsimd, avx512_target_feature)
)]

//! PersistentHOT: Persistent Rust Implementation of Height Optimized Trie
//!
//! This crate implements a persistent version of HOT (Height Optimized Trie),
//! based on the design from Binna et al. 2018 SIGMOD paper.
//!
//! # Core Data Structures (v5 Design)
//!
//! - **NodeId**: enum distinguishing Leaf/Internal, 40 bytes = 8 bytes version + 32 bytes content hash
//! - **LeafData**: Separately stored leaf data (key + value)
//! - **PersistentHOTNode**: Hybrid layout, maximum 32 children
//!
//! # Core Design Decisions
//!
//! 1. **Content-Addressed Storage**: NodeId = version + content_hash
//! 2. **Version Isolation**: Nodes of different versions are distinguished by version prefix
//! 3. **Leaf Separation**: LeafData stored independently, referenced by NodeId::Leaf
//! 4. **Hybrid Layout**: sparse_partial_keys[32] fixed (SIMD-friendly), children as compact Vec
//! 5. **SIMD Search**: AVX2 parallel comparison of 32 partial keys
//! 6. **Height Aligned with C++**: Leaf height = 0, node containing only leaves has height = 1
//!
//! # References
//!
//! - Paper: Binna et al. "HOT: A Height Optimized Trie Index for
//!   Main-Memory Database Systems" (SIGMOD'18)

pub mod bits;
pub mod hash;
pub mod key_distribution;
pub mod multiproof;
pub mod node;
pub mod proof;
pub mod simd;
pub mod store;
pub mod tree;

#[cfg(feature = "node-stats")]
pub mod stats;

// bits.rs exports
pub use bits::{pdep32, pdep64, pext32, pext64};

// key_distribution.rs exports
pub use key_distribution::{generate_keys, KeyDistribution};

// hash.rs exports
pub use hash::{Blake3Hasher, HashOutput, Hasher, Keccak256Hasher};

// node.rs exports
pub use node::{
    extract_bit, find_first_differing_bit, make_raw_id, BiNode, InsertInformation, LeafData,
    NodeId, PersistentHOTNode, SearchResult, NODE_ID_SIZE,
};

// simd.rs exports
pub use simd::{
    find_insert_position_scalar, simd_backend_name, simd_find_insert_position, simd_search,
    simd_search_scalar,
};

// store.rs exports
pub use store::{Result as StoreResult, StoreError};

// tree.rs exports
#[cfg(feature = "async-flush")]
pub use tree::AsyncFlushManager;
pub use tree::{
    HOTIterator, HOTTree, HashingMode, IterStackEntry, PathNodeInfo, StructureAnalysisResult,
};

// proof.rs exports
pub use proof::multi::{HOTMultiProof, MultiProofEntry, MultiProofNodeEntry};
pub use proof::non_membership::HOTNonMembershipProof;
pub use proof::{HOTProof, NodeProofEntry};

// multiproof.rs exports
pub use multiproof::CompactMultiproof;

// stats.rs exports (requires node-stats feature)
#[cfg(feature = "node-stats")]
pub use stats::{LolEstimate, NodeStats, PackingEstimate};

// ============================================================================
// AuthDB trait implementation (requires authdb feature)
// ============================================================================

#[cfg(feature = "authdb")]
mod authdb_impl {
    use crate::hash::Hasher;
    use crate::tree::HOTTree;
    use authdb_trait::AuthDB;

    impl<H: Hasher + 'static> AuthDB for HOTTree<H> {
        fn get(&self, key: Vec<u8>) -> Option<Box<[u8]>> {
            let key: [u8; 32] = key.try_into().ok()?;
            self.lookup(&key).ok()?.map(|v| v.into_boxed_slice())
        }

        fn set(&mut self, key: Vec<u8>, value: Vec<u8>) {
            let key: [u8; 32] = key.try_into().expect("key must be 32 bytes");
            self.insert(&key, value).expect("insert failed");
        }

        fn commit(&mut self, index: usize) {
            // Choose sync or async commit based on async_commit_mode
            // When async_commit_mode = true, async_flush_manager is guaranteed to be initialized
            #[cfg(feature = "async-flush")]
            {
                if self.async_commit_mode {
                    // Async mode: use commit_async, don't wait for flush completion
                    HOTTree::commit_async(self, index as u64).expect("async commit failed");
                } else {
                    // Sync mode: use standard commit
                    HOTTree::commit(self, index as u64).expect("commit failed");
                }
            }
            #[cfg(not(feature = "async-flush"))]
            {
                // No async-flush feature: use standard commit
                HOTTree::commit(self, index as u64).expect("commit failed");
            }
        }

        fn flush_all(&mut self) {
            // Ensure all pending flushes complete and force flush
            #[cfg(feature = "async-flush")]
            {
                if self.async_flush_manager.is_some() {
                    // Wait for all pending flushes to complete
                    if let Err(e) = self.wait_all_flushes() {
                        eprintln!("[AuthDB::flush_all] wait_all_flushes failed: {}", e);
                    }
                }
                // Force final flush to ensure data persistence
                // force_flush failure is a critical error, must panic
                self.force_flush()
                    .expect("[AuthDB::flush_all] force_flush failed - data may be lost");
            }
            #[cfg(not(feature = "async-flush"))]
            {
                // No async-flush feature: each commit already auto-flushes, no extra action needed
            }
        }

        fn backend(&self) -> Option<&dyn kvdb::KeyValueDB> {
            Some(self.backend())
        }

        fn print_optimization_stats(&self) {
            #[cfg(feature = "node-stats")]
            self.print_stats_report();
        }

        fn get_tree_height(&self) -> Option<u32> {
            let depth_counts = self.collect_leaf_depths().ok()?;
            let max_depth = depth_counts
                .iter()
                .enumerate()
                .filter(|(_, &count)| count > 0)
                .map(|(depth, _)| depth as u32)
                .max();
            Some(max_depth.map_or(0, |d| d + 1))
        }
    }
}

pub mod config;
