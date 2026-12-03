//! Non-membership proof
//!
//! Proves that a key does not exist in the HOT tree.

use serde::{Deserialize, Serialize};

use crate::hash::Hasher;
use crate::node::{LeafData, NodeId};

use super::{
    compute_dense_key, compute_merkle_root_from_proof, compute_node_content_hash,
    search_in_sparse_keys, NodeProofEntry,
};

/// HOT non-membership proof
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum HOTNonMembershipProof {
    /// Empty tree (key obviously doesn't exist)
    EmptyTree {
        /// Queried key
        query_key: [u8; 32],
    },

    /// Non-empty tree: neighbor leaf key found by search ≠ query key
    NonMember {
        /// Queried key
        query_key: [u8; 32],
        /// Neighbor key at end of search path (different from query_key)
        neighbor_key: [u8; 32],
        /// Neighbor's value
        neighbor_value: Vec<u8>,
        /// Neighbor leaf's version
        neighbor_leaf_version: u64,
        /// Path from root to neighbor leaf
        path: Vec<NodeProofEntry>,
    },
}

impl HOTNonMembershipProof {
    /// Verify non-membership proof
    ///
    /// # Parameters
    ///
    /// - `root_id`: Expected root NodeId (None for empty tree)
    ///
    /// # Returns
    ///
    /// - `true`: proof is valid, query_key indeed doesn't exist in tree
    /// - `false`: proof is invalid
    ///
    /// # Verification Logic
    ///
    /// 1. Verify path validity (same as membership proof)
    /// 2. Verify search consistency: search for query_key reaches neighbor_key
    /// 3. Verify inequality: query_key ≠ neighbor_key
    pub fn verify<H: Hasher>(&self, root_id: Option<&NodeId>) -> bool {
        match self {
            HOTNonMembershipProof::EmptyTree { query_key: _ } => {
                // Empty tree: root_id should be None
                root_id.is_none()
            }
            HOTNonMembershipProof::NonMember {
                query_key,
                neighbor_key,
                neighbor_value,
                neighbor_leaf_version,
                path,
            } => {
                // 1. query_key must be different from neighbor_key
                if query_key == neighbor_key {
                    return false;
                }

                // 2. root_id must exist
                let expected_root = match root_id {
                    Some(id) => id,
                    None => return false,
                };

                // 3. Verify path validity (same logic as membership proof)
                let leaf = LeafData {
                    key: *neighbor_key,
                    value: neighbor_value.clone(),
                };
                let leaf_id = leaf.compute_node_id::<H>(*neighbor_leaf_version);
                let mut child_content_hash = *leaf_id.content_hash();

                for entry in path.iter().rev() {
                    let num_children = entry.sparse_partial_keys.len();

                    // Compute children_merkle_root
                    let children_merkle_root = compute_merkle_root_from_proof::<H>(
                        &child_content_hash,
                        entry.child_index as usize,
                        num_children,
                        &entry.merkle_siblings,
                    );

                    // Compute node's content_hash
                    let node_content_hash = compute_node_content_hash::<H>(
                        &entry.extraction_masks,
                        &entry.sparse_partial_keys,
                        &children_merkle_root,
                        &entry.child_leaf_counts,
                    );

                    child_content_hash = node_content_hash;
                }

                // 4. Verify reconstructed root matches expected root
                if path.is_empty() {
                    return false; // non-empty tree should have at least one node
                }

                let root_entry = &path[0];
                let computed_root_id = NodeId::internal_with_height(
                    root_entry.version,
                    root_entry.height,
                    &child_content_hash,
                );

                if &computed_root_id != expected_root {
                    return false;
                }

                // 5. Verify search consistency: search for query_key should reach leaf where neighbor_key is
                // i.e.: searching for query_key along path, should select child_index at each layer
                for entry in path.iter() {
                    let dense_key = compute_dense_key(query_key, &entry.extraction_masks);
                    let matched_idx = search_in_sparse_keys(dense_key, &entry.sparse_partial_keys);

                    if matched_idx != entry.child_index as usize {
                        return false; // searching for query_key won't reach this path
                    }
                }

                true
            }
        }
    }

    /// Calculate proof size
    pub fn calc_size(&self) -> usize {
        match self {
            HOTNonMembershipProof::EmptyTree { .. } => 32 + 1, // query_key + variant tag
            HOTNonMembershipProof::NonMember {
                neighbor_value,
                path,
                ..
            } => {
                let fixed = 1 + 32 + 32 + 8; // tag + query_key + neighbor_key + version
                let value_size = 8 + neighbor_value.len();
                let path_size: usize = path.iter().map(|e| e.calc_size()).sum();
                fixed + value_size + path_size
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_tree_proof() {
        let proof = HOTNonMembershipProof::EmptyTree {
            query_key: [0x11; 32],
        };
        assert!(proof.verify::<crate::hash::Blake3Hasher>(None));
    }

    #[test]
    fn test_empty_tree_proof_invalid() {
        let proof = HOTNonMembershipProof::EmptyTree {
            query_key: [0x11; 32],
        };
        let fake_root = NodeId::internal_with_height(0, 1, &[0u8; 32]);
        // Empty tree proof should not pass verification with non-empty root
        assert!(!proof.verify::<crate::hash::Blake3Hasher>(Some(&fake_root)));
    }
}
