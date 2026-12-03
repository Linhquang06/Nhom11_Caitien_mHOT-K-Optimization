//! Multi-point membership proof
//!
//! Batch proof that multiple key-values exist in the HOT tree.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::hash::Hasher;
use crate::multiproof::CompactMultiproof;
use crate::node::{LeafData, NodeId};

use super::{compute_dense_key, compute_node_content_hash, search_in_sparse_keys};

/// Key-value pair being proved
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiProofEntry {
    /// Key (32 bytes)
    pub key: [u8; 32],
    /// Value
    pub value: Vec<u8>,
    /// Leaf's version
    pub leaf_version: u64,
}

/// Node information in multi-point proof
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MultiProofNodeEntry {
    /// Node's extraction masks
    pub extraction_masks: [u64; 4],
    /// Sparse partial keys of all children
    pub sparse_partial_keys: Vec<crate::config::PKey>,
    /// Leaf counts of all children (used to compute content_hash and Range Proof)
    ///
    /// V3 added: Number of leaves in each child subtree
    pub child_leaf_counts: Vec<u32>,
    /// Node's height
    pub height: u8,
    /// Node's version
    pub version: u64,
    /// Compact multiproof within node (proves traversed children)
    pub children_multiproof: CompactMultiproof,
    /// Which children need to be traversed downward (index list)
    pub traversed_child_indices: Vec<u8>,
    /// Parent node info (parent_node_index, parent_child_index)
    /// - parent_node_index: Index of parent node in its layer
    /// - parent_child_index: Child index of this node in parent
    /// root node is None
    pub parent_info: Option<(u16, u8)>,
}

/// HOT multi-point membership proof
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HOTMultiProof {
    /// Key-value pairs being proved (sorted by key)
    pub entries: Vec<MultiProofEntry>,
    /// Proof nodes (in layer order, root first)
    /// Each layer may have multiple nodes (when paths fork)
    pub proof_nodes: Vec<Vec<MultiProofNodeEntry>>,
}

impl HOTMultiProof {
    /// Verify multi-point proof
    ///
    /// # Parameters
    ///
    /// - `root_id`: Expected root NodeId
    ///
    /// # Returns
    ///
    /// - `true`: all key-values exist in tree rooted at root_id
    /// - `false`: verification failed
    pub fn verify<H: Hasher>(&self, root_id: &NodeId) -> bool {
        if self.entries.is_empty() {
            return true;
        }

        if self.proof_nodes.is_empty() {
            return false;
        }

        // 1. Compute content_hash of all leaves
        let mut leaf_hashes: BTreeMap<[u8; 32], [u8; 32]> = BTreeMap::new();
        for entry in &self.entries {
            let leaf = LeafData {
                key: entry.key,
                value: entry.value.clone(),
            };
            let leaf_id = leaf.compute_node_id::<H>(entry.leaf_version);
            leaf_hashes.insert(entry.key, *leaf_id.content_hash());
        }

        // 2. Top-down routing assignment: determine which node each key belongs to at each layer
        // key_to_node[level] = { key -> node_index }
        let mut key_to_node: Vec<BTreeMap<[u8; 32], usize>> = Vec::new();

        // level 0: all keys belong to root (node index 0)
        let level0_map: BTreeMap<[u8; 32], usize> =
            self.entries.iter().map(|e| (e.key, 0usize)).collect();
        key_to_node.push(level0_map);

        // level 1+: compute assignment based on parent node routing
        for level in 0..self.proof_nodes.len().saturating_sub(1) {
            let mut next_level_map: BTreeMap<[u8; 32], usize> = BTreeMap::new();

            for (key, &node_idx) in &key_to_node[level] {
                let node = &self.proof_nodes[level][node_idx];
                let dense_key = compute_dense_key(key, &node.extraction_masks);
                let child_idx = search_in_sparse_keys(dense_key, &node.sparse_partial_keys);

                // Find node in next layer where parent_info == (node_idx, child_idx)
                let next_node_idx = self.proof_nodes[level + 1]
                    .iter()
                    .position(|n| n.parent_info == Some((node_idx as u16, child_idx as u8)));

                match next_node_idx {
                    Some(idx) => {
                        next_level_map.insert(*key, idx);
                    }
                    None => {
                        // The routed child may be a leaf directly under this node.
                        // Its hash remains in current_hashes and is authenticated
                        // when the parent node is reconstructed.
                        if !leaf_hashes.contains_key(key) {
                            return false;
                        }
                    }
                }
            }
            key_to_node.push(next_level_map);
        }

        // 3. Verify hash from bottom up
        let mut current_hashes: BTreeMap<[u8; 32], [u8; 32]> = leaf_hashes;
        let num_levels = self.proof_nodes.len();

        for level in (0..num_levels).rev() {
            let level_nodes = &self.proof_nodes[level];
            let mut next_hashes: BTreeMap<[u8; 32], [u8; 32]> = BTreeMap::new();

            // Preserve hashes of leaves that are direct children of a node
            // and therefore do not have a MultiProofNodeEntry at this level.
            for (key, hash) in &current_hashes {
                if !key_to_node[level].contains_key(key) {
                    next_hashes.insert(*key, *hash);
                }
            }

            for (node_idx, node_entry) in level_nodes.iter().enumerate() {
                // Find keys belonging to this node
                let node_keys: BTreeSet<[u8; 32]> = key_to_node[level]
                    .iter()
                    .filter(|(_, &idx)| idx == node_idx)
                    .map(|(k, _)| *k)
                    .collect();

                // Safety check: verify each key's routed child is in traversed_child_indices
                // Prevent attacker from omitting a key's child and providing its hash as multiproof sibling
                for key in &node_keys {
                    let dense_key = compute_dense_key(key, &node_entry.extraction_masks);
                    let routed_child_idx =
                        search_in_sparse_keys(dense_key, &node_entry.sparse_partial_keys);

                    if !node_entry
                        .traversed_child_indices
                        .contains(&(routed_child_idx as u8))
                    {
                        // Key's routed child not traversed, proof invalid
                        return false;
                    }
                }

                // Collect children hashes in traversed_child_indices order
                let mut ordered_child_hashes: Vec<[u8; 32]> = Vec::new();

                for &child_idx in &node_entry.traversed_child_indices {
                    let mut found_hash: Option<[u8; 32]> = None;

                    for key in &node_keys {
                        let hash = match current_hashes.get(key) {
                            Some(h) => h,
                            None => continue,
                        };

                        let dense_key = compute_dense_key(key, &node_entry.extraction_masks);
                        let matched_idx =
                            search_in_sparse_keys(dense_key, &node_entry.sparse_partial_keys);
                        if matched_idx == child_idx as usize {
                            // Safety check: all keys of same child must have same hash
                            match found_hash {
                                None => found_hash = Some(*hash),
                                Some(existing) => {
                                    if existing != *hash {
                                        return false;
                                    }
                                }
                            }
                        }
                    }

                    if let Some(h) = found_hash {
                        ordered_child_hashes.push(h);
                    }
                }

                if ordered_child_hashes.len() != node_entry.traversed_child_indices.len() {
                    return false;
                }

                // Use compact multiproof to verify and get children_merkle_root
                let children_merkle_root = match node_entry
                    .children_multiproof
                    .verify::<H>(&ordered_child_hashes)
                {
                    Some(root) => root,
                    None => return false,
                };

                // Compute node's content_hash
                let node_content_hash = compute_node_content_hash::<H>(
                    &node_entry.extraction_masks,
                    &node_entry.sparse_partial_keys,
                    &children_merkle_root,
                    &node_entry.child_leaf_counts,
                );

                // All keys of this node use this node's hash
                for key in &node_keys {
                    next_hashes.insert(*key, node_content_hash);
                }
            }

            current_hashes = next_hashes;
        }

        // 4. Finally all keys should map to the same root hash
        let mut unique_hashes: BTreeSet<[u8; 32]> = current_hashes.values().copied().collect();
        if unique_hashes.len() != 1 {
            return false;
        }

        let computed_hash = unique_hashes.pop_first().unwrap();
        let root_entry = &self.proof_nodes[0][0];
        let computed_root_id =
            NodeId::internal_with_height(root_entry.version, root_entry.height, &computed_hash);

        &computed_root_id == root_id
    }

    /// Calculate proof size
    pub fn calc_size(&self) -> usize {
        let entries_size: usize = self
            .entries
            .iter()
            .map(|e| 32 + 8 + e.value.len() + 8)
            .sum();

        let nodes_size: usize = self
            .proof_nodes
            .iter()
            .flat_map(|level| level.iter())
            .map(|n| {
                32 + n.sparse_partial_keys.len() * core::mem::size_of::<crate::config::PKey>()
                    + 1
                    + 8
                    + n.children_multiproof.size()
                    + n.traversed_child_indices.len()
                    + 3 // parent_info (Option<(u16, u8)>)
            })
            .sum();

        entries_size + nodes_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Basic structure tests
    #[test]
    fn test_multi_proof_entry_creation() {
        let entry = MultiProofEntry {
            key: [0x11; 32],
            value: vec![1, 2, 3],
            leaf_version: 42,
        };
        assert_eq!(entry.key, [0x11; 32]);
        assert_eq!(entry.leaf_version, 42);
    }

    #[test]
    fn test_compute_dense_key() {
        let key = [0u8; 32];
        let masks = [0u64; 4];
        let dense = super::compute_dense_key(&key, &masks);
        assert_eq!(dense, 0);
    }
}
