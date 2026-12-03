//! Lower Bound proof
//!
//! Proves `k1 = lower_bound(k0)`, i.e., k1 is the first key in the tree greater than or equal to k0.
//!
//! # Proof Structure
//!
//! 1. **Search path**: Complete path from root to search leaf
//! 2. **Adjustment info**: When search leaf ≠ query_key, additional info is needed
//! 3. **Result leaf**: Final lower_bound result

use serde::{Deserialize, Serialize};

use crate::hash::Hasher;
use crate::node::{extract_bit, find_first_differing_bit, LeafData, NodeId};

use super::{
    compute_dense_key, compute_merkle_root_from_proof, compute_node_content_hash,
    search_in_sparse_keys, NodeProofEntry,
};

// ============================================================================
// Data structures
// ============================================================================

/// Result leaf in Lower Bound proof
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ResultLeaf {
    /// Leaf key
    pub key: [u8; 32],
    /// Leaf value
    pub value: Vec<u8>,
    /// Leaf version
    pub version: u64,
}

/// Adjustment path node
///
/// Used for path from fork point to result leaf
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdjustPathEntry {
    /// Index of child in node
    pub child_index: u8,
    /// In-node Merkle proof siblings
    pub merkle_siblings: Vec<[u8; 32]>,
    /// If new node (not in search path), need complete node data
    pub node_data: Option<NodeProofEntry>,
}

/// Adjustment stage information
///
/// Needed when search leaf ≠ query_key
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdjustmentInfo {
    /// Differing bit index
    pub diff_bit: u16,
    /// Value of query_key at differing bit
    pub query_bit_value: bool,
    /// Fork point depth in path
    pub fork_depth: usize,
    /// Adjustment path from fork point to result
    pub adjust_path: Vec<AdjustPathEntry>,
}

/// HOT Lower Bound proof
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HOTLowerBoundProof {
    /// Query key
    pub query_key: [u8; 32],
    /// Path from root to search leaf
    pub path: Vec<NodeProofEntry>,
    /// Key of reached search leaf
    pub search_leaf_key: [u8; 32],
    /// Value of reached search leaf
    pub search_leaf_value: Vec<u8>,
    /// Version of search leaf
    pub search_leaf_version: u64,
    /// Adjustment info (needed when search_leaf_key != query_key)
    pub adjustment: Option<AdjustmentInfo>,
    /// Final result (None means query_key is greater than all keys)
    pub result: Option<ResultLeaf>,
}

impl HOTLowerBoundProof {
    /// Verify Lower Bound proof
    ///
    /// # Parameters
    ///
    /// - `root_id`: Expected root NodeId
    ///
    /// # Returns
    ///
    /// - `true`: proof is valid
    /// - `false`: proof is invalid
    pub fn verify<H: Hasher>(&self, root_id: &NodeId) -> bool {
        // ===== Step 1: Verify search path and collect content_hash for each layer =====
        let search_leaf = LeafData {
            key: self.search_leaf_key,
            value: self.search_leaf_value.clone(),
        };
        let search_leaf_id = search_leaf.compute_node_id::<H>(self.search_leaf_version);
        let mut child_content_hash = *search_leaf_id.content_hash();

        // Collect content_hash of each layer's node (for adjustment path verification)
        // path_hashes[i] = content_hash of path[i] node
        let mut path_hashes: Vec<[u8; 32]> = Vec::with_capacity(self.path.len());

        // Rebuild from leaf upward
        for entry in self.path.iter().rev() {
            let num_children = entry.sparse_partial_keys.len();

            // Rebuild children_merkle_root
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

            path_hashes.push(node_content_hash);
            child_content_hash = node_content_hash;
        }

        // path_hashes is in leaf-to-root order, reverse to root-to-leaf
        path_hashes.reverse();

        // Handle single-leaf tree: root is directly a leaf
        if self.path.is_empty() {
            // Single-leaf tree: search_leaf is root
            // Verify if search_leaf's hash matches root_id
            if !root_id.is_leaf() {
                return false;
            }
            if root_id.content_hash() != search_leaf_id.content_hash() {
                return false;
            }

            // Single-leaf tree lower_bound logic:
            // - query_key <= search_leaf_key: result = search_leaf
            // - query_key > search_leaf_key: result = None
            if self.query_key > self.search_leaf_key {
                return self.result.is_none();
            }
            return self
                .result
                .as_ref()
                .map_or(false, |r| r.key == self.search_leaf_key);
        }

        let root_entry = &self.path[0];
        let computed_root_id = NodeId::internal_with_height(
            root_entry.version,
            root_entry.height,
            &child_content_hash,
        );

        if &computed_root_id != root_id {
            return false;
        }

        // ===== Step 2: Verify search consistency =====
        // Search for query_key should reach search_leaf
        for entry in &self.path {
            let dense_key = compute_dense_key(&self.query_key, &entry.extraction_masks);
            let matched_idx = search_in_sparse_keys(dense_key, &entry.sparse_partial_keys);
            if matched_idx != entry.child_index as usize {
                return false;
            }
        }

        // ===== Step 3: Check if adjustment is needed =====
        if self.search_leaf_key == self.query_key {
            // Exact match
            if self.adjustment.is_some() {
                return false; // should not have adjustment info
            }
            // result should equal search_leaf
            return match &self.result {
                Some(result) => {
                    result.key == self.search_leaf_key
                        && result.value == self.search_leaf_value
                        && result.version == self.search_leaf_version
                }
                None => false,
            };
        }

        // ===== Step 4: Verify adjustment logic =====
        let adj = match &self.adjustment {
            Some(a) => a,
            None => return false, // missing adjustment info
        };

        // 4.1 Verify differing bit
        let expected_diff_bit =
            match find_first_differing_bit(&self.query_key, &self.search_leaf_key) {
                Some(d) => d,
                None => return false,
            };
        if adj.diff_bit != expected_diff_bit {
            return false;
        }

        // 4.2 Verify value of query_key at differing bit
        if adj.query_bit_value != extract_bit(&self.query_key, adj.diff_bit) {
            return false;
        }

        // 4.3 Verify fork depth
        let expected_fork_depth = self.find_fork_depth(adj.diff_bit);
        if adj.fork_depth != expected_fork_depth {
            return false;
        }

        // 4.4 Verify adjustment path (pass path_hashes for fork point verification)
        if !self.verify_adjust_path::<H>(adj, &path_hashes) {
            return false;
        }

        // ===== Step 5: Verify result =====
        if let Some(result) = &self.result {
            if result.key < self.query_key {
                return false; // result should be >= query_key
            }
        }

        true
    }

    /// Find fork depth
    fn find_fork_depth(&self, diff_bit: u16) -> usize {
        for depth in (0..self.path.len()).rev() {
            let entry = &self.path[depth];
            let first_disc_bit = self.get_first_disc_bit(entry);
            if diff_bit >= first_disc_bit {
                return depth;
            }
        }
        0
    }

    /// Get first_disc_bit from NodeProofEntry
    fn get_first_disc_bit(&self, entry: &NodeProofEntry) -> u16 {
        // Compute first discriminative bit from extraction_masks
        for (chunk, &mask) in entry.extraction_masks.iter().enumerate() {
            if mask != 0 {
                let u64_msb = 63 - mask.leading_zeros() as u16;
                let key_bit_in_chunk = 63 - u64_msb;
                return (chunk as u16) * 64 + key_bit_in_chunk;
            }
        }
        u16::MAX
    }

    /// Verify adjustment path
    ///
    /// # Parameters
    /// - `adj`: Adjustment info
    /// - `path_hashes`: content_hash of each layer's node in search path (for fork point verification)
    fn verify_adjust_path<H: Hasher>(
        &self,
        adj: &AdjustmentInfo,
        path_hashes: &[[u8; 32]],
    ) -> bool {
        if adj.adjust_path.is_empty() {
            // Empty adjust_path is only valid when query_bit_value = true
            // and must prove no successor exists (search_leaf is the largest key in tree)
            if !adj.query_bit_value {
                return false;
            }

            // Verify: from fork_depth up to root, check if each node is rightmost child
            // If any node has right sibling, successor exists, adjust_path should not be empty
            for depth in (0..=adj.fork_depth).rev() {
                if depth >= self.path.len() {
                    return false;
                }
                let entry = &self.path[depth];
                let num_children = entry.sparse_partial_keys.len();

                // Boundary check: prevent malicious proof
                if num_children == 0 || (entry.child_index as usize) >= num_children {
                    return false;
                }

                // If not rightmost child, right sibling exists, successor should exist
                if (entry.child_index as usize) < num_children - 1 {
                    return false; // successor exists, proof invalid
                }
            }

            // All nodes are rightmost child → search_leaf is largest key in tree
            return self.result.is_none();
        }

        // Get fork node
        if adj.fork_depth >= self.path.len() {
            return false;
        }
        let fork_entry = &self.path[adj.fork_depth];

        // Extract result data (extract key and compute hash at once)
        let result = match &self.result {
            Some(r) => r,
            None => return false,
        };
        let result_key = result.key;
        let result_hash = {
            let leaf = LeafData {
                key: result.key,
                value: result.value.clone(),
            };
            *leaf.compute_node_id::<H>(result.version).content_hash()
        };

        // Routing verification: check if result.key routing matches child_index
        let verify_routing = |masks: &[u64; 4], sparse_keys: &[u32], expected_idx: u8| -> bool {
            let dense_key = compute_dense_key(&result_key, masks);
            let matched_idx = search_in_sparse_keys(dense_key, sparse_keys);
            matched_idx == expected_idx as usize
        };

        // Rebuild adjustment path from result leaf upward
        let mut child_hash = result_hash;
        for (i, entry) in adj.adjust_path.iter().enumerate().rev() {
            if i == 0 {
                // Fork point: use search path's node data
                let num_children = fork_entry.sparse_partial_keys.len();
                if entry.child_index as usize >= num_children {
                    return false;
                }

                // Routing verification
                if !verify_routing(
                    &fork_entry.extraction_masks,
                    &fork_entry.sparse_partial_keys,
                    entry.child_index,
                ) {
                    return false;
                }

                // Minimality verification: ensure smallest branch >= query_key is selected
                if !adj.query_bit_value {
                    // query_bit = 0: query_key < search_leaf, adjustment child should be search child
                    if entry.child_index != fork_entry.child_index {
                        return false;
                    }
                } else {
                    // query_bit = 1: query_key > search_leaf, adjustment child must be immediate right sibling
                    // This ensures selecting the smallest successor branch
                    if entry.child_index != fork_entry.child_index + 1 {
                        return false;
                    }
                }

                // Merkle verification: rebuild fork node's content_hash and compare with search path
                let children_merkle_root = compute_merkle_root_from_proof::<H>(
                    &child_hash,
                    entry.child_index as usize,
                    num_children,
                    &entry.merkle_siblings,
                );

                let fork_content_hash = compute_node_content_hash::<H>(
                    &fork_entry.extraction_masks,
                    &fork_entry.sparse_partial_keys,
                    &children_merkle_root,
                    &fork_entry.child_leaf_counts,
                );

                // Compare with content_hash of same node in search path
                if fork_content_hash != path_hashes[adj.fork_depth] {
                    return false;
                }
            } else {
                // New node: use complete data
                let node_data = match &entry.node_data {
                    Some(d) => d,
                    None => return false,
                };

                // Routing verification
                if !verify_routing(
                    &node_data.extraction_masks,
                    &node_data.sparse_partial_keys,
                    entry.child_index,
                ) {
                    return false;
                }

                // descend_to_minimum always selects leftmost child
                if entry.child_index != 0 {
                    return false;
                }

                let num_children = node_data.sparse_partial_keys.len();
                let merkle_root = compute_merkle_root_from_proof::<H>(
                    &child_hash,
                    0,
                    num_children,
                    &entry.merkle_siblings,
                );

                child_hash = compute_node_content_hash::<H>(
                    &node_data.extraction_masks,
                    &node_data.sparse_partial_keys,
                    &merkle_root,
                    &node_data.child_leaf_counts,
                );
            }
        }

        true
    }

    /// Calculate proof size (bytes)
    pub fn calc_size(&self) -> usize {
        let mut size = 32 + 8; // query_key + search_leaf_version
        size += 32 + self.search_leaf_value.len(); // search_leaf_key + value

        // path
        size += self.path.iter().map(|e| e.calc_size()).sum::<usize>();

        // adjustment
        if let Some(adj) = &self.adjustment {
            size += 2 + 1 + 8; // diff_bit + query_bit_value + fork_depth
            for entry in &adj.adjust_path {
                size += 1 + entry.merkle_siblings.len() * 32; // child_index + siblings
                if let Some(node_data) = &entry.node_data {
                    size += node_data.calc_size();
                }
            }
        }

        // result
        if let Some(result) = &self.result {
            size += 32 + result.value.len() + 8;
        }

        size
    }
}

// ============================================================================
// Upper Bound proof
// ============================================================================

/// HOT Upper Bound proof
///
/// upper_bound returns the first element strictly greater than query_key
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HOTUpperBoundProof {
    /// Internally uses lower_bound proof
    pub inner: HOTLowerBoundProof,
    /// When exact match occurs, need successor information
    pub successor_info: Option<SuccessorInfo>,
}

/// Successor information
///
/// When lower_bound exactly matches, upper_bound needs to ++it to find successor
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SuccessorInfo {
    /// Path from exact match leaf to successor leaf
    pub successor_path: Vec<AdjustPathEntry>,
    /// Successor leaf
    pub successor_leaf: ResultLeaf,
}

impl HOTUpperBoundProof {
    /// Verify Upper Bound proof
    pub fn verify<H: Hasher>(&self, root_id: &NodeId) -> bool {
        // First verify internal lower_bound proof
        if !self.inner.verify::<H>(root_id) {
            return false;
        }

        // If not exact match, upper_bound == lower_bound
        if self.inner.search_leaf_key != self.inner.query_key {
            return self.successor_info.is_none();
        }

        // When exact match occurs, need to verify successor
        match &self.successor_info {
            Some(succ) => {
                // Verify successor leaf > query_key
                if succ.successor_leaf.key <= self.inner.query_key {
                    return false;
                }

                // Verify successor path
                if !self.verify_successor_path::<H>(succ) {
                    return false;
                }

                true
            }
            None => {
                // No successor means query_key is the maximum element
                // Verify all nodes in search path are rightmost child
                self.verify_no_successor()
            }
        }
    }

    /// Verify when claiming no successor, search path is indeed all rightmost children
    fn verify_no_successor(&self) -> bool {
        for entry in &self.inner.path {
            let num_children = entry.sparse_partial_keys.len();
            if num_children == 0 {
                return false;
            }
            // If not rightmost child, right sibling exists, should have successor
            if (entry.child_index as usize) < num_children - 1 {
                return false;
            }
        }
        true
    }

    /// Verify Merkle hash chain and routing consistency of successor path
    fn verify_successor_path<H: Hasher>(&self, succ: &SuccessorInfo) -> bool {
        if succ.successor_path.is_empty() {
            return false; // When successor exists, path cannot be empty
        }

        // Find fork depth: deepest node in search path with right sibling
        let fork_depth = self.find_successor_fork_depth();
        let fork_depth = match fork_depth {
            Some(d) => d,
            None => return false, // Cannot find fork point but claims successor exists
        };

        if fork_depth >= self.inner.path.len() {
            return false;
        }
        let fork_entry = &self.inner.path[fork_depth];

        // Verify first entry of successor path is right sibling of fork point
        let first_succ_entry = &succ.successor_path[0];
        if first_succ_entry.child_index != fork_entry.child_index + 1 {
            return false;
        }

        // Compute content_hash at fork_depth position in search path
        // Need to rebuild from leaf upward
        let fork_content_hash = match self.compute_path_hash_at_depth::<H>(fork_depth) {
            Some(h) => h,
            None => return false,
        };

        // Extract successor leaf data
        let successor_key = succ.successor_leaf.key;
        let successor_hash = {
            let leaf = LeafData {
                key: successor_key,
                value: succ.successor_leaf.value.clone(),
            };
            *leaf
                .compute_node_id::<H>(succ.successor_leaf.version)
                .content_hash()
        };

        // Routing verification closure
        let verify_routing = |masks: &[u64; 4], sparse_keys: &[u32], expected_idx: u8| -> bool {
            let dense_key = compute_dense_key(&successor_key, masks);
            let matched_idx = search_in_sparse_keys(dense_key, sparse_keys);
            matched_idx == expected_idx as usize
        };

        // Rebuild path from successor leaf upward
        let mut child_hash = successor_hash;
        for (i, entry) in succ.successor_path.iter().enumerate().rev() {
            if i == 0 {
                // Fork point: use node data from search path
                let num_children = fork_entry.sparse_partial_keys.len();
                if entry.child_index as usize >= num_children {
                    return false;
                }

                // Routing verification
                if !verify_routing(
                    &fork_entry.extraction_masks,
                    &fork_entry.sparse_partial_keys,
                    entry.child_index,
                ) {
                    return false;
                }

                // Merkle verification: rebuild fork node's content_hash
                let children_merkle_root = compute_merkle_root_from_proof::<H>(
                    &child_hash,
                    entry.child_index as usize,
                    num_children,
                    &entry.merkle_siblings,
                );

                let computed_fork_hash = compute_node_content_hash::<H>(
                    &fork_entry.extraction_masks,
                    &fork_entry.sparse_partial_keys,
                    &children_merkle_root,
                    &fork_entry.child_leaf_counts,
                );

                // Verify matches content_hash of same node in search path
                if computed_fork_hash != fork_content_hash {
                    return false;
                }
            } else {
                // New node: use complete data
                let node_data = match &entry.node_data {
                    Some(d) => d,
                    None => return false,
                };

                // Routing verification
                if !verify_routing(
                    &node_data.extraction_masks,
                    &node_data.sparse_partial_keys,
                    entry.child_index,
                ) {
                    return false;
                }

                // descend_to_minimum always selects leftmost child
                if entry.child_index != 0 {
                    return false;
                }

                let num_children = node_data.sparse_partial_keys.len();
                let merkle_root = compute_merkle_root_from_proof::<H>(
                    &child_hash,
                    0,
                    num_children,
                    &entry.merkle_siblings,
                );

                child_hash = compute_node_content_hash::<H>(
                    &node_data.extraction_masks,
                    &node_data.sparse_partial_keys,
                    &merkle_root,
                    &node_data.child_leaf_counts,
                );
            }
        }

        true
    }

    /// Find fork depth for successor
    ///
    /// Returns depth of deepest node in search path with right sibling
    fn find_successor_fork_depth(&self) -> Option<usize> {
        for depth in (0..self.inner.path.len()).rev() {
            let entry = &self.inner.path[depth];
            let num_children = entry.sparse_partial_keys.len();
            if entry.child_index as usize + 1 < num_children {
                return Some(depth);
            }
        }
        None
    }

    /// Compute content_hash at specified depth in search path
    fn compute_path_hash_at_depth<H: Hasher>(&self, target_depth: usize) -> Option<[u8; 32]> {
        if self.inner.path.is_empty() {
            return None;
        }

        // Compute search leaf hash
        let search_leaf = LeafData {
            key: self.inner.search_leaf_key,
            value: self.inner.search_leaf_value.clone(),
        };
        let search_leaf_id = search_leaf.compute_node_id::<H>(self.inner.search_leaf_version);
        let mut child_content_hash = *search_leaf_id.content_hash();

        // Rebuild from leaf upward to target_depth
        let mut current_depth = self.inner.path.len();
        for entry in self.inner.path.iter().rev() {
            current_depth -= 1;
            let num_children = entry.sparse_partial_keys.len();

            let children_merkle_root = compute_merkle_root_from_proof::<H>(
                &child_content_hash,
                entry.child_index as usize,
                num_children,
                &entry.merkle_siblings,
            );

            let node_content_hash = compute_node_content_hash::<H>(
                &entry.extraction_masks,
                &entry.sparse_partial_keys,
                &children_merkle_root,
                &entry.child_leaf_counts,
            );

            if current_depth == target_depth {
                return Some(node_content_hash);
            }

            child_content_hash = node_content_hash;
        }

        None
    }

    /// Calculate proof size
    pub fn calc_size(&self) -> usize {
        let mut size = self.inner.calc_size();
        if let Some(succ) = &self.successor_info {
            for entry in &succ.successor_path {
                size += 1 + entry.merkle_siblings.len() * 32;
                if let Some(node_data) = &entry.node_data {
                    size += node_data.calc_size();
                }
            }
            size += 32 + succ.successor_leaf.value.len() + 8;
        }
        size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_result_leaf_creation() {
        let leaf = ResultLeaf {
            key: [0x11; 32],
            value: vec![1, 2, 3],
            version: 42,
        };
        assert_eq!(leaf.key, [0x11; 32]);
        assert_eq!(leaf.version, 42);
    }
}
