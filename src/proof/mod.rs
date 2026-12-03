//! HOT Merkle Proof data structures
//!
//! Used to prove that a key-value exists in the HOT tree.
//!
//! # V2 Design
//!
//! After introducing in-node Merkle trees, proof structure is optimized to:
//! - No longer stores all sibling NodeIds (O(n) space)
//! - Changed to store Merkle proof siblings (O(log n) space)

pub mod lower_bound;
pub mod multi;
pub mod non_membership;
pub mod range;

use serde::{Deserialize, Serialize};

use crate::hash::Hasher;
use crate::node::{LeafData, NodeId, PersistentHOTNode};

// ============================================================================
// Shared helper functions
// ============================================================================

/// Compute merkle_root from Merkle proof
pub(crate) fn compute_merkle_root_from_proof<H: Hasher>(
    leaf_hash: &[u8; 32],
    index: usize,
    num_leaves: usize,
    siblings: &[[u8; 32]],
) -> [u8; 32] {
    if num_leaves <= 1 {
        return *leaf_hash;
    }

    let depth = num_leaves.next_power_of_two().trailing_zeros() as usize;
    if siblings.len() != depth {
        return PersistentHOTNode::ZERO_HASH;
    }

    let mut current = *leaf_hash;
    let mut idx = index;

    for sibling in siblings {
        let mut combined = [0u8; 64];
        if idx % 2 == 0 {
            combined[..32].copy_from_slice(&current);
            combined[32..].copy_from_slice(sibling);
        } else {
            combined[..32].copy_from_slice(sibling);
            combined[32..].copy_from_slice(&current);
        }
        current = H::hash(&combined);
        idx /= 2;
    }

    current
}

/// Compute node's content_hash
///
/// V3 formula: H(extraction_masks || sparse_partial_keys[0..num_children] || children_merkle_root || child_leaf_counts[0..num_children])
///
/// Note: This is a breaking change, incompatible with V2 version data.
///
/// Optimization: Use incremental Hash API to avoid temporary buffer allocation, consistent with PersistentHOTNode::compute_content_hash
pub(crate) fn compute_node_content_hash<H: Hasher>(
    extraction_masks: &[u64; 4],
    sparse_partial_keys: &[u32],
    children_merkle_root: &[u8; 32],
    child_leaf_counts: &[u32],
) -> [u8; 32] {
    let mut hasher = H::new_hasher();

    // extraction_masks (32 bytes = 4 × 8 bytes)
    for &mask in extraction_masks.iter() {
        hasher.update(&mask.to_le_bytes());
    }

    // sparse_partial_keys (len × 4 bytes)
    for &key in sparse_partial_keys.iter() {
        hasher.update(&key.to_le_bytes());
    }

    // children_merkle_root (32 bytes)
    hasher.update(children_merkle_root);

    // child_leaf_counts (len × 4 bytes) - V3 added
    for &count in child_leaf_counts.iter() {
        hasher.update(&count.to_le_bytes());
    }

    hasher.finalize()
}

/// Compute dense key (using PEXT logic)
pub(crate) fn compute_dense_key(key: &[u8; 32], extraction_masks: &[u64; 4]) -> u32 {
    let mut dense = 0u32;
    let mut bit_pos = 0u32;

    for (chunk_idx, &mask) in extraction_masks.iter().enumerate() {
        if mask == 0 {
            continue;
        }

        let key_chunk = u64::from_be_bytes(
            key[chunk_idx * 8..(chunk_idx + 1) * 8]
                .try_into()
                .unwrap(),
        );

        let mut m = mask;
        while m != 0 {
            let bit = m.trailing_zeros();
            if (key_chunk >> bit) & 1 != 0 {
                dense |= 1 << bit_pos;
            }
            bit_pos += 1;
            m &= m - 1;
        }
    }

    dense
}

/// Search in sparse keys (returns matching index)
pub(crate) fn search_in_sparse_keys(dense_key: u32, sparse_keys: &[u32]) -> usize {
    for i in (0..sparse_keys.len()).rev() {
        let sparse = sparse_keys[i];
        if (dense_key & sparse) == sparse {
            return i;
        }
    }
    0
}

/// Proof information for each node on the path (V3: uses in-node Merkle tree + child_leaf_counts)
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeProofEntry {
    /// Index position of target child in current node
    pub child_index: u8,

    /// Node's extraction masks (4 x u64, covering 256 bits)
    pub extraction_masks: [u64; 4],

    /// Sparse partial keys of all children (used to compute content_hash)
    pub sparse_partial_keys: Vec<u32>,

    /// Leaf counts of all children (used to compute content_hash and Range Proof)
    ///
    /// V3 added: Number of leaves in each child subtree
    pub child_leaf_counts: Vec<u32>,

    /// Current node's height
    pub height: u8,

    /// Current node's version (used to reconstruct NodeId)
    pub version: u64,

    /// In-node Merkle proof siblings (path from leaf to root)
    /// Length = ceil(log2(num_children))
    pub merkle_siblings: Vec<[u8; 32]>,
}

impl NodeProofEntry {
    /// Calculate proof entry size (bytes)
    ///
    /// Formula:
    /// - child_index: 1 byte
    /// - extraction_masks: 32 bytes
    /// - sparse_partial_keys: num_children * 4 bytes
    /// - height: 1 byte
    /// - version: 8 bytes
    /// - merkle_siblings: log2(num_children) * 32 bytes
    pub fn calc_size(&self) -> usize {
        let fixed = 1 + 32 + 1 + 8;
        let keys_size = self.sparse_partial_keys.len() * 4;
        let siblings_size = self.merkle_siblings.len() * 32;
        fixed + keys_size + siblings_size
    }
}

/// HOT Merkle Proof - proves that a key-value exists in the tree
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HOTProof {
    /// Key being proved
    pub key: [u8; 32],

    /// Value being proved
    pub value: Vec<u8>,

    /// Leaf's version (used to reconstruct leaf NodeId)
    pub leaf_version: u64,

    /// Path from root to leaf (root first, leaf parent last)
    pub path: Vec<NodeProofEntry>,
}

impl HOTProof {
    /// Verify if proof is valid (V2: uses in-node Merkle tree)
    ///
    /// # Parameters
    ///
    /// - `root_id`: Expected root NodeId
    ///
    /// # Returns
    ///
    /// - `true`: proof is valid, key-value indeed exists in the tree rooted at root_id
    /// - `false`: proof is invalid
    ///
    /// # Verification Flow
    ///
    /// 1. Compute leaf's NodeId (content_hash)
    /// 2. For each node in the path (from leaf upward):
    ///    a. Compute children_merkle_root using child's content_hash and merkle_siblings
    ///    b. Compute node's content_hash = H(extraction_masks || sparse_partial_keys || children_merkle_root)
    ///    c. Reconstruct NodeId
    /// 3. Compare reconstructed root with expected root
    pub fn verify<H: Hasher>(&self, root_id: &NodeId) -> bool {
        // 1. Verify routing consistency: key should follow the path recorded in proof according to HOT search rules
        for entry in self.path.iter() {
            let dense_key = compute_dense_key(&self.key, &entry.extraction_masks);
            let matched_idx = search_in_sparse_keys(dense_key, &entry.sparse_partial_keys);
            if matched_idx != entry.child_index as usize {
                return false; // routing mismatch, proof is invalid
            }
        }

        // 2. Compute leaf's NodeId
        let leaf = LeafData {
            key: self.key,
            value: self.value.clone(),
        };
        let leaf_id = leaf.compute_node_id::<H>(self.leaf_version);
        let mut child_content_hash = *leaf_id.content_hash();

        // 3. Rebuild from leaf upward, verify each layer
        for entry in self.path.iter().rev() {
            let num_children = entry.sparse_partial_keys.len();

            // 3a. Rebuild children_merkle_root using merkle_siblings
            let children_merkle_root = compute_merkle_root_from_proof::<H>(
                &child_content_hash,
                entry.child_index as usize,
                num_children,
                &entry.merkle_siblings,
            );

            // 3b. Compute node's content_hash
            let node_content_hash = compute_node_content_hash::<H>(
                &entry.extraction_masks,
                &entry.sparse_partial_keys,
                &children_merkle_root,
                &entry.child_leaf_counts,
            );

            // 3c. Update child_content_hash
            child_content_hash = node_content_hash;
        }

        // 4. Construct complete NodeId and compare
        if self.path.is_empty() {
            // Edge case: root is a leaf
            return &leaf_id == root_id;
        }

        let root_entry = &self.path[0];
        let computed_root_id =
            NodeId::internal_with_height(root_entry.version, root_entry.height, &child_content_hash);

        &computed_root_id == root_id
    }

    /// Calculate proof size (bytes)
    pub fn calc_size(&self) -> usize {
        // key: 32 bytes
        // value: length prefix + data
        // leaf_version: 8 bytes
        // path entries
        let fixed = 32 + 8 + self.value.len() + 8;
        let path_size: usize = self.path.iter().map(|e| e.calc_size()).sum();
        fixed + path_size
    }
}
