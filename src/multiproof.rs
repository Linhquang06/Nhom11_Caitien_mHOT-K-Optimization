//! Compact Merkle Multiproof
//!
//! Implements batch proof for children within a node based on arXiv:2002.07648.
//!
//! # Core Concepts
//!
//! - Path nodes shared by multiple leaves are stored only once
//! - Derive required auxiliary hashes from leaf indices
//! - Reconstruct Merkle tree during verification and compare root

use crate::hash::Hasher;
use crate::node::PersistentHOTNode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// Compact Multiproof within a node
///
/// Used for batch proving the existence of multiple children within a node.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompactMultiproof {
    /// Child indices being proven (sorted)
    pub indices: Vec<u8>,
    /// Auxiliary hashes (in layer and index order)
    pub proof_hashes: Vec<[u8; 32]>,
    /// Depth of Merkle tree
    pub depth: u8,
}

impl CompactMultiproof {
    /// Generate multiproof
    ///
    /// # Parameters
    ///
    /// - `leaves`: Hashes of all leaves (in index order)
    /// - `indices`: Leaf indices to prove (will be sorted)
    ///
    /// # Returns
    ///
    /// CompactMultiproof containing deduplicated auxiliary hashes
    pub fn generate<H: Hasher>(leaves: &[[u8; 32]], indices: &[usize]) -> Self {
        if leaves.is_empty() || indices.is_empty() {
            return Self {
                indices: vec![],
                proof_hashes: vec![],
                depth: 0,
            };
        }

        // Sort and deduplicate
        let sorted_indices: BTreeSet<usize> = indices.iter().copied().collect();

        debug_assert!(
            leaves.len() <= crate::config::K,
            "HOT node fanout exceeds configured K"
        );

        let padded_len = leaves.len().next_power_of_two();
        let depth = padded_len.trailing_zeros() as usize;

        // Pad leaves using buffers sized for the configured fanout.
        let mut buf_a = vec![[0u8; 32]; padded_len];
        let mut buf_b = vec![[0u8; 32]; padded_len];
        buf_a[..leaves.len()].copy_from_slice(leaves);
        for i in leaves.len()..padded_len {
            buf_a[i] = PersistentHOTNode::ZERO_HASH;
        }

        // Collect required auxiliary hashes (in layer and index order)
        let mut proof_hashes = Vec::new();

        let mut known = sorted_indices.clone();
        let mut cur_len = padded_len;
        let mut use_a = true;
        let mut combined = [0u8; 64];

        for _ in 0..depth {
            let level_hashes = if use_a { &buf_a } else { &buf_b };

            // Iterate in index order
            let mut siblings_needed: BTreeSet<usize> = BTreeSet::new();
            for &idx in &known {
                let sibling_idx = idx ^ 1;
                if !known.contains(&sibling_idx) && sibling_idx < cur_len {
                    siblings_needed.insert(sibling_idx);
                }
            }

            for sibling_idx in siblings_needed {
                proof_hashes.push(level_hashes[sibling_idx]);
            }

            // Compute next layer
            if use_a {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_a[2 * i]);
                    combined[32..].copy_from_slice(&buf_a[2 * i + 1]);
                    buf_b[i] = H::hash(&combined);
                }
            } else {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_b[2 * i]);
                    combined[32..].copy_from_slice(&buf_b[2 * i + 1]);
                    buf_a[i] = H::hash(&combined);
                }
            }

            use_a = !use_a;
            cur_len /= 2;

            // Update known to parent node indices
            let parent_indices: BTreeSet<usize> = known.iter().map(|&idx| idx / 2).collect();
            known = parent_indices;
        }

        Self {
            indices: sorted_indices.iter().map(|&i| i as u8).collect(),
            proof_hashes,
            depth: depth as u8,
        }
    }

    /// Verify multiproof and return merkle_root
    ///
    /// # Parameters
    ///
    /// - `leaf_hashes`: Hashes of proven leaves (in indices order)
    ///
    /// # Returns
    ///
    /// - `Some(root)`: Verification successful, returns computed Merkle root
    /// - `None`: Verification failed (parameter mismatch)
    pub fn verify<H: Hasher>(&self, leaf_hashes: &[[u8; 32]]) -> Option<[u8; 32]> {
        if leaf_hashes.len() != self.indices.len() {
            return None;
        }

        if self.indices.is_empty() {
            return Some(PersistentHOTNode::ZERO_HASH);
        }

        let depth = self.depth as usize;
        if depth == 0 {
            return Some(leaf_hashes[0]);
        }

        // Initialize known hashes of current layer
        let mut known: HashMap<usize, [u8; 32]> = HashMap::new();
        for (i, &leaf_idx) in self.indices.iter().enumerate() {
            known.insert(leaf_idx as usize, leaf_hashes[i]);
        }

        let mut proof_iter = self.proof_hashes.iter();

        // Traverse upward layer by layer
        for _level in 0..depth {
            // Compute required siblings for current layer (sorted by index)
            let mut siblings_needed: BTreeSet<usize> = BTreeSet::new();
            for &idx in known.keys() {
                let sibling_idx = idx ^ 1;
                if !known.contains_key(&sibling_idx) {
                    siblings_needed.insert(sibling_idx);
                }
            }

            // Consume proof_hashes in order
            for sibling_idx in siblings_needed {
                let hash = proof_iter.next()?;
                known.insert(sibling_idx, *hash);
            }

            // Compute next layer
            let mut next_known: HashMap<usize, [u8; 32]> = HashMap::new();
            let parent_indices: BTreeSet<usize> = known.keys().map(|&idx| idx / 2).collect();

            for parent_idx in parent_indices {
                let left_idx = parent_idx * 2;
                let right_idx = parent_idx * 2 + 1;

                let left = known
                    .get(&left_idx)
                    .copied()
                    .unwrap_or(PersistentHOTNode::ZERO_HASH);
                let right = known
                    .get(&right_idx)
                    .copied()
                    .unwrap_or(PersistentHOTNode::ZERO_HASH);

                let mut combined = [0u8; 64];
                combined[..32].copy_from_slice(&left);
                combined[32..].copy_from_slice(&right);
                next_known.insert(parent_idx, H::hash(&combined));
            }

            known = next_known;
        }

        // Finally should only have root remaining (index 0)
        known.get(&0).copied()
    }

    /// Calculate proof size (bytes)
    pub fn size(&self) -> usize {
        // indices: 1 byte each + length prefix
        // proof_hashes: 32 bytes each + length prefix
        // depth: 1 byte
        1 + self.indices.len() + 1 + self.proof_hashes.len() * 32 + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Blake3Hasher;

    #[test]
    fn test_multiproof_single_leaf() {
        let leaves: Vec<[u8; 32]> = vec![[0x11; 32], [0x22; 32], [0x33; 32], [0x44; 32]];
        let indices = vec![1];

        let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &indices);

        // Verify
        let leaf_hashes = vec![leaves[1]];
        let root = proof.verify::<Blake3Hasher>(&leaf_hashes);
        assert!(root.is_some());

        // Compare with directly computed root
        let expected_root = PersistentHOTNode::build_merkle_root::<Blake3Hasher>(&leaves);
        assert_eq!(root.unwrap(), expected_root);
    }

    #[test]
    fn test_multiproof_two_leaves_same_parent() {
        let leaves: Vec<[u8; 32]> = vec![[0x11; 32], [0x22; 32], [0x33; 32], [0x44; 32]];
        let indices = vec![0, 1]; // Same parent node

        let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &indices);

        // Two leaves share path, proof_hashes should be fewer
        let single_proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &[0]);
        assert!(
            proof.proof_hashes.len() <= single_proof.proof_hashes.len(),
            "Shared path should reduce proof size"
        );

        // Verify
        let leaf_hashes = vec![leaves[0], leaves[1]];
        let root = proof.verify::<Blake3Hasher>(&leaf_hashes);
        let expected_root = PersistentHOTNode::build_merkle_root::<Blake3Hasher>(&leaves);
        assert_eq!(root.unwrap(), expected_root);
    }

    #[test]
    fn test_multiproof_two_leaves_different_subtrees() {
        let leaves: Vec<[u8; 32]> = vec![[0x11; 32], [0x22; 32], [0x33; 32], [0x44; 32]];
        let indices = vec![0, 2]; // Different subtrees

        let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &indices);

        let leaf_hashes = vec![leaves[0], leaves[2]];
        let root = proof.verify::<Blake3Hasher>(&leaf_hashes);
        let expected_root = PersistentHOTNode::build_merkle_root::<Blake3Hasher>(&leaves);
        assert_eq!(root.unwrap(), expected_root);
    }

    #[test]
    fn test_multiproof_all_leaves() {
        let leaves: Vec<[u8; 32]> = vec![[0x11; 32], [0x22; 32], [0x33; 32], [0x44; 32]];
        let indices = vec![0, 1, 2, 3];

        let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &indices);

        // All leaves are known, no auxiliary hashes needed
        assert_eq!(proof.proof_hashes.len(), 0);

        let root = proof.verify::<Blake3Hasher>(&leaves);
        let expected_root = PersistentHOTNode::build_merkle_root::<Blake3Hasher>(&leaves);
        assert_eq!(root.unwrap(), expected_root);
    }

    #[test]
    fn test_multiproof_various_sizes() {
        for len in [2, 3, 5, 7, 8, 15, 16] {
            let leaves: Vec<[u8; 32]> = (0..len).map(|i| [i as u8; 32]).collect();
            let expected_root = PersistentHOTNode::build_merkle_root::<Blake3Hasher>(&leaves);

            // Test single leaf
            for i in 0..len {
                let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &[i]);
                let root = proof.verify::<Blake3Hasher>(&[leaves[i]]);
                assert_eq!(
                    root.unwrap(),
                    expected_root,
                    "Single leaf {} in tree of size {}",
                    i,
                    len
                );
            }

            // Test multiple leaves
            if len >= 2 {
                let indices: Vec<usize> = (0..len).step_by(2).collect();
                let proof = CompactMultiproof::generate::<Blake3Hasher>(&leaves, &indices);
                let leaf_hashes: Vec<[u8; 32]> = indices.iter().map(|&i| leaves[i]).collect();
                let root = proof.verify::<Blake3Hasher>(&leaf_hashes);
                assert_eq!(
                    root.unwrap(),
                    expected_root,
                    "Multiple leaves in tree of size {}",
                    len
                );
            }
        }
    }
}
