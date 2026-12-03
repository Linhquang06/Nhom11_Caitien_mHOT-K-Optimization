//! Range Proof data structures
//!
//! Proves existence and boundary correctness of all key-value pairs in range [first, last).
//!
//! # Design
//!
//! Range Proof consists of three parts:
//! 1. **Left boundary proof** (`left_boundary_proof`): proves correctness of `lower_bound(first)`
//! 2. **Right boundary proof** (`right_boundary_proof`): proves correctness of `lower_bound(last)`
//! 3. **Batch existence proof** (`entries_proof`): proves existence of all leaves in the range
//!
//! # Verification Flow
//!
//! 1. Verify `left_boundary_proof`, get left boundary leaf k1 = lower_bound(first)
//! 2. Verify `right_boundary_proof`, get right boundary leaf k2 = lower_bound(last)
//! 3. Verify all entries in `entries_proof` are within range [k1, k2)
//! 4. Verify entries are contiguous (through MultiProof batch verification)

use serde::{Deserialize, Serialize};

use crate::hash::Hasher;
use crate::node::NodeId;

use super::lower_bound::HOTLowerBoundProof;
use super::multi::HOTMultiProof;
use super::{compute_dense_key, search_in_sparse_keys, NodeProofEntry};

// ============================================================================
// Rank computation
// ============================================================================

/// Compute rank of key in tree (0-indexed global position)
///
/// **Security critical**: child_idx must be recomputed by verifier, cannot trust value provided by proof!
///
/// # Computation Principle
///
/// Rank is the global position of a key among all leaves in the tree when sorted:
/// - At each node layer, compute which child (child_idx) query_key falls into
/// - Accumulate leaf_count of all sibling nodes to the left of that child
/// - All leaves of these left siblings are ordered before the leaf corresponding to query_key
///
/// # Parameters
///
/// - `query_key`: Key to compute rank for
/// - `path`: Proof path from root to leaf
///
/// # Returns
///
/// The rank of this key in the tree (0-indexed)
///
/// # Example
///
/// ```text
/// Assume tree structure:
///       [root: 5 leaves]
///        /     |     \
///    [2]     [1]    [2]
///   /  \      |     / \
///  L0  L1    L2   L3  L4
///
/// - rank(L0) = 0
/// - rank(L1) = 1 (L0 has 1 leaf on the left)
/// - rank(L2) = 2 (left siblings have 2 leaves)
/// - rank(L3) = 3 (left siblings have 2+1=3 leaves)
/// - rank(L4) = 4 (left siblings have 2+1+1=4 leaves, but L4 is in same subtree)
/// ```
pub fn compute_rank_verified(query_key: &[u8; 32], path: &[NodeProofEntry]) -> u64 {
    let mut rank = 0u64;

    for entry in path.iter() {
        // **Key**: Recompute child_idx, don't trust child_index in proof
        let dense_key = compute_dense_key(query_key, &entry.extraction_masks);
        let child_idx = search_in_sparse_keys(dense_key, &entry.sparse_partial_keys);

        // Accumulate leaf_count of all left siblings
        for i in 0..child_idx {
            rank += entry.child_leaf_counts[i] as u64;
        }
    }

    rank
}

/// HOT Range Proof
///
/// Proves existence of all key-value pairs in range [first, last).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HOTRangeProof {
    /// Query range start (inclusive)
    pub first: [u8; 32],
    /// Query range end (exclusive)
    pub last: [u8; 32],
    /// Left boundary proof: proves correctness of lower_bound(first)
    pub left_boundary_proof: HOTLowerBoundProof,
    /// Right boundary proof: proves correctness of lower_bound(last)
    pub right_boundary_proof: HOTLowerBoundProof,
    /// Batch existence proof of all leaves in the range
    pub entries_proof: HOTMultiProof,
}

impl HOTRangeProof {
    /// Calculate proof size (bytes)
    pub fn calc_size(&self) -> usize {
        let fixed = 32 + 32; // first + last
        let left_size = self.left_boundary_proof.calc_size();
        let right_size = self.right_boundary_proof.calc_size();
        let entries_size = self.entries_proof.calc_size();
        fixed + left_size + right_size + entries_size
    }

    /// Verify Range Proof
    ///
    /// # Parameters
    ///
    /// - `root_id`: Expected root NodeId
    ///
    /// # Returns
    ///
    /// - `true`: proof is valid
    /// - `false`: proof is invalid
    ///
    /// # Verification Flow
    ///
    /// 1. **Always verify boundary proofs first** (prevent empty proof attacks)
    /// 2. Handle boundary cases (empty tree, first > max_key, first > last, etc.)
    /// 3. Verify entries_proof
    /// 4. Compute and verify rank: `rank(last) - rank(first) == entries.len()`
    /// 5. Verify entries are strictly increasing and boundary-aligned
    pub fn verify<H: Hasher>(&self, root_id: &NodeId) -> bool {
        // ===== Step 1: Always verify boundary proofs first (prevent empty proof attacks) =====
        // Even for empty ranges, must verify proof matches root_id!
        if !self.left_boundary_proof.verify::<H>(root_id) {
            return false;
        }
        if !self.right_boundary_proof.verify::<H>(root_id) {
            return false;
        }

        // ===== Step 2: Handle boundary cases (proof verified, can trust results) =====
        // first > max_key (query range start exceeds all keys in tree)
        if self.left_boundary_proof.result.is_none() {
            return self.entries_proof.entries.is_empty();
        }

        // first > last (invalid range) or first == last (empty range)
        if self.first >= self.last {
            return self.entries_proof.entries.is_empty();
        }

        // ===== Step 3: Verify entries_proof =====
        if !self.entries_proof.verify::<H>(root_id) {
            return false;
        }

        // ===== Step 4: Compute and verify rank =====
        // Use compute_rank_verified to compute rank from path and child_leaf_counts
        let rank_first = compute_rank_verified(&self.first, &self.left_boundary_proof.path);

        let rank_last = if self.right_boundary_proof.result.is_none() {
            // last > max_key, rank = total leaf count (sum from root's child_leaf_counts)
            self.left_boundary_proof
                .path
                .first()
                .map(|entry| entry.child_leaf_counts.iter().map(|&c| c as u64).sum())
                .unwrap_or(1)
        } else {
            compute_rank_verified(&self.last, &self.right_boundary_proof.path)
        };

        let expected_count = rank_last.saturating_sub(rank_first);
        let actual_count = self.entries_proof.entries.len() as u64;

        if expected_count != actual_count {
            return false; // missing or over-reported
        }

        // ===== Step 5: Verify entries are strictly increasing and boundary-aligned =====
        self.verify_entries_strict_ordering_and_alignment()
    }

    /// Verify entries are strictly increasing and boundary-aligned
    ///
    /// Checks:
    /// 1. entries are strictly increasing by key (no duplicates)
    /// 2. First entry's key >= first (left boundary aligned)
    /// 3. Last entry's key < last (right boundary aligned)
    /// 4. First entry must equal the result of lower_bound(first)
    fn verify_entries_strict_ordering_and_alignment(&self) -> bool {
        let entries = &self.entries_proof.entries;

        if entries.is_empty() {
            return true;
        }

        // 1. Verify entries are strictly increasing
        for window in entries.windows(2) {
            if window[0].key >= window[1].key {
                return false;
            }
        }

        let first_key = &entries[0].key;
        let last_key = &entries[entries.len() - 1].key;

        // 2. Verify left boundary: first entry's key >= first
        if *first_key < self.first {
            return false;
        }

        // 3. Verify right boundary: last entry's key < last
        if *last_key >= self.last {
            return false;
        }

        // 4. Verify first entry equals result of lower_bound(first)
        if let Some(ref result) = self.left_boundary_proof.result {
            if result.key >= self.last {
                return false;
            }
            if *first_key != result.key {
                return false;
            }
        }

        // 5. Additional security verification: if right_boundary_proof.result.key < last,
        // then all entries must be < result.key
        if let Some(ref result) = self.right_boundary_proof.result {
            if result.key < self.last && *last_key >= result.key {
                return false;
            }
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof::lower_bound::ResultLeaf;
    use crate::proof::NodeProofEntry;

    // ========================================================================
    // compute_rank_verified tests
    // ========================================================================

    /// Create test NodeProofEntry
    fn make_test_entry(
        extraction_masks: [u64; 4],
        sparse_partial_keys: Vec<u32>,
        child_leaf_counts: Vec<u32>,
        child_index: u8,
    ) -> NodeProofEntry {
        NodeProofEntry {
            child_index,
            extraction_masks,
            sparse_partial_keys,
            child_leaf_counts,
            height: 1,
            version: 1,
            merkle_siblings: vec![],
        }
    }

    #[test]
    fn test_compute_rank_verified_empty_path() {
        // Empty path (leaf is root) should have rank 0
        let key = [0u8; 32];
        let rank = compute_rank_verified(&key, &[]);
        assert_eq!(rank, 0);
    }

    #[test]
    fn test_compute_rank_verified_single_layer_first_child() {
        // Single layer node, key falls in first child (index 0)
        // No left siblings, rank = 0
        let mut key = [0u8; 32];
        key[0] = 0b0000_0000; // first bit is 0

        // extraction_masks: only look at first bit (bit 0 = key[0] MSB)
        // bit 0 in chunk 0 is bit 63 of u64 (MSB)
        let masks = [1u64 << 63, 0, 0, 0];

        // sparse_partial_keys: [0, 1] represents two child nodes
        // key bit 0 = 0 → dense_key = 0 → matches sparse_key 0
        let sparse_keys = vec![0, 1];
        let leaf_counts = vec![5, 3]; // left subtree 5 leaves, right subtree 3 leaves

        let entry = make_test_entry(masks, sparse_keys, leaf_counts, 0);
        let rank = compute_rank_verified(&key, &[entry]);

        assert_eq!(rank, 0); // first child, no left siblings
    }

    #[test]
    fn test_compute_rank_verified_single_layer_second_child() {
        // Single layer node, key falls in second child (index 1)
        // One left sibling, rank = left sibling's leaf_count
        let mut key = [0u8; 32];
        key[0] = 0b1000_0000; // first bit is 1

        // extraction_masks: only look at first bit
        let masks = [1u64 << 63, 0, 0, 0];

        // sparse_partial_keys: [0, 1]
        // key bit 0 = 1 → dense_key = 1 → matches sparse_key 1
        let sparse_keys = vec![0, 1];
        let leaf_counts = vec![5, 3];

        let entry = make_test_entry(masks, sparse_keys, leaf_counts, 1);
        let rank = compute_rank_verified(&key, &[entry]);

        assert_eq!(rank, 5); // left sibling has 5 leaves
    }

    #[test]
    fn test_compute_rank_verified_multi_layer() {
        // Two-layer path
        //
        // compute_dense_key uses trailing_zeros to traverse mask bits:
        // - when mask = (1<<63) | (1<<62), process bit 62 first, then bit 63
        // - bit 62 corresponds to key bit 1, bit 63 corresponds to key bit 0
        //
        // key[0] = 0b0100_0000:
        // - key bit 0 (u64 bit 63) = 0
        // - key bit 1 (u64 bit 62) = 1
        //
        // PEXT order: extract bit 62 → dense bit 0, then bit 63 → dense bit 1
        // dense_key = (key_bit_1 << 0) | (key_bit_0 << 1) = (1 << 0) | (0 << 1) = 1
        //
        // search_in_sparse_keys(1, [0,1,2,3]):
        // - search backward for (dense_key & sparse) == sparse
        // - i=3: (1 & 3) = 1 ≠ 3
        // - i=2: (1 & 2) = 0 ≠ 2
        // - i=1: (1 & 1) = 1 = 1 ✓ → child_idx = 1

        let mut key = [0u8; 32];
        key[0] = 0b0100_0000; // bit 0 = 0, bit 1 = 1

        // Layer 0: 2-bit span
        let masks0_2bit = [(1u64 << 63) | (1u64 << 62), 0, 0, 0];
        let sparse_keys0 = vec![0b00, 0b01, 0b10, 0b11]; // 4 children
        let leaf_counts0 = vec![10, 20, 15, 5]; // total 50 leaves
        // dense_key = 1 → child_idx = 1
        // left sibling leaf_count = 10

        let entry0 = make_test_entry(masks0_2bit, sparse_keys0, leaf_counts0, 1);

        // Layer 1: 1-bit span (bit 2)
        let masks1 = [1u64 << 61, 0, 0, 0]; // bit 2 is bit 61 of u64
        // key[0] = 0b0100_0000, bit 2 (u64 bit 61) = 0
        // dense_key = 0 → child_idx = 0
        // no left siblings

        let sparse_keys1 = vec![0, 1];
        let leaf_counts1 = vec![8, 12]; // total 20 leaves

        let entry1 = make_test_entry(masks1, sparse_keys1, leaf_counts1, 0);

        let rank = compute_rank_verified(&key, &[entry0, entry1]);

        // Layer 0: child_idx = 1, left sibling [0]'s leaf_count = 10
        // Layer 1: child_idx = 0, no left siblings
        // total rank = 10 + 0 = 10
        assert_eq!(rank, 10);
    }

    #[test]
    fn test_compute_rank_verified_ignores_proof_child_index() {
        // Verify: even if child_index in proof is wrong,
        // compute_rank_verified will recompute correct child_idx

        let mut key = [0u8; 32];
        key[0] = 0b1000_0000; // bit 0 = 1 → should fall in child 1

        let masks = [1u64 << 63, 0, 0, 0];
        let sparse_keys = vec![0, 1];
        let leaf_counts = vec![5, 3];

        // Deliberately set wrong child_index = 0 (should actually be 1)
        let mut entry = make_test_entry(masks, sparse_keys, leaf_counts, 0);
        entry.child_index = 0; // malicious/wrong value

        let rank = compute_rank_verified(&key, &[entry]);

        // Even with child_index = 0, function should recompute to get child_idx = 1
        // rank = leaf_counts[0] = 5
        assert_eq!(rank, 5);
    }

    #[test]
    fn test_compute_rank_verified_leftmost_all_layers() {
        // All layers are leftmost child, rank should be 0
        let key = [0u8; 32]; // all bits are 0

        let masks_bit0 = [1u64 << 63, 0, 0, 0];
        let sparse_keys0 = vec![0, 1];
        let leaf_counts0 = vec![10, 5];
        let entry0 = make_test_entry(masks_bit0, sparse_keys0, leaf_counts0, 0);

        let masks1 = [1u64 << 62, 0, 0, 0];
        let sparse_keys1 = vec![0, 1];
        let leaf_counts1 = vec![3, 7];
        let entry1 = make_test_entry(masks1, sparse_keys1, leaf_counts1, 0);

        let masks2 = [1u64 << 61, 0, 0, 0];
        let sparse_keys2 = vec![0, 1];
        let leaf_counts2 = vec![1, 2];
        let entry2 = make_test_entry(masks2, sparse_keys2, leaf_counts2, 0);

        let rank = compute_rank_verified(&key, &[entry0, entry1, entry2]);
        assert_eq!(rank, 0);
    }

    #[test]
    fn test_compute_rank_verified_rightmost_single_layer() {
        // Single layer with 4 children, key falls in rightmost child
        let mut key = [0u8; 32];
        key[0] = 0b1100_0000; // bit 0 = 1, bit 1 = 1

        let masks = [(1u64 << 63) | (1u64 << 62), 0, 0, 0];
        // dense_key = (1 << 0) | (1 << 1) = 0b11 = 3
        let sparse_keys = vec![0b00, 0b01, 0b10, 0b11];
        let leaf_counts = vec![10, 20, 30, 40];

        let entry = make_test_entry(masks, sparse_keys, leaf_counts, 3);
        let rank = compute_rank_verified(&key, &[entry]);

        // child_idx = 3, left siblings [0,1,2]'s leaf_count = 10 + 20 + 30 = 60
        assert_eq!(rank, 60);
    }

    // ========================================================================
    // HOTRangeProof tests
    // ========================================================================

    #[test]
    fn test_hot_range_proof_creation() {
        // Create a minimal test structure
        let left_boundary = HOTLowerBoundProof {
            query_key: [0x10; 32],
            path: vec![],
            search_leaf_key: [0x10; 32],
            search_leaf_value: vec![1, 2, 3],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: [0x10; 32],
                value: vec![1, 2, 3],
                version: 1,
            }),
        };

        let right_boundary = HOTLowerBoundProof {
            query_key: [0x20; 32],
            path: vec![],
            search_leaf_key: [0x20; 32],
            search_leaf_value: vec![4, 5, 6],
            search_leaf_version: 2,
            adjustment: None,
            result: Some(ResultLeaf {
                key: [0x20; 32],
                value: vec![4, 5, 6],
                version: 2,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: [0x10; 32],
            last: [0x20; 32],
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert_eq!(range_proof.first, [0x10; 32]);
        assert_eq!(range_proof.last, [0x20; 32]);
    }

    #[test]
    fn test_calc_size() {
        let left_boundary = HOTLowerBoundProof {
            query_key: [0x10; 32],
            path: vec![],
            search_leaf_key: [0x10; 32],
            search_leaf_value: vec![1, 2, 3],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: [0x10; 32],
                value: vec![1, 2, 3],
                version: 1,
            }),
        };

        let right_boundary = HOTLowerBoundProof {
            query_key: [0x20; 32],
            path: vec![],
            search_leaf_key: [0x20; 32],
            search_leaf_value: vec![4, 5, 6],
            search_leaf_version: 2,
            adjustment: None,
            result: None,
        };

        let entries_proof = HOTMultiProof {
            entries: vec![],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: [0x10; 32],
            last: [0x20; 32],
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        // Verify calc_size doesn't panic
        let size = range_proof.calc_size();
        assert!(size >= 64); // at least contains first + last
    }

    // ========================================================================
    // verify_entries_strict_ordering_and_alignment tests
    // ========================================================================

    use super::super::multi::MultiProofEntry;

    /// Create test MultiProofEntry
    fn make_multi_entry(key: [u8; 32], value: Vec<u8>, version: u64) -> MultiProofEntry {
        MultiProofEntry {
            key,
            value,
            leaf_version: version,
        }
    }

    #[test]
    fn test_verify_entries_empty() {
        // Empty entries should pass
        let left_boundary = HOTLowerBoundProof {
            query_key: [0x10; 32],
            path: vec![],
            search_leaf_key: [0x10; 32],
            search_leaf_value: vec![1, 2, 3],
            search_leaf_version: 1,
            adjustment: None,
            result: None, // no result (first > max_key)
        };

        let right_boundary = HOTLowerBoundProof {
            query_key: [0x20; 32],
            path: vec![],
            search_leaf_key: [0x10; 32],
            search_leaf_value: vec![1, 2, 3],
            search_leaf_version: 1,
            adjustment: None,
            result: None,
        };

        let entries_proof = HOTMultiProof {
            entries: vec![],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: [0x10; 32],
            last: [0x20; 32],
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_strict_ordering_valid() {
        // Valid strictly increasing entries
        let mut key1 = [0u8; 32];
        key1[0] = 0x10;
        let mut key2 = [0u8; 32];
        key2[0] = 0x15;
        let mut key3 = [0u8; 32];
        key3[0] = 0x18;

        let left_boundary = HOTLowerBoundProof {
            query_key: [0x10; 32],
            path: vec![],
            search_leaf_key: key1,
            search_leaf_value: vec![1],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key1,
                value: vec![1],
                version: 1,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![4],
            search_leaf_version: 4,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![4],
                version: 4,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![
                make_multi_entry(key1, vec![1], 1),
                make_multi_entry(key2, vec![2], 2),
                make_multi_entry(key3, vec![3], 3),
            ],
            proof_nodes: vec![],
        };

        let mut first = [0u8; 32];
        first[0] = 0x10;

        let range_proof = HOTRangeProof {
            first,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_not_strictly_increasing() {
        // entries not strictly increasing (has duplicates)
        let mut key1 = [0u8; 32];
        key1[0] = 0x10;
        let mut key2 = [0u8; 32];
        key2[0] = 0x10; // same as key1

        let left_boundary = HOTLowerBoundProof {
            query_key: key1,
            path: vec![],
            search_leaf_key: key1,
            search_leaf_value: vec![1],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key1,
                value: vec![1],
                version: 1,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![3],
            search_leaf_version: 3,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![3],
                version: 3,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![
                make_multi_entry(key1, vec![1], 1),
                make_multi_entry(key2, vec![2], 2), // duplicate key
            ],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: key1,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(!range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_decreasing_order() {
        // entries in decreasing order (invalid)
        let mut key1 = [0u8; 32];
        key1[0] = 0x15;
        let mut key2 = [0u8; 32];
        key2[0] = 0x10; // key2 < key1

        let mut first = [0u8; 32];
        first[0] = 0x10;

        let left_boundary = HOTLowerBoundProof {
            query_key: first,
            path: vec![],
            search_leaf_key: key2,
            search_leaf_value: vec![2],
            search_leaf_version: 2,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key2,
                value: vec![2],
                version: 2,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![3],
            search_leaf_version: 3,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![3],
                version: 3,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![
                make_multi_entry(key1, vec![1], 1), // larger key first
                make_multi_entry(key2, vec![2], 2), // smaller key second
            ],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(!range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_first_key_less_than_first() {
        // First entry's key < first (invalid)
        let mut key1 = [0u8; 32];
        key1[0] = 0x05; // < first

        let mut first = [0u8; 32];
        first[0] = 0x10;

        let left_boundary = HOTLowerBoundProof {
            query_key: first,
            path: vec![],
            search_leaf_key: key1,
            search_leaf_value: vec![1],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key1,
                value: vec![1],
                version: 1,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![2],
            search_leaf_version: 2,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![2],
                version: 2,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![make_multi_entry(key1, vec![1], 1)],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(!range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_last_key_not_less_than_last() {
        // Last entry's key >= last (invalid)
        let mut key1 = [0u8; 32];
        key1[0] = 0x10;
        let mut key2 = [0u8; 32];
        key2[0] = 0x20; // == last

        let left_boundary = HOTLowerBoundProof {
            query_key: key1,
            path: vec![],
            search_leaf_key: key1,
            search_leaf_value: vec![1],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key1,
                value: vec![1],
                version: 1,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![2],
            search_leaf_version: 2,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![2],
                version: 2,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![
                make_multi_entry(key1, vec![1], 1),
                make_multi_entry(key2, vec![2], 2), // key2 == last (invalid)
            ],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: key1,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(!range_proof.verify_entries_strict_ordering_and_alignment());
    }

    #[test]
    fn test_verify_entries_mismatch_with_lower_bound_result() {
        // First entry doesn't equal lower_bound result (invalid)
        let mut key1 = [0u8; 32];
        key1[0] = 0x10;
        let mut key2 = [0u8; 32];
        key2[0] = 0x12; // doesn't equal lower_bound result

        let left_boundary = HOTLowerBoundProof {
            query_key: key1,
            path: vec![],
            search_leaf_key: key1,
            search_leaf_value: vec![1],
            search_leaf_version: 1,
            adjustment: None,
            result: Some(ResultLeaf {
                key: key1,     // lower_bound result is key1
                value: vec![1],
                version: 1,
            }),
        };

        let mut last_key = [0u8; 32];
        last_key[0] = 0x20;

        let right_boundary = HOTLowerBoundProof {
            query_key: last_key,
            path: vec![],
            search_leaf_key: last_key,
            search_leaf_value: vec![3],
            search_leaf_version: 3,
            adjustment: None,
            result: Some(ResultLeaf {
                key: last_key,
                value: vec![3],
                version: 3,
            }),
        };

        let entries_proof = HOTMultiProof {
            entries: vec![
                make_multi_entry(key2, vec![2], 2), // first entry is not key1
            ],
            proof_nodes: vec![],
        };

        let range_proof = HOTRangeProof {
            first: key1,
            last: last_key,
            left_boundary_proof: left_boundary,
            right_boundary_proof: right_boundary,
            entries_proof,
        };

        assert!(!range_proof.verify_entries_strict_ordering_and_alignment());
    }
}
