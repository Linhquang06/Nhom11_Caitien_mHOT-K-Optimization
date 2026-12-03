//! Range Proof Generation
//!
//! Generate Merkle proofs for all key-value pairs in range [first, last).
//!
//! # Algorithm
//!
//! 1. Generate left_boundary_proof (lower_bound(first))
//! 2. Generate right_boundary_proof (lower_bound(last))
//! 3. Collect all leaves in range
//! 4. Generate entries_proof (batch existence proof)

use crate::hash::Hasher;
use crate::proof::multi::HOTMultiProof;
use crate::proof::range::HOTRangeProof;
use crate::store::{Result, StoreError};

use super::core::HOTTree;

impl<H: Hasher> HOTTree<H> {
    /// Generate proof for range [first, last)
    ///
    /// # Parameters
    ///
    /// - `first`: Range start (inclusive)
    /// - `last`: Range end (exclusive)
    ///
    /// # Returns
    ///
    /// - `Ok(Some(HOTRangeProof))`: Successfully generated proof
    /// - `Ok(None)`: Tree is empty
    /// - `Err(_)`: Storage error
    ///
    /// # Edge Cases
    ///
    /// - Empty tree: Return `Ok(None)`
    /// - `first >= last`: Return empty range proof (entries_proof.entries is empty)
    /// - `first > max_key`: Left boundary result is None, return empty range proof
    ///
    /// # Constraints
    ///
    /// - Must call commit() before generating proof (Temp nodes not supported)
    pub fn prove_range(
        &self,
        first: &[u8; 32],
        last: &[u8; 32],
    ) -> Result<Option<HOTRangeProof>> {
        // Check if tree is empty
        if self.root_id.is_none() {
            return Ok(None);
        }

        // ===== Step 1: Generate left boundary proof =====
        let left_boundary_proof = match self.prove_lower_bound(first)? {
            Some(p) => p,
            None => return Ok(None),
        };

        // ===== Step 2: Generate right boundary proof =====
        let right_boundary_proof = match self.prove_lower_bound(last)? {
            Some(p) => p,
            None => return Ok(None),
        };

        // ===== Step 3: Collect keys of all leaves in range =====
        let range_keys = self.collect_range_keys(first, last)?;

        // ===== Step 4: Generate batch existence proof =====
        let entries_proof = if range_keys.is_empty() {
            // Empty range: return empty MultiProof
            HOTMultiProof {
                entries: vec![],
                proof_nodes: vec![],
            }
        } else {
            match self.prove_multi(&range_keys)? {
                Some(p) => p,
                None => {
                    // Should not happen: keys in range_keys should all exist
                    return Err(StoreError::InvalidState(
                        "prove_multi failed for existing keys".to_string(),
                    ));
                }
            }
        };

        // ===== Step 5: Assemble HOTRangeProof =====
        Ok(Some(HOTRangeProof {
            first: *first,
            last: *last,
            left_boundary_proof,
            right_boundary_proof,
            entries_proof,
        }))
    }

    /// Collect keys of all leaves in range [first, last)
    fn collect_range_keys(&self, first: &[u8; 32], last: &[u8; 32]) -> Result<Vec<[u8; 32]>> {
        if first >= last {
            return Ok(Vec::new());
        }
        Ok(self.range(first, last).map(|(key, _)| key).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Blake3Hasher;
    use crate::tree::HashingMode;
    use std::sync::Arc;

    fn create_test_tree() -> HOTTree<Blake3Hasher> {
        let db = Arc::new(kvdb_memorydb::create(1));
        HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred)
    }

    fn key_with_first_byte(byte: u8) -> [u8; 32] {
        let mut key = [0x00; 32];
        key[0] = byte;
        key
    }

    #[test]
    fn test_prove_range_empty_tree() {
        let tree = create_test_tree();
        let first = key_with_first_byte(0x10);
        let last = key_with_first_byte(0x20);

        let result = tree.prove_range(&first, &last).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_prove_range_empty_range() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), b"v10".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x50), b"v50".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // first >= last
        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x20);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert!(proof.entries_proof.entries.is_empty());
    }

    #[test]
    fn test_prove_range_no_elements_in_range() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), b"v10".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x50), b"v50".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Range [0x20, 0x30) has no elements
        let first = key_with_first_byte(0x20);
        let last = key_with_first_byte(0x30);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert!(proof.entries_proof.entries.is_empty());
    }

    #[test]
    fn test_prove_range_single_element() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Range [0x30, 0x50) contains 0x40
        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x50);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert_eq!(proof.entries_proof.entries.len(), 1);
        assert_eq!(proof.entries_proof.entries[0].key, key_with_first_byte(0x40));
    }

    #[test]
    fn test_prove_range_multiple_elements() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), format!("v{}", i * 16).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        // Range [0x30, 0x70) contains 0x30, 0x40, 0x50, 0x60
        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert_eq!(proof.entries_proof.entries.len(), 4);

        let keys: Vec<u8> = proof
            .entries_proof
            .entries
            .iter()
            .map(|e| e.key[0])
            .collect();
        assert_eq!(keys, vec![0x30, 0x40, 0x50, 0x60]);
    }

    #[test]
    fn test_prove_range_exact_boundaries() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Range [0x20, 0x60) contains 0x20, 0x40 (excludes 0x60)
        let first = key_with_first_byte(0x20);
        let last = key_with_first_byte(0x60);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert_eq!(proof.entries_proof.entries.len(), 2);

        let keys: Vec<u8> = proof
            .entries_proof
            .entries
            .iter()
            .map(|e| e.key[0])
            .collect();
        assert_eq!(keys, vec![0x20, 0x40]);
    }

    #[test]
    fn test_prove_range_query_beyond_max() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Range [0x30, 0x50) exceeds all elements
        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x50);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert!(proof.entries_proof.entries.is_empty());

        // Left boundary proof's result should be None (query > all elements)
        assert!(proof.left_boundary_proof.result.is_none());
    }

    #[test]
    fn test_prove_range_all_elements() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Range [0x00, 0xFF) contains all elements
        let first = key_with_first_byte(0x00);
        let last = key_with_first_byte(0xFF);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();
        assert_eq!(proof.entries_proof.entries.len(), 3);
    }

    #[test]
    fn test_prove_range_verify_boundary_proofs() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify left boundary proof
        assert!(proof.left_boundary_proof.verify::<Blake3Hasher>(&root_id));
        // Left boundary lower_bound(0x30) = 0x40
        assert!(proof.left_boundary_proof.result.is_some());
        assert_eq!(
            proof.left_boundary_proof.result.as_ref().unwrap().key,
            key_with_first_byte(0x40)
        );

        // Verify right boundary proof
        assert!(proof.right_boundary_proof.verify::<Blake3Hasher>(&root_id));
        // Right boundary lower_bound(0x70) should be None (no elements >= 0x70)
        // Or if tree has larger elements, return that element
    }

    #[test]
    fn test_prove_range_verify_entries_proof() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), format!("v{}", i * 16).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify entries_proof
        assert!(proof.entries_proof.verify::<Blake3Hasher>(&root_id));
    }

    #[test]
    fn test_prove_range_large_tree() {
        let mut tree = create_test_tree();

        // Insert 100 elements
        for i in 0u32..100 {
            let mut key = [0u8; 32];
            key[0..4].copy_from_slice(&i.to_be_bytes());
            tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query range [25, 75)
        let mut first = [0u8; 32];
        first[0..4].copy_from_slice(&25u32.to_be_bytes());
        let mut last = [0u8; 32];
        last[0..4].copy_from_slice(&75u32.to_be_bytes());

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Should have 50 elements (25..75)
        assert_eq!(proof.entries_proof.entries.len(), 50);

        // Verify proof
        assert!(proof.left_boundary_proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.right_boundary_proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.entries_proof.verify::<Blake3Hasher>(&root_id));
    }

    // ========================================================================
    // Red tests: Verify security
    // ========================================================================

    /// Red test: Attacker attempts to omit an entry from entries
    ///
    /// Scenario: Range contains [0x30, 0x40, 0x50, 0x60]
    /// Attack: Omit 0x50, only return [0x30, 0x40, 0x60]
    /// Expected: Verification fails (because MultiProof is incomplete)
    #[test]
    fn test_attack_omit_entry() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), format!("v{}", i * 16).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let mut proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify correct proof passes
        assert!(proof.entries_proof.verify::<Blake3Hasher>(&root_id));

        // Attack: Remove an entry
        if proof.entries_proof.entries.len() > 2 {
            proof.entries_proof.entries.remove(1); // Remove second element

            // Attack should fail! (MultiProof verification should detect missing entry)
            assert!(
                !proof.entries_proof.verify::<Blake3Hasher>(&root_id),
                "Attack succeeded! Proof with omitted entry should not pass verification"
            );
        }
    }

    /// Red test: Attacker attempts to tamper with entry's value
    #[test]
    fn test_attack_tamper_entry_value() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x30), b"v30".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x20);
        let last = key_with_first_byte(0x50);

        let mut proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify correct proof passes
        assert!(proof.entries_proof.verify::<Blake3Hasher>(&root_id));

        // Attack: Tamper with value
        if !proof.entries_proof.entries.is_empty() {
            proof.entries_proof.entries[0].value = b"tampered".to_vec();

            // Attack should fail!
            assert!(
                !proof.entries_proof.verify::<Blake3Hasher>(&root_id),
                "Attack succeeded! Proof with tampered value should not pass verification"
            );
        }
    }

    /// Red test: Attacker attempts to tamper with left boundary proof
    #[test]
    fn test_attack_tamper_left_boundary() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x50);

        let mut proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify correct proof passes
        assert!(proof.left_boundary_proof.verify::<Blake3Hasher>(&root_id));

        // Attack: Tamper with left boundary's query_key
        proof.left_boundary_proof.query_key = key_with_first_byte(0x10);

        // Attack should fail!
        assert!(
            !proof.left_boundary_proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Proof with tampered left boundary should not pass verification"
        );
    }

    // ========================================================================
    // End-to-end tests: HOTRangeProof::verify() complete flow
    // ========================================================================

    /// End-to-end test: Verify HOTRangeProof::verify complete flow (basic scenario)
    #[test]
    fn test_range_proof_verify_e2e_basic() {
        let mut tree = create_test_tree();

        // Insert 10 elements
        for i in 1u8..=10 {
            tree.insert(&key_with_first_byte(i * 10), format!("v{}", i * 10).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query range [0x30, 0x70) should contain 0x30, 0x40, 0x50, 0x60
        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // 🔴 Red test: End-to-end verification should pass
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "End-to-end verification failed! proof.verify() should pass\n\
             entries count: {}\n\
             left_boundary result: {:?}\n\
             right_boundary result: {:?}",
            proof.entries_proof.entries.len(),
            proof.left_boundary_proof.result.as_ref().map(|r| r.key[0]),
            proof.right_boundary_proof.result.as_ref().map(|r| r.key[0]),
        );

        // Verify entries count is correct
        // i*10 hex: 0x0A, 0x14, 0x1E, 0x28, 0x32, 0x3C, 0x46, 0x50, 0x5A, 0x64
        // Range [0x30, 0x70) contains: 0x32, 0x3C, 0x46, 0x50, 0x5A, 0x64 = 6 elements
        assert_eq!(proof.entries_proof.entries.len(), 6);
    }

    /// End-to-end test: Verify HOTRangeProof::verify complete flow (large tree scenario)
    #[test]
    fn test_range_proof_verify_e2e_large_tree() {
        let mut tree = create_test_tree();

        // Insert 100 elements
        for i in 0u32..100 {
            let mut key = [0u8; 32];
            key[0..4].copy_from_slice(&i.to_be_bytes());
            tree.insert(&key, format!("v{}", i).into_bytes()).unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query range [25, 75)
        let mut first = [0u8; 32];
        first[0..4].copy_from_slice(&25u32.to_be_bytes());
        let mut last = [0u8; 32];
        last[0..4].copy_from_slice(&75u32.to_be_bytes());

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // End-to-end verification
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "Large tree scenario end-to-end verification failed! entries count: {}",
            proof.entries_proof.entries.len()
        );

        // Verify entries count is correct
        assert_eq!(proof.entries_proof.entries.len(), 50);
    }

    /// End-to-end test: Verify HOTRangeProof::verify in disc_bit < first_bit scenario
    ///
    /// This test specifically verifies that after the leaf_count fix in overflow.rs,
    /// Range Proof's rank calculation is correct under special tree structure.
    #[test]
    fn test_range_proof_verify_e2e_disc_bit_less_than_first_bit() {
        let mut tree = create_test_tree();

        // Create a special tree structure:
        // 1. First insert 16 keys, all keys' first byte = 0x00
        for i in 0u8..16 {
            let mut key = [0u8; 32];
            key[1] = i; // Distinguish in the second byte
            tree.insert(&key, format!("v00_{}", i).into_bytes()).unwrap();
        }

        // 2. Then insert 1 key, first byte = 0x80
        // This triggers the disc_bit(0) < first_disc_bit branch
        let mut new_key = [0u8; 32];
        new_key[0] = 0x80;
        tree.insert(&new_key, b"v80".to_vec()).unwrap();

        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query entire range [0x00, 0xFF)
        let first = [0u8; 32];
        let mut last = [0u8; 32];
        last[0] = 0xFF;

        let proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // End-to-end verification (this depends on correct child_leaf_counts)
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "disc_bit < first_bit scenario end-to-end verification failed!\n\
             entries count: {} (expected 17)\n\
             This may indicate a problem with leaf_count calculation in overflow.rs",
            proof.entries_proof.entries.len()
        );

        // Verify entries count is correct
        assert_eq!(proof.entries_proof.entries.len(), 17);
    }

    /// End-to-end test: Verify empty range
    #[test]
    fn test_range_proof_verify_e2e_empty_range() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query [0x50, 0x60) - no elements in range
        let first = key_with_first_byte(0x50);
        let last = key_with_first_byte(0x60);

        let result = tree.prove_range(&first, &last).unwrap();

        // Empty range may return None or empty proof
        if let Some(proof) = result {
            assert!(
                proof.verify::<Blake3Hasher>(&root_id),
                "Empty range end-to-end verification failed"
            );
            assert_eq!(proof.entries_proof.entries.len(), 0);
        }
    }

    /// End-to-end test: Tampering with rank information should cause verification to fail
    #[test]
    fn test_range_proof_verify_e2e_tampered_leaf_count() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), format!("v{}", i * 16).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        let first = key_with_first_byte(0x30);
        let last = key_with_first_byte(0x70);

        let mut proof = tree.prove_range(&first, &last).unwrap().unwrap();

        // Verify correct proof passes
        assert!(proof.verify::<Blake3Hasher>(&root_id));

        // Attack: Tamper with left_boundary_proof's child_leaf_counts
        if !proof.left_boundary_proof.path.is_empty() {
            proof.left_boundary_proof.path[0].child_leaf_counts[0] += 1;

            // Tampering with leaf_count should cause rank calculation error, verification fails
            assert!(
                !proof.verify::<Blake3Hasher>(&root_id),
                "Attack succeeded! Verification should fail after tampering with leaf_count"
            );
        }
    }
}
