//! Lower Bound Proof Generation
//!
//! Generate Merkle proofs for lower_bound operations.

use crate::hash::Hasher;
use crate::node::{extract_bit, find_first_differing_bit, NodeRef};
use crate::proof::lower_bound::{
    AdjustPathEntry, AdjustmentInfo, HOTLowerBoundProof, HOTUpperBoundProof, ResultLeaf,
    SuccessorInfo,
};
use crate::proof::NodeProofEntry;
use crate::store::{Result, StoreError};

use super::core::HOTTree;

/// Detailed node information in search path (for proof generation)
#[derive(Debug, Clone)]
struct ProofPathEntry {
    /// Node reference
    node_ref: NodeRef,
    /// Child index selected by search
    child_index: usize,
    /// Node's first_disc_bit
    first_disc_bit: u16,
    /// Node's extraction_masks
    extraction_masks: [u64; 4],
    /// Node's sparse_partial_keys
    sparse_partial_keys: Vec<u32>,
    /// Node's child_leaf_counts (V3 addition)
    child_leaf_counts: Vec<u32>,
    /// Node's height
    height: u8,
    /// Node's version
    version: u64,
    /// Merkle proof siblings
    merkle_siblings: Vec<[u8; 32]>,
    /// Number of children
    num_children: usize,
    /// Child references (for subsequent traversal)
    children: Vec<NodeRef>,
}

impl<H: Hasher> HOTTree<H> {
    /// Generate proof for lower_bound operation
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte query key
    ///
    /// # Returns
    ///
    /// - `Ok(Some(proof))`: Generated proof
    /// - `Ok(None)`: Tree is empty
    /// - `Err(_)`: Storage error
    ///
    /// # Constraints
    ///
    /// - Must call commit() before generating proof (Temp nodes not supported)
    pub fn prove_lower_bound(&self, key: &[u8; 32]) -> Result<Option<HOTLowerBoundProof>> {
        let root_id = match &self.root_id {
            Some(id) => id,
            None => return Ok(None), // Empty tree
        };

        // ===== Phase 1: Search and record detailed path =====
        let (path, leaf_key, leaf_value, leaf_version) =
            self.search_with_proof_path(&NodeRef::Real(*root_id), key)?;

        // Convert path to NodeProofEntry
        let proof_path: Vec<NodeProofEntry> = path
            .iter()
            .map(|e| NodeProofEntry {
                child_index: e.child_index as u8,
                extraction_masks: e.extraction_masks,
                sparse_partial_keys: e.sparse_partial_keys.clone(),
                child_leaf_counts: e.child_leaf_counts.clone(),
                height: e.height,
                version: e.version,
                merkle_siblings: e.merkle_siblings.clone(),
            })
            .collect();

        // ===== Phase 2: Check for exact match =====
        if &leaf_key == key {
            return Ok(Some(HOTLowerBoundProof {
                query_key: *key,
                path: proof_path,
                search_leaf_key: leaf_key,
                search_leaf_value: leaf_value.clone(),
                search_leaf_version: leaf_version,
                adjustment: None,
                result: Some(ResultLeaf {
                    key: leaf_key,
                    value: leaf_value,
                    version: leaf_version,
                }),
            }));
        }

        // ===== Phase 3: Calculate adjustment information =====
        let diff_bit = match find_first_differing_bit(key, &leaf_key) {
            Some(d) => d,
            None => {
                return Ok(Some(HOTLowerBoundProof {
                    query_key: *key,
                    path: proof_path,
                    search_leaf_key: leaf_key,
                    search_leaf_value: leaf_value.clone(),
                    search_leaf_version: leaf_version,
                    adjustment: None,
                    result: Some(ResultLeaf {
                        key: leaf_key,
                        value: leaf_value,
                        version: leaf_version,
                    }),
                }));
            }
        };

        let query_bit_value = extract_bit(key, diff_bit);
        let fork_depth = self.find_fork_depth_for_proof(&path, diff_bit);

        // Generate adjustment path
        let (adjust_path, result) = if query_bit_value {
            // query_key[diff_bit] = 1: find successor
            self.generate_successor_path(&path, fork_depth)?
        } else {
            // query_key[diff_bit] = 0: descend to minimum
            self.generate_minimum_path(&path, fork_depth)?
        };

        Ok(Some(HOTLowerBoundProof {
            query_key: *key,
            path: proof_path,
            search_leaf_key: leaf_key,
            search_leaf_value: leaf_value,
            search_leaf_version: leaf_version,
            adjustment: Some(AdjustmentInfo {
                diff_bit,
                query_bit_value,
                fork_depth,
                adjust_path,
            }),
            result,
        }))
    }

    /// Search and record detailed path (for proof generation)
    fn search_with_proof_path(
        &self,
        root_ref: &NodeRef,
        key: &[u8; 32],
    ) -> Result<(Vec<ProofPathEntry>, [u8; 32], Vec<u8>, u64)> {
        let mut path = Vec::new();
        let mut current_ref = root_ref.clone();

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;
                    return Ok((path, leaf.key, leaf.value.clone(), node_id.version()));
                }
                NodeRef::Real(node_id) => {
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                    let result = node.search(key);
                    let child_index = result.index;

                    // Generate merkle siblings
                    let merkle_siblings = node.get_merkle_proof_siblings::<H>(child_index as u8);

                    // Collect all children
                    let children: Vec<NodeRef> = node.children[..node.len()].to_vec();

                    path.push(ProofPathEntry {
                        node_ref: current_ref.clone(),
                        child_index,
                        first_disc_bit: node.first_disc_bit,
                        extraction_masks: node.extraction_masks,
                        sparse_partial_keys: node.sparse_partial_keys[..node.len()].to_vec(),
                        child_leaf_counts: node.child_leaf_count[..node.len()].to_vec(),
                        height: node.height,
                        version: node_id.version(),
                        merkle_siblings,
                        num_children: node.len(),
                        children,
                    });

                    current_ref = node.children[child_index];
                }
                NodeRef::Temp(_) => {
                    return Err(StoreError::InvalidState(
                        "prove_lower_bound() requires committed tree (no Temp nodes)".to_string(),
                    ));
                }
            }
        }
    }

    /// Find fork point depth
    fn find_fork_depth_for_proof(&self, path: &[ProofPathEntry], diff_bit: u16) -> usize {
        for depth in (0..path.len()).rev() {
            if diff_bit >= path[depth].first_disc_bit {
                return depth;
            }
        }
        0
    }

    /// Generate successor path (when query_bit = 1)
    fn generate_successor_path(
        &self,
        path: &[ProofPathEntry],
        fork_depth: usize,
    ) -> Result<(Vec<AdjustPathEntry>, Option<ResultLeaf>)> {
        // Search upward from fork point for a node with right sibling
        for depth in (0..=fork_depth).rev() {
            let entry = &path[depth];

            if entry.child_index + 1 < entry.num_children {
                // Found! Descend from right sibling to minimum
                let next_child_index = entry.child_index + 1;
                let next_child_ref = entry.children[next_child_index];

                // Generate path from this child to minimum leaf
                let (mut adjust_path, result) =
                    self.descend_to_minimum_with_proof(&next_child_ref)?;

                // Insert fork point adjustment info at front
                let node = match &entry.node_ref {
                    NodeRef::Real(id) => self.get_node(id)?.ok_or(StoreError::NotFound)?,
                    NodeRef::Temp(_) => {
                        return Err(StoreError::InvalidState("No Temp nodes".to_string()))
                    }
                };

                let fork_merkle_siblings =
                    node.get_merkle_proof_siblings::<H>(next_child_index as u8);

                adjust_path.insert(
                    0,
                    AdjustPathEntry {
                        child_index: next_child_index as u8,
                        merkle_siblings: fork_merkle_siblings,
                        node_data: None, // Reuse node data from search path
                    },
                );

                return Ok((adjust_path, result));
            }
        }

        // No successor
        Ok((Vec::new(), None))
    }

    /// Generate minimum path (when query_bit = 0)
    fn generate_minimum_path(
        &self,
        path: &[ProofPathEntry],
        fork_depth: usize,
    ) -> Result<(Vec<AdjustPathEntry>, Option<ResultLeaf>)> {
        if fork_depth >= path.len() {
            return Ok((Vec::new(), None));
        }

        let fork_entry = &path[fork_depth];
        let child_ref = fork_entry.children[fork_entry.child_index];

        // Descend from this child to minimum
        let (mut adjust_path, result) = self.descend_to_minimum_with_proof(&child_ref)?;

        // Insert fork point adjustment info at front
        // Since child_index is same as search path, can reuse merkle_siblings
        adjust_path.insert(
            0,
            AdjustPathEntry {
                child_index: fork_entry.child_index as u8,
                merkle_siblings: fork_entry.merkle_siblings.clone(),
                node_data: None,
            },
        );

        Ok((adjust_path, result))
    }

    /// Descend from given node to minimum leaf and generate proof path
    fn descend_to_minimum_with_proof(
        &self,
        node_ref: &NodeRef,
    ) -> Result<(Vec<AdjustPathEntry>, Option<ResultLeaf>)> {
        let mut adjust_path = Vec::new();
        let mut current_ref = node_ref.clone();

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;
                    return Ok((
                        adjust_path,
                        Some(ResultLeaf {
                            key: leaf.key,
                            value: leaf.value.clone(),
                            version: node_id.version(),
                        }),
                    ));
                }
                NodeRef::Real(node_id) => {
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;

                    // Always select first (leftmost) child
                    let merkle_siblings = node.get_merkle_proof_siblings::<H>(0);

                    adjust_path.push(AdjustPathEntry {
                        child_index: 0,
                        merkle_siblings,
                        node_data: Some(NodeProofEntry {
                            child_index: 0,
                            extraction_masks: node.extraction_masks,
                            sparse_partial_keys: node.sparse_partial_keys[..node.len()].to_vec(),
                            child_leaf_counts: node.child_leaf_count[..node.len()].to_vec(),
                            height: node.height,
                            version: node_id.version(),
                            merkle_siblings: vec![], // No need to store redundantly here
                        }),
                    });

                    current_ref = node.children[0];
                }
                NodeRef::Temp(_) => {
                    return Err(StoreError::InvalidState("No Temp nodes".to_string()));
                }
            }
        }
    }

    /// Generate proof for upper_bound operation
    pub fn prove_upper_bound(&self, key: &[u8; 32]) -> Result<Option<HOTUpperBoundProof>> {
        let inner = match self.prove_lower_bound(key)? {
            Some(p) => p,
            None => return Ok(None),
        };

        // If not exact match, upper_bound == lower_bound
        if inner.search_leaf_key != inner.query_key {
            return Ok(Some(HOTUpperBoundProof {
                inner,
                successor_info: None,
            }));
        }

        // Exact match, need to find successor
        let root_id = match &self.root_id {
            Some(id) => id,
            None => return Ok(None),
        };

        // Search to exact match leaf, then find successor
        let (path, _, _, _) = self.search_with_proof_path(&NodeRef::Real(*root_id), key)?;

        // Search upward from path end for node with right sibling
        for depth in (0..path.len()).rev() {
            let entry = &path[depth];

            if entry.child_index + 1 < entry.num_children {
                let next_child_index = entry.child_index + 1;
                let next_child_ref = entry.children[next_child_index];

                let (mut successor_path, result) =
                    self.descend_to_minimum_with_proof(&next_child_ref)?;

                // Add fork point information
                let node = match &entry.node_ref {
                    NodeRef::Real(id) => self.get_node(id)?.ok_or(StoreError::NotFound)?,
                    NodeRef::Temp(_) => {
                        return Err(StoreError::InvalidState("No Temp nodes".to_string()))
                    }
                };

                let fork_merkle_siblings =
                    node.get_merkle_proof_siblings::<H>(next_child_index as u8);

                successor_path.insert(
                    0,
                    AdjustPathEntry {
                        child_index: next_child_index as u8,
                        merkle_siblings: fork_merkle_siblings,
                        node_data: None,
                    },
                );

                if let Some(leaf) = result {
                    return Ok(Some(HOTUpperBoundProof {
                        inner,
                        successor_info: Some(SuccessorInfo {
                            successor_path,
                            successor_leaf: leaf,
                        }),
                    }));
                }
            }
        }

        // No successor (query_key is the maximum element)
        Ok(Some(HOTUpperBoundProof {
            inner,
            successor_info: None,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Blake3Hasher;
    use crate::tree::core::HashingMode;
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
    fn test_prove_lower_bound_exact_match() {
        let mut tree = create_test_tree();

        let key = key_with_first_byte(0x50);
        tree.insert(&key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let proof = tree.prove_lower_bound(&key).unwrap();
        assert!(proof.is_some());

        let proof = proof.unwrap();
        assert_eq!(proof.query_key, key);
        assert_eq!(proof.search_leaf_key, key);
        assert!(proof.adjustment.is_none());
        assert!(proof.result.is_some());
        assert_eq!(proof.result.unwrap().key, key);
    }

    #[test]
    fn test_prove_lower_bound_not_found() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // Query for non-existent key
        let query = key_with_first_byte(0x30);
        let proof = tree.prove_lower_bound(&query).unwrap();
        assert!(proof.is_some());

        let proof = proof.unwrap();
        assert_eq!(proof.query_key, query);
        assert!(proof.adjustment.is_some());
        assert!(proof.result.is_some());
        assert_eq!(proof.result.unwrap().key, key_with_first_byte(0x40));
    }

    #[test]
    fn test_prove_lower_bound_verify() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Test exact match
        let proof = tree
            .prove_lower_bound(&key_with_first_byte(0x40))
            .unwrap()
            .unwrap();
        assert!(proof.verify::<Blake3Hasher>(&root_id));

        // Test non-exact match
        let proof = tree
            .prove_lower_bound(&key_with_first_byte(0x30))
            .unwrap()
            .unwrap();
        assert!(proof.verify::<Blake3Hasher>(&root_id));
        assert_eq!(proof.result.unwrap().key, key_with_first_byte(0x40));
    }

    #[test]
    fn test_prove_lower_bound_query_larger_than_all() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let query = key_with_first_byte(0xFF);
        let proof = tree.prove_lower_bound(&query).unwrap();
        assert!(proof.is_some());

        let proof = proof.unwrap();
        assert!(proof.adjustment.is_some());
        // result should be None (greater than all elements)
        assert!(proof.result.is_none());
    }

    #[test]
    fn test_prove_upper_bound() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        // upper_bound(0x20) should return 0x40
        let proof = tree
            .prove_upper_bound(&key_with_first_byte(0x20))
            .unwrap()
            .unwrap();
        assert!(proof.successor_info.is_some());
        assert_eq!(
            proof.successor_info.unwrap().successor_leaf.key,
            key_with_first_byte(0x40)
        );
    }

    // ========================================================================
    // Red tests: Verify security fixes are effective
    // ========================================================================

    /// Red test: Attacker attempts to forge "no successor"
    ///
    /// Scenario: Tree contains [0x20, 0x40], query 0x30
    /// Correct result: lower_bound = 0x40
    /// Attack: Claim result = None (no successor)
    #[test]
    fn test_attack_fake_no_successor() {

        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Get correct proof
        let mut proof = tree
            .prove_lower_bound(&key_with_first_byte(0x30))
            .unwrap()
            .unwrap();

        // Verify correct proof passes
        assert!(proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.result.is_some());
        assert_eq!(proof.result.as_ref().unwrap().key, key_with_first_byte(0x40));

        // Attack: Tamper with proof, claim result = None
        proof.result = None;

        // Attack should fail!
        assert!(
            !proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Forged 'no successor' proof should not pass verification"
        );
    }

    /// Red test: Attacker attempts to return non-minimal result
    ///
    /// Scenario: Tree contains [0x10, 0x20, 0x30, 0x40], query 0x15
    /// Correct result: lower_bound = 0x20 (smallest >= 0x15)
    /// Attack: Return 0x30 or 0x40 (larger but not minimal)
    #[test]
    fn test_attack_non_minimal_result() {
        use crate::proof::lower_bound::ResultLeaf;

        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), b"v10".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x30), b"v30".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Get correct proof
        let proof = tree
            .prove_lower_bound(&key_with_first_byte(0x15))
            .unwrap()
            .unwrap();

        // Verify correct proof returns minimal result
        assert!(proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.result.is_some());

        // Verify result is indeed the smallest >= query_key
        let result_key = proof.result.as_ref().unwrap().key;
        assert!(
            result_key >= key_with_first_byte(0x15),
            "Result should be >= query_key"
        );
        assert_eq!(
            result_key,
            key_with_first_byte(0x20),
            "Result should be smallest >= query_key, i.e. 0x20, not {:02x}",
            result_key[0]
        );

        // ========== Actual attack simulation ==========
        // Attack 1: Tamper result to non-minimal key (0x30)
        let mut malicious_proof = proof.clone();
        malicious_proof.result = Some(ResultLeaf {
            key: key_with_first_byte(0x30),
            value: b"v30".to_vec(),
            version: malicious_proof.result.as_ref().unwrap().version,
        });

        // Attack should fail! (because Merkle hash doesn't match)
        assert!(
            !malicious_proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Proof with result tampered to non-minimal key should not pass verification"
        );

        // Attack 2: Tamper adjust_path child_index to point to non-adjacent right sibling
        let mut malicious_proof2 = proof.clone();
        if let Some(ref mut adj) = malicious_proof2.adjustment {
            if !adj.adjust_path.is_empty() {
                // Try to increment child_index by 1 (point to further right sibling)
                adj.adjust_path[0].child_index = adj.adjust_path[0].child_index.saturating_add(1);

                // Attack should fail!
                assert!(
                    !malicious_proof2.verify::<Blake3Hasher>(&root_id),
                    "Attack succeeded! Proof with child_index modified to point to non-adjacent sibling should not pass verification"
                );
            }
        }
    }

    /// Red test: Verify right sibling check when adjust_path is empty
    ///
    /// Scenario: Tree contains [0x20, 0x40], query 0xFF
    /// Correct result: result = None (query > all elements)
    /// Verification: Only accept result = None when search_leaf is on rightmost path
    #[test]
    fn test_empty_adjust_path_requires_rightmost() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Query key greater than all elements
        let proof = tree
            .prove_lower_bound(&key_with_first_byte(0xFF))
            .unwrap()
            .unwrap();

        // Verify proof
        assert!(proof.verify::<Blake3Hasher>(&root_id));

        // Verify result is None
        assert!(
            proof.result.is_none(),
            "When query > all elements, result should be None"
        );

        // Verify adjustment exists and query_bit_value = true
        assert!(proof.adjustment.is_some());
        assert!(proof.adjustment.as_ref().unwrap().query_bit_value);
    }

    // ========================================================================
    // Upper Bound Red Tests
    // ========================================================================

    /// Red test: Attacker tampers with upper_bound successor leaf value
    ///
    /// Scenario: Tree contains [0x20, 0x40], query upper_bound(0x20)
    /// Correct result: successor = 0x40
    /// Attack: Tamper with successor leaf's value
    #[test]
    fn test_attack_tamper_upper_bound_successor_value() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // upper_bound(0x20) should return 0x40
        let mut proof = tree
            .prove_upper_bound(&key_with_first_byte(0x20))
            .unwrap()
            .unwrap();

        // Verify correct proof passes
        assert!(proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.successor_info.is_some());

        // Attack: Tamper with successor leaf's value
        proof.successor_info.as_mut().unwrap().successor_leaf.value = b"tampered".to_vec();

        // Attack should fail!
        assert!(
            !proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Proof with successor leaf value tampered should not pass verification"
        );
    }

    /// Red test: Attacker forges "no successor" when successor exists
    ///
    /// Scenario: Tree contains [0x20, 0x40], query upper_bound(0x20)
    /// Correct result: successor = 0x40
    /// Attack: Claim no successor (successor_info = None)
    #[test]
    fn test_attack_fake_no_upper_bound_successor() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // upper_bound(0x20) should return 0x40
        let mut proof = tree
            .prove_upper_bound(&key_with_first_byte(0x20))
            .unwrap()
            .unwrap();

        // Verify correct proof passes
        assert!(proof.verify::<Blake3Hasher>(&root_id));
        assert!(proof.successor_info.is_some());

        // Attack: Claim no successor
        proof.successor_info = None;

        // Attack should fail!
        assert!(
            !proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Forged 'no successor' proof should not pass verification"
        );
    }

    /// Red test: Verify upper_bound correctly returns no successor for last element
    ///
    /// Scenario: Tree contains [0x20, 0x40], query upper_bound(0x40)
    /// Correct result: No successor (0x40 is maximum element)
    #[test]
    fn test_upper_bound_no_successor_is_valid() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec())
            .unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec())
            .unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // upper_bound(0x40) should return None (0x40 is the maximum element)
        let proof = tree
            .prove_upper_bound(&key_with_first_byte(0x40))
            .unwrap()
            .unwrap();

        // Verify proof passes
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "When query is maximum element, no successor proof should pass verification"
        );

        // Verify indeed no successor
        assert!(
            proof.successor_info.is_none(),
            "When query is maximum element, successor_info should be None"
        );
    }
}
