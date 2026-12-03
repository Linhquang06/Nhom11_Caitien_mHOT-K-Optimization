//! Multi-point membership proof generation
//!
//! Generate Merkle proofs in batch for multiple keys.

use std::collections::{BTreeMap, BTreeSet};

use crate::hash::Hasher;
use crate::multiproof::CompactMultiproof;
use crate::node::NodeRef;
use crate::proof::multi::{HOTMultiProof, MultiProofEntry, MultiProofNodeEntry};
use crate::store::{Result, StoreError};

use super::core::HOTTree;

impl<H: Hasher> HOTTree<H> {
    /// Generate Merkle proofs in batch for multiple keys
    ///
    /// # Parameters
    ///
    /// - `keys`: List of keys to prove
    ///
    /// # Returns
    ///
    /// - `Ok(Some(HOTMultiProof))`: All keys exist, return batch proof
    /// - `Ok(None)`: Some or all keys don't exist
    /// - `Err(_)`: Storage error
    ///
    /// # Algorithm Complexity
    ///
    /// O(tree_nodes) - Single BFS traversal verifying existence and collecting proof info simultaneously
    pub fn prove_multi(&self, keys: &[[u8; 32]]) -> Result<Option<HOTMultiProof>> {
        if keys.is_empty() {
            return Ok(Some(HOTMultiProof {
                entries: vec![],
                proof_nodes: vec![],
            }));
        }

        let root_id = match &self.root_id {
            Some(id) => id,
            None => return Ok(None),
        };

        // Deduplicate and build key set
        let key_set: BTreeSet<[u8; 32]> = keys.iter().copied().collect();
        let expected_count = key_set.len();

        // Collect leaf information during BFS traversal
        let mut found_entries: BTreeMap<[u8; 32], MultiProofEntry> = BTreeMap::new();

        // Collect node information by level
        // level 0 = root, level n = closest to leaves
        let mut proof_nodes: Vec<Vec<MultiProofNodeEntry>> = Vec::new();

        // BFS traverse tree, collecting nodes and leaf info on the path simultaneously
        // current_refs: (NodeRef, keys routed to this node, parent_info)
        // parent_info = (parent_node_index, parent_child_index)
        let mut current_level: BTreeMap<Vec<u8>, (NodeRef, BTreeSet<[u8; 32]>, Option<(u16, u8)>)> =
            BTreeMap::new();
        current_level.insert(
            root_id.raw_bytes().to_vec(),
            (NodeRef::Real(*root_id), key_set.clone(), None), // root's parent_info is None
        );

        while !current_level.is_empty() {
            let mut level_nodes: Vec<MultiProofNodeEntry> = Vec::new();
            let mut next_level: BTreeMap<Vec<u8>, (NodeRef, BTreeSet<[u8; 32]>, Option<(u16, u8)>)> =
                BTreeMap::new();

            // Record number of nodes in current level, used for next level's parent_node_index
            let mut current_node_index: u16 = 0;

            for (_node_key, (node_ref, routed_keys, parent_info)) in current_level {
                match node_ref {
                    NodeRef::Real(node_id) if node_id.is_leaf() => {
                        // Reached leaf, collect leaf information
                        let leaf = self.get_leaf(&node_id)?.ok_or(StoreError::NotFound)?;

                        // Check if this leaf's key is in the set we're looking for
                        if routed_keys.contains(&leaf.key) {
                            found_entries.insert(
                                leaf.key,
                                MultiProofEntry {
                                    key: leaf.key,
                                    value: leaf.value.clone(),
                                    leaf_version: node_id.version(),
                                },
                            );
                        }
                        continue;
                    }
                    NodeRef::Real(node_id) => {
                        let node = self.get_node(&node_id)?.ok_or(StoreError::NotFound)?;

                        // Find which child each key routes to
                        let mut child_to_keys: BTreeMap<usize, BTreeSet<[u8; 32]>> =
                            BTreeMap::new();

                        for key in &routed_keys {
                            let result = node.search(key);
                            child_to_keys
                                .entry(result.index)
                                .or_insert_with(BTreeSet::new)
                                .insert(*key);
                        }

                        // Collect child indices that need traversal
                        let traversed_indices: Vec<u8> =
                            child_to_keys.keys().map(|&i| i as u8).collect();

                        // Collect children's content hashes
                        let child_hashes: Vec<[u8; 32]> = (0..node.len())
                            .map(|i| {
                                if let NodeRef::Real(child_id) = &node.children[i] {
                                    *child_id.content_hash()
                                } else {
                                    [0u8; 32]
                                }
                            })
                            .collect();

                        // Generate compact multiproof
                        let children_multiproof = CompactMultiproof::generate::<H>(
                            &child_hashes,
                            &traversed_indices.iter().map(|&i| i as usize).collect::<Vec<_>>(),
                        );

                        level_nodes.push(MultiProofNodeEntry {
                            extraction_masks: node.extraction_masks,
                            sparse_partial_keys: node.sparse_partial_keys[..node.len()].to_vec(),
                            child_leaf_counts: node.child_leaf_count[..node.len()].to_vec(),
                            height: node.height,
                            version: node_id.version(),
                            children_multiproof,
                            traversed_child_indices: traversed_indices.clone(),
                            parent_info,
                        });

                        // Add children to next level
                        for (child_idx, child_keys) in child_to_keys {
                            let child_ref = node.children[child_idx];
                            if let NodeRef::Real(child_id) = child_ref {
                                let child_key = child_id.raw_bytes().to_vec();
                                let entry = next_level.entry(child_key).or_insert_with(|| {
                                    (
                                        child_ref,
                                        BTreeSet::new(),
                                        Some((current_node_index, child_idx as u8)),
                                    )
                                });
                                entry.1.extend(child_keys);
                            }
                        }

                        current_node_index += 1;
                    }
                    NodeRef::Temp(_) => {
                        return Err(StoreError::InvalidState(
                            "prove_multi requires committed tree".to_string(),
                        ));
                    }
                }
            }

            if !level_nodes.is_empty() {
                proof_nodes.push(level_nodes);
            }
            current_level = next_level;
        }

        // Verify all requested keys were found
        if found_entries.len() != expected_count {
            return Ok(None);
        }

        // Collect entries in key order (BTreeMap auto-sorts)
        let entries: Vec<MultiProofEntry> = found_entries.into_values().collect();

        Ok(Some(HOTMultiProof {
            entries,
            proof_nodes,
        }))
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

    #[test]
    fn test_prove_multi_empty() {
        let tree = create_test_tree();
        let result = tree.prove_multi(&[]).unwrap();
        assert!(result.is_some());
        let proof = result.unwrap();
        assert!(proof.entries.is_empty());
    }

    #[test]
    fn test_prove_multi_single_key() {
        let mut tree = create_test_tree();
        let key = [0x11; 32];
        tree.insert(&key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let result = tree.prove_multi(&[key]).unwrap();
        assert!(result.is_some());
        let proof = result.unwrap();
        assert_eq!(proof.entries.len(), 1);
        assert_eq!(proof.entries[0].key, key);
    }

    #[test]
    fn test_prove_multi_multiple_keys() {
        let mut tree = create_test_tree();
        let keys: Vec<[u8; 32]> = (0..10).map(|i| [i as u8; 32]).collect();

        for (i, key) in keys.iter().enumerate() {
            tree.insert(key, format!("value_{}", i).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let result = tree.prove_multi(&keys).unwrap();
        assert!(result.is_some());
        let proof = result.unwrap();
        assert_eq!(proof.entries.len(), 10);
    }

    #[test]
    fn test_prove_multi_verify() {
        let mut tree = create_test_tree();
        let keys: Vec<[u8; 32]> = (0..5).map(|i| [i as u8; 32]).collect();

        for (i, key) in keys.iter().enumerate() {
            tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();
        let proof = tree.prove_multi(&keys).unwrap().unwrap();

        // Verify
        assert!(proof.verify::<Blake3Hasher>(&root_id));
    }

    #[test]
    fn test_prove_multi_nonexistent_key() {
        let mut tree = create_test_tree();
        let key = [0x11; 32];
        tree.insert(&key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let nonexistent = [0x22; 32];
        let result = tree.prove_multi(&[nonexistent]).unwrap();
        assert!(result.is_none());
    }

    // ========================================================================
    // Red tests: Verify security fixes are effective
    // ========================================================================

    /// Red test: Attacker attempts to omit a key's child
    ///
    /// Scenario: Prove key_A and key_B exist
    /// Attack: traversed_child_indices only contains key_A's child, omits key_B's
    /// Expected: Verification fails
    #[test]
    fn test_attack_omit_key_child() {
        let mut tree = create_test_tree();

        // Insert multiple keys to route them to different children
        let key_a = [0x10; 32];
        let key_b = [0x20; 32];
        let key_c = [0x30; 32];

        tree.insert(&key_a, b"value_a".to_vec()).unwrap();
        tree.insert(&key_b, b"value_b".to_vec()).unwrap();
        tree.insert(&key_c, b"value_c".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Get correct multipoint proof
        let proof = tree.prove_multi(&[key_a, key_b, key_c]).unwrap().unwrap();

        // Verify correct proof passes
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "Correct proof should pass verification"
        );

        // Verify all requested keys are in entries
        assert_eq!(proof.entries.len(), 3);

        // ========== Actual attack simulation ==========
        // Attack: Remove a child index from traversed_child_indices
        let mut malicious_proof = proof.clone();

        // Find first node with multiple traversed_child_indices and remove one
        let mut attack_successful = false;
        for level in &mut malicious_proof.proof_nodes {
            for node in level.iter_mut() {
                if node.traversed_child_indices.len() > 1 {
                    // Remove last child index
                    node.traversed_child_indices.pop();
                    attack_successful = true;
                    break;
                }
            }
            if attack_successful {
                break;
            }
        }

        if attack_successful {
            // Attack should fail!
            assert!(
                !malicious_proof.verify::<Blake3Hasher>(&root_id),
                "Attack succeeded! Proof with omitted child should not pass verification"
            );
        }
    }

    /// Red test: Verify tampering with entry's value is detected
    ///
    /// Scenario: After correctly generating proof, tamper with an entry's value
    /// Expected: Verification fails (because leaf hash doesn't match)
    #[test]
    fn test_attack_tamper_value() {
        let mut tree = create_test_tree();

        let key = [0x11; 32];
        tree.insert(&key, b"original_value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Get correct proof
        let mut proof = tree.prove_multi(&[key]).unwrap().unwrap();

        // Verify correct proof passes
        assert!(proof.verify::<Blake3Hasher>(&root_id));

        // Attack: Tamper with value
        proof.entries[0].value = b"tampered_value".to_vec();

        // Attack should fail!
        assert!(
            !proof.verify::<Blake3Hasher>(&root_id),
            "Attack succeeded! Proof with tampered value should not pass verification"
        );
    }

    /// Red test: Verify multipoint proof completeness
    ///
    /// Scenario: Batch prove multiple keys, verify each key is correctly validated
    #[test]
    fn test_multi_proof_integrity() {
        let mut tree = create_test_tree();

        // Insert enough keys to create multi-level tree
        let keys: Vec<[u8; 32]> = (0..20).map(|i| {
            let mut key = [0u8; 32];
            key[0] = (i * 10) as u8;
            key
        }).collect();

        for (i, key) in keys.iter().enumerate() {
            tree.insert(key, format!("value_{}", i).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Select subset of keys for batch proof
        let selected_keys: Vec<[u8; 32]> = keys.iter().step_by(3).copied().collect();

        let proof = tree.prove_multi(&selected_keys).unwrap().unwrap();

        // Verify proof
        assert!(
            proof.verify::<Blake3Hasher>(&root_id),
            "Multipoint proof verification failed"
        );

        // Verify entries count is correct
        assert_eq!(
            proof.entries.len(),
            selected_keys.len(),
            "Entries count should equal requested keys count"
        );

        // Verify each entry's key is in requested keys
        for entry in &proof.entries {
            assert!(
                selected_keys.contains(&entry.key),
                "Entry's key should be in requested keys"
            );
        }
    }
}
