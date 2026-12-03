//! Non-membership proof generation
//!
//! Generate non-membership proof for a specified key, proving the key does not exist in the HOT tree.

use crate::hash::Hasher;
use crate::node::NodeRef;
use crate::proof::non_membership::HOTNonMembershipProof;
use crate::proof::NodeProofEntry;
use crate::store::{Result, StoreError};

use super::core::HOTTree;

impl<H: Hasher> HOTTree<H> {
    /// Generate non-membership proof for specified key
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte key
    ///
    /// # Returns
    ///
    /// - `Ok(Some(HOTNonMembershipProof))`: Key doesn't exist, return proof
    /// - `Ok(None)`: Key exists in tree
    /// - `Err(_)`: Storage error
    ///
    /// # Verification Logic
    ///
    /// Non-membership proof works as follows:
    /// 1. If tree is empty, return EmptyTree proof
    /// 2. Otherwise, search for key along tree, reaching some leaf (neighbor)
    /// 3. If neighbor's key ≠ query key, query key doesn't exist
    /// 4. Verifier can verify: path is valid + search consistency + keys are unequal
    pub fn prove_non_membership(&self, key: &[u8; 32]) -> Result<Option<HOTNonMembershipProof>> {
        let root_id = match &self.root_id {
            Some(id) => id,
            None => {
                // Empty tree: key obviously doesn't exist
                return Ok(Some(HOTNonMembershipProof::EmptyTree { query_key: *key }));
            }
        };

        let mut path = Vec::new();
        let mut current_ref = NodeRef::Real(*root_id);

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    // Reached leaf
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;

                    if &leaf.key == key {
                        // Key exists, not a non-member
                        return Ok(None);
                    }

                    // Key doesn't exist, generate non-membership proof
                    let neighbor_leaf_version = node_id.version();

                    return Ok(Some(HOTNonMembershipProof::NonMember {
                        query_key: *key,
                        neighbor_key: leaf.key,
                        neighbor_value: leaf.value.clone(),
                        neighbor_leaf_version,
                        path,
                    }));
                }
                NodeRef::Real(node_id) => {
                    // Internal node
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;

                    // HOT search: find matching child index
                    let result = node.search(key);
                    let child_index = result.index;

                    // Extract version from node_id
                    let version = node_id.version();

                    // Collect all sparse partial keys
                    let sparse_partial_keys: Vec<u32> =
                        node.sparse_partial_keys[..node.len()].to_vec();

                    // Generate intra-node Merkle proof siblings
                    let merkle_siblings = node.get_merkle_proof_siblings::<H>(child_index as u8);

                    let child_leaf_counts: Vec<u32> =
                        node.child_leaf_count[..node.len()].to_vec();

                    path.push(NodeProofEntry {
                        child_index: child_index as u8,
                        extraction_masks: node.extraction_masks,
                        sparse_partial_keys,
                        child_leaf_counts,
                        height: node.height,
                        version,
                        merkle_siblings,
                    });

                    current_ref = node.children[child_index];
                }
                NodeRef::Temp(_) => {
                    return Err(StoreError::InvalidState(
                        "prove_non_membership() requires committed tree (no Temp nodes)"
                            .to_string(),
                    ));
                }
            }
        }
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
    fn test_prove_non_membership_empty_tree() {
        let tree = create_test_tree();
        let key = [0x11; 32];

        let result = tree.prove_non_membership(&key).unwrap();
        assert!(result.is_some());

        match result.unwrap() {
            HOTNonMembershipProof::EmptyTree { query_key } => {
                assert_eq!(query_key, key);
            }
            _ => panic!("Expected EmptyTree proof"),
        }
    }

    #[test]
    fn test_prove_non_membership_empty_tree_verify() {
        let tree = create_test_tree();
        let key = [0x11; 32];

        let proof = tree.prove_non_membership(&key).unwrap().unwrap();
        // Empty tree root_id is None
        assert!(proof.verify::<Blake3Hasher>(None));
    }

    #[test]
    fn test_prove_non_membership_key_exists() {
        let mut tree = create_test_tree();
        let key = [0x11; 32];
        tree.insert(&key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // When key exists, return None
        let result = tree.prove_non_membership(&key).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_prove_non_membership_key_not_exists() {
        let mut tree = create_test_tree();
        let existing_key = [0x11; 32];
        tree.insert(&existing_key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let nonexistent_key = [0x22; 32];
        let result = tree.prove_non_membership(&nonexistent_key).unwrap();
        assert!(result.is_some());

        match result.unwrap() {
            HOTNonMembershipProof::NonMember {
                query_key,
                neighbor_key,
                ..
            } => {
                assert_eq!(query_key, nonexistent_key);
                assert_eq!(neighbor_key, existing_key);
            }
            _ => panic!("Expected NonMember proof"),
        }
    }

    #[test]
    fn test_prove_non_membership_verify() {
        let mut tree = create_test_tree();
        let existing_key = [0x11; 32];
        tree.insert(&existing_key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();
        let nonexistent_key = [0x22; 32];

        let proof = tree.prove_non_membership(&nonexistent_key).unwrap().unwrap();
        assert!(proof.verify::<Blake3Hasher>(Some(&root_id)));
    }

    #[test]
    fn test_prove_non_membership_multiple_keys() {
        let mut tree = create_test_tree();
        // Insert some keys
        for i in 0..10u8 {
            let key = [i; 32];
            tree.insert(&key, format!("value_{}", i).into_bytes())
                .unwrap();
        }
        tree.commit(0).unwrap();

        let root_id = tree.root_id().unwrap();

        // Test non-existent keys
        for i in 10..20u8 {
            let nonexistent_key = [i; 32];
            let proof = tree
                .prove_non_membership(&nonexistent_key)
                .unwrap()
                .unwrap();
            assert!(
                proof.verify::<Blake3Hasher>(Some(&root_id)),
                "Failed to verify non-membership for key {}",
                i
            );
        }
    }

    #[test]
    fn test_prove_non_membership_invalid_root() {
        let mut tree = create_test_tree();
        let existing_key = [0x11; 32];
        tree.insert(&existing_key, b"value".to_vec()).unwrap();
        tree.commit(0).unwrap();

        let nonexistent_key = [0x22; 32];
        let proof = tree.prove_non_membership(&nonexistent_key).unwrap().unwrap();

        // Using wrong root, verification should fail
        let fake_root = crate::node::NodeId::internal_with_height(0, 1, &[0u8; 32]);
        assert!(!proof.verify::<Blake3Hasher>(Some(&fake_root)));
    }
}
