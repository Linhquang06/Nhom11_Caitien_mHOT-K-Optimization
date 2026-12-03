//! Merkle Proof Generation
//!
//! Generate Merkle Proof for a specified key, proving a key-value exists in the HOT tree.
//!
//! # V2 Design
//!
//! Optimize proof size using intra-node Merkle trees:
//! - No longer store all sibling NodeIds
//! - Instead store Merkle proof siblings

use crate::hash::Hasher;
use crate::node::NodeRef;
use crate::proof::{HOTProof, NodeProofEntry};
use crate::store::{Result, StoreError};

use super::core::HOTTree;

impl<H: Hasher> HOTTree<H> {
    /// Generate Merkle Proof for specified key (V2: using intra-node Merkle trees)
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte key
    ///
    /// # Returns
    ///
    /// - `Ok(Some(HOTProof))`: Key found, return proof
    /// - `Ok(None)`: Key doesn't exist or tree is empty
    /// - `Err(_)`: Storage error
    ///
    /// # Constraints
    ///
    /// - Does not support edge case of root being directly a leaf (path is empty)
    /// - Temp node behavior undefined (test convention: commit() before prove())
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let db = Arc::new(kvdb_memorydb::create(1));
    /// # let key = [0u8; 32];
    /// # let value = b"v".to_vec();
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// tree.insert(&key, value)?;
    /// tree.commit(0)?;  // Must commit first
    /// let proof = tree.prove(&key)?;
    /// # let _ = proof;
    /// # Ok(())
    /// # }
    /// ```
    pub fn prove(&self, key: &[u8; 32]) -> Result<Option<HOTProof>> {
        let root_id = match &self.root_id {
            Some(id) => id,
            None => return Ok(None), // Empty tree
        };

        let mut path = Vec::new();
        let mut current_ref = NodeRef::Real(*root_id);

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    // Reached leaf, get value
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;

                    if &leaf.key != key {
                        return Ok(None); // Key doesn't exist
                    }

                    // Extract version from leaf_id
                    let leaf_version = node_id.version();

                    return Ok(Some(HOTProof {
                        key: *key,
                        value: leaf.value.clone(),
                        leaf_version,
                        path,
                    }));
                }
                NodeRef::Real(node_id) => {
                    // Internal node
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;

                    // HOT invariant guarantees non-empty node always has matching partial key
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
                    // Temp node behavior undefined, return error
                    return Err(StoreError::InvalidState(
                        "prove() requires committed tree (no Temp nodes)".to_string(),
                    ));
                }
            }
        }
    }
}
