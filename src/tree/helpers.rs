//! Helper functions

use crate::hash::Hasher;
use crate::node::{NodeRef, PersistentHOTNode, SplitChild};
use crate::store::{Result, StoreError};

use super::core::{HOTTree, InsertStackEntry};

impl<H: Hasher> HOTTree<H> {
    /// Get the height of a child (Leaf=0, Internal retrieved from storage)
    ///
    /// Accepts NodeRef, supports both Real and Temp (including pending_leaves).
    ///
    /// For Real nodes:
    /// - Leaf: height is fixed at 0
    /// - Internal: read node.height from storage (not from NodeId)
    pub(super) fn get_child_height(&mut self, child_ref: &NodeRef) -> Result<u8> {
        match child_ref {
            NodeRef::Real(child_id) => {
                if child_id.is_leaf() {
                    // Leaf node height is fixed at 0
                    return Ok(0);
                }
                // Internal node: read height from storage (not from NodeId)
                let node = self.get_node(child_id)?.ok_or(StoreError::NotFound)?;
                Ok(node.height)
            }
            NodeRef::Temp(tid) => {
                // First check if it's a leaf (leaf height = 0)
                if self.is_temp_leaf(*tid) {
                    return Ok(0);
                }
                // Then check pending_nodes (internal nodes)
                let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                Ok(node.height)
            }
        }
    }

    /// Materialize a split child into (NodeRef, height) (deferred hashing version)
    ///
    /// Store the node in pending_nodes Arena and return a Temp reference.
    pub(super) fn materialize_split_child_deferred(
        &mut self,
        child: SplitChild,
    ) -> Result<(NodeRef, u8)> {
        match child {
            SplitChild::Existing { node_ref, .. } => {
                let height = self.get_child_height(&node_ref)?;
                Ok((node_ref, height))
            }
            SplitChild::Node { node, .. } => {
                // multi-entry case: store in pending_nodes Arena instead of immediate hashing
                let height = node.height;
                let tid = self.alloc_node(node);
                Ok((NodeRef::Temp(tid), height))
            }
            SplitChild::TwoEntryNode {
                discriminative_bit,
                left,
                right,
                left_leaf_count,
                right_leaf_count,
            } => {
                // Calculate height precisely
                let left_height = self.get_child_height(&left)?;
                let right_height = self.get_child_height(&right)?;
                let height = std::cmp::max(left_height, right_height) + 1;

                // Reuse BiNode::to_two_entry_node() to create node
                use crate::node::BiNode;
                let bi_node = BiNode {
                    discriminative_bit,
                    left,
                    right,
                    height,
                    left_leaf_count,
                    right_leaf_count,
                };
                let node = bi_node.to_two_entry_node();

                // Store in pending_nodes Arena instead of immediate hashing
                let tid = self.alloc_node(node);
                Ok((NodeRef::Temp(tid), height))
            }
        }
    }

    /// Propagate pointer updates upward (deferred hashing version)
    ///
    /// Unlike `propagate_pointer_updates`, this version does not compute hashes:
    /// - Copy node to pending_nodes (if not already there)
    /// - Update parent node's child reference to Temp
    /// - **Propagate child_leaf_count delta to all ancestors**
    /// - Finally set root_ref
    ///
    /// # Parameters
    ///
    /// - `stack`: Insert stack (path from modified node to root)
    /// - `child_ref`: Updated child node reference
    /// - `leaf_count_delta`: Leaf count change (insert +1, delete -1)
    ///
    /// Hash computation and persistence deferred until `commit_deferred`.
    pub fn propagate_pointer_updates_deferred(
        &mut self,
        stack: Vec<InsertStackEntry>,
        mut child_ref: NodeRef,
        leaf_count_delta: i32,
    ) -> Result<()> {
        for entry in stack.into_iter().rev() {
            // Ensure parent node is in pending_nodes
            let parent_tid = self.ensure_pending(&entry.node_ref)?;

            // Get child height first (avoid borrow conflict)
            let child_height = match child_ref {
                NodeRef::Temp(ctid) => {
                    // First check if it's a leaf (leaf height = 0)
                    if self.is_temp_leaf(ctid) {
                        Some(0)
                    } else {
                        self.get_pending_node(ctid).map(|n| n.height)
                    }
                }
                NodeRef::Real(ref node_id) => {
                    // Get height from storage (not from NodeId)
                    if node_id.is_leaf() {
                        Some(0)
                    } else {
                        // Internal node: read height from storage
                        self.get_node(node_id).ok().flatten().map(|n| n.height)
                    }
                }
            };

            // Update parent node's child reference and child_leaf_count
            let parent = self.get_pending_node_mut(parent_tid).unwrap();
            parent.children[entry.child_index] = child_ref;

            // Update child_leaf_count (propagate delta to ancestors)
            if leaf_count_delta != 0 {
                let old_count = parent.child_leaf_count[entry.child_index] as i32;
                let new_count = (old_count + leaf_count_delta).max(0) as u32;
                parent.child_leaf_count[entry.child_index] = new_count;
            }

            // Update height
            if let Some(h) = child_height {
                parent.height = std::cmp::max(parent.height, h + 1);
            }

            // Parent node becomes the child at current level
            child_ref = NodeRef::Temp(parent_tid);
        }

        // Update root_ref (may be Temp or Real)
        self.root_ref = Some(child_ref);
        Ok(())
    }

    /// Store node and propagate pointer updates as needed (deferred hashing version)
    ///
    /// Extract the repeated `match current_ref` pattern:
    /// - Temp: Directly reuse existing TempId, update pending_nodes, no propagate needed
    /// - Real: Allocate new TempId, store in pending_nodes, propagate pointer updates upward
    ///
    /// # Parameters
    ///
    /// - `current_ref`: Current node reference
    /// - `node`: New node content
    /// - `stack`: Insert stack (for upward propagation)
    /// - `leaf_count_delta`: Leaf count change (insert +1, delete -1, no change 0)
    pub(super) fn store_or_propagate_deferred(
        &mut self,
        current_ref: NodeRef,
        node: PersistentHOTNode,
        stack: Vec<InsertStackEntry>,
        leaf_count_delta: i32,
    ) -> Result<()> {
        match current_ref {
            NodeRef::Temp(tid) => {
                // ===== Optimization: in-place modification of pending node =====
                // Directly update pending_nodes[tid], TempId unchanged
                self.update_pending_node(tid, node);
                // Parent node's stored Temp(tid) reference remains valid, but need to propagate leaf_count_delta
                if leaf_count_delta != 0 && !stack.is_empty() {
                    self.propagate_pointer_updates_deferred(
                        stack,
                        NodeRef::Temp(tid),
                        leaf_count_delta,
                    )
                } else {
                    Ok(())
                }
            }
            NodeRef::Real(_) => {
                // Real node: create new Temp node and propagate upward
                let new_tid = self.alloc_node(node);
                self.propagate_pointer_updates_deferred(stack, NodeRef::Temp(new_tid), leaf_count_delta)
            }
        }
    }

    /// Find the affected entry index
    ///
    /// Use sparse matching to find the last entry where (dense & sparse) == sparse.
    /// According to HOT design, there should always be a match (at least sparse=0 always matches).
    /// Returns None if data structure is inconsistent.
    ///
    /// Note: This function is only used in immediate mode; deferred mode is optimized to directly use search result.
    #[cfg(feature = "immediate")]
    pub(super) fn find_affected_entry(
        &self,
        node: &PersistentHOTNode,
        dense_key: u32,
    ) -> Option<usize> {
        // Use sparse matching to find the last entry where (dense & sparse) == sparse
        for i in (0..node.len()).rev() {
            let sparse = node.sparse_partial_keys[i];
            if (dense_key & sparse) == sparse {
                return Some(i);
            }
        }
        None // Data structure inconsistent
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn materialize_two_entry_node_sets_first_disc_bit() {
        use crate::hash::Blake3Hasher;
        use crate::node::{LeafData, NodeRef, SplitChild};
        use crate::tree::core::{HashingMode, HOTTree};
        use kvdb_memorydb::create;
        use std::sync::Arc;

        let db = Arc::new(create(1));
        let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);

        let left_ref = NodeRef::Temp(tree.alloc_leaf(LeafData { key: [0u8; 32], value: vec![] }));
        let right_ref = NodeRef::Temp(tree.alloc_leaf(LeafData { key: [1u8; 32], value: vec![] }));
        let disc_bit = 7u16;

        let (node_ref, _height) = tree
            .materialize_split_child_deferred(SplitChild::TwoEntryNode {
                discriminative_bit: disc_bit,
                left: left_ref,
                right: right_ref,
                left_leaf_count: 1,
                right_leaf_count: 1,
            })
            .expect("materialize should succeed");

        let tid = match node_ref {
            NodeRef::Temp(tid) => tid,
            _ => panic!("expected temp node"),
        };

        let node = tree.get_pending_node(tid).expect("pending node");
        assert_eq!(node.first_disc_bit, disc_bit);
    }
}
