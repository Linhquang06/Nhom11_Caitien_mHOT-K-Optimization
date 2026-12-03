//! Immediate mode helper functions
//!
//! This module is only compiled when the `immediate` feature is enabled.
//! Contains helper functions for immediate hashing mode.

#![cfg(feature = "immediate")]

use crate::hash::Hasher;
use crate::node::{NodeRef, PersistentHOTNode, SplitChild};
use crate::store::Result;

use super::core::{HOTTree, InsertStackEntry};

impl<H: Hasher> HOTTree<H> {
    /// Materialize a split child into (NodeRef, height)
    ///
    /// The returned NodeRef is Real (hash computed and persisted).
    pub(super) fn materialize_split_child_with_height(
        &mut self,
        child: SplitChild,
    ) -> Result<(NodeRef, u8)> {
        match child {
            SplitChild::Existing { node_ref, .. } => {
                let height = self.get_child_height(&node_ref)?;
                Ok((node_ref, height))
            }
            SplitChild::Node { node, .. } => {
                // multi-entry case: inherit parent node height (C++ compressEntries semantics)
                let id = node.compute_node_id::<H>(self.version);
                let height = node.height;
                self.put_node(&id, node)?;
                Ok((NodeRef::Real(id), height))
            }
            SplitChild::TwoEntryNode {
                discriminative_bit,
                left,
                right,
                left_leaf_count,
                right_leaf_count,
            } => {
                // single-entry case: calculate height precisely (C++ createFromExistingAndNewEntry semantics)
                // height = max(left.height, right.height) + 1
                let left_height = self.get_child_height(&left)?;
                let right_height = self.get_child_height(&right)?;
                let height = std::cmp::max(left_height, right_height) + 1;

                // Create two-entry node
                let mut node = PersistentHOTNode::empty(height);
                node.extraction_masks = PersistentHOTNode::masks_from_bits(&[discriminative_bit]);
                node.sparse_partial_keys[0] = 0; // left: bit = 0
                node.sparse_partial_keys[1] = 1; // right: bit = 1
                node.children = vec![left, right];
                node.child_leaf_count[0] = left_leaf_count;
                node.child_leaf_count[1] = right_leaf_count;

                let id = node.compute_node_id::<H>(self.version);
                self.put_node(&id, node)?;
                Ok((NodeRef::Real(id), height))
            }
        }
    }

    /// Propagate pointer updates upward (immediate hashing version)
    ///
    /// Pop parent nodes from the stack in sequence and update their child references.
    /// Each step immediately computes hash and persists.
    pub(super) fn propagate_pointer_updates(
        &mut self,
        mut stack: Vec<InsertStackEntry>,
        mut new_child_ref: NodeRef,
    ) -> Result<()> {
        while let Some(entry) = stack.pop() {
            // Update parent node's child reference
            let mut new_node = entry.node;
            new_node.children[entry.child_index] = new_child_ref;

            // Read new child node to get height (to maintain height invariant)
            if let NodeRef::Real(new_child_id) = &new_child_ref {
                if let Ok(Some(child)) = self.get_node(new_child_id) {
                    new_node.height = std::cmp::max(new_node.height, child.height + 1);
                }
            }

            let new_node_id = new_node.compute_node_id::<H>(self.version);
            self.put_node(&new_node_id, new_node)?;
            new_child_ref = NodeRef::Real(new_node_id);
        }

        // Update root node
        self.root_id = Some(new_child_ref.unwrap_real());
        Ok(())
    }
}
