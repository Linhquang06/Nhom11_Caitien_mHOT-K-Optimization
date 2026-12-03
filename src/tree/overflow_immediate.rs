//! Immediate Mode Overflow Handling (Split / Parent Pull Up / Intermediate Node Creation)
//!
//! This module is only compiled when the `immediate` feature is enabled.
//! Contains overflow handling functions for immediate hashing mode.

#![cfg(feature = "immediate")]

use crate::hash::Hasher;
use crate::node::{BiNode, InsertInformation, NodeId, NodeRef, PersistentHOTNode};
use crate::store::Result;

use super::core::{HOTTree, InsertStackEntry};

impl<H: Hasher> HOTTree<H> {
    /// Integrate BiNode upward into parent node (extracted from handle_overflow_with_stack)
    ///
    /// Note: This function completes all pointer propagation internally, caller need not call propagate_pointer_updates again.
    /// Aligns with C++ integrateBiNodeIntoTree: returns void, all updates done in-place.
    pub(super) fn integrate_binode_upwards(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        bi_node: &mut BiNode,
    ) -> Result<()> {
        while let Some(parent_entry) = stack.pop() {
            let InsertStackEntry {
                child_index,
                node: mut parent_node,
                ..
            } = parent_entry;

            if bi_node.height == parent_node.height {
                // Parent Pull Up
                if parent_node.is_full() {
                    let (d, l, r) =
                        parent_node.split_with_binode(child_index, bi_node);
                    let (l_id, l_height) =
                        self.materialize_split_child_with_height(l)?;
                    let (r_id, r_height) =
                        self.materialize_split_child_with_height(r)?;

                    // Immediate mode: leaf_count set to 0 (toy implementation)
                    *bi_node = BiNode {
                        discriminative_bit: d,
                        left: l_id,
                        right: r_id,
                        height: std::cmp::max(l_height, r_height) + 1,
                        left_leaf_count: 0,
                        right_leaf_count: 0,
                    };
                } else {
                    // TODO: Immediate mode not currently maintained, refer to defer mode implementation if needed
                    // Reference: overflow.rs integrate_binode_upwards_deferred() lines 97-130
                    // Use get_insert_information + with_new_entry_from_info approach
                    todo!("Immediate mode BiNode integration: see overflow.rs for defer mode implementation");
                }
            } else {
                // Intermediate Node Creation
                let intermediate = bi_node.to_two_entry_node();
                let intermediate_id = intermediate.compute_node_id::<H>(self.version);
                let intermediate_height = intermediate.height;  // Extract height first
                self.put_node(&intermediate_id, intermediate)?;

                parent_node.children[child_index] = NodeRef::Real(intermediate_id);
                parent_node.height = std::cmp::max(parent_node.height, intermediate_height + 1);

                let new_parent_id = parent_node.compute_node_id::<H>(self.version);
                self.put_node(&new_parent_id, parent_node)?;
                self.propagate_pointer_updates(
                    std::mem::take(stack),
                    NodeRef::Real(new_parent_id),
                )?;
                return Ok(());
            }
        }

        // Create new root
        let new_root = bi_node.to_two_entry_node();
        let new_root_id = new_root.compute_node_id::<H>(self.version);
        self.put_node(&new_root_id, new_root)?;
        self.root_id = Some(new_root_id);
        Ok(())
    }

    // ========================================================================
    // NodeRef version methods (support deferred hashing)
    // ========================================================================

    /// Handle node overflow during Normal Insert (supports NodeRef)
    pub(super) fn handle_overflow_normal_insert_ref(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: &PersistentHOTNode,
        _key: &[u8; 32],
        insert_info: &InsertInformation,
        leaf_id: NodeId,
    ) -> Result<()> {
        let first_bit = node
            .first_discriminative_bit()
            .expect("Cannot overflow insert into node with span=0");

        if insert_info.discriminative_bit <= first_bit {
            // Directly create BiNode, use current_ref as existing node reference
            let new_leaf_ref = NodeRef::Real(leaf_id);
            let bi_node_height = node.height + 1;

            let (left, right) = if insert_info.new_bit_value {
                (current_ref, new_leaf_ref)
            } else {
                (new_leaf_ref, current_ref)
            };

            // Immediate mode: leaf_count set to 0 (toy implementation)
            let mut bi_node = BiNode {
                discriminative_bit: insert_info.discriminative_bit,
                left,
                right,
                height: bi_node_height,
                left_leaf_count: 0,
                right_leaf_count: 0,
            };

            return self.integrate_binode_upwards(stack, &mut bi_node);
        }

        // split_with_insert completes both split and insert simultaneously
        // Immediate mode: leaf_count set to 0 (toy implementation)
        let (disc_bit, left_child, right_child) = node.split_with_insert(
            insert_info.discriminative_bit,
            insert_info.new_bit_value,
            insert_info.first_index_in_affected_subtree,
            insert_info.number_entries_in_affected_subtree,
            insert_info.subtree_prefix_partial_key,
            NodeRef::Real(leaf_id),
            0, // toy implementation
        );

        let (left_id, left_height) = self.materialize_split_child_with_height(left_child)?;
        let (right_id, right_height) = self.materialize_split_child_with_height(right_child)?;

        let max_child_height = std::cmp::max(left_height, right_height);
        // Immediate mode: leaf_count set to 0 (toy implementation)
        let mut bi_node = BiNode {
            discriminative_bit: disc_bit,
            left: left_id,
            right: right_id,
            height: max_child_height + 1,
            left_leaf_count: 0,
            right_leaf_count: 0,
        };

        self.integrate_binode_upwards(stack, &mut bi_node)
    }

    /// Handle node overflow (supports NodeRef)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_overflow_with_stack_ref(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: &PersistentHOTNode,
        disc_bit: u16,
        new_bit_value: bool,
        first_affected_index: usize,
        num_affected_entries: usize,
        subtree_prefix: u32,
        leaf_id: NodeId,
    ) -> Result<()> {
        let first_bit = node
            .first_discriminative_bit()
            .expect("Cannot overflow insert into node with span=0");

        if disc_bit <= first_bit {
            // Directly create BiNode, use current_ref as existing node reference
            let new_leaf_ref = NodeRef::Real(leaf_id);
            let bi_node_height = node.height + 1;

            let (left, right) = if new_bit_value {
                (current_ref, new_leaf_ref)
            } else {
                (new_leaf_ref, current_ref)
            };

            // Immediate mode: leaf_count set to 0 (toy implementation)
            let mut bi_node = BiNode {
                discriminative_bit: disc_bit,
                left,
                right,
                height: bi_node_height,
                left_leaf_count: 0,
                right_leaf_count: 0,
            };

            return self.integrate_binode_upwards(stack, &mut bi_node);
        }

        // split_with_insert completes both split and insert simultaneously
        // Immediate mode: leaf_count set to 0 (toy implementation)
        let (split_bit, left_child, right_child) = node.split_with_insert(
            disc_bit,
            new_bit_value,
            first_affected_index,
            num_affected_entries,
            subtree_prefix,
            NodeRef::Real(leaf_id),
            0, // toy implementation
        );

        let (left_id, left_height) = self.materialize_split_child_with_height(left_child)?;
        let (right_id, right_height) = self.materialize_split_child_with_height(right_child)?;

        let max_child_height = std::cmp::max(left_height, right_height);
        // Immediate mode: leaf_count set to 0 (toy implementation)
        let mut bi_node = BiNode {
            discriminative_bit: split_bit,
            left: left_id,
            right: right_id,
            height: max_child_height + 1,
            left_leaf_count: 0,
            right_leaf_count: 0,
        };

        self.integrate_binode_upwards(stack, &mut bi_node)
    }
}
