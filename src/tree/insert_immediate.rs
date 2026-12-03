//! Immediate mode insert operations
//!
//! This module is only compiled when the `immediate` feature is enabled.
//! Contains all relevant functions for immediate hash insertion.
//!
//! TODO: immediate mode is not maintained; align with two-phase insert if re-enabled.

#![cfg(feature = "immediate")]

use crate::hash::Hasher;
use crate::node::{
    extract_bit, find_first_differing_bit, BiNode, LeafData, NodeId, NodeRef,
    PersistentHOTNode,
};
use crate::store::{Result, StoreError};

use super::core::{HOTTree, InsertStackEntry};

impl<H: Hasher> HOTTree<H> {
    /// Immediate hash insertion (internal implementation)
    ///
    /// Uses `self.version` managed internally by the tree as the version number.
    /// Immediately computes hash and persists after each insertion.
    pub(crate) fn insert_immediate(&mut self, key: &[u8; 32], value: Vec<u8>) -> Result<()> {
        // Create and store leaf
        let leaf = LeafData {
            key: *key,
            value,
        };
        let leaf_id = leaf.compute_node_id::<H>(self.version);
        self.put_leaf(&leaf_id, leaf)?;  // Transfer ownership to avoid clone

        match &self.root_id {
            None => {
                // Empty tree: create single-leaf node as root
                let node = PersistentHOTNode::single_leaf(leaf_id);
                let node_id = node.compute_node_id::<H>(self.version);
                self.put_node(&node_id, node)?;
                self.root_id = Some(node_id);
                Ok(())
            }
            Some(root_id) => {
                // Non-empty tree: use stack-based insertion
                self.insert_with_stack(*root_id, key, leaf_id)
            }
        }
    }

    /// Stack-based insertion (supports Parent Pull Up)
    ///
    /// # Procedure
    ///
    /// 1. Phase 1: Search downward, build stack (record path from root to target node)
    /// 2. Phase 2: Perform operation at target node (Normal Insert / Leaf Pushdown / Overflow)
    /// 3. Phase 3: If overflow occurs, call handle_overflow_with_stack to handle
    /// 4. Phase 4: Propagate pointer updates upward
    ///
    /// # Deferred Hash Support
    ///
    /// Supports encountering Temp nodes (nodes in pending) during search paths.
    /// This allows consecutive insertion of multiple keys in deferred hash mode.
    pub(super) fn insert_with_stack(
        &mut self,
        root_id: NodeId,
        key: &[u8; 32],
        leaf_id: NodeId,
    ) -> Result<()> {
        let mut stack: Vec<InsertStackEntry> = Vec::new();
        // Use NodeRef to support Real and Temp nodes
        let mut current_ref: NodeRef = NodeRef::Real(root_id);

        // Phase 1: Search downward, build stack
        loop {
            // Get node based on current_ref type
            let node = match &current_ref {
                NodeRef::Real(node_id) => {
                    let arc_node = self
                        .get_node(node_id)?
                        .ok_or(StoreError::NotFound)?;
                    (*arc_node).clone()
                }
                NodeRef::Temp(tid) => {
                    // In Immediate mode, Temp reference should be internal node, not leaf
                    if self.is_temp_leaf(*tid) {
                        return Err(StoreError::NotFound);
                    }
                    self.get_pending_node(*tid)
                        .cloned()
                        .ok_or(StoreError::NotFound)?
                }
            };

            // SearchResult is now a unified struct, directly use result.index
            // HOT invariant guarantees non-empty nodes always have matching partial key
            let result = node.search(key);
            let index = result.index;

            // Extract needed information first to avoid borrow conflicts
            let child_ref = node.children[index];

            // Get affected entry's key to compute diff bit
            let affected_key = self.get_entry_key(&child_ref)?;

            // Check if same key
            if &affected_key == key {
                // Same key: replace value
                match child_ref {
                    NodeRef::Real(id) if id.is_leaf() => {
                        // Directly replace leaf
                        let mut new_node = node;
                        new_node.children[index] = NodeRef::Real(leaf_id);
                        let new_node_id = new_node.compute_node_id::<H>(self.version);
                        self.put_node(&new_node_id, new_node)?;
                        return self
                            .propagate_pointer_updates(stack, NodeRef::Real(new_node_id));
                    }
                    NodeRef::Real(_) => {
                        // Internal node: recursively enter child node to replace
                        stack.push(InsertStackEntry {
                            node_ref: current_ref,
                            child_index: index,
                            node,
                        });
                        current_ref = child_ref;
                        continue;
                    }
                    NodeRef::Temp(_) => {
                        // Recursively enter Temp child node to replace
                        stack.push(InsertStackEntry {
                            node_ref: current_ref,
                            child_index: index,
                            node,
                        });
                        current_ref = child_ref;
                        continue;
                    }
                }
            }

            // Find diff bit
            let diff_bit = find_first_differing_bit(&affected_key, key)
                .expect("Keys must be different");
            let new_bit_value = extract_bit(key, diff_bit);

            // Get InsertInformation to determine isSingleEntry
            // Corresponds to C++ getInsertInformation + isSingleEntry check
            let insert_info = node.get_insert_information(index, diff_bit, new_bit_value);
            let is_single_entry = insert_info.is_single_entry();
            let is_leaf_entry = child_ref.is_leaf();

            if is_single_entry && is_leaf_entry {
                // ===== CASE 1: Leaf Node Pushdown =====
                // Affected subtree has only one entry and is a leaf (child_ref is already NodeId::Leaf)
                // Corresponds to C++ integrateBiNodeIntoTree: determine Parent Pull Up or Intermediate Node Creation based on height
                return self.leaf_pushdown_with_height_check_ref(
                    &mut stack,
                    current_ref,
                    node,
                    index,
                    diff_bit,
                    &affected_key,
                    child_ref, // child_ref is NodeId::Leaf
                    key,
                    leaf_id,
                );
            } else if is_single_entry {
                // ===== CASE 2: Recursively enter child node =====
                // Affected subtree has only one entry but is internal node
                // child_ref can be Real(Internal) or Temp
                stack.push(InsertStackEntry {
                    node_ref: current_ref,
                    child_index: index,
                    node,
                });
                current_ref = child_ref;
                continue;
            } else {
                // ===== CASE 3: Normal Insert =====
                // Affected subtree has multiple entries, add new entry at current node
                // normal_insert completes all pointer propagation internally
                return self.normal_insert_ref(
                    &mut stack,
                    current_ref,
                    node,
                    key,
                    &insert_info,
                    leaf_id,
                );
            }
        }
    }

    // ========================================================================
    // NodeRef version methods (support deferred hashing)
    // ========================================================================

    /// Leaf Node Pushdown (supports NodeRef)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn leaf_pushdown_with_height_check_ref(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        parent_node: PersistentHOTNode,
        affected_index: usize,
        diff_bit: u16,
        existing_key: &[u8; 32],
        existing_leaf_ref: NodeRef,
        new_key: &[u8; 32],
        new_leaf_id: NodeId,
    ) -> Result<()> {
        let existing_leaf_id = existing_leaf_ref.unwrap_real();
        let bi_node_height: u8 = 1;

        if parent_node.height > bi_node_height {
            // Intermediate Node Creation
            let new_child = PersistentHOTNode::two_leaves(
                existing_key,
                existing_leaf_id,
                new_key,
                new_leaf_id,
            );
            let new_child_id = new_child.compute_node_id::<H>(self.version);
            self.put_node(&new_child_id, new_child)?;

            let mut new_parent = parent_node;
            new_parent.children[affected_index] = NodeRef::Real(new_child_id);

            let new_parent_id = new_parent.compute_node_id::<H>(self.version);
            self.put_node(&new_parent_id, new_parent)?;
            self.propagate_pointer_updates(std::mem::take(stack), NodeRef::Real(new_parent_id))
        } else {
            // Parent Pull Up
            if parent_node.len() < 32 {
                let bi_node = BiNode::from_existing_and_new(
                    diff_bit,
                    existing_key,
                    NodeRef::Real(existing_leaf_id),
                    NodeRef::Real(new_leaf_id),
                    bi_node_height,
                );

                let insert_info = parent_node.get_insert_information(affected_index, diff_bit, true);
                let mut new_node = parent_node.with_new_entry_from_info(&insert_info, bi_node.right);
                new_node.children[affected_index] = bi_node.left;

                let new_node_id = new_node.compute_node_id::<H>(self.version);
                self.put_node(&new_node_id, new_node)?;
                self.propagate_pointer_updates(std::mem::take(stack), NodeRef::Real(new_node_id))
            } else {
                // Parent node is full: create BiNode and handle overflow upward
                let mut bi_node = BiNode::from_existing_and_new(
                    diff_bit,
                    existing_key,
                    NodeRef::Real(existing_leaf_id),
                    NodeRef::Real(new_leaf_id),
                    bi_node_height,
                );

                stack.push(InsertStackEntry {
                    node_ref: current_ref,
                    child_index: affected_index,
                    node: parent_node,
                });

                self.integrate_binode_upwards(stack, &mut bi_node)
            }
        }
    }

    /// Normal Insert (supports NodeRef)
    pub(super) fn normal_insert_ref(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: PersistentHOTNode,
        key: &[u8; 32],
        insert_info: &crate::node::InsertInformation,
        leaf_id: NodeId,
    ) -> Result<()> {
        if node.len() >= 32 {
            return self.handle_overflow_normal_insert_ref(
                stack,
                current_ref,
                &node,
                key,
                insert_info,
                leaf_id,
            );
        }

        let new_node = node.with_new_entry_from_info(insert_info, NodeRef::Real(leaf_id));
        let new_node_id = new_node.compute_node_id::<H>(self.version);
        self.put_node(&new_node_id, new_node)?;
        self.propagate_pointer_updates(std::mem::take(stack), NodeRef::Real(new_node_id))
    }

    /// Add new entry to node (supports NodeRef)
    pub(super) fn add_entry_to_node_with_stack_ref(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: PersistentHOTNode,
        key: &[u8; 32],
        dense_key: u32,
        leaf_id: NodeId,
    ) -> Result<()> {
        let affected_index = self
            .find_affected_entry(&node, dense_key)
            .expect("HOT invariant violated: no matching entry found");
        let affected_child = &node.children[affected_index];
        let affected_key = self.get_entry_key(affected_child)?;
        let diff_bit =
            find_first_differing_bit(&affected_key, key).expect("Keys must be different");
        let new_bit_value = extract_bit(key, diff_bit);

        if node.len() >= 32 {
            let insert_info = node.get_insert_information(affected_index, diff_bit, new_bit_value);
            return self.handle_overflow_with_stack_ref(
                stack,
                current_ref,
                &node,
                diff_bit,
                new_bit_value,
                insert_info.first_index_in_affected_subtree,
                insert_info.number_entries_in_affected_subtree,
                insert_info.subtree_prefix_partial_key,
                leaf_id,
            );
        }

        let new_node = node.with_new_entry(
            diff_bit,
            new_bit_value,
            affected_index,
            NodeRef::Real(leaf_id),
        );

        let new_node_id = new_node.compute_node_id::<H>(self.version);
        self.put_node(&new_node_id, new_node)?;
        self.propagate_pointer_updates(std::mem::take(stack), NodeRef::Real(new_node_id))
    }
}
