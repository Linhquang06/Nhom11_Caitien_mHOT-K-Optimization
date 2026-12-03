//! Insert operations

use std::sync::Arc;

use crate::hash::Hasher;
use crate::node::{
    extract_bit, find_first_differing_bit, BiNode, InsertInformation, LeafData, NodeRef,
    PersistentHOTNode,
};
use crate::store::{Result, StoreError};

#[cfg(feature = "immediate")]
use super::core::HashingMode;
use super::core::{HOTTree, InsertStackEntry};

/// Read-only node handle, avoids clone in search phase and overflow path
///
/// For Temp nodes, directly borrows reference from pending_nodes, no clone needed.
/// For Real nodes, holds Arc reference (Arc clone has minimal overhead).
pub(super) enum NodeHandle<'a> {
    Temp(&'a PersistentHOTNode),
    Real(Arc<PersistentHOTNode>),
}

impl<'a> NodeHandle<'a> {
    #[inline]
    pub(super) fn node(&self) -> &PersistentHOTNode {
        match self {
            NodeHandle::Temp(node) => node,
            NodeHandle::Real(arc) => arc.as_ref(),
        }
    }
}

impl<H: Hasher> HOTTree<H> {
    /// Insert a key-value pair (unified entry point)
    ///
    /// Automatically selects insert path based on tree's hashing mode:
    /// - `Immediate`: Compute hash and persist immediately (requires `immediate` feature)
    /// - `Deferred`: Batch compute on `commit_pending()` (default)
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte key
    /// - `value`: Value of any length
    ///
    /// # Returns
    ///
    /// - `Ok(())`: Insert successful
    /// - `Err(_)`: Storage error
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
    /// # let batch = vec![(key, value.clone())];
    /// // Deferred hashing mode (default)
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(
    ///     db.clone(),
    ///     0,
    ///     HashingMode::Deferred,
    /// );
    /// for (key, value) in batch {
    ///     tree.insert(&key, value)?;
    /// }
    /// let _root = tree.commit_pending()?; // Batch commit
    ///
    /// // Immediate hashing mode (requires immediate feature)
    /// #[cfg(feature = "immediate")]
    /// {
    ///     let mut tree = HOTTree::<Blake3Hasher>::new(db.clone(), 0);
    ///     tree.insert(&key, value)?;
    ///     let _root = tree.root_id(); // Immediately available
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn insert(&mut self, key: &[u8; 32], value: Vec<u8>) -> Result<()> {
        #[cfg(feature = "immediate")]
        if self.mode() == HashingMode::Immediate {
            return self.insert_immediate(key, value);
        }
        self.insert_deferred_internal(key, value)
    }

    /// Deferred hashing insert (internal implementation)
    ///
    /// Does not immediately compute hash and persist:
    /// - Leaves stored in pending_leaves Arena (using TempId with LEAF_FLAG)
    /// - Internal nodes stored in pending_nodes Arena (using TempId without LEAF_FLAG)
    /// - Hash computation and persistence unified after calling `commit_pending()`
    ///
    /// # Optimization
    ///
    /// Deferred leaf creation: Do not create leaf here, instead pass key/value to insert_with_stack_deferred,
    /// only allocate TempId when confirmed a new leaf is needed. This allows in-place modification of existing leaf for same key updates.
    fn insert_deferred_internal(&mut self, key: &[u8; 32], value: Vec<u8>) -> Result<()> {
        // Decide operation based on current root_ref
        // Note: root_ref may be None (empty tree), Real (committed), or Temp (has pending)
        match self.root_ref {
            None => {
                // Empty tree (or first deferred insert): check root_id
                if let Some(root_id) = self.root_id {
                    // Has committed root, use stack mode insert
                    let root_ref = NodeRef::Real(root_id);
                    self.insert_with_stack_deferred(root_ref, key, value)
                } else {
                    // Truly empty tree: create single-leaf node in pending
                    let leaf = LeafData { key: *key, value };
                    let leaf_tid = self.alloc_leaf(leaf);
                    let node = PersistentHOTNode::single_leaf_ref(NodeRef::Temp(leaf_tid));
                    let tid = self.alloc_node(node);
                    self.root_ref = Some(NodeRef::Temp(tid));
                    Ok(())
                }
            }
            Some(root_ref) => {
                // Has root_ref (may be Real or Temp)
                self.insert_with_stack_deferred(root_ref, key, value)
            }
        }
    }

    /// Insert using stack mode (deferred hashing version - two-phase implementation)
    ///
    /// Two-phase insert:
    /// 1. Search phase: Traverse from root to leaf, collect stack entries (including msb index)
    /// 2. Insert phase: Determine insert_depth based on diff_bit, insert at correct position
    ///
    /// # Optimizations
    ///
    /// - Get key only once when reaching leaf (avoid calling get_entry_key at each level)
    /// - Use msb index to determine insert depth (O(stack.len()) instead of repeated search)
    /// - In-place modification: If current_ref is Temp, directly modify node in pending
    /// - Skip unnecessary propagate: No need to propagate upward when TempId unchanged
    fn insert_with_stack_deferred(
        &mut self,
        root_ref: NodeRef,
        key: &[u8; 32],
        value: Vec<u8>,
    ) -> Result<()> {
        // Phase 1: Search to leaf
        let (mut stack, leaf_ref, existing_key) =
            self.search_for_insert_deferred(root_ref, key)?;

        // Same key: update value
        if existing_key == *key {
            let last_entry = stack.last().unwrap();
            let last_node = self.fetch_node_for_insert(&last_entry.node_ref)?;
            let node_ref = last_entry.node_ref;
            let child_index = last_entry.child_index;
            return self.handle_same_key_update(
                stack,
                node_ref,
                last_node,
                key,
                value,
                child_index,
                leaf_ref,
            );
        }

        // Phase 2: Calculate diff_bit and determine insert depth
        let diff_bit =
            find_first_differing_bit(&existing_key, key).expect("Keys must be different");
        let new_bit_value = extract_bit(key, diff_bit);

        // Determine insert depth: Find deepest node where msb > diff_bit
        // i.e.: insert at stack[insert_depth]
        let mut insert_depth = 0;
        while insert_depth + 1 < stack.len()
            && diff_bit > stack[insert_depth + 1].most_significant_bit_index
        {
            insert_depth += 1;
        }

        // Insert at insert_depth
        self.insert_at_depth_deferred(
            &mut stack,
            insert_depth,
            key,
            value,
            diff_bit,
            new_bit_value,
            &existing_key,
            leaf_ref,
        )
    }

    /// Insert new value at specified depth (second phase of two-phase insert)
    #[allow(clippy::too_many_arguments)]
    fn insert_at_depth_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        insert_depth: usize,
        key: &[u8; 32],
        value: Vec<u8>,
        diff_bit: u16,
        new_bit_value: bool,
        existing_key: &[u8; 32],
        existing_leaf_ref: NodeRef,
    ) -> Result<()> {
        // Truncate stack, keep only up to insert_depth
        stack.truncate(insert_depth + 1);

        let entry = stack.pop().unwrap();
        let node = self.fetch_node_for_insert(&entry.node_ref)?;
        let current_ref = entry.node_ref;
        let affected_index = entry.child_index;

        // Create new leaf
        let new_leaf = LeafData { key: *key, value };
        let new_leaf_tid = self.alloc_leaf(new_leaf);
        let new_leaf_ref = NodeRef::Temp(new_leaf_tid);

        // Get child at current depth (may be leaf or internal node)
        let child_at_depth = node.children[affected_index];
        let is_leaf_entry = match child_at_depth {
            NodeRef::Real(id) => id.is_leaf(),
            NodeRef::Temp(tid) => self.is_temp_leaf(tid),
        };

        let insert_info = node.get_insert_information(affected_index, diff_bit, new_bit_value);
        let is_single_entry = insert_info.is_single_entry();

        if is_single_entry && is_leaf_entry {
            // Leaf Pushdown: child is a leaf
            self.leaf_pushdown_deferred(
                stack,
                current_ref,
                node,
                affected_index,
                diff_bit,
                existing_key,
                existing_leaf_ref,
                key,
                new_leaf_ref,
            )
        } else if is_single_entry {
            // Single entry and child is internal node: try inserting into child partition (align with C++ semantics)
            self.insert_into_child_partition_deferred(
                stack,
                current_ref,
                node,
                affected_index,
                diff_bit,
                new_bit_value,
                new_leaf_ref,
                entry.most_significant_bit_index,
            )
        } else {
            // Normal Insert: add new entry to current node
            self.normal_insert_deferred(stack, current_ref, node, key, &insert_info, new_leaf_ref)
        }
    }

    /// Get the height of a subtree
    fn get_subtree_height(&self, node_ref: &NodeRef) -> Result<u8> {
        match node_ref {
            NodeRef::Real(id) => {
                if id.is_leaf() {
                    Ok(0)
                } else {
                    let node = self.get_node(id)?.ok_or(StoreError::NotFound)?;
                    Ok(node.height)
                }
            }
            NodeRef::Temp(tid) => {
                if self.is_temp_leaf(*tid) {
                    Ok(0)
                } else {
                    let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                    Ok(node.height)
                }
            }
        }
    }

    /// Get node for insert operation (supports both Real and Temp)
    #[inline]
    pub(super) fn fetch_node_for_insert(&self, node_ref: &NodeRef) -> Result<PersistentHOTNode> {
        match node_ref {
            NodeRef::Real(node_id) => {
                let arc_node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                Ok((*arc_node).clone())
            }
            NodeRef::Temp(tid) => self
                .get_pending_node(*tid)
                .cloned()
                .ok_or(StoreError::NotFound),
        }
    }

    /// Get read-only node handle (avoid clone)
    ///
    /// Used for search phase and overflow path, achieves 0 clone for Temp nodes.
    #[inline]
    pub(super) fn fetch_node_for_search(&self, node_ref: &NodeRef) -> Result<NodeHandle<'_>> {
        match node_ref {
            NodeRef::Real(node_id) => {
                let arc = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                Ok(NodeHandle::Real(arc))
            }
            NodeRef::Temp(tid) => {
                let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                Ok(NodeHandle::Temp(node))
            }
        }
    }

    /// First phase of two-phase insert: search to leaf
    ///
    /// Traverse from root to leaf, collect stack entries for all nodes on path (including msb index).
    /// Returns (stack, leaf_ref, existing_key).
    ///
    /// # Advantage
    ///
    /// Compared to original implementation, avoids calling `get_entry_key` at each node, only gets key once when reaching leaf.
    fn search_for_insert_deferred(
        &mut self,
        root_ref: NodeRef,
        key: &[u8; 32],
    ) -> Result<(Vec<InsertStackEntry>, NodeRef, [u8; 32])> {
        let mut stack = Vec::with_capacity(16);
        let mut current_ref = root_ref;

        loop {
            let node_handle = self.fetch_node_for_search(&current_ref)?;
            let node = node_handle.node();
            let result = node.search(key);
            let child_index = result.index;

            let msb_index = node.first_disc_bit;

            let child_ref = node.children[child_index];

            stack.push(InsertStackEntry {
                node_ref: current_ref,
                child_index,
                most_significant_bit_index: msb_index,
            });

            // Check if child_ref is a leaf
            let is_leaf = match child_ref {
                NodeRef::Real(id) => id.is_leaf(),
                NodeRef::Temp(tid) => self.is_temp_leaf(tid),
            };

            if is_leaf {
                // Reached leaf, get leaf's key
                let leaf_key = match child_ref {
                    NodeRef::Real(id) => {
                        let leaf = self.get_leaf(&id)?.ok_or(StoreError::NotFound)?;
                        leaf.key
                    }
                    NodeRef::Temp(tid) => {
                        let leaf = self.get_pending_leaf(tid).ok_or(StoreError::NotFound)?;
                        leaf.key
                    }
                };
                return Ok((stack, child_ref, leaf_key));
            }

            // Continue descending
            current_ref = child_ref;
        }
    }

    /// Handle update for same key (for two-phase insert)
    #[allow(clippy::too_many_arguments)]
    fn handle_same_key_update(
        &mut self,
        stack: Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: PersistentHOTNode,
        key: &[u8; 32],
        value: Vec<u8>,
        index: usize,
        child_ref: NodeRef,
    ) -> Result<()> {
        match child_ref {
            NodeRef::Temp(leaf_tid) if self.is_temp_leaf(leaf_tid) => {
                // In-place modify pending leaf (stack discarded, no propagation needed)
                if let Some(leaf) = self.get_pending_leaf_mut(leaf_tid) {
                    leaf.value = value;
                }
                Ok(())
            }
            NodeRef::Real(id) if id.is_leaf() => {
                // Real leaf: create new Temp leaf to replace
                let new_leaf = LeafData { key: *key, value };
                let new_leaf_tid = self.alloc_leaf(new_leaf);
                let new_leaf_ref = NodeRef::Temp(new_leaf_tid);

                self.update_node_child_deferred(
                    {
                        let mut parent_stack = stack;
                        parent_stack.pop();
                        parent_stack
                    },
                    current_ref,
                    node,
                    index,
                    new_leaf_ref,
                    0, // Value update, leaf count unchanged
                )
            }
            _ => {
                // Two-phase insert should not reach here, as we've already searched to leaf
                unreachable!("Two-phase insert: child should always be a leaf")
            }
        }
    }

    /// Update node's child reference (deferred hashing version, supports in-place modification)
    ///
    /// If current_ref is Temp, directly modify node in pending, skip propagate.
    /// Otherwise create new Temp node and propagate upward.
    ///
    /// # Parameters
    ///
    /// - `leaf_count_delta`: Leaf count change, propagated to ancestor nodes
    fn update_node_child_deferred(
        &mut self,
        stack: Vec<InsertStackEntry>,
        current_ref: NodeRef,
        mut node: PersistentHOTNode,
        child_index: usize,
        new_child_ref: NodeRef,
        leaf_count_delta: i32,
    ) -> Result<()> {
        node.children[child_index] = new_child_ref;
        self.store_or_propagate_deferred(current_ref, node, stack, leaf_count_delta)
    }

    // ========================================================================
    // Helper methods for deferred hashing version
    // ========================================================================

    /// Leaf Node Pushdown (deferred hashing version, optimized for in-place Temp node modification)
    ///
    /// # Optimizations
    ///
    /// - Temp node Parent Pull Up (non-overflow): **0 clones** (in-place modification)
    /// - Real node path: maintains COW semantics
    ///
    /// # Parameters
    ///
    /// - `existing_leaf_ref`: Existing leaf reference (may be Real or Temp)
    /// - `new_leaf_ref`: New leaf reference (may be Real or Temp)
    #[allow(clippy::too_many_arguments)]
    fn leaf_pushdown_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        parent_node: PersistentHOTNode,
        affected_index: usize,
        diff_bit: u16,
        existing_key: &[u8; 32],
        existing_leaf_ref: NodeRef,
        new_key: &[u8; 32],
        new_leaf_ref: NodeRef,
    ) -> Result<()> {
        let bi_node_height: u8 = 1;

        if parent_node.height > bi_node_height {
            // ===== Intermediate Node Creation =====
            // Create intermediate node containing two leaves
            let new_child = PersistentHOTNode::two_leaves_ref(
                existing_key,
                existing_leaf_ref,
                new_key,
                new_leaf_ref,
            );
            // Store in pending_nodes Arena
            let new_child_tid = self.alloc_node(new_child);
            let new_child_ref = NodeRef::Temp(new_child_tid);

            // Update parent node's child reference (select path based on Temp/Real)
            // Intermediate Node contains 2 leaves, so child_leaf_count changes from 1 to 2
            // delta = 1 because it changes from 1 leaf to 2 leaves
            match current_ref {
                NodeRef::Temp(tid) => {
                    // In-place modify Temp node
                    let node_mut = self.get_pending_node_mut(tid).unwrap();
                    node_mut.children[affected_index] = new_child_ref;
                    node_mut.child_leaf_count[affected_index] = 2; // Intermediate node contains 2 leaves
                    // Need to propagate leaf_count_delta = 1 to ancestors
                    if !stack.is_empty() {
                        self.propagate_pointer_updates_deferred(
                            std::mem::take(stack),
                            NodeRef::Temp(tid),
                            1, // Add 1 leaf
                        )
                    } else {
                        Ok(())
                    }
                }
                NodeRef::Real(_) => {
                    let mut new_parent = parent_node;
                    new_parent.children[affected_index] = new_child_ref;
                    new_parent.child_leaf_count[affected_index] = 2; // Intermediate node contains 2 leaves
                    self.store_or_propagate_deferred(current_ref, new_parent, std::mem::take(stack), 1) // Add 1 leaf
                }
            }
        } else {
            // ===== Parent Pull Up =====
            if parent_node.len() < 32 {
                let bi_node = BiNode::from_existing_and_new(
                    diff_bit,
                    existing_key,
                    existing_leaf_ref,
                    new_leaf_ref,
                    bi_node_height,
                );

                let insert_info = parent_node.get_insert_information(affected_index, diff_bit, true);

                match current_ref {
                    NodeRef::Temp(tid) => {
                        // Modify Temp node in-place
                        let node_mut = self.get_pending_node_mut(tid).unwrap();
                        node_mut.add_entry_from_info(&insert_info, bi_node.right);
                        // add_entry_from_info has set child_leaf_count = 1 at insert_pos (bi_node.right)
                        node_mut.children[affected_index] = bi_node.left;
                        node_mut.child_leaf_count[affected_index] = bi_node.left_leaf_count;
                        // Need to propagate leaf_count_delta = 1 to ancestors
                        if !stack.is_empty() {
                            self.propagate_pointer_updates_deferred(
                                std::mem::take(stack),
                                NodeRef::Temp(tid),
                                1, // Added 1 new leaf
                            )
                        } else {
                            Ok(())
                        }
                    }
                    NodeRef::Real(_) => {
                        let mut new_node = parent_node.with_new_entry_from_info(&insert_info, bi_node.right);
                        // with_new_entry_from_info has set child_leaf_count = 1 at insert_pos (bi_node.right)
                        new_node.children[affected_index] = bi_node.left;
                        new_node.child_leaf_count[affected_index] = bi_node.left_leaf_count;
                        self.store_or_propagate_deferred(current_ref, new_node, std::mem::take(stack), 1) // Added 1 new leaf
                    }
                }
            } else {
                // Parent node is full: create BiNode and handle overflow upward
                let mut bi_node = BiNode::from_existing_and_new(
                    diff_bit,
                    existing_key,
                    existing_leaf_ref,
                    new_leaf_ref,
                    bi_node_height,
                );

                let msb = parent_node.first_disc_bit;
                stack.push(InsertStackEntry {
                    node_ref: current_ref,
                    child_index: affected_index,
                    most_significant_bit_index: msb,
                });

                self.integrate_binode_upwards_deferred(stack, &mut bi_node)
            }
        }
    }

    /// Normal Insert (deferred hashing version, optimized for in-place Temp node modification)
    ///
    /// # Optimizations
    ///
    /// - Temp node non-overflow path: **0 clones** (in-place modification)
    /// - Real node path: maintains COW semantics
    ///
    /// # Parameters
    ///
    /// - `leaf_ref`: Leaf reference (may be Real or Temp)
    fn normal_insert_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        node: PersistentHOTNode,
        _key: &[u8; 32],
        insert_info: &InsertInformation,
        leaf_ref: NodeRef,
    ) -> Result<()> {
        match current_ref {
            NodeRef::Temp(tid) => {
                // ===== Temp path: attempt in-place modification =====
                // First check if overflow is needed (within immutable borrow scope)
                let is_full = node.len() >= 32;

                if is_full {
                    // Overflow: use scope isolation, no clone needed
                    return self.handle_overflow_normal_insert_deferred(
                        stack,
                        current_ref,
                        _key,
                        insert_info,
                        leaf_ref,
                    );
                }

                // In-place modify pending node
                let node_mut = self.get_pending_node_mut(tid).unwrap();
                node_mut.add_entry_from_info(insert_info, leaf_ref);
                // Need to propagate leaf_count_delta = 1 to ancestors
                if !stack.is_empty() {
                    self.propagate_pointer_updates_deferred(
                        std::mem::take(stack),
                        NodeRef::Temp(tid),
                        1, // Add 1 leaf
                    )
                } else {
                    Ok(())
                }
            }
            NodeRef::Real(_) => {
                // ===== Real path: maintain COW semantics =====
                if node.len() >= 32 {
                    return self.handle_overflow_normal_insert_deferred(
                        stack,
                        current_ref,
                        _key,
                        insert_info,
                        leaf_ref,
                    );
                }

                let new_node = node.with_new_entry_from_info(insert_info, leaf_ref);
                self.store_or_propagate_deferred(current_ref, new_node, std::mem::take(stack), 1) // Add 1 leaf
            }
        }
    }

    /// Insert into child partition (align with C++ insertNewValueResultingInNewPartitionRoot semantics)
    ///
    /// When is_single_entry=true and affected entry is an internal child node,
    /// should try to directly insert into child partition instead of creating BiNode.
    ///
    /// # Optimizations
    ///
    /// - Child node is Temp and not full: **0 clones** (in-place modify child node)
    /// - Parent node is Temp: **0 clones** (in-place update child pointer)
    ///
    /// - If child node is not full: directly insert into child node, update parent's child pointer
    /// - If child node is full: create BiNode and integrate upward
    #[allow(clippy::too_many_arguments)]
    fn insert_into_child_partition_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        parent_ref: NodeRef,
        parent_node: PersistentHOTNode,
        child_index: usize,
        diff_bit: u16,
        new_bit_value: bool,
        new_leaf_ref: NodeRef,
        parent_msb: u16,
    ) -> Result<()> {
        let child_ref = parent_node.children[child_index];
        let child_node = self.fetch_node_for_insert(&child_ref)?;

        if !child_node.is_full() {
            // Child node not full: insert directly
            // Since diff_bit < child.first_disc_bit, all child node entries are affected
            let child_info = InsertInformation {
                subtree_prefix_partial_key: 0,
                first_index_in_affected_subtree: 0,
                number_entries_in_affected_subtree: child_node.len(),
                discriminative_bit: diff_bit,
                new_bit_value,
                affected_subtree_mask: child_node.used_entries_mask,
            };

            // Update child node (select path based on Temp/Real)
            let new_child_ref = match child_ref {
                NodeRef::Temp(tid) => {
                    // In-place modify Temp child node
                    let child_mut = self.get_pending_node_mut(tid).unwrap();
                    child_mut.add_entry_from_info(&child_info, new_leaf_ref);
                    NodeRef::Temp(tid)
                }
                NodeRef::Real(_) => {
                    // Real child node: COW
                    let new_child_node = child_node.with_new_entry_from_info(&child_info, new_leaf_ref);
                    NodeRef::Temp(self.alloc_node(new_child_node))
                }
            };

            // Get new child node's height
            let new_child_height = match new_child_ref {
                NodeRef::Temp(tid) => self.get_pending_node(tid).map(|n| n.height).unwrap_or(0),
                NodeRef::Real(_) => 0, // Should not happen
            };

            // Update parent node (select path based on Temp/Real)
            // Since inserted a new leaf, child_leaf_count needs to add 1
            let old_leaf_count = parent_node.child_leaf_count[child_index];
            match parent_ref {
                NodeRef::Temp(ptid) => {
                    // In-place modify Temp parent node
                    let parent_mut = self.get_pending_node_mut(ptid).unwrap();
                    parent_mut.children[child_index] = new_child_ref;
                    parent_mut.height = std::cmp::max(parent_mut.height, new_child_height + 1);
                    parent_mut.child_leaf_count[child_index] = old_leaf_count + 1;
                    // Need to propagate leaf_count_delta = 1 to ancestors
                    if !stack.is_empty() {
                        self.propagate_pointer_updates_deferred(
                            std::mem::take(stack),
                            NodeRef::Temp(ptid),
                            1, // Add 1 leaf
                        )
                    } else {
                        Ok(())
                    }
                }
                NodeRef::Real(_) => {
                    // Real parent node: COW
                    let mut new_parent = parent_node;
                    new_parent.children[child_index] = new_child_ref;
                    new_parent.height = std::cmp::max(new_parent.height, new_child_height + 1);
                    new_parent.child_leaf_count[child_index] = old_leaf_count + 1;
                    self.store_or_propagate_deferred(
                        parent_ref,
                        new_parent,
                        std::mem::take(stack),
                        1, // Add 1 leaf
                    )
                }
            }
        } else {
            // Child node is full: create BiNode and integrate upward
            let child_height = self.get_subtree_height(&child_ref)?;
            // Get child_ref subtree's leaf_count from parent node
            let child_subtree_leaf_count = parent_node.child_leaf_count[child_index];
            let (left, right) = if new_bit_value {
                (child_ref, new_leaf_ref)
            } else {
                (new_leaf_ref, child_ref)
            };

            // Calculate leaf_count: new leaf is 1, child_ref's leaf_count obtained from parent
            let (left_leaf_count, right_leaf_count) = if new_bit_value {
                (child_subtree_leaf_count, 1) // left = child_ref (subtree), right = new_leaf_ref (new leaf)
            } else {
                (1, child_subtree_leaf_count) // left = new_leaf_ref (new leaf), right = child_ref (subtree)
            };

            let mut bi_node = BiNode {
                discriminative_bit: diff_bit,
                left,
                right,
                height: child_height + 1,
                left_leaf_count,
                right_leaf_count,
            };

            // Push parent node back onto stack
            stack.push(InsertStackEntry {
                node_ref: parent_ref,
                child_index,
                most_significant_bit_index: parent_msb,
            });

            self.integrate_binode_upwards_deferred(stack, &mut bi_node)
        }
    }
}
