//! Overflow Handling (Split / Parent Pull Up / Intermediate Node Creation)

use crate::hash::Hasher;
use crate::node::{BiNode, InsertInformation, NodeRef};
use crate::store::Result;

use super::core::{HOTTree, InsertStackEntry};

impl<H: Hasher> HOTTree<H> {
    // ========================================================================
    // Deferred hashing version methods
    // ========================================================================

    /// Integrate BiNode upward into parent node (deferred hashing version, optimized for 0 clone of Temp nodes)
    ///
    /// # Optimizations
    ///
    /// - Temp node Parent Pull Up (non-overflow): **0 clones** (in-place modification)
    /// - Temp node Parent Pull Up (overflow): **0 clones** (scope isolation)
    /// - Temp node Intermediate Node Creation: **0 clones** (in-place modification)
    /// - Real node path: maintains COW semantics
    pub(super) fn integrate_binode_upwards_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        bi_node: &mut BiNode,
    ) -> Result<()> {
        while let Some(parent_entry) = stack.pop() {
            let InsertStackEntry {
                node_ref,
                child_index,
                ..
            } = parent_entry;

            // Get parent node info first (for decision logic)
            let (parent_height, parent_is_full) = {
                let handle = self.fetch_node_for_search(&node_ref)?;
                let node = handle.node();
                (node.height, node.is_full())
            };

            if parent_height > bi_node.height {
                // ===== Intermediate Node Creation =====
                // New node's child_leaf_count already correctly set by to_two_entry_node()
                let intermediate = bi_node.to_two_entry_node();
                let intermediate_height = intermediate.height;
                let intermediate_tid = self.alloc_node(intermediate);

                // Calculate new child_leaf_count: sum of leaves on both sides of bi_node
                let new_child_leaf_count = bi_node.left_leaf_count + bi_node.right_leaf_count;

                match node_ref {
                    NodeRef::Temp(tid) => {
                        // In-place modify Temp parent node
                        let parent_mut = self.get_pending_node_mut(tid).unwrap();
                        let original_leaf_count = parent_mut.child_leaf_count[child_index];
                        parent_mut.children[child_index] = NodeRef::Temp(intermediate_tid);
                        parent_mut.height =
                            std::cmp::max(parent_mut.height, intermediate_height + 1);
                        parent_mut.child_leaf_count[child_index] = new_child_leaf_count;

                        // Calculate delta and propagate to ancestors
                        let delta = new_child_leaf_count as i32 - original_leaf_count as i32;
                        if delta != 0 && !stack.is_empty() {
                            self.propagate_pointer_updates_deferred(
                                std::mem::take(stack),
                                NodeRef::Temp(tid),
                                delta,
                            )?;
                        }
                    }
                    NodeRef::Real(_) => {
                        let mut parent_node = self.fetch_node_for_insert(&node_ref)?;
                        let original_leaf_count = parent_node.child_leaf_count[child_index];
                        parent_node.children[child_index] = NodeRef::Temp(intermediate_tid);
                        parent_node.height =
                            std::cmp::max(parent_node.height, intermediate_height + 1);
                        parent_node.child_leaf_count[child_index] = new_child_leaf_count;
                        let new_tid = self.alloc_node(parent_node);

                        // Calculate delta and propagate to ancestors
                        let delta = new_child_leaf_count as i32 - original_leaf_count as i32;
                        self.propagate_pointer_updates_deferred(
                            std::mem::take(stack),
                            NodeRef::Temp(new_tid),
                            delta,
                        )?;
                    }
                }
                return Ok(());
            } else {
                // ===== Parent Pull Up =====
                if parent_is_full {
                    // Overflow: use scope isolation to avoid Temp node clone
                    let split_result = {
                        let handle = self.fetch_node_for_search(&node_ref)?;
                        let node = handle.node();
                        node.split_with_binode(child_index, bi_node)
                    };
                    // Scope ends, borrow released

                    let (d, l, r) = split_result;
                    // Extract leaf_count before materialize (materialize consumes SplitChild)
                    let left_leaf_count = l.total_leaf_count();
                    let right_leaf_count = r.total_leaf_count();
                    let (l_ref, l_height) = self.materialize_split_child_deferred(l)?;
                    let (r_ref, r_height) = self.materialize_split_child_deferred(r)?;

                    *bi_node = BiNode {
                        discriminative_bit: d,
                        left: l_ref,
                        right: r_ref,
                        height: std::cmp::max(l_height, r_height) + 1,
                        left_leaf_count,
                        right_leaf_count,
                    };
                } else {
                    // Non-overflow: integrate BiNode
                    // C++ reference: HOTSingleThreaded.hpp L516-519
                    // C++ uses addEntry(insertInformation, valueToInsert) + pointer replacement,
                    // needs subtree prefix and affected range based on InsertInformation.
                    match node_ref {
                        NodeRef::Temp(tid) => {
                            // Calculate insert_info first (within immutable borrow scope)
                            let insert_info = {
                                let parent_node = self.get_pending_node(tid).unwrap();
                                parent_node.get_insert_information(
                                    child_index,
                                    bi_node.discriminative_bit,
                                    true,
                                )
                            };
                            // Calculate insert_pos: since new_bit_value = true,
                            // insert_pos = first_index + number_entries
                            let insert_pos = insert_info.first_index_in_affected_subtree
                                + insert_info.number_entries_in_affected_subtree;
                            // In-place modify Temp node (0 clone optimization)
                            let node_mut = self.get_pending_node_mut(tid).unwrap();
                            // add_entry_from_info will set child_leaf_count[insert_pos] = 1
                            node_mut.add_entry_from_info(&insert_info, bi_node.right);
                            node_mut.children[child_index] = bi_node.left;
                            // Fix child_leaf_count:
                            // - child_index position now points to bi_node.left
                            // - insert_pos position points to bi_node.right
                            node_mut.child_leaf_count[child_index] = bi_node.left_leaf_count;
                            node_mut.child_leaf_count[insert_pos] = bi_node.right_leaf_count;
                            // Need to propagate leaf_count_delta = 1 to ancestors
                            if !stack.is_empty() {
                                self.propagate_pointer_updates_deferred(
                                    std::mem::take(stack),
                                    NodeRef::Temp(tid),
                                    1, // Add 1 leaf
                                )?;
                            }
                        }
                        NodeRef::Real(_) => {
                            let parent_node = self.fetch_node_for_insert(&node_ref)?;
                            let insert_info = parent_node.get_insert_information(
                                child_index,
                                bi_node.discriminative_bit,
                                true,
                            );
                            // Calculate insert_pos: since new_bit_value = true,
                            // insert_pos = first_index + number_entries
                            let insert_pos = insert_info.first_index_in_affected_subtree
                                + insert_info.number_entries_in_affected_subtree;
                            // with_new_entry_from_info will set child_leaf_count[insert_pos] = 1
                            let mut new_parent =
                                parent_node.with_new_entry_from_info(&insert_info, bi_node.right);
                            new_parent.children[child_index] = bi_node.left;
                            // Fix child_leaf_count:
                            // - child_index position now points to bi_node.left
                            // - insert_pos position points to bi_node.right
                            new_parent.child_leaf_count[child_index] = bi_node.left_leaf_count;
                            new_parent.child_leaf_count[insert_pos] = bi_node.right_leaf_count;
                            let new_tid = self.alloc_node(new_parent);
                            self.propagate_pointer_updates_deferred(
                                std::mem::take(stack),
                                NodeRef::Temp(new_tid),
                                1, // Add 1 leaf
                            )?;
                        }
                    }
                    return Ok(());
                }
            }
        }

        // Create new root (store in pending_nodes Arena)
        let new_root = bi_node.to_two_entry_node();
        let new_root_tid = self.alloc_node(new_root);
        self.root_ref = Some(NodeRef::Temp(new_root_tid));
        Ok(())
    }

    /// Handle node overflow during Normal Insert (deferred hashing version, optimized for 0 clone of Temp nodes)
    ///
    /// # Optimizations
    ///
    /// - Temp node overflow path: **0 clones** (use `fetch_node_for_search` + scope isolation)
    /// - Real node path: maintains COW semantics
    ///
    /// # Parameters
    ///
    /// - `leaf_ref`: Leaf reference (may be Real or Temp)
    pub(super) fn handle_overflow_normal_insert_deferred(
        &mut self,
        stack: &mut Vec<InsertStackEntry>,
        current_ref: NodeRef,
        _key: &[u8; 32],
        insert_info: &InsertInformation,
        leaf_ref: NodeRef,
    ) -> Result<()> {
        // ===== Scope isolation: get necessary info within immutable borrow scope =====
        // For Temp nodes, avoid clone; for Real nodes, Arc clone has minimal overhead
        let (first_bit, node_height, subtree_leaf_count, split_result) = {
            let handle = self.fetch_node_for_search(&current_ref)?;
            let node = handle.node();

            let first_bit = node
                .first_discriminative_bit()
                .expect("Cannot overflow insert into node with span=0");

            // Calculate total leaf count of existing subtree (for disc_bit < first_bit branch)
            let subtree_leaf_count: u32 = node.child_leaf_count[..node.len()].iter().sum();

            // C++ alignment: discriminative_bit should not equal first_bit
            // If equal, indicates InsertInformation calculation error
            debug_assert!(
                insert_info.discriminative_bit != first_bit,
                "discriminative_bit ({}) should not equal first_bit ({})",
                insert_info.discriminative_bit,
                first_bit
            );

            if insert_info.discriminative_bit < first_bit {
                // Directly create BiNode, no split needed
                (first_bit, node.height, subtree_leaf_count, None)
            } else {
                // split_with_insert completes both split and insert simultaneously
                // new_child is a leaf, leaf_count = 1
                let split = node.split_with_insert(
                    insert_info.discriminative_bit,
                    insert_info.new_bit_value,
                    insert_info.first_index_in_affected_subtree,
                    insert_info.number_entries_in_affected_subtree,
                    insert_info.subtree_prefix_partial_key,
                    leaf_ref,
                    1, // new_child is a leaf
                );
                (first_bit, node.height, subtree_leaf_count, Some(split))
            }
        };
        // ===== Scope ends, immutable borrow released, can now use &mut self =====

        if insert_info.discriminative_bit < first_bit {
            // Directly create BiNode
            let bi_node_height = node_height + 1;

            let (left, right) = if insert_info.new_bit_value {
                (current_ref, leaf_ref)
            } else {
                (leaf_ref, current_ref)
            };

            // Calculate leaf_count: new leaf is 1, current_ref points to existing subtree
            let (left_leaf_count, right_leaf_count) = if insert_info.new_bit_value {
                (subtree_leaf_count, 1) // left = current_ref (subtree), right = leaf_ref (new leaf)
            } else {
                (1, subtree_leaf_count) // left = leaf_ref (new leaf), right = current_ref (subtree)
            };

            let mut bi_node = BiNode {
                discriminative_bit: insert_info.discriminative_bit,
                left,
                right,
                height: bi_node_height,
                left_leaf_count,
                right_leaf_count,
            };

            return self.integrate_binode_upwards_deferred(stack, &mut bi_node);
        }

        // Handle split result
        let (disc_bit, left_child, right_child) = split_result.unwrap();

        // Extract leaf_count before materialize
        let left_leaf_count = left_child.total_leaf_count();
        let right_leaf_count = right_child.total_leaf_count();

        let (left_ref, left_height) = self.materialize_split_child_deferred(left_child)?;
        let (right_ref, right_height) = self.materialize_split_child_deferred(right_child)?;

        let max_child_height = std::cmp::max(left_height, right_height);
        let mut bi_node = BiNode {
            discriminative_bit: disc_bit,
            left: left_ref,
            right: right_ref,
            height: max_child_height + 1,
            left_leaf_count,
            right_leaf_count,
        };

        self.integrate_binode_upwards_deferred(stack, &mut bi_node)
    }
}

#[cfg(test)]
mod tests {
    use super::{HOTTree, InsertStackEntry};
    use crate::hash::Blake3Hasher;
    use crate::node::{BiNode, LeafData, NodeRef, PersistentHOTNode};
    use crate::tree::HashingMode;
    use std::sync::Arc;

    fn create_deferred_test_tree() -> HOTTree {
        let db = Arc::new(kvdb_memorydb::create(1));
        HOTTree::with_mode(db, 0, HashingMode::Deferred)
    }

    /// Verify handle_overflow_normal_insert_deferred
    /// `disc_bit < first_bit` branch's leaf_count correctness
    ///
    /// Scenario:
    /// 1. Create a full node (32 entries), all keys' first byte = 0x00
    /// 2. Insert a new key with first byte = 0x80 (bit 0 different)
    /// 3. Since disc_bit(0) < first_disc_bit(>=8), triggers BiNode wrapping branch
    /// 4. Verify subtree's leaf_count is correct (32, not 0)
    #[test]
    fn test_overflow_disc_bit_less_than_first_bit_preserves_subtree_leaf_count() {
        let mut tree = create_deferred_test_tree();

        // Step 1: Insert 32 keys, all keys' first byte = 0x00, subsequent bytes different
        // This ensures the node's first_disc_bit >= 8 (since first 8 bits are all same)
        for i in 0u8..crate::config::K as u8 {
            let mut key = [0u8; 32];
            key[1] = i; // Distinguish in second byte
            tree.insert(&key, format!("value_{}", i).into_bytes())
                .unwrap();
        }

        // Commit ensures node is correctly built
        tree.commit(0).unwrap();

        // Verify there are 32 leaves at this point
        let count_before = tree.iter().count();
        assert_eq!(count_before, crate::config::K, "Should have K leaves");

        // Step 2: Insert a new key with first byte = 0x80
        // This key differs from all existing keys at bit 0
        // Triggers disc_bit(0) < first_disc_bit branch
        let mut new_key = [0u8; 32];
        new_key[0] = 0x80; // bit 0 = 1, differs from all 0x00 keys at bit 0

        tree.insert(&new_key, b"new_value".to_vec()).unwrap();

        // Step 3: Commit and get root
        tree.commit(1).unwrap();
        let _root_id = tree.root_id().expect("Should have root");

        // Verify leaf count
        let count_after = tree.iter().count();
        assert_eq!(count_after, crate::config::K + 1, "Should have K+1 leaves");

        // Step 4: Verify leaf_count via lower_bound proof
        // If leaf_count is wrong, rank calculation will be incorrect
        let first = [0u8; 32];
        let proof = tree
            .prove_lower_bound(&first)
            .expect("prove_lower_bound should not fail")
            .expect("lower_bound proof should exist");

        // Key verification: check root's child_leaf_counts
        // If overflow path's leaf_count fix is correct, should be [32, 1]
        // If incorrect (old code), would be [0, 1] or similar
        assert!(!proof.path.is_empty(), "Path should not be empty");

        let root_entry = &proof.path[0];
        let total_leaf_count: u32 = root_entry.child_leaf_counts.iter().sum();

        assert_eq!(
            total_leaf_count, (crate::config::K + 1) as u32,
            "Root's child_leaf_counts sum should be 33, but is {}.\n\
             child_leaf_counts = {:?}\n\
             This indicates overflow disc_bit < first_bit branch has incorrect leaf_count calculation",
            total_leaf_count,
            root_entry.child_leaf_counts
        );

        // Additional verification: check specific distribution
        // Since new key (0x80...) differs from old keys (0x00...) at bit 0
        // root should have 2 children: one subtree with 32 leaves, one subtree with 1 leaf
        assert_eq!(
            root_entry.child_leaf_counts.len(),
            2,
            "Root should have 2 children"
        );

        // Verify specific leaf_count distribution
        let sorted_counts: Vec<u32> = {
            let mut c = root_entry.child_leaf_counts.clone();
            c.sort();
            c
        };
        assert_eq!(
            sorted_counts,
            vec![1, crate::config::K as u32],
            "child_leaf_counts should be [1, 32] or [32, 1], but is {:?}",
            root_entry.child_leaf_counts
        );
    }

    #[test]
    fn test_integrate_binode_prefers_pullup_when_bi_height_greater() {
        let mut tree = create_deferred_test_tree();

        let key1 = [0u8; 32];
        let mut key2 = [0u8; 32];
        key2[0] = 0x80;

        let leaf1 = LeafData {
            key: key1,
            value: b"v1".to_vec(),
        };
        let leaf1_id = leaf1.compute_node_id::<Blake3Hasher>(0);
        tree.put_leaf(&leaf1_id, leaf1).unwrap();

        let leaf2 = LeafData {
            key: key2,
            value: b"v2".to_vec(),
        };
        let leaf2_id = leaf2.compute_node_id::<Blake3Hasher>(0);
        tree.put_leaf(&leaf2_id, leaf2).unwrap();

        let parent = PersistentHOTNode::two_leaves(&key1, leaf1_id, &key2, leaf2_id);
        let parent_first_disc_bit = parent.first_disc_bit;
        let parent_height = parent.height;
        let parent_tid = tree.alloc_node(parent);
        tree.root_ref = Some(NodeRef::Temp(parent_tid));

        let key3 = [1u8; 32];
        let key4 = [2u8; 32];

        let leaf3 = LeafData {
            key: key3,
            value: b"v3".to_vec(),
        };
        let leaf3_id = leaf3.compute_node_id::<Blake3Hasher>(0);
        tree.put_leaf(&leaf3_id, leaf3).unwrap();

        let leaf4 = LeafData {
            key: key4,
            value: b"v4".to_vec(),
        };
        let leaf4_id = leaf4.compute_node_id::<Blake3Hasher>(0);
        tree.put_leaf(&leaf4_id, leaf4).unwrap();

        let new_disc_bit = parent_first_disc_bit + 1;
        let mut bi_node = BiNode {
            discriminative_bit: new_disc_bit,
            left: NodeRef::Real(leaf3_id),
            right: NodeRef::Real(leaf4_id),
            height: parent_height + 1,
            left_leaf_count: 1,  // leaf3 is a leaf
            right_leaf_count: 1, // leaf4 is a leaf
        };

        let mut stack = vec![InsertStackEntry {
            node_ref: NodeRef::Temp(parent_tid),
            child_index: 0,
            most_significant_bit_index: parent_first_disc_bit,
        }];

        tree.integrate_binode_upwards_deferred(&mut stack, &mut bi_node)
            .unwrap();

        let updated_parent = tree.get_pending_node(parent_tid).unwrap();
        assert_eq!(
            updated_parent.len(),
            3,
            "bi_node.height > parent.height should still pull up (C++ semantics)"
        );
        assert_eq!(
            tree.pending_nodes.len(),
            1,
            "pull-up should not allocate intermediate nodes"
        );
    }
}
