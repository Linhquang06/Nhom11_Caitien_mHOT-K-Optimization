//! Split operations (node splitting and Parent Pull Up)

use super::core::PersistentHOTNode;
use super::types::{BiNode, NodeRef};
use crate::bits::{pdep32, pext32};

/// Representation of child nodes after Split
///
/// - `Existing`: Original child pointer (single-entry partition, compress_entries)
/// - `Node`: Newly created compressed node (multi-entry partition, inherits parent height)
/// - `TwoEntryNode`: Two-entry node created from single entry + new entry (requires precise height calculation)
///
/// C++ alignment:
/// - multi-entry inherits sourceNode.mHeight (conservative estimate)
/// - single-entry uses existingChild.getHeight() + 1 (precise calculation)
///
/// Each variant carries leaf_count information for range proof support:
/// - `Existing`: single entry's leaf_count
/// - `Node`: node has child_leaf_count array, total_leaf_count for convenience
/// - `TwoEntryNode`: left/right_leaf_count for the two children
#[derive(Debug, Clone)]
pub enum SplitChild {
    /// Single entry partition - return original child pointer with its leaf_count
    Existing {
        node_ref: NodeRef,
        /// Leaf count for this single entry (from parent's child_leaf_count)
        leaf_count: u32,
    },
    /// Multi-entry partition - newly created compressed node
    Node {
        node: PersistentHOTNode,
        /// Total leaf count (sum of all entries' leaf counts)
        total_leaf_count: u32,
    },
    /// Two-entry node created in single-entry scenario
    /// Contains: (discriminative_bit, left_child, right_child)
    /// Height needs to be calculated as max(left.height, right.height) + 1 during materialization
    TwoEntryNode {
        discriminative_bit: u16,
        left: NodeRef,
        right: NodeRef,
        /// Leaf count for left child
        left_leaf_count: u32,
        /// Leaf count for right child
        right_leaf_count: u32,
    },
}

impl SplitChild {
    /// Returns the total leaf count for this split child.
    ///
    /// - `Existing`: returns the single entry's leaf_count
    /// - `Node`: returns total_leaf_count
    /// - `TwoEntryNode`: returns left_leaf_count + right_leaf_count
    pub fn total_leaf_count(&self) -> u32 {
        match self {
            SplitChild::Existing { leaf_count, .. } => *leaf_count,
            SplitChild::Node { total_leaf_count, .. } => *total_leaf_count,
            SplitChild::TwoEntryNode {
                left_leaf_count,
                right_leaf_count,
                ..
            } => left_leaf_count + right_leaf_count,
        }
    }
}

impl PersistentHOTNode {
    // ========================================================================
    // Split Operations
    // ========================================================================

    /// C++ style: Split + Insert in one step
    ///
    /// Corresponds to C++ `HOTSingleThreadedNode::split(InsertInformation, newValue)`:
    /// Splits the node while adding the new entry to the target side.
    ///
    /// # Parameters
    ///
    /// - `new_disc_bit`: Discriminative bit between new entry and existing entry
    /// - `new_bit_value`: Value of new entry at that bit (determines left or right)
    /// - `first_affected_index`: First entry index of the affected subtree
    /// - `num_affected_entries`: Number of entries in the affected subtree
    /// - `subtree_prefix`: Shared prefix of the affected subtree (used to generate new entry's sparse key)
    /// - `new_child`: NodeRef of the new entry
    /// - `new_child_leaf_count`: Leaf count for the new entry
    ///
    /// # Returns
    ///
    /// `(split_bit, left_child, right_child)` - The two nodes after splitting
    ///
    /// # C++ Correspondence
    ///
    /// ```cpp
    /// return (insertInformation.mFirstIndexInAffectedSubtree >= numberSmallerEntries)
    ///     ? BiNode { disc_bit, compressEntries(...), compressEntriesAndAddOneEntryIntoNewNode(...) }
    ///     : BiNode { disc_bit, compressEntriesAndAddOneEntryIntoNewNode(...), compressEntries(...) };
    /// ```
    pub fn split_with_insert(
        &self,
        new_disc_bit: u16,
        new_bit_value: bool,
        first_affected_index: usize,
        num_affected_entries: usize,
        subtree_prefix: u32,
        new_child: NodeRef,
        new_child_leaf_count: u32,
    ) -> (u16, SplitChild, SplitChild) {
        let split_bit = self
            .first_discriminative_bit()
            .expect("Cannot split node with span=0");
        let root_mask = self.get_root_mask();

        // Collect two groups of entries (pre-allocate capacity, worst case all entries on one side)
        let len = self.len();
        let mut left_indices = Vec::with_capacity(len);
        let mut right_indices = Vec::with_capacity(len);

        for i in 0..len {
            if (self.sparse_partial_keys[i] & root_mask) == 0 {
                left_indices.push(i);
            } else {
                right_indices.push(i);
            }
        }

        // Determine which side the new entry goes to (based on partition of first_affected_index)
        // C++ uses mFirstIndexInAffectedSubtree >= numberSmallerEntries to determine
        let affected_sparse = self.sparse_partial_keys[first_affected_index];
        let goes_right = (affected_sparse & root_mask) != 0;

        // Create child nodes: compress+add on target side, only compress on other side
        if goes_right {
            let left_node = self.compress_entries(&left_indices, split_bit);
            let right_node = self.compress_entries_and_add(
                &right_indices,
                split_bit,
                new_disc_bit,
                new_bit_value,
                first_affected_index,
                num_affected_entries,
                subtree_prefix,
                new_child,
                new_child_leaf_count,
            );
            (split_bit, left_node, right_node)
        } else {
            let left_node = self.compress_entries_and_add(
                &left_indices,
                split_bit,
                new_disc_bit,
                new_bit_value,
                first_affected_index,
                num_affected_entries,
                subtree_prefix,
                new_child,
                new_child_leaf_count,
            );
            let right_node = self.compress_entries(&right_indices, split_bit);
            (split_bit, left_node, right_node)
        }
    }

    /// Compress entries and add new entry (C++ compressEntriesAndAddOneEntryIntoNewNode)
    ///
    /// Aligns with C++ HOTSingleThreadedNode.hpp L185-248:
    /// - Set new bit for **all** entries in the affected subtree
    /// - Insert new entry at the boundary of affected subtree
    ///
    /// # Parameters
    ///
    /// - `indices`: Entry indices within the partition
    /// - `_removed_bit`: Removed partition bit (used for compression)
    /// - `new_disc_bit`: Discriminative bit of the new entry
    /// - `new_bit_value`: Value of new entry at that bit
    /// - `first_affected_index`: First entry index of affected subtree (in original node)
    /// - `num_affected_entries`: Number of entries in the affected subtree
    /// - `subtree_prefix`: Shared prefix of affected subtree (C++ mSubtreePrefixPartialKey)
    /// - `new_child`: New entry
    /// - `new_child_leaf_count`: Leaf count for the new entry
    #[allow(clippy::too_many_arguments)]
    fn compress_entries_and_add(
        &self,
        indices: &[usize],
        _removed_bit: u16,
        new_disc_bit: u16,
        new_bit_value: bool,
        first_affected_index: usize,
        num_affected_entries: usize,
        subtree_prefix: u32,
        new_child: NodeRef,
        new_child_leaf_count: u32,
    ) -> SplitChild {
        debug_assert!(!indices.is_empty());

        // Single entry and is affected: return TwoEntryNode, calculate height precisely during materialization
        // Corresponds to else branch of C++ compressEntriesAndAddOneEntryIntoNewNode
        // C++ uses createFromExistingAndNewEntry, height = existingChild.getHeight() + 1
        if indices.len() == 1 {
            let existing_child = self.children[indices[0]];
            let existing_leaf_count = self.child_leaf_count[indices[0]];
            let (left, right, left_leaf_count, right_leaf_count) = if new_bit_value {
                (existing_child, new_child, existing_leaf_count, new_child_leaf_count)
            } else {
                (new_child, existing_child, new_child_leaf_count, existing_leaf_count)
            };
            // Return TwoEntryNode, height calculated during materialization
            return SplitChild::TwoEntryNode {
                discriminative_bit: new_disc_bit,
                left,
                right,
                left_leaf_count,
                right_leaf_count,
            };
        }

        // Multiple entries: compress and add new entry
        // Corresponds to if branch of C++ compressEntriesAndAddOneEntryIntoNewNode

        // Step 1: Calculate relevant bits within the partition
        let relevant_bits = self.get_relevant_bits_for_indices(indices);

        // Step 2: Rebuild extraction_masks and add new bit
        let mut new_masks = self.rebuild_extraction_masks_from_relevant_bits(relevant_bits);

        // Add new_disc_bit
        let new_chunk = (new_disc_bit / 64) as usize;
        let new_bit_in_chunk = new_disc_bit % 64;
        let new_u64_bit_pos = 63 - new_bit_in_chunk;
        let bit_to_add = 1u64 << new_u64_bit_pos;
        let is_new_bit = (new_masks[new_chunk] & bit_to_add) == 0;
        if is_new_bit {
            new_masks[new_chunk] |= bit_to_add;
        }

        // Step 3: Build new node
        let mut new_node = PersistentHOTNode {
            height: self.height,
            first_disc_bit: PersistentHOTNode::compute_first_disc_bit(&new_masks),
            used_entries_mask: 0,
            extraction_masks: new_masks,
            sparse_partial_keys: [0; 32],
            children: [NodeRef::default(); 32],
            child_leaf_count: [0; 32], // Initialize to 0, maintained by Phase 2.x later
        };

        // Get mask for new bit in sparse key
        let new_bit_mask = new_node.get_mask_for_bit(new_disc_bit);

        // Calculate PDEP deposit mask (if new bit was added)
        let deposit_mask = if is_new_bit {
            let compressed_span = relevant_bits.count_ones();
            let low_mask = new_bit_mask - 1;
            let high_mask = if compressed_span > 0 {
                ((1u32 << compressed_span) - 1) & !low_mask
            } else {
                0
            };
            (high_mask << 1) | low_mask
        } else {
            u32::MAX
        };

        // Step 4: Calculate boundary of affected subtree within partition
        // C++ L203: numberEntriesBeforeAffectedSubtree = firstIndexInAffectedSubtree - firstIndexInRange
        let first_affected_pos = indices
            .iter()
            .position(|&i| i == first_affected_index)
            .expect("first_affected_index must be in indices");

        // Within the partition, affected subtree may only contain partial entries
        // Need to find how many entries in indices belong to affected subtree
        let last_affected_index = first_affected_index + num_affected_entries;
        let num_affected_in_partition = indices
            .iter()
            .filter(|&&i| i >= first_affected_index && i < last_affected_index)
            .count();

        // C++ L217: newBitForExistingEntries = (1 - keyInformation.mValue)
        // If new_bit_value = true, existing entries' new bit = 0
        // If new_bit_value = false, existing entries' new bit = 1
        let additional_mask_for_existing = if new_bit_value { 0 } else { new_bit_mask };

        // Step 5: Calculate new entry's sparse key
        // C++ L200: Use mSubtreePrefixPartialKey (shared prefix of affected subtree), not single entry's sparse key
        // This ensures new entry's sparse key doesn't contain discriminative bits within affected subtree
        let prefix_compressed = pext32(subtree_prefix, relevant_bits);
        let prefix_reencoded = if is_new_bit {
            pdep32(prefix_compressed, deposit_mask)
        } else {
            prefix_compressed
        };
        let new_entry_sparse = if new_bit_value {
            prefix_reencoded | new_bit_mask  // bit = 1
        } else {
            prefix_reencoded  // bit = 0
        };

        // Step 6: Compress entries, following C++ three-section processing
        // C++ L240: targetIndexForNewValue = numberEntriesBeforeAffectedSubtree + (mValue * numAffected)
        // If new_bit_value = true, new entry is after affected subtree
        // If new_bit_value = false, new entry is before affected subtree
        let new_entry_pos = if new_bit_value {
            first_affected_pos + num_affected_in_partition
        } else {
            first_affected_pos
        };

        let mut new_idx = 0;
        let mut new_entry_inserted = false;
        let mut total_leaf_count = 0u32;

        for (pos, &old_idx) in indices.iter().enumerate() {
            // Insert new entry at new_entry_pos position
            if pos == new_entry_pos && !new_entry_inserted {
                new_node.sparse_partial_keys[new_idx] = new_entry_sparse;
                new_node.children[new_idx] = new_child;
                new_node.child_leaf_count[new_idx] = new_child_leaf_count;
                total_leaf_count += new_child_leaf_count;
                new_idx += 1;
                new_entry_inserted = true;
            }

            // Process current entry
            let old_sparse = self.sparse_partial_keys[old_idx];
            let compressed = pext32(old_sparse, relevant_bits);
            let reencoded = if is_new_bit {
                pdep32(compressed, deposit_mask)
            } else {
                compressed
            };

            // Check if current entry is in the affected subtree
            let is_in_affected = old_idx >= first_affected_index && old_idx < last_affected_index;
            let final_sparse = if is_in_affected {
                // C++ L225: Set new bit for entries in affected subtree
                reencoded | additional_mask_for_existing
            } else {
                reencoded
            };

            new_node.sparse_partial_keys[new_idx] = final_sparse;
            new_node.children[new_idx] = self.children[old_idx];
            // Copy child_leaf_count from original entry
            new_node.child_leaf_count[new_idx] = self.child_leaf_count[old_idx];
            total_leaf_count += self.child_leaf_count[old_idx];
            new_idx += 1;
        }

        // If new entry should be at the end and hasn't been inserted yet
        if !new_entry_inserted {
            new_node.sparse_partial_keys[new_idx] = new_entry_sparse;
            new_node.children[new_idx] = new_child;
            new_node.child_leaf_count[new_idx] = new_child_leaf_count;
            total_leaf_count += new_child_leaf_count;
            new_idx += 1;
        }

        // Set used_entries_mask
        new_node.set_len(new_idx);

        SplitChild::Node {
            node: new_node,
            total_leaf_count,
        }
    }

    /// Compress specified entries into a new node
    ///
    /// Following C++ `compressEntries` semantics, recalculates the discriminative bits actually needed within the partition.
    ///
    /// # C++ Corresponding Implementation
    ///
    /// ```cpp
    /// PartialKeyType relevantBits = mPartialKeys.getRelevantBitsForRange(firstIndexInRange, numberEntriesInRange);
    /// return extractAndExecuteWithCorrectMaskAndDiscriminativeBitsRepresentation(
    ///     mDiscriminativeBitsRepresentation, relevantBits, ...);
    /// ```
    ///
    /// # Height Handling (aligned with C++)
    ///
    /// - **Single entry**: Directly return original child pointer (no new node created)
    /// - **Multiple entries**: New node inherits `self.height` (does not recalculate actual subtree height)
    ///
    /// # Panics
    ///
    /// In debug mode, panics if `indices` is empty.
    /// Both sides must be non-empty after Split - this is a HOT invariant.
    #[allow(unused_variables)]
    pub(super) fn compress_entries(&self, indices: &[usize], removed_bit: u16) -> SplitChild {
        debug_assert!(
            !indices.is_empty(),
            "HOT invariant violated: split should produce non-empty partitions"
        );
        if indices.is_empty() {
            return SplitChild::Node {
                node: PersistentHOTNode::empty(self.height),
                total_leaf_count: 0,
            };
        }

        // Single entry: C++ compressEntries directly returns original ChildPointer
        if indices.len() == 1 {
            let idx = indices[0];
            return SplitChild::Existing {
                node_ref: self.children[idx],
                leaf_count: self.child_leaf_count[idx],
            };
        }

        // Key fix: Recalculate discriminative bits actually needed within partition per C++ semantics
        // Corresponds to C++ getRelevantBitsForRange
        let relevant_bits = self.get_relevant_bits_for_indices(indices);

        // Rebuild extraction_masks from relevant_bits
        // Corresponds to C++ extractAndExecuteWithCorrectMaskAndDiscriminativeBitsRepresentation
        let new_masks = self.rebuild_extraction_masks_from_relevant_bits(relevant_bits);

        // Calculate new node height: inherit self.height (aligned with C++)
        let height = self.height;

        // Build new node
        let mut new_node = PersistentHOTNode {
            height,
            first_disc_bit: PersistentHOTNode::compute_first_disc_bit(&new_masks),
            used_entries_mask: 0,
            extraction_masks: new_masks,
            sparse_partial_keys: [0; 32],
            children: [NodeRef::default(); 32],
            child_leaf_count: [0; 32],
        };

        // Re-encode sparse keys using relevant_bits as compression mask
        // Also copy child_leaf_count and calculate total
        let mut total_leaf_count = 0u32;
        for (new_idx, &old_idx) in indices.iter().enumerate() {
            let old_sparse = self.sparse_partial_keys[old_idx];
            let new_sparse = pext32(old_sparse, relevant_bits);
            new_node.sparse_partial_keys[new_idx] = new_sparse;
            new_node.children[new_idx] = self.children[old_idx];
            new_node.child_leaf_count[new_idx] = self.child_leaf_count[old_idx];
            total_leaf_count += self.child_leaf_count[old_idx];
        }

        // Set used_entries_mask
        new_node.set_len(indices.len());

        SplitChild::Node {
            node: new_node,
            total_leaf_count,
        }
    }
    /// Split full node and integrate BiNode simultaneously (for when parent node is full during Parent Pull Up)
    ///
    /// Corresponds to C++ `HOTSingleThreaded.hpp` L520-536: When parent node is full,
    /// first split the parent node, then integrate BiNode into the correct side.
    ///
    /// # Parameters
    ///
    /// - `child_index`: Index of child being replaced by BiNode in current node
    /// - `bi_node`: BiNode to be integrated
    ///
    /// # Returns
    ///
    /// `(discriminative_bit, left_node, right_node)` - The two nodes after splitting
    ///
    /// # Preconditions
    ///
    /// - `self.is_full()` must be true
    /// - `self.span() >= 1` (has discriminative bit to split on)
    pub fn split_with_binode(
        &self,
        child_index: usize,
        bi_node: &BiNode,
    ) -> (u16, SplitChild, SplitChild) {
        debug_assert!(self.is_full(), "split_with_binode requires full node");

        // C++-aligned: split with insert using InsertInformation, then replace the old child pointer
        let insert_info =
            self.get_insert_information(child_index, bi_node.discriminative_bit, true);

        let (disc_bit, mut left_child, mut right_child) = self.split_with_insert(
            insert_info.discriminative_bit,
            insert_info.new_bit_value,
            insert_info.first_index_in_affected_subtree,
            insert_info.number_entries_in_affected_subtree,
            insert_info.subtree_prefix_partial_key,
            bi_node.right,
            bi_node.right_leaf_count,
        );

        // Mirror C++ numberEntriesInLowerPart logic:
        // if left child height == parent height => use entry count; otherwise treat as single entry.
        let number_entries_in_lower_part = match &left_child {
            SplitChild::Node { node, .. } => node.len(),
            _ => 1,
        };

        let is_in_upper_part = number_entries_in_lower_part <= child_index;
        let corresponding_index =
            child_index - (is_in_upper_part as usize * number_entries_in_lower_part);

        // Helper function to replace NodeRef in a SplitChild
        // Note: leaf_count is preserved; Phase 2.x will handle proper leaf_count updates
        fn replace_in_split_child(
            child: &mut SplitChild,
            index: usize,
            new_ref: NodeRef,
            new_leaf_count: u32,
        ) {
            match child {
                SplitChild::Existing { node_ref, leaf_count } => {
                    debug_assert!(index == 0, "index out of bounds for Existing split child");
                    *node_ref = new_ref;
                    *leaf_count = new_leaf_count;
                }
                SplitChild::Node { node, total_leaf_count } => {
                    debug_assert!(index < node.len(), "index out of bounds for split child node");
                    // Update total_leaf_count: subtract old, add new
                    *total_leaf_count = total_leaf_count
                        .saturating_sub(node.child_leaf_count[index])
                        .saturating_add(new_leaf_count);
                    node.children[index] = new_ref;
                    node.child_leaf_count[index] = new_leaf_count;
                }
                SplitChild::TwoEntryNode {
                    left,
                    right,
                    left_leaf_count,
                    right_leaf_count,
                    ..
                } => {
                    debug_assert!(index < 2, "index out of bounds for TwoEntryNode");
                    if index == 0 {
                        *left = new_ref;
                        *left_leaf_count = new_leaf_count;
                    } else {
                        *right = new_ref;
                        *right_leaf_count = new_leaf_count;
                    }
                }
            }
        }

        if is_in_upper_part {
            replace_in_split_child(
                &mut right_child,
                corresponding_index,
                bi_node.left,
                bi_node.left_leaf_count,
            );
        } else {
            replace_in_split_child(
                &mut left_child,
                corresponding_index,
                bi_node.left,
                bi_node.left_leaf_count,
            );
        }

        (disc_bit, left_child, right_child)
    }
}
