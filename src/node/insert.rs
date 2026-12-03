//! Insert operations (Copy-on-Write)

use super::core::PersistentHOTNode;
use super::types::{InsertInformation, NodeRef};
use crate::bits::pdep_key;
use crate::config::{Mask, PKey};

impl PersistentHOTNode {
    /// Normal Insert: add new entry, return new node
    ///
    /// Follows Copy-on-Write principle: does not modify self, returns new node.
    ///
    /// # Parameters
    /// - `new_bit`: new discriminative bit position (0-255)
    /// - `new_bit_value`: value of new key at that bit position (true=1, false=0)
    /// - `affected_index`: affected entry index (shares prefix with new key)
    /// - `child`: new NodeRef (leaf or internal node reference)
    ///
    /// # Panics
    /// - If the node is full (debug mode)
    pub fn with_new_entry(
        &self,
        new_bit: u16,
        new_bit_value: bool,
        affected_index: usize,
        child: NodeRef,
    ) -> Self {
        debug_assert!(!self.is_full(), "Cannot add entry to full node");
        debug_assert!(affected_index < self.len(), "affected_index out of bounds");

        // Create a copy
        let mut new_node = self.clone();

        // Step 1: Check if we need to add a new discriminative bit
        let bit_chunk = (new_bit / 64) as usize;
        let bit_in_chunk = new_bit % 64;
        let u64_bit_pos = 63 - bit_in_chunk; // MSB-first conversion
        let bit_mask = 1u64 << u64_bit_pos;
        let is_new_bit = (new_node.extraction_masks[bit_chunk] & bit_mask) == 0;

        // Step 2: If it's a new bit, update extraction_masks and re-encode sparse keys
        let new_bit_mask: PKey = if is_new_bit {
            // First add to extraction_masks (so get_mask_for_bit can work)
            new_node.extraction_masks[bit_chunk] |= bit_mask;
            // Update first_disc_bit cache (if new bit is smaller)
            if new_bit < new_node.first_disc_bit {
                new_node.first_disc_bit = new_bit;
            }

            // Get mask for new bit in sparse key
            let new_bit_mask = new_node.get_mask_for_bit(new_bit);

            // Calculate PDEP deposit mask based on mask (replaces compute_deposit_mask)
            // deposit_mask role: leave a 0 at new_bit_mask position, keep the rest
            let old_all_bits = self.get_all_mask_bits();
            let low_mask = new_bit_mask - 1; // bits before new_bit_mask
            let high_mask = old_all_bits & !low_mask; // new_bit_mask and bits after
            let deposit_mask = (high_mask << 1) | low_mask;

            // Re-encode all existing sparse keys using PDEP
            for i in 0..new_node.len() {
                new_node.sparse_partial_keys[i] =
                    pdep_key(new_node.sparse_partial_keys[i], deposit_mask);
            }

            new_bit_mask
        } else {
            // Bit already exists, directly get its mask
            new_node.get_mask_for_bit(new_bit)
        };

        // Step 3: Calculate sparse partial key for new entry
        let affected_sparse = new_node.sparse_partial_keys[affected_index];
        let new_sparse_key = if new_bit_value {
            affected_sparse | new_bit_mask
        } else {
            affected_sparse & !new_bit_mask
        };

        // Step 4: If it's a new bit, update affected entry's sparse key
        if is_new_bit && !new_bit_value {
            // New key's bit=0, so affected entry's bit=1
            new_node.sparse_partial_keys[affected_index] |= new_bit_mask;
        }
        // Note: If new_bit_value=true, affected entry keeps bit=0 (PDEP already filled 0)

        // Step 5: Find insert position (maintain sparse keys ascending order)
        let insert_pos = new_node.find_insert_position(new_sparse_key);

        // Step 6: Insert new entry (use copy_within to shift)
        let old_len = new_node.len();
        new_node
            .sparse_partial_keys
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.sparse_partial_keys[insert_pos] = new_sparse_key;

        new_node
            .children
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.children[insert_pos] = child;

        new_node
            .child_leaf_count
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.child_leaf_count[insert_pos] = 1; // Newly inserted is a single leaf

        // 6d. Update used_entries_mask (dense packing)
        new_node.set_len(old_len + 1);

        new_node
    }

    /// Add new entry using InsertInformation (for Normal Insert)
    ///
    /// Unlike `with_new_entry`, this method updates sparse keys of **all** entries in the affected subtree,
    /// not just first_index_in_affected_subtree. This is the correct behavior for Normal Insert (isSingleEntry==false).
    ///
    /// # Parameters
    ///
    /// - `info`: InsertInformation containing affected_subtree_mask
    /// - `child`: NodeRef of new entry (leaf or internal node reference)
    pub fn with_new_entry_from_info(&self, info: &InsertInformation, child: NodeRef) -> Self {
        debug_assert!(!self.is_full(), "Cannot add entry to full node");

        let mut new_node = self.clone();

        // Step 1: Check if we need to add a new discriminative bit
        let new_bit = info.discriminative_bit;
        let bit_chunk = (new_bit / 64) as usize;
        let bit_in_chunk = new_bit % 64;
        let u64_bit_pos = 63 - bit_in_chunk; // MSB-first conversion
        let bit_mask = 1u64 << u64_bit_pos;
        let is_new_bit = (new_node.extraction_masks[bit_chunk] & bit_mask) == 0;

        // Step 2: If it's a new bit, update extraction_masks and re-encode sparse keys
        let mut deposit_mask: Option<Mask> = None;
        let new_bit_mask: PKey = if is_new_bit {
            new_node.extraction_masks[bit_chunk] |= bit_mask;
            // Update first_disc_bit cache (if new bit is smaller)
            if new_bit < new_node.first_disc_bit {
                new_node.first_disc_bit = new_bit;
            }
            let new_bit_mask = new_node.get_mask_for_bit(new_bit);

            // Calculate PDEP deposit mask
            let old_all_bits = self.get_all_mask_bits();
            let low_mask = new_bit_mask - 1;
            let high_mask = old_all_bits & !low_mask;
            let deposit_mask_value = (high_mask << 1) | low_mask;
            deposit_mask = Some(deposit_mask_value);

            // Re-encode all existing sparse keys using PDEP
            for i in 0..new_node.len() {
                new_node.sparse_partial_keys[i] =
                    pdep_key(new_node.sparse_partial_keys[i], deposit_mask_value);
            }

            new_bit_mask
        } else {
            new_node.get_mask_for_bit(new_bit)
        };

        // Step 3: Update sparse keys of **all** entries in affected subtree
        // This is the key difference from with_new_entry!
        let affected_mask: Mask = info.affected_subtree_mask;
        for i in 0..new_node.len() {
            if (affected_mask & ((1 as Mask) << i)) != 0 {
                // This entry belongs to affected subtree
                // Set its new bit to !new_bit_value (opposite of new key)
                if info.new_bit_value {
                    // New key's bit=1, affected entries' bit=0 (keep, because PDEP filled 0)
                    // Do nothing
                } else {
                    // New key's bit=0, affected entries' bit=1
                    new_node.sparse_partial_keys[i] |= new_bit_mask;
                }
            }
        }

        // Step 4: Calculate sparse partial key for new entry
        // Based on subtree_prefix + new_bit_value (aligned with C++ addEntry)
        let base_prefix = match deposit_mask {
            Some(mask) => pdep_key(info.subtree_prefix_partial_key, mask),
            None => info.subtree_prefix_partial_key,
        };
        let new_sparse_key = if info.new_bit_value {
            base_prefix | new_bit_mask
        } else {
            base_prefix & !new_bit_mask
        };

        // Step 5: Calculate insert position (affected subtree boundary)
        let insert_pos = info.first_index_in_affected_subtree
            + if info.new_bit_value {
                info.number_entries_in_affected_subtree
            } else {
                0
            };

        // Step 6: Insert new entry
        // Step 6: Insert new entry (use copy_within to shift)
        let old_len = new_node.len();
        new_node
            .sparse_partial_keys
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.sparse_partial_keys[insert_pos] = new_sparse_key;

        new_node
            .children
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.children[insert_pos] = child;

        new_node
            .child_leaf_count
            .copy_within(insert_pos..old_len, insert_pos + 1);
        new_node.child_leaf_count[insert_pos] = 1; // Newly inserted is a single leaf

        new_node.set_len(old_len + 1);
        new_node
    }

    /// In-place modification: add new entry using InsertInformation
    ///
    /// Same functionality as `with_new_entry_from_info`, but directly modifies `self`,
    /// avoiding unnecessary clone overhead for Temp nodes.
    ///
    /// # Parameters
    ///
    /// - `info`: InsertInformation containing affected_subtree_mask
    /// - `child`: NodeRef of new entry (leaf or internal node reference)
    ///
    /// # Usage Scenario
    ///
    /// In Deferred mode, Temp nodes can be modified in-place, no COW needed.
    pub fn add_entry_from_info(&mut self, info: &InsertInformation, child: NodeRef) {
        debug_assert!(!self.is_full(), "Cannot add entry to full node");

        // Step 1: Check if we need to add a new discriminative bit
        let new_bit = info.discriminative_bit;
        let bit_chunk = (new_bit / 64) as usize;
        let bit_in_chunk = new_bit % 64;
        let u64_bit_pos = 63 - bit_in_chunk; // MSB-first conversion
        let bit_mask = 1u64 << u64_bit_pos;
        let is_new_bit = (self.extraction_masks[bit_chunk] & bit_mask) == 0;

        // Save old all_mask_bits (before updating extraction_masks)
        let old_all_bits = self.get_all_mask_bits();

        // Step 2: If it's a new bit, update extraction_masks and re-encode sparse keys
        let mut deposit_mask: Option<Mask> = None;
        let new_bit_mask: PKey = if is_new_bit {
            self.extraction_masks[bit_chunk] |= bit_mask;
            // Update first_disc_bit cache (if new bit is smaller)
            if new_bit < self.first_disc_bit {
                self.first_disc_bit = new_bit;
            }
            let new_bit_mask = self.get_mask_for_bit(new_bit);

            // Calculate PDEP deposit mask
            let low_mask = new_bit_mask - 1;
            let high_mask = old_all_bits & !low_mask;
            let deposit_mask_value = (high_mask << 1) | low_mask;
            deposit_mask = Some(deposit_mask_value);

            // Re-encode all existing sparse keys using PDEP
            for i in 0..self.len() {
                self.sparse_partial_keys[i] =
                    pdep_key(self.sparse_partial_keys[i], deposit_mask_value);
            }

            new_bit_mask
        } else {
            self.get_mask_for_bit(new_bit)
        };

        // Step 3: Update sparse keys of **all** entries in affected subtree
        let affected_mask: Mask = info.affected_subtree_mask;
        for i in 0..self.len() {
            if (affected_mask & ((1 as Mask) << i)) != 0 {
                if !info.new_bit_value {
                    // New key's bit=0, affected entries' bit=1
                    self.sparse_partial_keys[i] |= new_bit_mask;
                }
            }
        }

        // Step 4: Calculate sparse partial key for new entry
        let base_prefix = match deposit_mask {
            Some(mask) => pdep_key(info.subtree_prefix_partial_key, mask),
            None => info.subtree_prefix_partial_key,
        };
        let new_sparse_key = if info.new_bit_value {
            base_prefix | new_bit_mask
        } else {
            base_prefix & !new_bit_mask
        };

        // Step 5: Calculate insert position (affected subtree boundary)
        let insert_pos = info.first_index_in_affected_subtree
            + if info.new_bit_value {
                info.number_entries_in_affected_subtree
            } else {
                0
            };

        // Step 6: Insert new entry (use copy_within to shift)
        let old_len = self.len();
        self.sparse_partial_keys
            .copy_within(insert_pos..old_len, insert_pos + 1);
        self.sparse_partial_keys[insert_pos] = new_sparse_key;

        self.children
            .copy_within(insert_pos..old_len, insert_pos + 1);
        self.children[insert_pos] = child;

        self.child_leaf_count
            .copy_within(insert_pos..old_len, insert_pos + 1);
        self.child_leaf_count[insert_pos] = 1; // Newly inserted is a single leaf

        self.set_len(old_len + 1);
    }
}
