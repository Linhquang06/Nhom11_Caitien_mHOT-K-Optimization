//! Bitmask-style operations (aligned with C++ HOT implementation)

use super::core::PersistentHOTNode;
use super::types::InsertInformation;

impl PersistentHOTNode {
    /// Returns the smallest discriminative bit index (for Split partitioning)
    ///
    /// Corresponds to C++'s `mMostSignificantDiscriminativeBitIndex`.
    /// Note: C++ calls it "most significant" because it is checked first in trie,
    /// not because it is numerically largest.
    ///
    /// # Returns
    /// - `Some(bit_index)`: smallest key bit index
    /// - `None`: node has no discriminative bits
    ///
    /// # Performance
    /// O(1) - uses cached `first_disc_bit` field
    #[inline]
    pub fn first_discriminative_bit(&self) -> Option<u16> {
        if self.first_disc_bit == u16::MAX {
            None
        } else {
            Some(self.first_disc_bit)
        }
    }

    /// Returns mask of all valid bits (consecutive low-order 1s)
    ///
    /// Corresponds to C++'s `getAllMaskBits()`.
    /// Used for PDEP/PEXT conversion mask calculation.
    ///
    /// # Examples
    /// - span = 3 → returns 0b111
    /// - span = 5 → returns 0b11111
    #[inline]
    pub fn get_all_mask_bits(&self) -> u32 {
        let span = self.span();
        if span >= 32 {
            u32::MAX
        } else if span == 0 {
            0
        } else {
            (1u32 << span) - 1
        }
    }

    /// Get the mask corresponding to a key bit in sparse key
    ///
    /// Corresponds to C++'s `getMaskFor(DiscriminativeBit)`.
    /// Returns a mask with only one bit set to 1, indicating the position of that key bit in sparse key.
    ///
    /// # Parameters
    /// - `bit`: key bit index (0-255)
    ///
    /// # Returns
    /// - If the bit is a discriminative bit, returns corresponding mask
    /// - If the bit is not a discriminative bit, returns 0
    ///
    /// # Implementation
    /// Construct virtual key chunk with only target bit, then extract using PEXT.
    #[inline]
    pub fn get_mask_for_bit(&self, bit: u16) -> u32 {
        let chunk = (bit / 64) as usize;
        let bit_in_chunk = bit % 64;
        let u64_bit_pos = 63 - bit_in_chunk; // MSB-first conversion

        if chunk >= 4 {
            return 0;
        }

        let mask = self.extraction_masks[chunk];
        let single_bit = 1u64 << u64_bit_pos;

        // Check if the bit is in mask
        if (mask & single_bit) == 0 {
            return 0;
        }

        // Use PEXT to calculate the position of this bit in sparse key
        // First calculate number of bits contributed by all previous chunks
        let offset: u32 = self.extraction_masks[..chunk]
            .iter()
            .map(|m| m.count_ones())
            .sum();

        // In current chunk, how many 1s before this bit (lower u64 bit position)
        let lower_mask = single_bit - 1; // All bits lower than single_bit
        let bits_before = (mask & lower_mask).count_ones();

        1u32 << (offset + bits_before)
    }

    /// Get root mask for Split partitioning
    ///
    /// Returns the sparse key mask corresponding to the smallest discriminative bit.
    ///
    /// **Note**: Since PEXT processes by chunk order, smallest key bit does not necessarily correspond to
    /// the highest bit of sparse key. Must calculate actual position via `get_mask_for_bit`.
    #[inline]
    pub fn get_root_mask(&self) -> u32 {
        match self.first_discriminative_bit() {
            Some(bit) => self.get_mask_for_bit(bit),
            None => 0,
        }
    }

    /// Get insert information (corresponds to C++ `getInsertInformation`)
    ///
    /// Calculates affected subtree information when inserting new key, used to determine which insert strategy to use:
    /// - `isSingleEntry && isLeafEntry` → Leaf Pushdown
    /// - `isSingleEntry && !isLeafEntry` → Recurse into child node
    /// - `!isSingleEntry` → Normal Insert (add new entry in current node)
    ///
    /// # Parameters
    ///
    /// - `entry_index`: Entry index found by search
    /// - `discriminative_bit`: First differing bit between new key and this entry
    /// - `new_bit_value`: Value of new key at this bit
    ///
    /// # Algorithm
    ///
    /// 1. Get entry's sparse key
    /// 2. Calculate prefix_bits_mask: all bits < discriminative_bit
    /// 3. Calculate subtree_prefix_mask = entry_sparse & prefix_bits_mask
    /// 4. Find all entries satisfying (sparse & prefix) == subtree_prefix_mask
    /// 5. Return matched entries information
    pub fn get_insert_information(
        &self,
        entry_index: usize,
        discriminative_bit: u16,
        new_bit_value: bool,
    ) -> InsertInformation {
        debug_assert!(entry_index < self.len(), "entry_index out of bounds");

        let existing_mask = self.sparse_partial_keys[entry_index];
        let prefix_bits = self.get_prefix_bits_mask(discriminative_bit);
        let subtree_prefix = existing_mask & prefix_bits;

        // Find all entries satisfying (sparse & prefix) == subtree_prefix
        let mut affected_mask = 0u32;
        for i in 0..self.len() {
            if (self.sparse_partial_keys[i] & prefix_bits) == subtree_prefix {
                affected_mask |= 1 << i;
            }
        }

        debug_assert!(affected_mask != 0, "At least entry_index should match");

        InsertInformation {
            subtree_prefix_partial_key: subtree_prefix,
            first_index_in_affected_subtree: affected_mask.trailing_zeros() as usize,
            number_entries_in_affected_subtree: affected_mask.count_ones() as usize,
            discriminative_bit,
            new_bit_value,
            affected_subtree_mask: affected_mask,
        }
    }

    /// Get prefix bits mask (sparse mask of all discriminative bits < given bit)
    ///
    /// Used in `get_insert_information`, corresponds to C++ `getPrefixBitsMask`.
    ///
    /// # Parameters
    ///
    /// - `bit`: Discriminative bit position
    ///
    /// # Returns
    ///
    /// OR of sparse key masks corresponding to all discriminative bits with key bit index < `bit`
    ///
    /// # Performance
    ///
    /// O(1) - Direct calculation using bit counting, does not enumerate disc bits
    ///
    /// # Algorithm
    ///
    /// PEXT processes by chunk order, within each chunk by ascending u64 bit position.
    /// Since key bit N → u64 bit (63 - N%64), smaller key bit corresponds to larger u64 bit position,
    /// thus processed later by PEXT within same chunk, occupying higher sparse position.
    ///
    /// For each chunk, handle cases:
    /// - chunk < target_chunk: All disc bits in this chunk < bit, they occupy [offset, offset+count)
    /// - chunk == target_chunk: Disc bits with u64_pos > target_u64_pos < bit,
    ///   they occupy highest few sparse positions within this chunk
    /// - chunk > target_chunk: All disc bits >= bit, stop
    #[inline]
    pub(super) fn get_prefix_bits_mask(&self, bit: u16) -> u32 {
        let target_chunk = (bit / 64) as usize;
        let bit_in_chunk = bit % 64;
        let target_u64_pos = 63 - bit_in_chunk;

        let mut result = 0u32;
        let mut offset = 0u32;

        for chunk in 0..4 {
            let mask = self.extraction_masks[chunk];
            let count_in_chunk = mask.count_ones();

            if chunk < target_chunk {
                // All disc bits in this chunk < bit
                // They occupy sparse positions [offset, offset + count_in_chunk)
                if count_in_chunk > 0 {
                    let contribution = if count_in_chunk >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << count_in_chunk) - 1
                    };
                    if offset < 32 {
                        result |= contribution << offset;
                    }
                }
                offset += count_in_chunk;
            } else if chunk == target_chunk {
                // Disc bits in current chunk with u64_pos > target_u64_pos < bit
                // Within same chunk, smaller key bit (larger u64_pos) is processed later by PEXT
                // So these disc bits < bit occupy the highest few sparse positions within this chunk
                let higher_bits = if target_u64_pos >= 63 {
                    0
                } else {
                    mask >> (target_u64_pos + 1)
                };
                let count_lt_in_chunk = higher_bits.count_ones();

                if count_lt_in_chunk > 0 {
                    // Number of disc bits >= bit = count_in_chunk - count_lt_in_chunk
                    let count_ge_in_chunk = count_in_chunk - count_lt_in_chunk;
                    // Disc bits < bit occupy [offset + count_ge_in_chunk, offset + count_in_chunk)
                    let contribution = if count_lt_in_chunk >= 32 {
                        u32::MAX
                    } else {
                        (1u32 << count_lt_in_chunk) - 1
                    };
                    let shift = offset + count_ge_in_chunk;
                    if shift < 32 {
                        result |= contribution << shift;
                    }
                }
                break; // All following chunks are >= bit
            } else {
                break; // bit's chunk passed, all following chunks are >= bit
            }
        }

        result
    }

    /// Calculate the last discriminative bit passed by given entry in BiNode tree (max(D_path))
    ///
    /// D_path is all disc_bits passed on the path from root BiNode to this entry.
    ///
    /// # Algorithm
    ///
    /// Starting from first_disc_bit, traverse BiNode tree in disc_bit order:
    /// 1. For each disc_bit, decide to go left(0) or right(1) based on entry's sparse_key
    /// 2. If current subtree only contains this entry, stop
    /// 3. Otherwise continue, record the last disc_bit passed
    ///
    /// # Parameters
    ///
    /// - `entry_index`: Index of entry in the node
    ///
    /// # Returns
    ///
    /// - `Some(max_d_path)`: Last disc_bit passed by this entry
    /// - `None`: Node has only one entry (no disc_bits)
    pub fn compute_max_d_path(&self, entry_index: usize) -> Option<u16> {
        let disc_bits = self.discriminative_bits();
        if disc_bits.is_empty() || self.len() <= 1 {
            return None;
        }

        let target_sparse = self.sparse_partial_keys[entry_index];
        let mut max_d_path = disc_bits[0]; // At least passes first_disc_bit

        // Track entries in current subtree (using bitmask)
        // Note: when len=32, 1u32 << 32 will overflow, use wrapping or conditional handling
        let mut subtree_mask: u32 = if self.len() >= 32 {
            u32::MAX
        } else {
            (1u32 << self.len()) - 1
        }; // Initial: all entries

        for &disc_bit in &disc_bits {
            // Get sparse key mask corresponding to this disc_bit
            let sparse_mask = self.get_mask_for_bit(disc_bit);
            if sparse_mask == 0 {
                continue;
            }

            // target entry's value on this bit
            let target_bit_value = (target_sparse & sparse_mask) != 0;

            // Split current subtree into two halves
            let mut left_mask = 0u32;  // bit = 0
            let mut right_mask = 0u32; // bit = 1

            for i in 0..self.len() {
                if (subtree_mask & (1 << i)) == 0 {
                    continue; // Not in current subtree
                }
                let entry_bit = (self.sparse_partial_keys[i] & sparse_mask) != 0;
                if entry_bit {
                    right_mask |= 1 << i;
                } else {
                    left_mask |= 1 << i;
                }
            }

            // Select subtree containing target entry
            let new_subtree = if target_bit_value { right_mask } else { left_mask };

            // If new subtree only has target entry, stop
            if new_subtree.count_ones() == 1 {
                break;
            }

            // Continue traversal
            subtree_mask = new_subtree;
            max_d_path = disc_bit;
        }

        Some(max_d_path)
    }

    /// Calculate the maximum span achievable by current node through normal insert
    ///
    /// # Parameters
    ///
    /// - `parent_max_d_path`: Last disc bit passed when parent node routes to current node
    ///
    /// # Returns
    ///
    /// `last_disc_bit - parent_max_d_path`
    ///
    /// This is the range [parent_max_d_path+1, last_disc_bit] where normal insert can add disc bits
    pub fn max_span_for_normal_insert(&self, parent_max_d_path: u16) -> usize {
        let disc_bits = self.discriminative_bits();
        if disc_bits.is_empty() {
            return 0;
        }

        let last_disc_bit = disc_bits[disc_bits.len() - 1];
        if last_disc_bit <= parent_max_d_path {
            return 0;
        }

        (last_disc_bit - parent_max_d_path) as usize
    }

    /// Find the position where sparse key should be inserted (maintain ascending order)
    ///
    /// Uses SIMD optimization (when AVX2 available)
    pub fn find_insert_position(&self, sparse_key: u32) -> usize {
        crate::simd::simd_find_insert_position(
            &self.sparse_partial_keys,
            sparse_key,
            self.len() as u8,
        )
    }

    /// Calculate bits that actually distinguish entries within specified indices range (sparse key mask)
    ///
    /// Corresponds to C++'s `getRelevantBitsForRange`.
    ///
    /// # Algorithm
    ///
    /// Traverse adjacent entries, find bits that change between adjacent entries:
    /// ```text
    /// relevantBits |= (mEntries[i] & ~mEntries[i - 1])
    /// ```
    ///
    /// If a bit is constant across all entries (all 0 or all 1), it won't appear in result.
    ///
    /// # Parameters
    ///
    /// - `indices`: Entry indices to analyze (must be sorted)
    ///
    /// # Returns
    ///
    /// mask of bits in sparse key that actually distinguish these entries
    #[inline]
    pub fn get_relevant_bits_for_indices(&self, indices: &[usize]) -> u32 {
        if indices.len() <= 1 {
            return 0;
        }

        let mut relevant_bits = 0u32;
        for i in 1..indices.len() {
            let curr = self.sparse_partial_keys[indices[i]];
            let prev = self.sparse_partial_keys[indices[i - 1]];
            // Find bits set in curr but not in prev
            relevant_bits |= curr & !prev;
        }
        relevant_bits
    }

    /// Rebuild extraction_masks based on relevant_bits
    ///
    /// Map relevant bits in sparse key back to key bit positions,
    /// then rebuild extraction_masks.
    ///
    /// # Parameters
    ///
    /// - `relevant_bits`: sparse key mask returned by `get_relevant_bits_for_indices`
    ///
    /// # Returns
    ///
    /// New extraction_masks, only containing key bits corresponding to relevant_bits
    pub fn rebuild_extraction_masks_from_relevant_bits(&self, relevant_bits: u32) -> [u64; 4] {
        let mut new_masks = [0u64; 4];

        // Traverse all discriminative bits, check if they are in relevant_bits
        for disc_bit in self.discriminative_bits() {
            let sparse_mask = self.get_mask_for_bit(disc_bit);
            if (relevant_bits & sparse_mask) != 0 {
                // This bit is relevant, add to new extraction_masks
                let chunk = (disc_bit / 64) as usize;
                let bit_in_chunk = disc_bit % 64;
                let u64_bit_pos = 63 - bit_in_chunk;
                new_masks[chunk] |= 1u64 << u64_bit_pos;
            }
        }

        new_masks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create test node with specified discriminative bits
    fn make_test_node(disc_bits: &[u16]) -> PersistentHOTNode {
        let mut node = PersistentHOTNode::empty(1);
        node.extraction_masks = PersistentHOTNode::masks_from_bits(disc_bits);
        node.first_disc_bit = disc_bits.iter().copied().min().unwrap_or(u16::MAX);
        node
    }

    /// Original O(n²) implementation for verifying optimized version
    fn get_prefix_bits_mask_naive(node: &PersistentHOTNode, bit: u16) -> u32 {
        let mut mask = 0u32;
        for disc_bit in node.discriminative_bits() {
            if disc_bit < bit {
                mask |= node.get_mask_for_bit(disc_bit);
            }
        }
        mask
    }

    #[test]
    fn test_prefix_bits_mask_single_chunk() {
        // disc bits: [5, 10, 20, 30] all in chunk 0
        let node = make_test_node(&[5, 10, 20, 30]);

        // Verify various bit values
        for bit in [0, 5, 6, 10, 15, 20, 25, 30, 31, 64, 128] {
            let optimized = node.get_prefix_bits_mask(bit);
            let naive = get_prefix_bits_mask_naive(&node, bit);
            assert_eq!(
                optimized, naive,
                "Mismatch at bit={}: optimized={:#x}, naive={:#x}",
                bit, optimized, naive
            );
        }
    }

    #[test]
    fn test_prefix_bits_mask_multi_chunk() {
        // disc bits distributed across multiple chunks
        let node = make_test_node(&[10, 70, 130, 200]);

        for bit in [0, 10, 11, 70, 71, 130, 131, 200, 201, 255] {
            let optimized = node.get_prefix_bits_mask(bit);
            let naive = get_prefix_bits_mask_naive(&node, bit);
            assert_eq!(
                optimized, naive,
                "Mismatch at bit={}: optimized={:#x}, naive={:#x}",
                bit, optimized, naive
            );
        }
    }

    #[test]
    fn test_prefix_bits_mask_edge_cases() {
        // Empty node
        let empty = PersistentHOTNode::empty(1);
        assert_eq!(empty.get_prefix_bits_mask(100), 0);

        // Single disc bit
        let single = make_test_node(&[50]);
        assert_eq!(single.get_prefix_bits_mask(50), 0); // None < 50
        assert_eq!(single.get_prefix_bits_mask(51), 1); // Only one disc bit

        // Chunk boundary
        let boundary = make_test_node(&[63, 64, 127, 128]);
        for bit in [63, 64, 65, 127, 128, 129] {
            let optimized = boundary.get_prefix_bits_mask(bit);
            let naive = get_prefix_bits_mask_naive(&boundary, bit);
            assert_eq!(optimized, naive, "Mismatch at bit={}", bit);
        }
    }

    #[test]
    fn test_prefix_bits_mask_full_span() {
        // Near full span (32 bits)
        let bits: Vec<u16> = (0..32).map(|i| i * 8).collect();
        let node = make_test_node(&bits);

        for bit in [0, 8, 16, 128, 248, 255] {
            let optimized = node.get_prefix_bits_mask(bit);
            let naive = get_prefix_bits_mask_naive(&node, bit);
            assert_eq!(optimized, naive, "Mismatch at bit={}", bit);
        }
    }
}

impl PersistentHOTNode {
    /// Print BiNode tree structure of the node
    ///
    /// Output node's internal BiNode structure in readable format, including:
    /// - discriminative bits
    /// - sparse_partial_keys
    /// - children structure
    ///
    /// # Format Example
    ///
    /// ```text
    /// === Node BiNode Structure ===
    /// Height: 5, Entries: 12, Span: 11
    /// Disc Bits: [5, 12, 18, 25, 33, 41, 50, 62, 78, 95, 112]
    ///
    /// BiNode Tree:
    ///   BiNode(5)
    ///   ├─0→ BiNode(12)
    ///   │    ├─0→ entry[0]
    ///   │    └─1→ entry[1]
    ///   └─1→ BiNode(12)
    ///        ├─0→ entry[2]
    ///        └─1→ BiNode(18)
    ///             ...
    /// ```
    pub fn print_binode_structure(&self) {
        let disc_bits = self.discriminative_bits();
        let len = self.len();
        let span = self.span();

        println!("=== Node BiNode Structure ===");
        println!("Height: {}, Entries: {}, Span: {}", self.height, len, span);
        println!("Disc Bits: {:?}", disc_bits);
        println!();

        if disc_bits.is_empty() {
            println!("No BiNodes (single entry node)");
            return;
        }

        // Print sparse keys of entries
        println!("Entries and Sparse Keys:");
        for i in 0..len {
            let sparse = self.sparse_partial_keys[i];
            let child = &self.children[i];
            let child_type = match child {
                super::types::NodeRef::Real(id) if id.is_leaf() => "Leaf",
                super::types::NodeRef::Real(_) => "Node",
                super::types::NodeRef::Temp(tid) => {
                    if (*tid & 0x8000_0000_0000_0000) != 0 {
                        "TempLeaf"
                    } else {
                        "TempNode"
                    }
                }
            };
            // Print binary representation of sparse key (only show valid bits)
            let binary = if span > 0 {
                format!("{:0width$b}", sparse, width = span as usize)
            } else {
                "0".to_string()
            };
            println!("  [{:2}] sparse={} ({}) -> {}", i, binary, sparse, child_type);
        }

        println!();
        println!("BiNode Tree:");
        self.print_binode_tree_recursive(&disc_bits, 0, (1u32 << len) - 1, "  ", "");
    }

    /// Recursively print BiNode tree
    fn print_binode_tree_recursive(
        &self,
        disc_bits: &[u16],
        bit_idx: usize,
        entry_mask: u32,
        prefix: &str,
        connector: &str,
    ) {
        let len = self.len();

        // If only one entry left or no more disc bits, print entry
        let entry_count = entry_mask.count_ones();
        if entry_count == 0 {
            return;
        }
        if entry_count == 1 {
            let entry_idx = entry_mask.trailing_zeros() as usize;
            println!("{}{}entry[{}]", prefix, connector, entry_idx);
            return;
        }
        if bit_idx >= disc_bits.len() {
            // Multiple entries but no more disc bits (should not happen)
            println!("{}{}entries: {:b}", prefix, connector, entry_mask);
            return;
        }

        let disc_bit = disc_bits[bit_idx];
        let disc_mask = self.get_mask_for_bit(disc_bit);

        // Split entries into left and right subtrees
        let mut left_mask = 0u32;
        let mut right_mask = 0u32;
        for i in 0..len {
            if (entry_mask & (1 << i)) != 0 {
                if (self.sparse_partial_keys[i] & disc_mask) != 0 {
                    right_mask |= 1 << i;
                } else {
                    left_mask |= 1 << i;
                }
            }
        }

        // Print current BiNode
        println!("{}{}BiNode({})", prefix, connector, disc_bit);

        // Calculate new prefix
        let _is_last = bit_idx >= disc_bits.len() - 1;
        let new_prefix = if connector.is_empty() {
            prefix.to_string()
        } else if connector.contains("└") {
            format!("{}     ", prefix)
        } else {
            format!("{}│    ", prefix)
        };

        // Recursively print left and right subtrees
        if left_mask != 0 || right_mask != 0 {
            let left_connector = if right_mask != 0 { "├─0→ " } else { "└─0→ " };
            let right_connector = "└─1→ ";

            if left_mask != 0 {
                self.print_binode_tree_recursive(
                    disc_bits,
                    bit_idx + 1,
                    left_mask,
                    &new_prefix,
                    left_connector,
                );
            }
            if right_mask != 0 {
                self.print_binode_tree_recursive(
                    disc_bits,
                    bit_idx + 1,
                    right_mask,
                    &new_prefix,
                    right_connector,
                );
            }
        }
    }

    /// Get detailed info string of the node (for debugging)
    pub fn debug_info(&self) -> String {
        let disc_bits = self.discriminative_bits();
        format!(
            "HOTNode {{ h={}, len={}, span={}, disc_bits={:?}, first_disc={} }}",
            self.height,
            self.len(),
            self.span(),
            disc_bits,
            self.first_disc_bit
        )
    }
}
