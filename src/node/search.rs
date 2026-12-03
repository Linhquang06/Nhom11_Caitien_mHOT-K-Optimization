//! Search operations

use super::core::PersistentHOTNode;
use super::types::SearchResult;
use crate::bits::pext64;
use crate::config::PKey;
use crate::simd::simd_search;

impl PersistentHOTNode {
    // ========================================================================
    // Dense Key Extraction (4×PEXT)
    // ========================================================================

    /// Extract dense partial key from U256 key
    ///
    /// Uses 4 PEXT operations, processing 64 bits each time
    #[inline]
    pub fn extract_dense_partial_key(&self, key: &[u8; 32]) -> PKey {
        let mut dense_key: PKey = 0;
        let mut bit_offset = 0u32;

        for (i, &mask) in self.extraction_masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }

            // Load corresponding 8 bytes (big-endian)
            let start = i * 8;
            let key_chunk = u64::from_be_bytes(key[start..start + 8].try_into().unwrap());

            // PEXT to extract bits in this section
            let extracted = pext64(key_chunk, mask);
            let bits_count = mask.count_ones();

            // Merge into dense_key
            dense_key |= (extracted as PKey) << bit_offset;
            bit_offset += bits_count;
        }

        dense_key
    }

    // ========================================================================
    // Search
    // ========================================================================

    /// Search for matching entry
    ///
    /// Uses sparse partial key matching logic: `(dense & sparse) == sparse`
    pub fn search(&self, key: &[u8; 32]) -> SearchResult {
        let dense_key = self.extract_dense_partial_key(key);
        self.search_with_dense_key(dense_key)
    }

    /// Search using pre-calculated dense key (SIMD optimized)
    ///
    /// Returns SearchResult { index, dense_key }, where index is the last
    /// position with partial key match. Whether it's a true "Found" depends on
    /// subsequent full-key comparison.
    ///
    /// Directly passes `used_entries_mask` to SIMD search (single source of truth).
    #[inline]
    pub fn search_with_dense_key(&self, dense_key: PKey) -> SearchResult {
        if self.used_entries_mask == 0 {
            return SearchResult {
                index: 0,
                dense_key,
            };
        }
        let index = simd_search(&self.sparse_partial_keys, dense_key, self.used_entries_mask);
        SearchResult { index, dense_key }
    }
}
