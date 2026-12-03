//! SIMD search module
//!
//! Provides AVX2-optimized sparse partial key search with software fallback implementation.
//!
//! # Compile-time dispatch
//!
//! Uses `target_feature = "avx2"` for compile-time implementation selection, no runtime branches.
//! AVX2 is enabled by default through `.cargo/config.toml` configuration.
//!
//! # Search algorithm
//!
//! HOT uses sparse matching: `(dense & sparse) == sparse`
//!
//! Since entries are arranged in trie traversal order, take the last match.
//!
//! # SIMD optimization
//!
//! Uses AVX2 to compare 8 u32 partial keys at once:
//! 1. Broadcast dense key to ymm register
//! 2. Load 8 sparse keys
//! 3. AND operation
//! 4. Compare if equal to sparse keys
//! 5. Take last match

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::arch::x86_64::*;

// SIMD search now directly returns index (usize)
// HOT invariant guarantees non-empty nodes always have a match, caller should ensure len > 0

// ============================================================================
// AVX2 implementation (used when enabled at compile time)
// ============================================================================

/// SIMD search (AVX2 optimized version)
///
/// # Parameters
/// - `sparse_keys`: sparse partial keys array (fixed 32 elements)
/// - `dense_key`: dense partial key to search for
/// - `used_entries_mask`: bitmask identifying valid entries (single source of truth)
///
/// # Returns
/// - Matching index (last partial key match)
///
/// # Panics (debug)
/// - If mask != 0 but no match found (violates HOT invariant)
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub fn simd_search(sparse_keys: &[u32; 32], dense_key: u32, used_entries_mask: u32) -> usize {
    unsafe { simd_search_avx2(sparse_keys, dense_key, used_entries_mask) }
}

// NOTE: Before optimization, simd_search_avx2 always executed 4 AVX2 operations
// After optimization, early exit based on len (inferred from mask):
// - len <= 8:  1 AVX2 operation
// - len <= 16: 2 AVX2 operations
// - len <= 24: 3 AVX2 operations
// - len <= 32: 4 AVX2 operations

/// AVX2 optimized implementation (early exit version)
///
/// Uses `used_entries_mask` as single source of truth:
/// - Infer len from mask for early exit decisions
/// - Use mask directly for match filtering
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn simd_search_avx2(sparse_keys: &[u32; 32], dense_key: u32, used_entries_mask: u32) -> usize {
    // Fast path: empty node - return 0 (caller should ensure mask != 0)
    if used_entries_mask == 0 {
        return 0;
    }

    // Infer len from mask (for early exit decisions)
    let len = used_entries_mask.count_ones() as u8;

    // Broadcast dense_key to 8 lanes
    let dense_vec = _mm256_set1_epi32(dense_key as i32);

    let mut match_mask: u32 = 0;

    // Group 0: entries 0-7 (always processed)
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr() as *const __m256i);
        let and_result = _mm256_and_si256(dense_vec, sparse_vec);
        let cmp_result = _mm256_cmpeq_epi32(and_result, sparse_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        match_mask |= mask;
    }

    // Early exit: if len <= 8, no need to process more groups
    if len <= 8 {
        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        return 31 - match_mask.leading_zeros() as usize;
    }

    // Group 1: entries 8-15
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(8) as *const __m256i);
        let and_result = _mm256_and_si256(dense_vec, sparse_vec);
        let cmp_result = _mm256_cmpeq_epi32(and_result, sparse_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        match_mask |= mask << 8;
    }

    // Early exit: if len <= 16
    if len <= 16 {
        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        return 31 - match_mask.leading_zeros() as usize;
    }

    // Group 2: entries 16-23
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(16) as *const __m256i);
        let and_result = _mm256_and_si256(dense_vec, sparse_vec);
        let cmp_result = _mm256_cmpeq_epi32(and_result, sparse_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        match_mask |= mask << 16;
    }

    // Early exit: if len <= 24
    if len <= 24 {
        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        return 31 - match_mask.leading_zeros() as usize;
    }

    // Group 3: entries 24-31
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(24) as *const __m256i);
        let and_result = _mm256_and_si256(dense_vec, sparse_vec);
        let cmp_result = _mm256_cmpeq_epi32(and_result, sparse_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        match_mask |= mask << 24;
    }

    // Use used_entries_mask directly to filter match results
    match_mask &= used_entries_mask;

    debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
    // Take highest bit 1 (last match)
    31 - match_mask.leading_zeros() as usize
}

/// Find position where sparse_key should be inserted (maintain ascending order) - AVX2 version
///
/// Returns index of first element greater than sparse_key, or len if none are greater
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub fn simd_find_insert_position(sparse_keys: &[u32; 32], sparse_key: u32, len: u8) -> usize {
    unsafe { simd_find_insert_position_avx2(sparse_keys, sparse_key, len) }
}

/// AVX2 optimized implementation (early exit version)
///
/// Uses unsigned comparison (converted to signed comparison via XOR 0x80000000)
///
/// AVX2 lacks unsigned comparison instructions, but can be emulated by flipping sign bit:
/// - After XOR 0x80000000, unsigned order becomes signed order
/// - Example: 0x00000000 → 0x80000000 (smallest), 0xFFFFFFFF → 0x7FFFFFFF (largest)
///
/// Skips unnecessary vector operations based on len parameter
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn simd_find_insert_position_avx2(
    sparse_keys: &[u32; 32],
    sparse_key: u32,
    len: u8,
) -> usize {
    // Fast path: empty node
    if len == 0 {
        return 0;
    }

    // Constant for converting unsigned comparison to signed comparison
    let sign_bit = _mm256_set1_epi32(0x80000000u32 as i32);

    // Broadcast sparse_key and flip sign bit
    let key_vec = _mm256_xor_si256(_mm256_set1_epi32(sparse_key as i32), sign_bit);

    // Build valid bit mask
    let valid_mask: u32 = if len >= 32 {
        u32::MAX
    } else {
        (1u32 << len) - 1
    };

    let mut gt_mask: u32 = 0;

    // Group 0: entries 0-7 (always processed)
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr() as *const __m256i);
        let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
        let cmp_result = _mm256_cmpgt_epi32(sparse_xor, key_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        gt_mask |= mask;
    }

    // Early exit check: if len <= 8
    if len <= 8 {
        gt_mask &= valid_mask;
        return if gt_mask == 0 {
            len as usize
        } else {
            gt_mask.trailing_zeros() as usize
        };
    }

    // Group 1: entries 8-15
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(8) as *const __m256i);
        let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
        let cmp_result = _mm256_cmpgt_epi32(sparse_xor, key_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        gt_mask |= mask << 8;
    }

    // Early exit: if len <= 16
    if len <= 16 {
        gt_mask &= valid_mask;
        return if gt_mask == 0 {
            len as usize
        } else {
            gt_mask.trailing_zeros() as usize
        };
    }

    // Group 2: entries 16-23
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(16) as *const __m256i);
        let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
        let cmp_result = _mm256_cmpgt_epi32(sparse_xor, key_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        gt_mask |= mask << 16;
    }

    // Early exit: if len <= 24
    if len <= 24 {
        gt_mask &= valid_mask;
        return if gt_mask == 0 {
            len as usize
        } else {
            gt_mask.trailing_zeros() as usize
        };
    }

    // Group 3: entries 24-31
    {
        let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(24) as *const __m256i);
        let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
        let cmp_result = _mm256_cmpgt_epi32(sparse_xor, key_vec);
        let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
        gt_mask |= mask << 24;
    }

    // Keep only valid entries
    gt_mask &= valid_mask;

    if gt_mask == 0 {
        len as usize
    } else {
        // Take lowest bit 1 (first position greater than sparse_key)
        gt_mask.trailing_zeros() as usize
    }
}

// ============================================================================
// Software fallback implementation (used for non-AVX2 targets)
// ============================================================================

/// SIMD search (software fallback version)
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
pub fn simd_search(sparse_keys: &[u32; 32], dense_key: u32, used_entries_mask: u32) -> usize {
    simd_search_scalar(sparse_keys, dense_key, used_entries_mask)
}

/// Find position where sparse_key should be inserted (maintain ascending order) - software fallback version
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline]
pub fn simd_find_insert_position(sparse_keys: &[u32; 32], sparse_key: u32, len: u8) -> usize {
    find_insert_position_scalar(sparse_keys, sparse_key, len)
}

/// Software fallback implementation - search
///
/// Simple linear search, find last match
/// Uses `used_entries_mask` as single source of truth
#[inline]
pub fn simd_search_scalar(sparse_keys: &[u32; 32], dense_key: u32, used_entries_mask: u32) -> usize {
    if used_entries_mask == 0 {
        return 0;
    }

    let len = used_entries_mask.count_ones() as usize;
    let mut last_match: usize = 0;

    for i in 0..len {
        let sparse = sparse_keys[i];
        if (dense_key & sparse) == sparse {
            last_match = i;
        }
    }

    last_match
}

/// Software fallback implementation - insert position
#[inline]
pub fn find_insert_position_scalar(sparse_keys: &[u32; 32], sparse_key: u32, len: u8) -> usize {
    for i in 0..len as usize {
        if sparse_keys[i] > sparse_key {
            return i;
        }
    }
    len as usize
}
