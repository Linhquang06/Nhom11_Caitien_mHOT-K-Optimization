//! SIMD search module for configurable HOT fanout (K=16, K=32, K=64).
//!
//! Provides AVX-512F acceleration (with AVX2 and scalar fallbacks) for:
//! - `simd_search`: find the last valid sparse partial key matching `(dense & sparse) == sparse`
//! - `simd_find_insert_position`: find the first position whose sparse key > `sparse_key`
//!
//! For `k64` (`PKey = u64`, `K = 64`), AVX-512F processes 8 `u64` keys per 512-bit ZMM
//! register using `_mm512_testn_epi64_mask` (`VPTESTNMQ`, checking `(!dense & sparse) == 0`)
//! and `_mm512_cmpgt_epu64_mask` (`VPCMPUQ`) with early exit based on `used_entries_mask` / `len`.

use crate::config::{Mask, PKey, K};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Return the active SIMD backend name used by `simd_search` / `simd_find_insert_position`.
#[inline]
pub fn simd_backend_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        return "AVX-512F (compile-time)";
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            return "AVX-512F (runtime)";
        }
        #[cfg(target_feature = "avx2")]
        {
            return "AVX2 (compile-time)";
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                return "AVX2 (runtime)";
            }
            return "Scalar";
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        "Scalar"
    }
}

/// Find the last valid sparse key matching `(dense_key & sparse) == sparse`.
#[inline]
pub fn simd_search(sparse_keys: &[PKey; K], dense_key: PKey, used_entries_mask: Mask) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        // SAFETY: target_feature = "avx512f" is enabled at compile time.
        unsafe { simd_search_avx512(sparse_keys, dense_key, used_entries_mask) }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPU support for avx512f verified at runtime.
            return unsafe { simd_search_avx512(sparse_keys, dense_key, used_entries_mask) };
        }
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: target_feature = "avx2" is enabled at compile time.
            unsafe { simd_search_avx2(sparse_keys, dense_key, used_entries_mask) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: CPU support for avx2 verified at runtime.
                return unsafe { simd_search_avx2(sparse_keys, dense_key, used_entries_mask) };
            }
            simd_search_scalar(sparse_keys, dense_key, used_entries_mask)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        simd_search_scalar(sparse_keys, dense_key, used_entries_mask)
    }
}

/// Find the first position in `0..len` whose key is strictly greater than `sparse_key`.
#[inline]
pub fn simd_find_insert_position(sparse_keys: &[PKey; K], sparse_key: PKey, len: u8) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        // SAFETY: target_feature = "avx512f" is enabled at compile time.
        unsafe { simd_find_insert_position_avx512(sparse_keys, sparse_key, len) }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: CPU support for avx512f verified at runtime.
            return unsafe { simd_find_insert_position_avx512(sparse_keys, sparse_key, len) };
        }
        #[cfg(target_feature = "avx2")]
        {
            // SAFETY: target_feature = "avx2" is enabled at compile time.
            unsafe { simd_find_insert_position_avx2(sparse_keys, sparse_key, len) }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: CPU support for avx2 verified at runtime.
                return unsafe { simd_find_insert_position_avx2(sparse_keys, sparse_key, len) };
            }
            find_insert_position_scalar(sparse_keys, sparse_key, len)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        find_insert_position_scalar(sparse_keys, sparse_key, len)
    }
}

// ============================================================================
// AVX-512F Implementation (8 x u64 lanes for K=64; 16 x u32 lanes for K=16/32)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn simd_search_avx512(
    sparse_keys: &[PKey; K],
    dense_key: PKey,
    used_entries_mask: Mask,
) -> usize {
    if used_entries_mask == 0 {
        return 0;
    }

    #[cfg(feature = "k64")]
    {
        // (dense & sparse) == sparse  <=>  (!dense & sparse) == 0
        let not_dense_vec = _mm512_set1_epi64((!dense_key) as i64);
        let mut match_mask: u64 = 0;
        let mut remaining = used_entries_mask;

        for group in 0..(K / 8) {
            let offset = group * 8;
            let sparse_vec =
                core::ptr::read_unaligned(sparse_keys.as_ptr().add(offset) as *const __m512i);
            let m = _mm512_testn_epi64_mask(not_dense_vec, sparse_vec) as u64;
            match_mask |= m << offset;
            remaining >>= 8;
            if remaining == 0 {
                break;
            }
        }

        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        if match_mask == 0 {
            0
        } else {
            (u64::BITS - 1 - match_mask.leading_zeros()) as usize
        }
    }

    #[cfg(not(feature = "k64"))]
    {
        let not_dense_vec = _mm512_set1_epi32((!dense_key) as i32);
        let mut match_mask: u32 = 0;
        let mut remaining = used_entries_mask;

        for group in 0..(K / 16) {
            let offset = group * 16;
            let sparse_vec =
                core::ptr::read_unaligned(sparse_keys.as_ptr().add(offset) as *const __m512i);
            let m = _mm512_testn_epi32_mask(not_dense_vec, sparse_vec) as u32;
            match_mask |= m << offset;
            remaining >>= 16;
            if remaining == 0 {
                break;
            }
        }

        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        if match_mask == 0 {
            0
        } else {
            (u32::BITS - 1 - match_mask.leading_zeros()) as usize
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn simd_find_insert_position_avx512(
    sparse_keys: &[PKey; K],
    sparse_key: PKey,
    len: u8,
) -> usize {
    let len = (len as usize).min(K);
    if len == 0 {
        return 0;
    }

    #[cfg(feature = "k64")]
    {
        let key_vec = _mm512_set1_epi64(sparse_key as i64);
        for group in 0..(K / 8) {
            let base = group * 8;
            if base >= len {
                break;
            }
            let sparse_vec =
                core::ptr::read_unaligned(sparse_keys.as_ptr().add(base) as *const __m512i);
            let cmp_mask = _mm512_cmpgt_epu64_mask(sparse_vec, key_vec);
            let rem = len - base;
            let valid_mask: u8 = if rem >= 8 { 0xFF } else { (1u8 << rem) - 1 };
            let gt_mask = cmp_mask & valid_mask;
            if gt_mask != 0 {
                return base + gt_mask.trailing_zeros() as usize;
            }
        }
        len
    }

    #[cfg(not(feature = "k64"))]
    {
        let key_vec = _mm512_set1_epi32(sparse_key as i32);
        for group in 0..(K / 16) {
            let base = group * 16;
            if base >= len {
                break;
            }
            let sparse_vec =
                core::ptr::read_unaligned(sparse_keys.as_ptr().add(base) as *const __m512i);
            let cmp_mask = _mm512_cmpgt_epu32_mask(sparse_vec, key_vec);
            let rem = len - base;
            let valid_mask: u16 = if rem >= 16 {
                u16::MAX
            } else {
                (1u16 << rem) - 1
            };
            let gt_mask = cmp_mask & valid_mask;
            if gt_mask != 0 {
                return base + gt_mask.trailing_zeros() as usize;
            }
        }
        len
    }
}

// ============================================================================
// AVX2 Implementation (4 x u64 lanes for K=64; 8 x u32 lanes for K=16/32)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline]
unsafe fn simd_search_avx2(
    sparse_keys: &[PKey; K],
    dense_key: PKey,
    used_entries_mask: Mask,
) -> usize {
    if used_entries_mask == 0 {
        return 0;
    }

    #[cfg(feature = "k64")]
    {
        let dense_vec = _mm256_set1_epi64x(dense_key as i64);
        let mut match_mask: u64 = 0;
        let mut remaining = used_entries_mask;

        for group in 0..(K / 4) {
            let offset = group * 4;
            let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(offset) as *const __m256i);
            let and_result = _mm256_and_si256(dense_vec, sparse_vec);
            let cmp_result = _mm256_cmpeq_epi64(and_result, sparse_vec);
            let m = _mm256_movemask_pd(_mm256_castsi256_pd(cmp_result)) as u64;
            match_mask |= m << offset;
            remaining >>= 4;
            if remaining == 0 {
                break;
            }
        }

        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        if match_mask == 0 {
            0
        } else {
            (u64::BITS - 1 - match_mask.leading_zeros()) as usize
        }
    }

    #[cfg(not(feature = "k64"))]
    {
        let dense_vec = _mm256_set1_epi32(dense_key as i32);
        let mut match_mask: u32 = 0;
        let mut remaining = used_entries_mask;

        for group in 0..(K / 8) {
            let offset = group * 8;
            let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(offset) as *const __m256i);
            let and_result = _mm256_and_si256(dense_vec, sparse_vec);
            let cmp_result = _mm256_cmpeq_epi32(and_result, sparse_vec);
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u32;
            match_mask |= m << offset;
            remaining >>= 8;
            if remaining == 0 {
                break;
            }
        }

        match_mask &= used_entries_mask;
        debug_assert!(match_mask != 0, "HOT invariant violated: no matching entry");
        if match_mask == 0 {
            0
        } else {
            (u32::BITS - 1 - match_mask.leading_zeros()) as usize
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline]
unsafe fn simd_find_insert_position_avx2(
    sparse_keys: &[PKey; K],
    sparse_key: PKey,
    len: u8,
) -> usize {
    let len = (len as usize).min(K);
    if len == 0 {
        return 0;
    }

    #[cfg(feature = "k64")]
    {
        let sign_bit = _mm256_set1_epi64x(i64::MIN);
        let key_vec = _mm256_xor_si256(_mm256_set1_epi64x(sparse_key as i64), sign_bit);
        for group in 0..(K / 4) {
            let base = group * 4;
            if base >= len {
                break;
            }
            let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(base) as *const __m256i);
            let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
            let cmp_result = _mm256_cmpgt_epi64(sparse_xor, key_vec);
            let cmp_mask = _mm256_movemask_pd(_mm256_castsi256_pd(cmp_result)) as u8;
            let rem = len - base;
            let valid_mask: u8 = if rem >= 4 { 0x0F } else { (1u8 << rem) - 1 };
            let gt_mask = cmp_mask & valid_mask;
            if gt_mask != 0 {
                return base + gt_mask.trailing_zeros() as usize;
            }
        }
        len
    }

    #[cfg(not(feature = "k64"))]
    {
        let sign_bit = _mm256_set1_epi32(i32::MIN);
        let key_vec = _mm256_xor_si256(_mm256_set1_epi32(sparse_key as i32), sign_bit);
        for group in 0..(K / 8) {
            let base = group * 8;
            if base >= len {
                break;
            }
            let sparse_vec = _mm256_loadu_si256(sparse_keys.as_ptr().add(base) as *const __m256i);
            let sparse_xor = _mm256_xor_si256(sparse_vec, sign_bit);
            let cmp_result = _mm256_cmpgt_epi32(sparse_xor, key_vec);
            let cmp_mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp_result)) as u8;
            let rem = len - base;
            let valid_mask: u8 = if rem >= 8 { 0xFF } else { (1u8 << rem) - 1 };
            let gt_mask = cmp_mask & valid_mask;
            if gt_mask != 0 {
                return base + gt_mask.trailing_zeros() as usize;
            }
        }
        len
    }
}

// ============================================================================
// Scalar Reference Implementation
// ============================================================================

/// Scalar reference search: finds the last valid sparse key matching `(dense_key & sparse) == sparse`.
#[inline]
pub fn simd_search_scalar(
    sparse_keys: &[PKey; K],
    dense_key: PKey,
    used_entries_mask: Mask,
) -> usize {
    if used_entries_mask == 0 {
        return 0;
    }

    let mut last_match = 0;
    let mut remaining = used_entries_mask;
    while remaining != 0 {
        let i = remaining.trailing_zeros() as usize;
        let sparse = sparse_keys[i];
        if (dense_key & sparse) == sparse {
            last_match = i;
        }
        remaining &= remaining - 1;
    }
    last_match
}

/// Scalar reference insert position: finds the first index in `0..len` with `sparse_keys[i] > sparse_key`.
#[inline]
pub fn find_insert_position_scalar(sparse_keys: &[PKey; K], sparse_key: PKey, len: u8) -> usize {
    let len = (len as usize).min(K);
    for i in 0..len {
        if sparse_keys[i] > sparse_key {
            return i;
        }
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::mask_for_len;

    #[test]
    fn test_simd_search_matches_scalar_across_all_lengths() {
        let mut keys = [0 as PKey; K];
        for i in 0..K {
            // Mix low and high bits (including bit 63 under k64)
            keys[i] = if i == 0 {
                0
            } else {
                ((i as PKey) << 1) | ((i as PKey & 1) << (PKey::BITS - 1))
            };
        }

        assert_eq!(simd_search(&keys, 0, 0), 0);

        for len in 1..=K {
            let mask = mask_for_len(len);
            for probe_idx in [0, len / 3, len / 2, len - 1] {
                let dense = keys[probe_idx];
                let expected = simd_search_scalar(&keys, dense, mask);
                let actual = simd_search(&keys, dense, mask);
                assert_eq!(
                    actual, expected,
                    "simd_search mismatch at len={}, probe_idx={}",
                    len, probe_idx
                );
            }

            // Dense key with all bits set matches the last valid entry
            let all_ones = !0 as PKey;
            assert_eq!(
                simd_search(&keys, all_ones, mask),
                simd_search_scalar(&keys, all_ones, mask)
            );
        }
    }

    #[test]
    fn test_simd_search_randomized_differential() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for _ in 0..500 {
            let len = (next_u64() as usize % K) + 1;
            let mask = mask_for_len(len);
            let mut keys = [0 as PKey; K];
            keys[0] = 0; // HOT invariant: at least one matching sparse key
            for i in 1..len {
                keys[i] = next_u64() as PKey;
            }
            let dense = next_u64() as PKey;
            assert_eq!(
                simd_search(&keys, dense, mask),
                simd_search_scalar(&keys, dense, mask)
            );

            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    let avx2_res = unsafe { simd_search_avx2(&keys, dense, mask) };
                    assert_eq!(avx2_res, simd_search_scalar(&keys, dense, mask));
                }
                if std::is_x86_feature_detected!("avx512f") {
                    let avx512_res = unsafe { simd_search_avx512(&keys, dense, mask) };
                    assert_eq!(avx512_res, simd_search_scalar(&keys, dense, mask));
                }
            }
        }
    }

    #[test]
    fn test_simd_find_insert_position_matches_scalar() {
        let mut keys = [0 as PKey; K];
        for i in 0..K {
            keys[i] = (i as PKey).wrapping_mul(0x0100_0001) + 10;
        }
        // Ensure high-bit unsigned comparison works (values >= 2^63 for k64, >= 2^31 for k32)
        if K >= 4 {
            keys[K - 2] = (!0 as PKey) - 10;
            keys[K - 1] = !0 as PKey;
        }

        assert_eq!(simd_find_insert_position(&keys, 0, 0), 0);

        for len in 1..=K {
            let probes = [
                0 as PKey,
                5,
                keys[0],
                keys[len / 2],
                keys[len / 2].saturating_add(1),
                keys[len - 1],
                !0 as PKey,
            ];
            for &probe in &probes {
                let expected = find_insert_position_scalar(&keys, probe, len as u8);
                let actual = simd_find_insert_position(&keys, probe, len as u8);
                assert_eq!(
                    actual, expected,
                    "find_insert_position mismatch at len={}, probe={}",
                    len, probe
                );

                #[cfg(target_arch = "x86_64")]
                {
                    if std::is_x86_feature_detected!("avx2") {
                        let avx2_res =
                            unsafe { simd_find_insert_position_avx2(&keys, probe, len as u8) };
                        assert_eq!(avx2_res, expected);
                    }
                    if std::is_x86_feature_detected!("avx512f") {
                        let avx512_res =
                            unsafe { simd_find_insert_position_avx512(&keys, probe, len as u8) };
                        assert_eq!(avx512_res, expected);
                    }
                }
            }
        }
    }
}
