//! Scalar search for configurable HOT fanout.

use crate::config::{Mask, PKey, K};

/// Find the last valid sparse key matching (dense & sparse) == sparse.
#[inline]
pub fn simd_search(sparse_keys: &[PKey; K], dense_key: PKey, used_entries_mask: Mask) -> usize {
    if used_entries_mask == 0 {
        return 0;
    }

    let len = used_entries_mask.count_ones() as usize;
    let mut last_match = 0;

    for (i, &sparse) in sparse_keys.iter().take(len).enumerate() {
        if (dense_key & sparse) == sparse {
            last_match = i;
        }
    }

    debug_assert!(
        (dense_key & sparse_keys[last_match]) == sparse_keys[last_match],
        "HOT invariant violated: no matching entry"
    );

    last_match
}

/// Find the first position whose key is greater than sparse_key.
#[inline]
pub fn simd_find_insert_position(sparse_keys: &[PKey; K], sparse_key: PKey, len: u8) -> usize {
    find_insert_position_scalar(sparse_keys, sparse_key, len)
}

#[inline]
pub fn simd_search_scalar(
    sparse_keys: &[PKey; K],
    dense_key: PKey,
    used_entries_mask: Mask,
) -> usize {
    simd_search(sparse_keys, dense_key, used_entries_mask)
}

#[inline]
pub fn find_insert_position_scalar(sparse_keys: &[PKey; K], sparse_key: PKey, len: u8) -> usize {
    for i in 0..(len as usize) {
        if sparse_keys[i] > sparse_key {
            return i;
        }
    }
    len as usize
}
