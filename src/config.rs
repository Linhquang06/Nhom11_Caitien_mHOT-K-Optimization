//! Cấu hình fanout k, chọn lúc biên dịch bằng Cargo feature.
//! Ưu tiên: k64 > k16 > mặc định (k32, bản gốc).

#[cfg(feature = "k64")]
pub const K: usize = 64;
#[cfg(all(feature = "k16", not(feature = "k64")))]
pub const K: usize = 16;
#[cfg(not(any(feature = "k16", feature = "k64")))]
pub const K: usize = 32;

/// Kiểu partial key. Span tối đa của nút là K-1 bit nên k=64 cần u64.
#[cfg(feature = "k64")]
pub type PKey = u64;
#[cfg(not(feature = "k64"))]
pub type PKey = u32;

/// Kiểu mặt nạ phần tử dùng (used_entries_mask), cần rộng ít nhất K bit.
pub type Mask = PKey;

pub const PKEY_BITS: u32 = PKey::BITS;

/// Mặt nạ khi nút đầy K phần tử.
pub const FULL_MASK: Mask = mask_for_len(K);

/// Mặt nạ dày đặc cho `len` phần tử đầu (len >= K cho mặt nạ đầy, tránh tràn dịch bit).
pub const fn mask_for_len(len: usize) -> Mask {
    if len >= K {
        Mask::MAX >> (Mask::BITS - K as u32)
    } else {
        ((1 as Mask) << len) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_and_widths_are_consistent() {
        assert!(K == 16 || K == 32 || K == 64);
        assert!(
            PKEY_BITS as usize >= K - 1,
            "span K-1 phải vừa một partial key"
        );
        assert!(Mask::BITS as usize >= K, "mask phải đủ K bit");
    }

    #[test]
    fn masks_are_correct() {
        assert_eq!(mask_for_len(0), 0);
        assert_eq!(mask_for_len(1), 1);
        assert_eq!(mask_for_len(K), FULL_MASK);
        assert_eq!(FULL_MASK.count_ones() as usize, K);
    }
}
