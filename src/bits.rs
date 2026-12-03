//! Bit manipulation helper functions
//!
//! Provides PEXT/PDEP operations for:
//! - Search: extract discriminative bits from U256 key → dense partial key (PEXT)
//! - Insert: expand existing sparse partial keys (PDEP)
//! - Delete: compress sparse partial keys (PEXT)
//!
//! BMI2 support through compile-time feature detection. Use `-C target-feature=+bmi2` or
//! `-C target-cpu=native` to enable hardware acceleration.

// ============================================================================
// PEXT - Parallel Bits Extract
// ============================================================================

/// 64-bit PEXT - Parallel Bits Extract
///
/// Extract bits from source at positions specified by mask, compressed to lower bits of result.
///
/// # Example
/// ```
/// use persistent_hot::pext64;
/// // mask = 0b1010, source = 0b1111
/// // Extract bit 1 and bit 3, result = 0b11
/// assert_eq!(pext64(0b1111, 0b1010), 0b11);
/// ```
#[inline]
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
pub fn pext64(source: u64, mask: u64) -> u64 {
    // BMI2 guaranteed at compile time
    unsafe { std::arch::x86_64::_pext_u64(source, mask) }
}

#[inline]
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
pub fn pext64(source: u64, mask: u64) -> u64 {
    pext64_soft(source, mask)
}

/// 32-bit PEXT
#[inline]
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
pub fn pext32(source: u32, mask: u32) -> u32 {
    unsafe { std::arch::x86_64::_pext_u32(source, mask) }
}

#[inline]
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
pub fn pext32(source: u32, mask: u32) -> u32 {
    pext32_soft(source, mask)
}

/// 64-bit PEXT software implementation
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn pext64_soft(mut source: u64, mut mask: u64) -> u64 {
    let mut result = 0u64;
    let mut result_bit = 0;
    while mask != 0 {
        if mask & 1 != 0 {
            if source & 1 != 0 {
                result |= 1 << result_bit;
            }
            result_bit += 1;
        }
        source >>= 1;
        mask >>= 1;
    }
    result
}

/// 32-bit PEXT software implementation
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn pext32_soft(source: u32, mask: u32) -> u32 {
    pext64_soft(source as u64, mask as u64) as u32
}

// ============================================================================
// PDEP - Parallel Bits Deposit
// ============================================================================

/// 64-bit PDEP - Parallel Bits Deposit
///
/// Scatter lower bits of source to positions specified by mask.
///
/// # Example
/// ```
/// use persistent_hot::pdep64;
/// // source = 0b11, mask = 0b1010
/// // Deposit bit 0 and bit 1 to positions 1 and 3, result = 0b1010
/// assert_eq!(pdep64(0b11, 0b1010), 0b1010);
/// ```
#[inline]
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
pub fn pdep64(source: u64, mask: u64) -> u64 {
    unsafe { std::arch::x86_64::_pdep_u64(source, mask) }
}

#[inline]
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
pub fn pdep64(source: u64, mask: u64) -> u64 {
    pdep64_soft(source, mask)
}

/// 32-bit PDEP
#[inline]
#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
pub fn pdep32(source: u32, mask: u32) -> u32 {
    unsafe { std::arch::x86_64::_pdep_u32(source, mask) }
}

#[inline]
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
pub fn pdep32(source: u32, mask: u32) -> u32 {
    pdep32_soft(source, mask)
}

/// 64-bit PDEP software implementation
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn pdep64_soft(mut source: u64, mut mask: u64) -> u64 {
    let mut result = 0u64;
    let mut dst_bit = 1u64;
    while mask != 0 {
        if mask & 1 != 0 {
            if source & 1 != 0 {
                result |= dst_bit;
            }
            source >>= 1;
        }
        mask >>= 1;
        dst_bit <<= 1;
    }
    result
}

/// 32-bit PDEP software implementation
#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn pdep32_soft(source: u32, mask: u32) -> u32 {
    pdep64_soft(source as u64, mask as u64) as u32
}

// Width-independent helpers used by configurable HOT nodes.
#[cfg(feature = "k64")]
#[inline]
pub fn pext_key(source: crate::config::PKey, mask: crate::config::Mask) -> crate::config::PKey {
    pext64(source, mask)
}

#[cfg(not(feature = "k64"))]
#[inline]
pub fn pext_key(source: crate::config::PKey, mask: crate::config::Mask) -> crate::config::PKey {
    pext32(source, mask)
}

#[cfg(feature = "k64")]
#[inline]
pub fn pdep_key(source: crate::config::PKey, mask: crate::config::Mask) -> crate::config::PKey {
    pdep64(source, mask)
}

#[cfg(not(feature = "k64"))]
#[inline]
pub fn pdep_key(source: crate::config::PKey, mask: crate::config::Mask) -> crate::config::PKey {
    pdep32(source, mask)
}
