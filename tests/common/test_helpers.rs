//! Test Helper Functions
//!
//! Corresponds to C++ PartialKeyMappingTestHelper

use std::collections::BTreeSet;

/// Create 256-byte array with specified bits set
///
/// Corresponds to C++ getRawBytesWithBitsSet
///
/// # Bit ordering convention (MSB-first)
/// - bit 0 = key[0] MSB (0x80)
/// - bit 7 = key[0] LSB (0x01)
/// - bit 8 = key[1] MSB (0x80)
pub fn get_raw_bytes_with_bits_set(bits: &[u16]) -> [u8; 256] {
    let mut raw_bytes = [0u8; 256];
    for &bit_pos in bits {
        let byte_index = (bit_pos / 8) as usize;
        let bit_in_byte = bit_pos % 8;
        // MSB-first: bit 0 in byte = 0x80, bit 7 in byte = 0x01
        let extraction_byte = 0x80u8 >> bit_in_byte;
        if byte_index < 256 {
            raw_bytes[byte_index] |= extraction_byte;
        }
    }
    raw_bytes
}

/// Create array with only a single bit set
///
/// Corresponds to C++ getRawBytesWithSingleBitSet
pub fn get_raw_bytes_with_single_bit_set(bit: u16) -> [u8; 256] {
    get_raw_bytes_with_bits_set(&[bit])
}

/// Get byte index for bit
#[inline]
#[allow(dead_code)]
pub fn get_byte_index(bit: u16) -> usize {
    (bit / 8) as usize
}

/// Get extraction mask for bit within byte (MSB-first)
#[inline]
pub fn get_extraction_byte(bit: u16) -> u8 {
    let bit_in_byte = bit % 8;
    0x80u8 >> bit_in_byte
}

/// Invert byte array
#[allow(dead_code)]
pub fn invert_bytes(bytes: &[u8; 256]) -> [u8; 256] {
    let mut inverted = [0u8; 256];
    for i in 0..256 {
        inverted[i] = !bytes[i];
    }
    inverted
}

/// Generic validation suite
///
/// Corresponds to C++ checkExtractionInformationOnExpectedBits
/// Verify correctness of node extraction masks
///
/// # Validation items
/// 1. All-zero input -> extraction result is 0
/// 2. Correct number of bits
/// 3. Correct set of discriminative bits
/// 4. All-ones input -> extraction result is all_bits_set
/// 5. Only extraction bits set -> extraction result is all_bits_set
/// 6. All except extraction bits set -> extraction result is 0
/// 7. Set each bit individually -> correct extraction
#[allow(dead_code)]
pub fn check_extraction_information(
    extract_fn: impl Fn(&[u8; 256]) -> u32,
    get_mask_for_bit_fn: impl Fn(u16) -> u32,
    expected_bits: &[u16],
) {
    let expected_bits_set: BTreeSet<u16> = expected_bits.iter().copied().collect();
    let num_bits = expected_bits_set.len();

    // 1. All-zero input -> extraction result is 0
    let all_zeros = [0u8; 256];
    let zero_mask = extract_fn(&all_zeros);
    assert_eq!(zero_mask, 0, "Zero input should extract to 0");

    // 2 & 3. Bit count verification done by caller

    // 4. All-ones input -> extraction result is all_bits_set
    let all_bits_set = if num_bits >= 32 {
        u32::MAX
    } else {
        (1u32 << num_bits) - 1
    };
    let all_ones = [0xFFu8; 256];
    let all_ones_mask = extract_fn(&all_ones);
    assert_eq!(
        all_ones_mask, all_bits_set,
        "All ones input should extract to all bits set"
    );

    // 5. Only extraction bits set -> extraction result is all_bits_set
    let only_extraction_bits = get_raw_bytes_with_bits_set(expected_bits);
    let extraction_mask = extract_fn(&only_extraction_bits);
    assert_eq!(
        extraction_mask, all_bits_set,
        "Only extraction bits set should extract to all bits set"
    );

    // 6. All except extraction bits set -> extraction result is 0
    let all_except_extraction = invert_bytes(&only_extraction_bits);
    let except_mask = extract_fn(&all_except_extraction);
    assert_eq!(
        except_mask, 0,
        "All bits except extraction bits should extract to 0"
    );

    // 7. Set each bit individually -> correct extraction
    let mut extracted_mask = 0u32;
    for &bit_pos in expected_bits {
        let single_bit_bytes = get_raw_bytes_with_single_bit_set(bit_pos);
        let single_extracted = extract_fn(&single_bit_bytes);

        // Should have exactly one bit set
        assert_eq!(
            single_extracted.count_ones(),
            1,
            "Single bit {} should extract to exactly one bit",
            bit_pos
        );

        // Should not overlap with previously extracted bits
        assert_eq!(
            single_extracted & extracted_mask,
            0,
            "Bit {} should not overlap with previously extracted bits",
            bit_pos
        );

        // Verify getMaskFor consistency
        let mask_for_bit = get_mask_for_bit_fn(bit_pos);
        assert_eq!(
            single_extracted, mask_for_bit,
            "Extracted mask for bit {} should match getMaskFor",
            bit_pos
        );

        extracted_mask |= single_extracted;
    }

    assert_eq!(
        extracted_mask, all_bits_set,
        "All extracted bits should cover all bits set"
    );
}

/// Calculate popcount
#[inline]
#[allow(dead_code)]
pub fn popcount(x: u32) -> u32 {
    x.count_ones()
}

/// Deterministic random number generator (for reproducible tests)
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generate next random u64
    pub fn next_u64(&mut self) -> u64 {
        // xorshift64
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// Generate random number in range [min, max)
    #[allow(dead_code)]
    pub fn next_range(&mut self, min: u64, max: u64) -> u64 {
        min + (self.next_u64() % (max - min))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_raw_bytes_with_bits_set() {
        // bit 0 = key[0] MSB
        let bytes = get_raw_bytes_with_single_bit_set(0);
        assert_eq!(bytes[0], 0x80);

        // bit 7 = key[0] LSB
        let bytes = get_raw_bytes_with_single_bit_set(7);
        assert_eq!(bytes[0], 0x01);

        // bit 8 = key[1] MSB
        let bytes = get_raw_bytes_with_single_bit_set(8);
        assert_eq!(bytes[1], 0x80);

        // Multiple bits
        let bytes = get_raw_bytes_with_bits_set(&[0, 7, 8]);
        assert_eq!(bytes[0], 0x81); // bit 0 and bit 7
        assert_eq!(bytes[1], 0x80); // bit 8
    }

    #[test]
    fn test_extraction_byte() {
        assert_eq!(get_extraction_byte(0), 0x80);
        assert_eq!(get_extraction_byte(1), 0x40);
        assert_eq!(get_extraction_byte(7), 0x01);
        assert_eq!(get_extraction_byte(8), 0x80);
    }

    #[test]
    fn test_deterministic_rng() {
        let mut rng1 = DeterministicRng::new(12345);
        let mut rng2 = DeterministicRng::new(12345);

        for _ in 0..100 {
            assert_eq!(rng1.next_u64(), rng2.next_u64());
        }
    }
}
