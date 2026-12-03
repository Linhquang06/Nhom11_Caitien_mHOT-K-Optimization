//! Bit manipulation utility functions

/// Extract bit at specified position from byte array
///
/// # Bit Encoding
/// Uses MSB-first encoding (consistent with C++ HOT):
/// - bit 0 = bit 7 of byte 0 (MSB)
/// - bit 7 = bit 0 of byte 0 (LSB)
/// - bit 8 = bit 7 of byte 1
/// - ...
///
/// # Returns
/// - `true`: bit is 1
/// - `false`: bit is 0 (or out of key range)
#[inline]
pub fn extract_bit(key: &[u8], bit_pos: u16) -> bool {
    let byte_idx = (bit_pos / 8) as usize;
    let bit_idx = 7 - (bit_pos % 8); // MSB-first

    if byte_idx >= key.len() {
        return false; // Out of range treated as 0
    }

    (key[byte_idx] >> bit_idx) & 1 == 1
}

/// Find the first differing bit position between two keys
///
/// Corresponds to `DiscriminativeBit` calculation in C++.
///
/// # Returns
/// - `Some(bit_pos)`: First differing bit position
/// - `None`: Two keys are completely identical
pub fn find_first_differing_bit(key1: &[u8], key2: &[u8]) -> Option<u16> {
    let min_len = key1.len().min(key2.len());

    for i in 0..min_len {
        if key1[i] != key2[i] {
            let xor = key1[i] ^ key2[i];
            let bit_in_byte = xor.leading_zeros() as u16;
            return Some((i as u16) * 8 + bit_in_byte);
        }
    }

    // Check for different lengths
    if key1.len() != key2.len() {
        let longer = if key1.len() > key2.len() { key1 } else { key2 };
        for i in min_len..longer.len() {
            if longer[i] != 0 {
                let bit_in_byte = longer[i].leading_zeros() as u16;
                return Some((i as u16) * 8 + bit_in_byte);
            }
        }
    }

    None
}
