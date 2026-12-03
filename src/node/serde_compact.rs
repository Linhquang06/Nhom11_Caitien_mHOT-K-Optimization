//! Compact serialization: compress sparse_partial_keys based on span
//!
//! Optimization strategy:
//! - span <= 8: 1 byte per key (u8)
//! - span <= 16: 2 bytes per key (u16 LE)
//! - span > 16: 4 bytes per key (u32 LE)
//!
//! During deserialization, span is inferred from extraction_masks.

use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

use super::core::PersistentHOTNode;
use super::types::NodeRef;

/// Compress sparse keys to byte array based on span
fn pack_sparse_keys(keys: &[u32], span: u32) -> Vec<u8> {
    if span <= 8 {
        // 1 byte per key
        keys.iter().map(|&k| k as u8).collect()
    } else if span <= 16 {
        // 2 bytes per key (LE)
        let mut bytes = Vec::with_capacity(keys.len() * 2);
        for &k in keys {
            bytes.extend_from_slice(&(k as u16).to_le_bytes());
        }
        bytes
    } else {
        // 4 bytes per key (LE)
        let mut bytes = Vec::with_capacity(keys.len() * 4);
        for &k in keys {
            bytes.extend_from_slice(&k.to_le_bytes());
        }
        bytes
    }
}

/// Decompress sparse keys from byte array based on span
fn unpack_sparse_keys(bytes: &[u8], span: u32) -> Vec<u32> {
    if span <= 8 {
        // 1 byte per key
        bytes.iter().map(|&b| b as u32).collect()
    } else if span <= 16 {
        // 2 bytes per key (LE)
        bytes
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]) as u32)
            .collect()
    } else {
        // 4 bytes per key (LE)
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }
}

/// Calculate span from extraction_masks
#[inline]
fn compute_span(masks: &[u64; 4]) -> u32 {
    masks.iter().map(|m| m.count_ones()).sum()
}

impl Serialize for PersistentHOTNode {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let len = self.len();
        let span = compute_span(&self.extraction_masks);
        let packed_keys = pack_sparse_keys(&self.sparse_partial_keys[..len], span);

        let mut state = serializer.serialize_struct("PersistentHOTNode", 5)?;
        state.serialize_field("height", &self.height)?;
        state.serialize_field("extraction_masks", &self.extraction_masks)?;
        // Serialize as Vec<u8>, decompress based on span during deserialization
        state.serialize_field("sparse_partial_keys", &packed_keys)?;
        state.serialize_field("children", &self.children[..len])?;
        // child_leaf_count: only serialize valid len elements
        state.serialize_field("child_leaf_count", &self.child_leaf_count[..len])?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for PersistentHOTNode {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct NodeVisitor;

        impl<'de> Visitor<'de> for NodeVisitor {
            type Value = PersistentHOTNode;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("struct PersistentHOTNode")
            }

            fn visit_seq<V>(self, mut seq: V) -> Result<PersistentHOTNode, V::Error>
            where
                V: SeqAccess<'de>,
            {
                let height: u8 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let extraction_masks: [u64; 4] = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;

                // Calculate span from extraction_masks for decompressing sparse keys
                let span = compute_span(&extraction_masks);

                // sparse_partial_keys now serialized as Vec<u8> (compressed format)
                let packed_keys: Vec<u8> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                let keys_vec = unpack_sparse_keys(&packed_keys, span);

                let children_vec: Vec<NodeRef> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(3, &self))?;

                // child_leaf_count: deserialize Vec<u32>
                let child_leaf_count_vec: Vec<u32> = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(4, &self))?;

                let mut sparse_partial_keys = [0u32; 32];
                for (i, &k) in keys_vec.iter().enumerate().take(32) {
                    sparse_partial_keys[i] = k;
                }

                let len = children_vec.len();
                let mut children = [NodeRef::default(); 32];
                for (i, child) in children_vec.into_iter().enumerate().take(32) {
                    children[i] = child;
                }

                let used_entries_mask = if len == 0 {
                    0
                } else if len >= 32 {
                    u32::MAX
                } else {
                    (1u32 << len) - 1
                };

                // child_leaf_count: fill from Vec to fixed array
                let mut child_leaf_count = [0u32; 32];
                for (i, &count) in child_leaf_count_vec.iter().enumerate().take(32) {
                    child_leaf_count[i] = count;
                }

                Ok(PersistentHOTNode {
                    height,
                    first_disc_bit: PersistentHOTNode::compute_first_disc_bit(&extraction_masks),
                    used_entries_mask,
                    extraction_masks,
                    sparse_partial_keys,
                    children,
                    child_leaf_count,
                })
            }
        }

        const FIELDS: &[&str] = &[
            "height",
            "extraction_masks",
            "sparse_partial_keys",
            "children",
            "child_leaf_count",
        ];
        deserializer.deserialize_struct("PersistentHOTNode", FIELDS, NodeVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::types::{bincode_config, NodeId};
    use bincode::Options;

    #[test]
    fn test_compact_roundtrip() {
        for len in [1, 2, 4, 8, 16, 24, 32] {
            let mut node = PersistentHOTNode::empty(1);
            node.extraction_masks = [0x0102030405060708u64, 0x1112131415161718, 0, 0];
            for i in 0..len {
                let fake_id = NodeId::leaf(0, &[i as u8; 32]);
                node.push_entry((i * 100) as u32, NodeRef::Real(fake_id));
                // Set child_leaf_count to test values
                node.child_leaf_count[i] = (i as u32 + 1) * 10;
            }

            let bytes = bincode_config().serialize(&node).unwrap();
            let restored: PersistentHOTNode = bincode_config().deserialize(&bytes).unwrap();

            assert_eq!(restored.height, node.height);
            assert_eq!(restored.extraction_masks, node.extraction_masks);
            assert_eq!(restored.len(), node.len());
            for i in 0..len {
                assert_eq!(restored.sparse_partial_keys[i], node.sparse_partial_keys[i]);
                assert_eq!(restored.children[i], node.children[i]);
                assert_eq!(restored.child_leaf_count[i], node.child_leaf_count[i]);
            }
        }
    }

    #[test]
    fn test_compact_size_reduction() {
        let mut node1 = PersistentHOTNode::empty(1);
        let fake_id = NodeId::leaf(0, &[0u8; 32]);
        node1.push_entry(42, NodeRef::Real(fake_id));
        let bytes1 = bincode_config().serialize(&node1).unwrap();

        let mut node32 = PersistentHOTNode::empty(1);
        for i in 0..32 {
            let fake_id = NodeId::leaf(0, &[i as u8; 32]);
            node32.push_entry(i as u32, NodeRef::Real(fake_id));
        }
        let bytes32 = bincode_config().serialize(&node32).unwrap();

        println!(
            "Compact: len=1: {} bytes, len=32: {} bytes",
            bytes1.len(),
            bytes32.len()
        );
        assert!(bytes1.len() < bytes32.len() / 2);
    }

    #[test]
    fn test_pack_unpack_sparse_keys() {
        // Test u8 packing (span <= 8)
        let keys = [0u32, 128, 255, 1];
        let packed = pack_sparse_keys(&keys, 8);
        assert_eq!(packed.len(), 4); // 1 byte per key
        let unpacked = unpack_sparse_keys(&packed, 8);
        assert_eq!(unpacked, keys);

        // Test u16 packing (span <= 16)
        let keys = [0u32, 1000, 65535, 256];
        let packed = pack_sparse_keys(&keys, 16);
        assert_eq!(packed.len(), 8); // 2 bytes per key
        let unpacked = unpack_sparse_keys(&packed, 16);
        assert_eq!(unpacked, keys);

        // Test u32 packing (span > 16)
        let keys = [0u32, 100000, 0xFFFFFFFF, 0x12345678];
        let packed = pack_sparse_keys(&keys, 32);
        assert_eq!(packed.len(), 16); // 4 bytes per key
        let unpacked = unpack_sparse_keys(&packed, 32);
        assert_eq!(unpacked, keys);
    }

    #[test]
    fn test_span_based_compression() {
        // span = 4 (fits in u8) - 4 disc bits
        let mut node_u8 = PersistentHOTNode::empty(1);
        node_u8.extraction_masks = [0xF0_00_00_00_00_00_00_00u64, 0, 0, 0]; // 4 bits
        for i in 0..8 {
            let fake_id = NodeId::leaf(0, &[i as u8; 32]);
            node_u8.push_entry(i as u32, NodeRef::Real(fake_id));
        }

        // span = 12 (fits in u16) - 12 disc bits
        let mut node_u16 = PersistentHOTNode::empty(1);
        node_u16.extraction_masks = [0xFF_F0_00_00_00_00_00_00u64, 0, 0, 0]; // 12 bits
        for i in 0..8 {
            let fake_id = NodeId::leaf(0, &[i as u8; 32]);
            node_u16.push_entry(i as u32, NodeRef::Real(fake_id));
        }

        // span = 24 (needs u32) - 24 disc bits
        let mut node_u32 = PersistentHOTNode::empty(1);
        node_u32.extraction_masks = [0xFF_FF_FF_00_00_00_00_00u64, 0, 0, 0]; // 24 bits
        for i in 0..8 {
            let fake_id = NodeId::leaf(0, &[i as u8; 32]);
            node_u32.push_entry(i as u32, NodeRef::Real(fake_id));
        }

        let bytes_u8 = bincode_config().serialize(&node_u8).unwrap();
        let bytes_u16 = bincode_config().serialize(&node_u16).unwrap();
        let bytes_u32 = bincode_config().serialize(&node_u32).unwrap();

        println!("Span-based compression:");
        println!("  span=4 (u8):  {} bytes", bytes_u8.len());
        println!("  span=12 (u16): {} bytes", bytes_u16.len());
        println!("  span=24 (u32): {} bytes", bytes_u32.len());

        // u8 should be smallest, u32 should be largest
        assert!(bytes_u8.len() < bytes_u16.len());
        assert!(bytes_u16.len() < bytes_u32.len());

        // Verify roundtrip for all
        let restored_u8: PersistentHOTNode = bincode_config().deserialize(&bytes_u8).unwrap();
        let restored_u16: PersistentHOTNode = bincode_config().deserialize(&bytes_u16).unwrap();
        let restored_u32: PersistentHOTNode = bincode_config().deserialize(&bytes_u32).unwrap();

        assert_eq!(restored_u8.len(), node_u8.len());
        assert_eq!(restored_u16.len(), node_u16.len());
        assert_eq!(restored_u32.len(), node_u32.len());

        for i in 0..8 {
            assert_eq!(restored_u8.sparse_partial_keys[i], node_u8.sparse_partial_keys[i]);
            assert_eq!(restored_u16.sparse_partial_keys[i], node_u16.sparse_partial_keys[i]);
            assert_eq!(restored_u32.sparse_partial_keys[i], node_u32.sparse_partial_keys[i]);
        }
    }

    #[test]
    fn test_child_leaf_count_roundtrip() {
        // Test various values of child_leaf_count
        let test_cases: Vec<Vec<u32>> = vec![
            vec![1],                              // Single-leaf node
            vec![1, 1],                           // Two-leaf node
            vec![100, 200, 300, 400],             // Node with height > 1
            vec![0, 1, u32::MAX, 1000],           // Boundary values
            (0..32).map(|i| i * 1000).collect(),  // Full node
        ];

        for counts in test_cases {
            let len = counts.len();
            let mut node = PersistentHOTNode::empty(2); // height=2 for internal nodes
            node.extraction_masks = [0xFF_00_00_00_00_00_00_00u64, 0, 0, 0];

            for i in 0..len {
                let fake_id = NodeId::leaf(0, &[i as u8; 32]);
                node.push_entry(i as u32, NodeRef::Real(fake_id));
                node.child_leaf_count[i] = counts[i];
            }

            let bytes = bincode_config().serialize(&node).unwrap();
            let restored: PersistentHOTNode = bincode_config().deserialize(&bytes).unwrap();

            assert_eq!(restored.len(), len, "len mismatch for counts: {:?}", counts);
            for i in 0..len {
                assert_eq!(
                    restored.child_leaf_count[i], counts[i],
                    "child_leaf_count[{}] mismatch: expected {}, got {}",
                    i, counts[i], restored.child_leaf_count[i]
                );
            }

            // Ensure unused slots remain 0
            for i in len..32 {
                assert_eq!(
                    restored.child_leaf_count[i], 0,
                    "unused slot child_leaf_count[{}] should be 0, got {}",
                    i, restored.child_leaf_count[i]
                );
            }
        }
    }

    #[test]
    fn test_child_leaf_count_height1_nodes() {
        // child_leaf_count for height=1 nodes should all be 1
        let mut node = PersistentHOTNode::empty(1);
        node.extraction_masks = [0x80_00_00_00_00_00_00_00u64, 0, 0, 0]; // 1 bit

        for i in 0..2 {
            let fake_id = NodeId::leaf(0, &[i as u8; 32]);
            node.push_entry(i as u32, NodeRef::Real(fake_id));
            node.child_leaf_count[i] = 1; // Each child is a leaf
        }

        let bytes = bincode_config().serialize(&node).unwrap();
        let restored: PersistentHOTNode = bincode_config().deserialize(&bytes).unwrap();

        assert_eq!(restored.height, 1);
        assert_eq!(restored.len(), 2);
        assert_eq!(restored.child_leaf_count[0], 1);
        assert_eq!(restored.child_leaf_count[1], 1);
    }
}
