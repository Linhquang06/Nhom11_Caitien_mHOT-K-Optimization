//! Node core type definitions
//!
//! Contains NodeId, SearchResult, LeafData, InsertInformation, BiNode

use bincode::Options;
use serde::{Deserialize, Serialize};

use super::utils::extract_bit;
use crate::hash::Hasher;

// ============================================================================
// NodeId
// ============================================================================

/// NodeId raw byte size: 8 bytes prefix + 32 bytes content hash
pub const NODE_ID_SIZE: usize = 40;

/// Type bit: MSB of prefix used to distinguish Leaf/Internal
/// - 1 = Leaf
/// - 0 = Internal
const TYPE_BIT: u64 = 1 << 63;

/// Version shift amount (make room for 8 bits of height)
const VERSION_SHIFT: u32 = 8;

/// Height mask (bits 0-7)
const HEIGHT_MASK: u64 = 0xFF;

/// Maximum version (55 bits, ~3.6 × 10^16)
const VERSION_MAX: u64 = (1 << 55) - 1;

/// Node identifier (unified struct)
///
/// Format: `[prefix: 8 bytes big-endian][content_hash: 32 bytes]`
///
/// Prefix encoding (v2):
/// - bit 63: type flag (1 = Leaf, 0 = Internal)
/// - bits 8-62: version (55 bits, supports ~3.6 × 10^16 epochs)
/// - bits 0-7: height (8 bits, supports 0-255)
///
/// Version purposes:
/// - Epoch tracking: identifies which commit epoch the data belongs to
/// - Historical queries: supports querying specific version states
/// - Garbage collection: determines if data can be reclaimed based on version
/// - Conflict detection: same content hash with different version is different data
///
/// Height encoding advantages:
/// - Obtain node height without I/O
/// - Aids in Merkle proof verification
///
/// Height semantics (aligned with C++):
/// - Leaf (type bit = 1): height = 0
/// - Internal (type bit = 0): height ≥ 1
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId([u8; NODE_ID_SIZE]);

impl NodeId {
    /// Create Leaf NodeId (set type bit, height fixed at 0)
    #[inline]
    pub fn leaf(version: u64, content_hash: &[u8; 32]) -> Self {
        debug_assert!(version <= VERSION_MAX, "version exceeds 55-bit limit");
        let prefix = encode_prefix(true, version, 0);
        NodeId(make_raw_id(prefix, content_hash))
    }

    /// Create Internal NodeId (without setting type bit, requires height specification)
    ///
    /// # Parameters
    ///
    /// - `version`: epoch version number (must be ≤ VERSION_MAX, i.e., 55 bits)
    /// - `height`: node height (Internal node height ≥ 1)
    /// - `content_hash`: content hash
    #[inline]
    pub fn internal(version: u64, content_hash: &[u8; 32]) -> Self {
        debug_assert!(version <= VERSION_MAX, "version exceeds 55-bit limit");
        // Note: This method maintains backward compatibility, height defaults to 0
        // New code should use internal_with_height
        let prefix = encode_prefix(false, version, 0);
        NodeId(make_raw_id(prefix, content_hash))
    }

    /// Create Internal NodeId (with height parameter)
    ///
    /// # Parameters
    ///
    /// - `version`: epoch version number (must be ≤ VERSION_MAX, i.e., 55 bits)
    /// - `height`: node height (Internal node height ≥ 1)
    /// - `content_hash`: content hash
    #[inline]
    pub fn internal_with_height(version: u64, height: u8, content_hash: &[u8; 32]) -> Self {
        debug_assert!(version <= VERSION_MAX, "version exceeds 55-bit limit");
        debug_assert!(height >= 1, "internal node height must be >= 1");
        let prefix = encode_prefix(false, version, height);
        NodeId(make_raw_id(prefix, content_hash))
    }

    /// Check if it's a leaf node
    ///
    /// Optimization: directly check the highest bit of the first byte (big-endian format)
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.0[0] & 0x80 != 0
    }

    /// Check if it's an internal node
    #[inline]
    pub fn is_internal(&self) -> bool {
        self.0[0] & 0x80 == 0
    }

    /// Get raw byte reference
    #[inline]
    pub fn raw_bytes(&self) -> &[u8; NODE_ID_SIZE] {
        &self.0
    }

    /// Get height
    ///
    /// - Leaf node: height = 0 (decoded from prefix)
    /// - Internal node: height ≥ 1 (decoded from prefix)
    ///
    /// Note: Old NodeIds (without encoded height) for Internal nodes will return 0
    #[inline]
    pub fn height(&self) -> u8 {
        let prefix = self.prefix_raw();
        (prefix & HEIGHT_MASK) as u8
    }

    /// Get height (returns Some(0) if leaf, None otherwise)
    ///
    /// Note: This method maintains backward compatibility. New code should use `height()` method.
    #[inline]
    #[deprecated(note = "use height() instead, which works for both Leaf and Internal")]
    pub fn height_if_leaf(&self) -> Option<u8> {
        if self.is_leaf() {
            Some(0)
        } else {
            None
        }
    }

    /// Extract version (clear type bit and height, return actual version)
    #[inline]
    pub fn version(&self) -> u64 {
        let prefix = self.prefix_raw();
        // Clear type bit, then right shift 8 bits to remove height
        (prefix & !TYPE_BIT) >> VERSION_SHIFT
    }

    /// Extract raw prefix (containing type bit, version, height)
    #[inline]
    fn prefix_raw(&self) -> u64 {
        u64::from_be_bytes(self.0[0..8].try_into().unwrap())
    }

    /// Get content hash
    #[inline]
    pub fn content_hash(&self) -> &[u8; 32] {
        self.0[8..40].try_into().unwrap()
    }
}

/// Encode prefix (type_bit + version + height)
#[inline]
fn encode_prefix(is_leaf: bool, version: u64, height: u8) -> u64 {
    let type_flag = if is_leaf { TYPE_BIT } else { 0 };
    type_flag | (version << VERSION_SHIFT) | (height as u64)
}

// Serialization: directly write 40 bytes (single call, high performance)
impl Serialize for NodeId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct NodeIdVisitor;

        impl<'de> serde::de::Visitor<'de> for NodeIdVisitor {
            type Value = NodeId;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("40 bytes (version_with_type + content_hash)")
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                if v.len() != NODE_ID_SIZE {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut bytes = [0u8; NODE_ID_SIZE];
                bytes.copy_from_slice(v);
                Ok(NodeId(bytes))
            }

            // bincode may call visit_seq, need compatibility
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut bytes = [0u8; NODE_ID_SIZE];
                for i in 0..NODE_ID_SIZE {
                    bytes[i] = seq
                        .next_element()?
                        .ok_or_else(|| serde::de::Error::invalid_length(i, &self))?;
                }
                Ok(NodeId(bytes))
            }
        }

        deserializer.deserialize_bytes(NodeIdVisitor)
    }
}

/// Construct raw ID bytes from prefix and content hash
///
/// prefix format: type_bit (1) | version (55) | height (8)
#[inline]
pub fn make_raw_id(prefix: u64, content_hash: &[u8; 32]) -> [u8; NODE_ID_SIZE] {
    let mut id = [0u8; NODE_ID_SIZE];
    id[0..8].copy_from_slice(&prefix.to_be_bytes());
    id[8..40].copy_from_slice(content_hash);
    id
}

// ============================================================================
// NodeRef (deferred hashing support)
// ============================================================================

/// LEAF_FLAG: bit 63 = 1 indicates leaf node
///
/// Used to distinguish leaf nodes and internal nodes in TempId:
/// - TempId & LEAF_FLAG == 0: internal node, indexes into pending_nodes Arena
/// - TempId & LEAF_FLAG != 0: leaf node, indexes into pending_leaves Arena
pub const LEAF_FLAG: u64 = 1 << 63;

/// Node reference: real ID or temporary ID
///
/// # Design Notes
///
/// - `Real(NodeId)`: committed node, contains complete 40-byte hash
/// - `Temp(u64)`: pending node, uses 8-byte temporary ID
///
/// # TempId Encoding
///
/// TempId uses bit 63 to distinguish leaf and internal nodes:
/// - `LEAF_FLAG | index`: leaf node, indexes into pending_leaves Arena
/// - `index` (without LEAF_FLAG): internal node, indexes into pending_nodes Arena
///
/// # Copy Implementation
///
/// Although the Real variant has 41 bytes (including enum discriminant), it's still Copy.
/// For high-frequency operations, stack copying is more efficient than Clone.
///
/// # Serialization Convention
///
/// **Temp variant is forbidden from serialization**. All children must be converted to Real before commit.
/// Serialize implementation will panic if attempting to serialize Temp.
/// INVALID_TEMP_ID: used to initialize unused children slots
///
/// Uses `u64::MAX` as invalid value, as it cannot be a real Arena index.
pub const INVALID_TEMP_ID: u64 = u64::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeRef {
    /// Committed node (complete NodeId)
    Real(NodeId),
    /// Pending node (temporary ID)
    Temp(u64),
}

impl Default for NodeRef {
    /// Returns a placeholder value (for initializing fixed-size arrays)
    ///
    /// Uses `Temp(INVALID_TEMP_ID)` as placeholder, actual usage filters
    /// invalid slots via `used_entries_mask`.
    #[inline]
    fn default() -> Self {
        NodeRef::Temp(INVALID_TEMP_ID)
    }
}

impl NodeRef {
    // ========== LEAF_FLAG Encoding Helper Methods ==========

    /// Create Temp reference for internal node
    ///
    /// index directly as TempId (no LEAF_FLAG)
    #[inline]
    pub fn temp_node(index: usize) -> Self {
        NodeRef::Temp(index as u64)
    }

    /// Create Temp reference for leaf node
    ///
    /// index combined with LEAF_FLAG as TempId
    #[inline]
    pub fn temp_leaf(index: usize) -> Self {
        NodeRef::Temp(LEAF_FLAG | (index as u64))
    }

    /// Determine if Temp reference is a leaf
    ///
    /// For Real references, use NodeId::is_leaf() to determine
    /// Note: INVALID_TEMP_ID (u64::MAX) is not a valid leaf, returns false
    #[inline]
    pub fn is_temp_leaf(&self) -> bool {
        match self {
            NodeRef::Temp(tid) => *tid != INVALID_TEMP_ID && (*tid & LEAF_FLAG) != 0,
            _ => false,
        }
    }

    /// Determine if Temp reference is an internal node
    ///
    /// Returns false for Real references
    /// Note: INVALID_TEMP_ID (u64::MAX) is not a valid internal node, returns false
    #[inline]
    pub fn is_temp_node(&self) -> bool {
        match self {
            NodeRef::Temp(tid) => *tid != INVALID_TEMP_ID && (*tid & LEAF_FLAG) == 0,
            _ => false,
        }
    }

    /// Get Arena index (remove leaf flag)
    ///
    /// Only valid for Temp references, Real references return None
    #[inline]
    pub fn temp_index(&self) -> Option<usize> {
        match self {
            NodeRef::Temp(tid) => Some((*tid & !LEAF_FLAG) as usize),
            _ => None,
        }
    }

    // ========== Original Methods ==========

    /// Check if it's a temporary reference
    #[inline]
    pub fn is_temp(&self) -> bool {
        matches!(self, NodeRef::Temp(_))
    }

    /// Check if it's a real reference
    #[inline]
    pub fn is_real(&self) -> bool {
        matches!(self, NodeRef::Real(_))
    }

    /// Get temporary ID (if Temp)
    #[inline]
    pub fn as_temp(&self) -> Option<u64> {
        match self {
            NodeRef::Temp(tid) => Some(*tid),
            NodeRef::Real(_) => None,
        }
    }

    /// Get NodeId reference (if Real)
    #[inline]
    pub fn as_real(&self) -> Option<&NodeId> {
        match self {
            NodeRef::Real(id) => Some(id),
            NodeRef::Temp(_) => None,
        }
    }

    /// Unwrap to NodeId (if Real)
    ///
    /// # Panics
    ///
    /// If it's a Temp variant
    #[inline]
    pub fn unwrap_real(self) -> NodeId {
        match self {
            NodeRef::Real(id) => id,
            NodeRef::Temp(tid) => panic!("Called unwrap_real on NodeRef::Temp({})", tid),
        }
    }

    /// Check if it's a leaf (only valid for Real)
    ///
    /// Temp variant returns false (pending only has internal nodes)
    #[inline]
    pub fn is_leaf(&self) -> bool {
        match self {
            NodeRef::Real(id) => id.is_leaf(),
            NodeRef::Temp(_) => false,
        }
    }

    /// Get leaf height (only valid for Real Leaf)
    ///
    /// Note: This method maintains backward compatibility. New code should use `NodeId::height()` directly.
    #[inline]
    #[deprecated(note = "use NodeId::height() instead via as_real()")]
    pub fn height_if_leaf(&self) -> Option<u8> {
        match self {
            NodeRef::Real(id) if id.is_leaf() => Some(0),
            _ => None,
        }
    }

    /// Create Real reference from NodeId
    #[inline]
    pub fn from_node_id(id: NodeId) -> Self {
        NodeRef::Real(id)
    }
}

// Serialize: Temp variant will panic
impl Serialize for NodeRef {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            NodeRef::Real(id) => id.serialize(serializer),
            NodeRef::Temp(tid) => {
                panic!(
                    "Attempted to serialize NodeRef::Temp({}) - must commit first!",
                    tid
                );
            }
        }
    }
}

// Deserialize: only produces Real
impl<'de> Deserialize<'de> for NodeRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let id = NodeId::deserialize(deserializer)?;
        Ok(NodeRef::Real(id))
    }
}

// ============================================================================
// SearchResult
// ============================================================================

/// Node search result (unified structure)
///
/// Aligned with C++: search always returns affected entry index, whether it's "Found"
/// depends on subsequent full-key comparison. HOT invariant guarantees non-empty nodes
/// always have a match, no need to distinguish Found/NotFound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchResult {
    /// Matched index (last partial key match)
    pub index: usize,
    /// Searched dense partial key (avoid redundant calculation)
    pub dense_key: crate::config::PKey,
}

// ============================================================================
// LeafData
// ============================================================================

/// Leaf data (stored separately)
///
/// Stored separately from internal nodes, supports large values, predictable node size.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LeafData {
    /// U256 key (fixed 32 bytes)
    pub key: [u8; 32],
    /// Value (variable length)
    pub value: Vec<u8>,
}

impl LeafData {
    /// Create new leaf
    pub fn new(key: [u8; 32], value: Vec<u8>) -> Self {
        Self { key, value }
    }

    /// Compute NodeId (returns NodeId::Leaf)
    pub fn compute_node_id<H: Hasher>(&self, version: u64) -> NodeId {
        let bytes = self
            .to_bytes()
            .expect("LeafData serialization should never fail");
        let hash = H::hash(&bytes);
        NodeId::leaf(version, &hash)
    }

    /// Compute NodeId and return serialized bytes (avoid double serialization)
    pub fn compute_node_id_with_bytes<H: Hasher>(&self, version: u64) -> (NodeId, Vec<u8>) {
        let bytes = self
            .to_bytes()
            .expect("LeafData serialization should never fail");
        let hash = H::hash(&bytes);
        (NodeId::leaf(version, &hash), bytes)
    }

    /// Serialize to bytes
    pub fn to_bytes(&self) -> Result<Vec<u8>, bincode::Error> {
        bincode_config().serialize(self)
    }

    /// Deserialize from bytes
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bincode::Error> {
        bincode_config().deserialize(bytes)
    }
}

// ============================================================================
// InsertInformation
// ============================================================================

/// Insert information (corresponds to C++ `InsertInformation`)
///
/// Contains information needed to execute insert operation:
/// - Prefix partial key shared within affected subtree
/// - Range of affected subtree (first index and entry count)
/// - New key's discriminative bit information
///
/// # Key Purpose
///
/// Used to determine `isSingleEntry`: if `number_entries_in_affected_subtree == 1`,
/// it means new key only affects one entry, can perform Leaf Pushdown or recursive insert.
/// Otherwise, should execute Normal Insert at current node.
#[derive(Debug, Clone)]
pub struct InsertInformation {
    /// Partial key of prefix bits shared by all entries in affected subtree
    pub subtree_prefix_partial_key: crate::config::PKey,
    /// Index of first entry in affected subtree
    pub first_index_in_affected_subtree: usize,
    /// Total number of entries in affected subtree
    pub number_entries_in_affected_subtree: usize,
    /// New key's discriminative bit position
    pub discriminative_bit: u16,
    /// New key's value at discriminative bit
    pub new_bit_value: bool,
    /// Bitmask of affected subtree (bit i = 1 means entry i belongs to affected subtree)
    pub affected_subtree_mask: crate::config::Mask,
}

impl InsertInformation {
    /// Check if affected subtree has only one entry
    #[inline]
    pub fn is_single_entry(&self) -> bool {
        self.number_entries_in_affected_subtree == 1
    }
}

// ============================================================================
// BiNode
// ============================================================================

/// Result of Split operation
///
/// Represents the result of splitting a full node into two child nodes.
/// BiNode holds references to child nodes (can be Real or Temp).
///
/// # Fields
///
/// - `discriminative_bit`: bit position of split point (MSB)
/// - `left`: left subtree reference (that bit = 0)
/// - `right`: right subtree reference (that bit = 1)
/// - `height`: height of materialized node (child height + 1)
/// - `left_leaf_count`: Leaf count for left child
/// - `right_leaf_count`: Leaf count for right child
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiNode {
    /// Absolute position of split bit (0-255)
    pub discriminative_bit: u16,
    /// Left subtree (bit = 0)
    pub left: NodeRef,
    /// Right subtree (bit = 1)
    pub right: NodeRef,
    /// Height of materialized node
    pub height: u8,
    /// Leaf count for left child (for Range Proof rank calculation)
    pub left_leaf_count: u32,
    /// Leaf count for right child (for Range Proof rank calculation)
    pub right_leaf_count: u32,
}

impl BiNode {
    /// Create BiNode from two existing values (typically for Leaf Pushdown)
    ///
    /// Determines left/right position based on discriminative_bit value in key.
    /// Parameter is NodeRef, supports Real and Temp.
    ///
    /// # leaf_count Setting
    ///
    /// This method assumes both child nodes are leaves, therefore:
    /// - `left_leaf_count = 1`
    /// - `right_leaf_count = 1`
    ///
    /// If child nodes are not leaves, caller should use `from_existing_and_new_with_counts` method.
    pub fn from_existing_and_new(
        discriminative_bit: u16,
        existing_key: &[u8; 32],
        existing_ref: NodeRef,
        new_ref: NodeRef,
        height: u8,
    ) -> Self {
        // Leaf Pushdown scenario: both child nodes are leaves
        Self::from_existing_and_new_with_counts(
            discriminative_bit,
            existing_key,
            existing_ref,
            1, // existing is a leaf
            new_ref,
            1, // new is a leaf
            height,
        )
    }

    /// Create BiNode from two existing values (with explicit leaf_count)
    ///
    /// Use this method when child nodes are not leaves, allows caller to specify correct leaf_count.
    pub fn from_existing_and_new_with_counts(
        discriminative_bit: u16,
        existing_key: &[u8; 32],
        existing_ref: NodeRef,
        existing_leaf_count: u32,
        new_ref: NodeRef,
        new_leaf_count: u32,
        height: u8,
    ) -> Self {
        let existing_bit = extract_bit(existing_key, discriminative_bit);
        if existing_bit {
            // existing's bit = 1, place on right
            BiNode {
                discriminative_bit,
                left: new_ref,
                right: existing_ref,
                height,
                left_leaf_count: new_leaf_count,
                right_leaf_count: existing_leaf_count,
            }
        } else {
            // existing's bit = 0, place on left
            BiNode {
                discriminative_bit,
                left: existing_ref,
                right: new_ref,
                height,
                left_leaf_count: existing_leaf_count,
                right_leaf_count: new_leaf_count,
            }
        }
    }

    /// Create node containing two entries
    ///
    /// Creates a new PersistentHOTNode based on BiNode information.
    /// Used for Intermediate Node Creation scenarios.
    ///
    /// # Height
    ///
    /// Returns node height = bi_node.height
    /// BiNode.height already represents "height of materialized node" (child height + 1)
    ///
    /// # child_leaf_count
    ///
    /// Uses BiNode's `left_leaf_count` and `right_leaf_count` fields to set:
    /// - `child_leaf_count[0] = self.left_leaf_count`
    /// - `child_leaf_count[1] = self.right_leaf_count`
    pub fn to_two_entry_node(&self) -> super::core::PersistentHOTNode {
        let mut node = super::core::PersistentHOTNode::empty(self.height);
        node.extraction_masks =
            super::core::PersistentHOTNode::masks_from_bits(&[self.discriminative_bit]);
        // Update first_disc_bit (single bit, it's this one)
        node.first_disc_bit = self.discriminative_bit;
        // left (bit=0) goes first, sparse_key = 0
        // right (bit=1) goes after, sparse_key = 1
        node.sparse_partial_keys[0] = 0;
        node.sparse_partial_keys[1] = 1;
        // left/right are NodeRef types
        node.children[0] = self.left;
        node.children[1] = self.right;
        // Use BiNode's leaf_count fields to set child_leaf_count
        node.child_leaf_count[0] = self.left_leaf_count;
        node.child_leaf_count[1] = self.right_leaf_count;
        node.set_len(2);
        node
    }
}

// ============================================================================
// bincode configuration (internal use)
// ============================================================================

/// Create deterministic bincode configuration
pub fn bincode_config() -> impl bincode::Options {
    bincode::options()
        .with_little_endian()
        .with_fixint_encoding()
        .allow_trailing_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_id_version() {
        let content_hash = [0xab; 32];

        // Test Leaf NodeId
        let leaf = NodeId::leaf(12345, &content_hash);
        assert_eq!(leaf.version(), 12345);
        assert_eq!(leaf.height(), 0); // Leaf height fixed to 0
        assert!(leaf.is_leaf());
        assert!(!leaf.is_internal());

        // Test Internal NodeId (backward compatible interface, height defaults to 0)
        let internal = NodeId::internal(0x0EADBEEF_CAFE, &content_hash); // Note: version changed to within 48 bits
        assert_eq!(internal.version(), 0x0EADBEEF_CAFE);
        assert_eq!(internal.height(), 0); // Old interface height defaults to 0
        assert!(!internal.is_leaf());
        assert!(internal.is_internal());

        // Test Internal NodeId with height
        let internal_h5 = NodeId::internal_with_height(999, 5, &content_hash);
        assert_eq!(internal_h5.version(), 999);
        assert_eq!(internal_h5.height(), 5);
        assert!(internal_h5.is_internal());

        // Test boundary values (version now only 55 bits)
        let max_version = NodeId::leaf(VERSION_MAX, &content_hash);
        assert_eq!(max_version.version(), VERSION_MAX);

        let zero_version = NodeId::internal(0, &content_hash);
        assert_eq!(zero_version.version(), 0);
    }

    #[test]
    fn test_node_id_height_encoding() {
        let content_hash = [0xcd; 32];

        // Test different height values
        for h in [1u8, 5, 10, 20, 100, 255] {
            let node = NodeId::internal_with_height(42, h, &content_hash);
            assert_eq!(node.height(), h, "height {} should be preserved", h);
            assert_eq!(
                node.version(),
                42,
                "version should be preserved for height {}",
                h
            );
            assert!(node.is_internal());
        }

        // Leaf height fixed to 0
        let leaf = NodeId::leaf(42, &content_hash);
        assert_eq!(leaf.height(), 0);
    }

    #[test]
    fn test_node_id_type_bit() {
        let content_hash = [0x42; 32];

        // Leaf and Internal using same version should produce different raw_bytes
        let leaf = NodeId::leaf(100, &content_hash);
        let internal = NodeId::internal(100, &content_hash);

        assert_ne!(leaf.raw_bytes(), internal.raw_bytes());
        assert_eq!(leaf.version(), 100);
        assert_eq!(internal.version(), 100);
        assert!(leaf.is_leaf());
        assert!(internal.is_internal());
    }

    #[test]
    fn test_node_id_serialization_size() {
        let content_hash = [0xab; 32];
        let leaf = NodeId::leaf(12345, &content_hash);

        // bincode serialize_bytes: 8 bytes length prefix + 40 bytes data = 48 bytes
        let bytes = bincode_config().serialize(&leaf).unwrap();
        assert_eq!(bytes.len(), NODE_ID_SIZE + 8);
    }

    #[test]
    fn test_node_id_roundtrip() {
        let content_hash = [0xcd; 32];

        let leaf = NodeId::leaf(999, &content_hash);
        let bytes = bincode_config().serialize(&leaf).unwrap();
        let restored: NodeId = bincode_config().deserialize(&bytes).unwrap();
        assert_eq!(leaf, restored);
        assert!(restored.is_leaf());

        let internal = NodeId::internal(888, &content_hash);
        let bytes = bincode_config().serialize(&internal).unwrap();
        let restored: NodeId = bincode_config().deserialize(&bytes).unwrap();
        assert_eq!(internal, restored);
        assert!(restored.is_internal());
    }
}
