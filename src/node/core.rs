//! PersistentHOTNode core structure

use bincode::Options;

use super::types::{bincode_config, NodeId, NodeRef};
use super::utils::{extract_bit, find_first_differing_bit};
use crate::hash::Hasher;

/// Persistent representation of HOT node
///
/// Hybrid layout strategy (v5 design):
/// - `sparse_partial_keys: [u32; 32]` — Fixed size, SIMD friendly
/// - `children: [NodeRef; 32]` — Fixed size, inline storage, cache friendly
/// - `used_entries_mask: u32` — Bitmask identifying valid entries
/// - `len()` inferred from `used_entries_mask.count_ones()`
/// - Direct index correspondence: `keys[i] ↔ children[i]`
///
/// # Core Constraints
///
/// - Maximum Span: 32 (bit width of u32 partial key)
/// - Maximum Fanout: 32 (SIMD friendly, 4 × AVX2)
///
/// # Invariants
///
/// 1. `len() <= 32`
/// 2. `span() <= 32`
/// 3. `height > 0`
/// 4. `(used_entries_mask & (1 << i)) != 0` means `sparse_partial_keys[i]` and `children[i]` are valid
/// 5. Valid entries are sorted in ascending order by sparse_partial_key value (dense packing)
/// 6. Invalid slots contain placeholder values, filtered by `used_entries_mask`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentHOTNode {
    /// Node height in the tree
    ///
    /// Definition: h(n) = max(h(children)) + 1
    /// Node containing only leaves has height = 1 (because Leaf height = 0)
    pub height: u8,

    /// Cached first discriminative bit index
    ///
    /// Corresponds to C++'s `mMostSignificantDiscriminativeBitIndex`.
    /// Value of `u16::MAX` indicates node has no discriminative bits (span == 0).
    ///
    /// This field is maintained during node construction and extraction_masks modifications.
    pub first_disc_bit: u16,

    /// Used entries mask (bit i = 1 means entry i is valid)
    ///
    /// Corresponds to C++'s `mUsedEntriesMask`.
    /// - `count_ones()` = number of valid entries
    /// - Directly used as valid_mask for SIMD search
    pub used_entries_mask: u32,

    /// Extraction masks for PEXT to extract dense partial key
    ///
    /// Covers all 256 bits of U256:
    /// - masks[0]: bits 0-63
    /// - masks[1]: bits 64-127
    /// - masks[2]: bits 128-191
    /// - masks[3]: bits 192-255
    pub extraction_masks: [u64; 4],

    /// Sparse partial keys (fixed 32 slots, SIMD friendly)
    ///
    /// Valid slots are identified by `used_entries_mask`.
    /// Valid entries are sorted in ascending order (dense packing at indices 0..len()).
    pub sparse_partial_keys: [u32; 32],

    /// Children (fixed 32 slots, inline storage)
    ///
    /// `children[i]` corresponds to `sparse_partial_keys[i]` (direct indexing).
    /// Valid slots are identified by `used_entries_mask`.
    ///
    /// Type is `NodeRef`:
    /// - `NodeRef::Real(NodeId)`: committed node
    /// - `NodeRef::Temp(u64)`: pending node (deferred hashing support)
    ///
    /// During serialization, all children must be `Real`, otherwise panic.
    /// Invalid slots contain `NodeRef::default()` placeholder values.
    pub children: [NodeRef; 32],

    /// Leaf count of each child subtree (for Range Proof)
    ///
    /// - For height=1 nodes: child_leaf_count[i] = 1 (each child is a leaf)
    /// - For height>1 nodes: child_leaf_count[i] = total leaf count of i-th child subtree
    ///
    /// u32 max supports ~4.2 billion leaves, sufficient for any practical scenario.
    /// Valid slots are identified by `used_entries_mask`.
    pub child_leaf_count: [u32; 32],
}

impl PersistentHOTNode {
    // ========================================================================
    // Basic Accessors
    // ========================================================================

    /// Number of valid entries (inferred from used_entries_mask)
    #[inline]
    pub fn len(&self) -> usize {
        self.used_entries_mask.count_ones() as usize
    }

    /// Whether the node is empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.used_entries_mask == 0
    }

    /// Whether the node is full
    #[inline]
    pub fn is_full(&self) -> bool {
        self.used_entries_mask == u32::MAX
    }

    /// Get child (direct indexing)
    #[inline]
    pub fn get_child(&self, index: usize) -> &NodeRef {
        debug_assert!((self.used_entries_mask & (1u32 << index)) != 0);
        &self.children[index]
    }

    /// Number of discriminative bits (span)
    #[inline]
    pub fn span(&self) -> u32 {
        self.extraction_masks.iter().map(|m| m.count_ones()).sum()
    }

    // ========================================================================
    // Children Operations (Dense Packing)
    // ========================================================================

    /// Add entry at the end (dense packing)
    ///
    /// # Panics
    ///
    /// If the node is full (len >= 32)
    #[inline]
    pub fn push_entry(&mut self, sparse_key: u32, child: NodeRef) {
        let idx = self.len();
        debug_assert!(idx < 32, "Cannot push to full node");
        self.sparse_partial_keys[idx] = sparse_key;
        self.children[idx] = child;
        self.used_entries_mask |= 1 << idx;
    }

    /// Insert entry at specified position (move subsequent elements, maintain dense packing)
    ///
    /// # Panics
    ///
    /// If the node is full (len >= 32) or pos > len
    #[inline]
    pub fn insert_entry(&mut self, pos: usize, sparse_key: u32, child: NodeRef) {
        let len = self.len();
        debug_assert!(len < 32, "Cannot insert to full node");
        debug_assert!(pos <= len, "Insert position out of bounds");

        // Move [pos, len) to [pos+1, len+1)
        for i in (pos..len).rev() {
            self.sparse_partial_keys[i + 1] = self.sparse_partial_keys[i];
            self.children[i + 1] = self.children[i];
        }
        self.sparse_partial_keys[pos] = sparse_key;
        self.children[pos] = child;

        // Dense packing: mask becomes (1 << (len + 1)) - 1
        self.set_len(len + 1);
    }

    /// Set the number of entries in the node (for setting mask after batch construction)
    ///
    /// Assumes entries are already placed in [0, len) slots according to dense packing.
    #[inline]
    pub fn set_len(&mut self, len: usize) {
        debug_assert!(len <= 32);
        self.used_entries_mask = if len == 0 {
            0
        } else if len >= 32 {
            u32::MAX
        } else {
            (1u32 << len) - 1
        };
    }

    // ========================================================================
    // Constructors
    // ========================================================================

    /// Create empty node
    pub fn empty(height: u8) -> Self {
        Self {
            height,
            first_disc_bit: u16::MAX, // No discriminative bits
            used_entries_mask: 0,
            extraction_masks: [0; 4],
            sparse_partial_keys: [0; 32],
            children: [NodeRef::default(); 32],
            child_leaf_count: [0; 32],
        }
    }

    /// Create single-leaf node
    ///
    /// Requires passing in the NodeId of an already stored leaf (must be NodeId::Leaf)
    pub fn single_leaf(leaf_id: NodeId) -> Self {
        debug_assert!(leaf_id.is_leaf(), "single_leaf requires NodeId::Leaf");
        let mut children = [NodeRef::default(); 32];
        children[0] = NodeRef::Real(leaf_id);
        let mut child_leaf_count = [0u32; 32];
        child_leaf_count[0] = 1; // height=1, each child is a leaf
        Self {
            height: 1, // max(leaf.height=0) + 1 = 1
            first_disc_bit: u16::MAX, // No discriminative bits
            used_entries_mask: 1, // Only entry 0 is valid
            extraction_masks: [0; 4],
            sparse_partial_keys: [0; 32], // sparse key = 0
            children,
            child_leaf_count,
        }
    }

    /// Create single-leaf node (using NodeRef)
    ///
    /// For deferred hashing mode: leaf reference can be Temp (in pending_leaves) or Real.
    pub fn single_leaf_ref(leaf_ref: NodeRef) -> Self {
        let mut children = [NodeRef::default(); 32];
        children[0] = leaf_ref;
        let mut child_leaf_count = [0u32; 32];
        child_leaf_count[0] = 1; // height=1, each child is a leaf
        Self {
            height: 1, // max(leaf.height=0) + 1 = 1
            first_disc_bit: u16::MAX, // No discriminative bits
            used_entries_mask: 1, // Only entry 0 is valid
            extraction_masks: [0; 4],
            sparse_partial_keys: [0; 32], // sparse key = 0
            children,
            child_leaf_count,
        }
    }

    /// Create two-leaf node
    ///
    /// Requires passing in two already stored leaf NodeIds (must be NodeId::Leaf) and their keys (for calculating diff bit)
    pub fn two_leaves(
        key1: &[u8; 32],
        leaf_id1: NodeId,
        key2: &[u8; 32],
        leaf_id2: NodeId,
    ) -> Self {
        debug_assert!(leaf_id1.is_leaf(), "two_leaves requires NodeId::Leaf");
        debug_assert!(leaf_id2.is_leaf(), "two_leaves requires NodeId::Leaf");

        let diff_bit = find_first_differing_bit(key1, key2).expect("keys must be different");

        let bit1 = extract_bit(key1, diff_bit);

        // Ensure bit=0 comes first to maintain sorted order
        let (id_first, id_second) = if !bit1 {
            (leaf_id1, leaf_id2)
        } else {
            (leaf_id2, leaf_id1)
        };

        let mut sparse_partial_keys = [0u32; 32];
        sparse_partial_keys[0] = 0; // bit = 0
        sparse_partial_keys[1] = 1; // bit = 1

        let mut children = [NodeRef::default(); 32];
        children[0] = NodeRef::Real(id_first);
        children[1] = NodeRef::Real(id_second);

        let mut child_leaf_count = [0u32; 32];
        child_leaf_count[0] = 1; // height=1, each child is a leaf
        child_leaf_count[1] = 1;

        Self {
            height: 1, // max(leaf.height=0, leaf.height=0) + 1 = 1
            first_disc_bit: diff_bit, // Single bit, this is it
            used_entries_mask: 0b11, // entries 0 and 1 are valid
            extraction_masks: Self::masks_from_bits(&[diff_bit]),
            sparse_partial_keys,
            children,
            child_leaf_count,
        }
    }

    /// Create two-leaf node (using NodeRef)
    ///
    /// For deferred hashing mode: leaf reference can be Temp (in pending_leaves) or Real.
    pub fn two_leaves_ref(
        key1: &[u8; 32],
        leaf_ref1: NodeRef,
        key2: &[u8; 32],
        leaf_ref2: NodeRef,
    ) -> Self {
        let diff_bit = find_first_differing_bit(key1, key2).expect("keys must be different");

        let bit1 = extract_bit(key1, diff_bit);

        // Ensure bit=0 comes first to maintain sorted order
        let (ref_first, ref_second) = if !bit1 {
            (leaf_ref1, leaf_ref2)
        } else {
            (leaf_ref2, leaf_ref1)
        };

        let mut sparse_partial_keys = [0u32; 32];
        sparse_partial_keys[0] = 0; // bit = 0
        sparse_partial_keys[1] = 1; // bit = 1

        let mut children = [NodeRef::default(); 32];
        children[0] = ref_first;
        children[1] = ref_second;

        let mut child_leaf_count = [0u32; 32];
        child_leaf_count[0] = 1; // height=1, each child is a leaf
        child_leaf_count[1] = 1;

        Self {
            height: 1, // max(leaf.height=0, leaf.height=0) + 1 = 1
            first_disc_bit: diff_bit, // Single bit, this is it
            used_entries_mask: 0b11, // entries 0 and 1 are valid
            extraction_masks: Self::masks_from_bits(&[diff_bit]),
            sparse_partial_keys,
            children,
            child_leaf_count,
        }
    }

    // ========================================================================
    // Mask Conversion
    // ========================================================================

    /// Compute first discriminative bit from extraction_masks (static method)
    ///
    /// Returns `u16::MAX` to indicate no discriminative bits.
    /// Used to set the `first_disc_bit` field when constructing/modifying nodes.
    #[inline]
    pub fn compute_first_disc_bit(extraction_masks: &[u64; 4]) -> u16 {
        for (chunk, &mask) in extraction_masks.iter().enumerate() {
            if mask != 0 {
                // The highest u64 bit in mask corresponds to the smallest key bit
                // Because key bit N → u64 bit (63 - N%64)
                let u64_msb = 63 - mask.leading_zeros() as u16;
                let key_bit_in_chunk = 63 - u64_msb;
                return (chunk as u16) * 64 + key_bit_in_chunk;
            }
        }
        u16::MAX // No discriminative bits
    }

    /// Reverse-engineer discriminative bits from extraction_masks
    ///
    /// Uses MSB-first convention: bit 0 is the MSB of key[0]
    pub fn discriminative_bits(&self) -> Vec<u16> {
        let mut bits = Vec::with_capacity(32);
        for (chunk, &mask) in self.extraction_masks.iter().enumerate() {
            let base = (chunk * 64) as u16;
            let mut m = mask;
            while m != 0 {
                // u64 bit position (0 = LSB, 63 = MSB)
                let u64_pos = m.trailing_zeros() as u16;
                // Convert to key bit position (0 = MSB of byte 0)
                let key_pos = 63 - u64_pos;
                bits.push(base + key_pos);
                m &= m - 1;
            }
        }
        // Sort by key bit position
        bits.sort();
        bits
    }

    /// Construct extraction_masks from discriminative_bits
    ///
    /// Uses MSB-first convention: bit 0 is the MSB of key[0]
    /// Designed to work with u64 loaded via from_be_bytes
    pub fn masks_from_bits(bits: &[u16]) -> [u64; 4] {
        let mut masks = [0u64; 4];
        for &bit in bits {
            let chunk = (bit / 64) as usize;
            let pos_in_chunk = bit % 64;
            // Conversion: key bit N → u64 bit (63 - N)
            // Because from_be_bytes makes key[0] the MSB of u64
            masks[chunk] |= 1u64 << (63 - pos_in_chunk);
        }
        masks
    }

    // ========================================================================
    // Serialization
    // ========================================================================

    /// Compute NodeId of the node (V3: uses in-node Merkle tree + child_leaf_count)
    ///
    /// content_hash = H(extraction_masks || sparse_partial_keys[0..len] || children_merkle_root || child_leaf_count[0..len])
    ///
    /// Note: V3 version includes child_leaf_count, incompatible with V2 version data.
    ///
    /// NodeId contains the node's height information.
    pub fn compute_node_id<H: Hasher>(&self, version: u64) -> NodeId {
        let hash = self.compute_content_hash::<H>();
        NodeId::internal_with_height(version, self.height, &hash)
    }

    /// Compute NodeId of the node and return serialized bytes (for storage)
    ///
    /// NodeId contains the node's height information.
    pub fn compute_node_id_with_bytes<H: Hasher>(&self, version: u64) -> (NodeId, Vec<u8>) {
        let hash = self.compute_content_hash::<H>();
        let bytes = self.to_bytes().expect("Node serialization should never fail");
        (NodeId::internal_with_height(version, self.height, &hash), bytes)
    }

    /// Compute content_hash of the node (V3: includes child_leaf_count for Range Proof)
    ///
    /// Formula: H(extraction_masks || sparse_partial_keys[0..len] || children_merkle_root || child_leaf_count[0..len])
    ///
    /// Note: This is a breaking change, incompatible with V2 version data.
    ///
    /// Optimization: uses stack buffer + unsafe cast + single hash call
    /// - Avoids 45-69 update() function call overhead
    /// - Avoids to_le_bytes() loop overhead
    /// - Contiguous memory access, leverages hash block processing optimization
    ///
    /// # Safety
    /// Uses unsafe ptr::copy_nonoverlapping to directly cast integer array to bytes.
    /// On little-endian platforms (x86_64), this is equivalent to to_le_bytes().
    #[cfg(target_endian = "little")]
    pub fn compute_content_hash<H: Hasher>(&self) -> [u8; 32] {
        let children_merkle_root = self.compute_children_merkle_root::<H>();
        let len = self.len();

        // Stack buffer: max 320 bytes (32 + 32×4 + 32 + 32×4 = 64 + 256)
        let mut buf = [0u8; 320];

        // extraction_masks: [u64; 4] -> 32 bytes
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.extraction_masks.as_ptr() as *const u8,
                buf.as_mut_ptr(),
                32,
            );
        }

        // sparse_partial_keys[0..len]: len × 4 bytes
        let spk_len = len * 4;
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.sparse_partial_keys.as_ptr() as *const u8,
                buf.as_mut_ptr().add(32),
                spk_len,
            );
        }

        // children_merkle_root: 32 bytes
        let offset1 = 32 + spk_len;
        buf[offset1..offset1 + 32].copy_from_slice(&children_merkle_root);

        // child_leaf_count[0..len]: len × 4 bytes
        let clc_len = len * 4;
        let offset2 = offset1 + 32;
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.child_leaf_count.as_ptr() as *const u8,
                buf.as_mut_ptr().add(offset2),
                clc_len,
            );
        }

        let total_len = offset2 + clc_len;
        H::hash(&buf[..total_len])
    }

    /// Big-endian fallback (maintains original logic)
    #[cfg(target_endian = "big")]
    pub fn compute_content_hash<H: Hasher>(&self) -> [u8; 32] {
        let children_merkle_root = self.compute_children_merkle_root::<H>();
        let len = self.len();

        let mut hasher = H::new_hasher();

        for &mask in self.extraction_masks.iter() {
            hasher.update(&mask.to_le_bytes());
        }
        for &spk in &self.sparse_partial_keys[..len] {
            hasher.update(&spk.to_le_bytes());
        }
        hasher.update(&children_merkle_root);
        for &count in &self.child_leaf_count[..len] {
            hasher.update(&count.to_le_bytes());
        }

        hasher.finalize()
    }

    /// Serialize to bytes (for storage)
    pub fn to_bytes(&self) -> Result<Vec<u8>, bincode::Error> {
        bincode_config().serialize(self)
    }

    /// Deserialize from bytes
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, bincode::Error> {
        bincode_config().deserialize(bytes)
    }

    // ========================================================================
    // In-node Merkle Tree (for Multiproof)
    // ========================================================================

    /// Zero hash constant (for padding)
    pub const ZERO_HASH: [u8; 32] = [0u8; 32];

    /// Compute Merkle root of children
    ///
    /// Dynamically builds Merkle tree based on actual children count, padding to 2^depth.
    ///
    /// Note: This method is only called at commit phase, all children are Real.
    ///
    /// # Algorithm
    ///
    /// 1. Collect content_hash of len() children
    /// 2. Calculate depth = ceil(log2(len)), pad to 2^depth
    /// 3. Build Merkle tree bottom-up
    pub fn compute_children_merkle_root<H: Hasher>(&self) -> [u8; 32] {
        let len = self.len();
        if len == 0 {
            return Self::ZERO_HASH;
        }

        debug_assert!(len <= 32, "HOT node fanout exceeds 32");

        // Collect leaf hashes (fixed-size stack buffer)
        let mut leaves = [[0u8; 32]; 32];
        for i in 0..len {
            match &self.children[i] {
                NodeRef::Real(node_id) => leaves[i] = *node_id.content_hash(),
                NodeRef::Temp(_) => panic!("compute_children_merkle_root called with Temp child"),
            }
        }

        Self::build_merkle_root::<H>(&leaves[..len])
    }

    /// Build Merkle root from hash array (static method)
    ///
    /// Optimization: uses two alternating stack buffers to avoid heap allocation
    /// Constraint: maximum 32 leaves (k=32), 5-level tree
    pub fn build_merkle_root<H: Hasher>(leaves: &[[u8; 32]]) -> [u8; 32] {
        if leaves.is_empty() {
            return Self::ZERO_HASH;
        }
        if leaves.len() == 1 {
            return leaves[0];
        }

        debug_assert!(leaves.len() <= 32, "HOT node fanout exceeds 32");

        // Pad to 2^depth (max 32)
        let padded_len = leaves.len().next_power_of_two();
        let _depth = padded_len.trailing_zeros() as usize;

        // Alternating stack buffers (max 32 elements)
        let mut buf_a = [[0u8; 32]; 32];
        let mut buf_b = [[0u8; 32]; 32];
        buf_a[..leaves.len()].copy_from_slice(leaves);
        for i in leaves.len()..padded_len {
            buf_a[i] = Self::ZERO_HASH;
        }

        let mut use_a = true;
        let mut cur_len = padded_len;

        // Reusable combine buffer (on stack, 64 bytes)
        let mut combined = [0u8; 64];

        // Bottom-up (max 5 levels)
        while cur_len > 1 {
            debug_assert!(cur_len % 2 == 0, "cur_len must be even (padded to power of 2)");
            if use_a {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_a[2 * i]);
                    combined[32..].copy_from_slice(&buf_a[2 * i + 1]);
                    buf_b[i] = H::hash(&combined);
                }
            } else {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_b[2 * i]);
                    combined[32..].copy_from_slice(&buf_b[2 * i + 1]);
                    buf_a[i] = H::hash(&combined);
                }
            }
            use_a = !use_a;
            cur_len /= 2;
        }

        if use_a { buf_a[0] } else { buf_b[0] }
    }

    /// Get sibling hashes needed for Merkle proof (for a single child)
    ///
    /// Returns all sibling hashes on the path from leaf to root.
    /// Array length = depth = ceil(log2(len)).
    ///
    /// Note: This method is only called at commit phase, all children are Real.
    pub fn get_merkle_proof_siblings<H: Hasher>(&self, child_index: u8) -> Vec<[u8; 32]> {
        let len = self.len();
        if len <= 1 {
            return vec![];
        }

        debug_assert!(len <= 32, "HOT node fanout exceeds 32");

        // Collect leaf hashes (fixed-size stack buffer)
        let mut leaves = [[0u8; 32]; 32];
        for i in 0..len {
            match &self.children[i] {
                NodeRef::Real(node_id) => leaves[i] = *node_id.content_hash(),
                NodeRef::Temp(_) => panic!("get_merkle_proof_siblings called with Temp child"),
            }
        }

        Self::get_proof_siblings::<H>(&leaves[..len], child_index as usize)
    }

    /// Get Merkle proof siblings from hash array (static method)
    pub fn get_proof_siblings<H: Hasher>(leaves: &[[u8; 32]], index: usize) -> Vec<[u8; 32]> {
        if leaves.len() <= 1 {
            return vec![];
        }

        debug_assert!(leaves.len() <= 32, "HOT node fanout exceeds 32");

        let padded_len = leaves.len().next_power_of_two();
        let depth = padded_len.trailing_zeros() as usize;

        let mut buf_a = [[0u8; 32]; 32];
        let mut buf_b = [[0u8; 32]; 32];
        buf_a[..leaves.len()].copy_from_slice(leaves);
        for i in leaves.len()..padded_len {
            buf_a[i] = Self::ZERO_HASH;
        }

        let mut siblings = Vec::with_capacity(depth);
        let mut idx = index;
        let mut cur_len = padded_len;
        let mut use_a = true;
        let mut combined = [0u8; 64];

        for _ in 0..depth {
            let level = if use_a { &buf_a } else { &buf_b };
            let sibling_idx = idx ^ 1;
            siblings.push(level[sibling_idx]);

            if use_a {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_a[2 * i]);
                    combined[32..].copy_from_slice(&buf_a[2 * i + 1]);
                    buf_b[i] = H::hash(&combined);
                }
            } else {
                for i in 0..(cur_len / 2) {
                    combined[..32].copy_from_slice(&buf_b[2 * i]);
                    combined[32..].copy_from_slice(&buf_b[2 * i + 1]);
                    buf_a[i] = H::hash(&combined);
                }
            }

            use_a = !use_a;
            cur_len /= 2;
            idx /= 2;
        }

        siblings
    }

    /// Verify Merkle proof
    ///
    /// Given leaf hash, index and siblings, verify if the specified root can be reconstructed.
    pub fn verify_merkle_proof<H: Hasher>(
        leaf_hash: &[u8; 32],
        index: usize,
        siblings: &[[u8; 32]],
        expected_root: &[u8; 32],
    ) -> bool {
        let mut current = *leaf_hash;
        let mut idx = index;

        for sibling in siblings {
            let mut combined = [0u8; 64];
            if idx % 2 == 0 {
                combined[..32].copy_from_slice(&current);
                combined[32..].copy_from_slice(sibling);
            } else {
                combined[..32].copy_from_slice(sibling);
                combined[32..].copy_from_slice(&current);
            }
            current = H::hash(&combined);
            idx /= 2;
        }

        &current == expected_root
    }

    // ========================================================================
    // Multipoint Merkle Proof (Path Merging)
    // ========================================================================

    /// Generate compact multipoint proof for multiple children
    ///
    /// # Parameters
    ///
    /// - `child_indices`: List of child indices to prove
    ///
    /// # Returns
    ///
    /// `CompactMultiproof` containing deduplicated auxiliary hashes (using path merging)
    ///
    /// # Panics
    ///
    /// If any child is a `Temp` node (should be called after commit)
    pub fn get_multi_proof_for_children<H: Hasher>(
        &self,
        child_indices: &[usize],
    ) -> crate::multiproof::CompactMultiproof {
        let len = self.len();
        if len == 0 || child_indices.is_empty() {
            return crate::multiproof::CompactMultiproof {
                indices: vec![],
                proof_hashes: vec![],
                depth: 0,
            };
        }

        // Collect all children hashes
        let mut leaves: Vec<[u8; 32]> = Vec::with_capacity(len);
        for i in 0..len {
            match &self.children[i] {
                NodeRef::Real(node_id) => leaves.push(*node_id.content_hash()),
                NodeRef::Temp(_) => panic!("get_multi_proof_for_children called with Temp child"),
            }
        }

        crate::multiproof::CompactMultiproof::generate::<H>(&leaves, child_indices)
    }

    /// Verify multipoint proof for multiple children
    ///
    /// # Parameters
    ///
    /// - `child_hashes`: Hashes of children being proven (order corresponds to proof.indices)
    /// - `proof`: Compact multipoint proof
    /// - `expected_root`: Expected children Merkle root
    ///
    /// # Returns
    ///
    /// - `true`: All children exist and hashes are correct
    /// - `false`: Verification failed
    pub fn verify_multi_proof_for_children<H: Hasher>(
        child_hashes: &[[u8; 32]],
        proof: &crate::multiproof::CompactMultiproof,
        expected_root: &[u8; 32],
    ) -> bool {
        match proof.verify::<H>(child_hashes) {
            Some(computed_root) => &computed_root == expected_root,
            None => false,
        }
    }
}

#[cfg(test)]
mod serialization_tests {
    use super::*;
    use crate::node::types::bincode_config;
    use bincode::Options;

    #[test]
    fn test_serialization_sizes() {
        println!("\n=== Serialization Size Baseline ===");
        for len in [1usize, 2, 4, 8, 16, 24, 32] {
            let mut node = PersistentHOTNode::empty(1);
            node.extraction_masks = [0x0102030405060708u64, 0, 0, 0];
            for i in 0..len {
                let fake_id = NodeId::leaf(0, &[i as u8; 32]);
                node.push_entry(i as u32, NodeRef::Real(fake_id));
            }
            let bytes = bincode_config().serialize(&node).unwrap();
            println!("len={:2}: {} bytes", len, bytes.len());
        }
        println!("=====================================\n");
    }
}

#[cfg(test)]
mod merkle_tree_tests {
    use super::*;
    use crate::hash::Blake3Hasher;

    #[test]
    fn test_children_merkle_root_empty_node() {
        let node = PersistentHOTNode::empty(1);
        let root = node.compute_children_merkle_root::<Blake3Hasher>();
        assert_eq!(root, PersistentHOTNode::ZERO_HASH);
    }

    #[test]
    fn test_children_merkle_root_single_child() {
        let mut node = PersistentHOTNode::empty(1);
        let child_hash = [0xab; 32];
        let child_id = NodeId::leaf(1, &child_hash);
        node.push_entry(0, NodeRef::Real(child_id));

        let root = node.compute_children_merkle_root::<Blake3Hasher>();
        // Single leaf root is the leaf itself
        assert_eq!(root, child_hash);
    }

    #[test]
    fn test_children_merkle_root_two_children() {
        let mut node = PersistentHOTNode::empty(1);
        let hash1 = [0x11; 32];
        let hash2 = [0x22; 32];
        node.push_entry(0, NodeRef::Real(NodeId::leaf(1, &hash1)));
        node.push_entry(1, NodeRef::Real(NodeId::leaf(1, &hash2)));

        let root = node.compute_children_merkle_root::<Blake3Hasher>();
        // H(hash1 || hash2)
        let mut combined = [0u8; 64];
        combined[..32].copy_from_slice(&hash1);
        combined[32..].copy_from_slice(&hash2);
        let expected = Blake3Hasher::hash(&combined);
        assert_eq!(root, expected);

        // Swapping order should produce different root
        let mut node2 = PersistentHOTNode::empty(1);
        node2.push_entry(0, NodeRef::Real(NodeId::leaf(1, &hash2)));
        node2.push_entry(1, NodeRef::Real(NodeId::leaf(1, &hash1)));
        let root2 = node2.compute_children_merkle_root::<Blake3Hasher>();
        assert_ne!(root, root2);
    }

    #[test]
    fn test_children_merkle_root_three_children() {
        // 3 leaves -> pad to 4 -> depth = 2
        let mut node = PersistentHOTNode::empty(1);
        let hashes: [[u8; 32]; 3] = [[0x11; 32], [0x22; 32], [0x33; 32]];
        for (i, h) in hashes.iter().enumerate() {
            node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
        }

        let root = node.compute_children_merkle_root::<Blake3Hasher>();

        // Manual calculation: [h0, h1, h2, ZERO] -> [H(h0,h1), H(h2,ZERO)] -> H(...)
        let h01 = {
            let mut c = [0u8; 64];
            c[..32].copy_from_slice(&hashes[0]);
            c[32..].copy_from_slice(&hashes[1]);
            Blake3Hasher::hash(&c)
        };
        let h2z = {
            let mut c = [0u8; 64];
            c[..32].copy_from_slice(&hashes[2]);
            c[32..].copy_from_slice(&PersistentHOTNode::ZERO_HASH);
            Blake3Hasher::hash(&c)
        };
        let expected = {
            let mut c = [0u8; 64];
            c[..32].copy_from_slice(&h01);
            c[32..].copy_from_slice(&h2z);
            Blake3Hasher::hash(&c)
        };
        assert_eq!(root, expected);
    }

    #[test]
    fn test_merkle_proof_verify() {
        // Create node with 4 children
        let mut node = PersistentHOTNode::empty(1);
        let hashes: [[u8; 32]; 4] = [[0x00; 32], [0x11; 32], [0x22; 32], [0x33; 32]];
        for (i, h) in hashes.iter().enumerate() {
            node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
        }

        let root = node.compute_children_merkle_root::<Blake3Hasher>();

        // Verify proof for each child
        for i in 0..4 {
            let siblings = node.get_merkle_proof_siblings::<Blake3Hasher>(i as u8);
            assert_eq!(siblings.len(), 2, "4 leaves -> depth 2 -> 2 siblings");

            let valid = PersistentHOTNode::verify_merkle_proof::<Blake3Hasher>(
                &hashes[i], i, &siblings, &root
            );
            assert!(valid, "Proof for child {} should be valid", i);
        }
    }

    #[test]
    fn test_merkle_proof_various_sizes() {
        // Test trees of different sizes
        for len in [2, 3, 5, 7, 8, 15, 16, 31, 32] {
            let mut node = PersistentHOTNode::empty(1);
            let mut hashes = Vec::with_capacity(len);
            for i in 0..len {
                let mut h = [0u8; 32];
                h[0] = i as u8;
                hashes.push(h);
                node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, &h)));
            }

            let root = node.compute_children_merkle_root::<Blake3Hasher>();

            for i in 0..len {
                let siblings = node.get_merkle_proof_siblings::<Blake3Hasher>(i as u8);
                let valid = PersistentHOTNode::verify_merkle_proof::<Blake3Hasher>(
                    &hashes[i], i, &siblings, &root
                );
                assert!(valid, "Proof for child {} in tree of size {} should be valid", i, len);
            }
        }
    }

    // ========================================================================
    // Multipoint Merkle Proof Tests
    // ========================================================================

    #[test]
    fn test_multi_proof_two_children() {
        let mut node = PersistentHOTNode::empty(1);
        let hashes: Vec<[u8; 32]> = (0..4).map(|i| {
            let mut h = [0u8; 32];
            h[0] = i as u8;
            h
        }).collect();

        for (i, h) in hashes.iter().enumerate() {
            node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
        }

        let root = node.compute_children_merkle_root::<Blake3Hasher>();

        // Generate multipoint proof for children 0 and 2
        let indices = vec![0, 2];
        let proof = node.get_multi_proof_for_children::<Blake3Hasher>(&indices);

        // Verify
        let child_hashes = vec![hashes[0], hashes[2]];
        let valid = PersistentHOTNode::verify_multi_proof_for_children::<Blake3Hasher>(
            &child_hashes,
            &proof,
            &root,
        );
        assert!(valid, "Multi-proof for children 0,2 should be valid");
    }

    #[test]
    fn test_multi_proof_all_children() {
        let mut node = PersistentHOTNode::empty(1);
        let hashes: Vec<[u8; 32]> = (0..8).map(|i| {
            let mut h = [0u8; 32];
            h[0] = i as u8;
            h
        }).collect();

        for (i, h) in hashes.iter().enumerate() {
            node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
        }

        let root = node.compute_children_merkle_root::<Blake3Hasher>();

        // Generate proof for all children
        let indices: Vec<usize> = (0..8).collect();
        let proof = node.get_multi_proof_for_children::<Blake3Hasher>(&indices);

        // When all children are proven, proof_hashes should be empty (no auxiliary hashes needed)
        assert!(proof.proof_hashes.is_empty(), "All children proven -> no auxiliary hashes needed");

        // Verify
        let valid = PersistentHOTNode::verify_multi_proof_for_children::<Blake3Hasher>(
            &hashes,
            &proof,
            &root,
        );
        assert!(valid, "Multi-proof for all children should be valid");
    }

    #[test]
    fn test_multi_proof_invalid_hash() {
        let mut node = PersistentHOTNode::empty(1);
        let hashes: Vec<[u8; 32]> = (0..4).map(|i| {
            let mut h = [0u8; 32];
            h[0] = i as u8;
            h
        }).collect();

        for (i, h) in hashes.iter().enumerate() {
            node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
        }

        let root = node.compute_children_merkle_root::<Blake3Hasher>();

        // Generate proof
        let indices = vec![0, 1];
        let proof = node.get_multi_proof_for_children::<Blake3Hasher>(&indices);

        // Verify with wrong hash
        let wrong_hashes = vec![[0xff; 32], hashes[1]];
        let valid = PersistentHOTNode::verify_multi_proof_for_children::<Blake3Hasher>(
            &wrong_hashes,
            &proof,
            &root,
        );
        assert!(!valid, "Multi-proof with wrong hash should fail");
    }

    #[test]
    fn test_multi_proof_various_sizes() {
        for len in [3, 5, 7, 8, 15, 16, 31, 32] {
            let mut node = PersistentHOTNode::empty(1);
            let hashes: Vec<[u8; 32]> = (0..len).map(|i| {
                let mut h = [0u8; 32];
                h[0] = i as u8;
                h
            }).collect();

            for (i, h) in hashes.iter().enumerate() {
                node.push_entry(i as u32, NodeRef::Real(NodeId::leaf(1, h)));
            }

            let root = node.compute_children_merkle_root::<Blake3Hasher>();

            // Prove first half of children
            let half = len / 2;
            let indices: Vec<usize> = (0..half).collect();
            let proof = node.get_multi_proof_for_children::<Blake3Hasher>(&indices);

            let child_hashes: Vec<[u8; 32]> = indices.iter().map(|&i| hashes[i]).collect();
            let valid = PersistentHOTNode::verify_multi_proof_for_children::<Blake3Hasher>(
                &child_hashes,
                &proof,
                &root,
            );
            assert!(valid, "Multi-proof for first half of {} children should be valid", len);
        }
    }
}
