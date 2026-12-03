//! Lower Bound Operation
//!
//! Implements HOT tree's lower_bound functionality, returning the first element greater than or equal to the given key.
//!
//! # Algorithm Overview
//!
//! 1. **Search Phase**: Use `node.search(key)` to traverse to leaf, record `first_disc_bit` of each node on path
//! 2. **Adjustment Phase**:
//!    - If leaf key == query key: exact match, return directly
//!    - Otherwise calculate difference bit, backtrack to correct level, decide target position based on k0[d] value
//!
//! # Reference
//!
//! - C++ HOT: `lower_bound` implementation in `HOTSingleThreaded.hpp`

use crate::hash::Hasher;
use crate::node::{extract_bit, find_first_differing_bit, NodeRef, PersistentHOTNode};
use crate::store::{Result, StoreError};

use super::core::HOTTree;

/// Node information in search path
#[derive(Debug, Clone)]
struct PathEntry {
    /// Node reference
    node_ref: NodeRef,
    /// Child index selected by search
    child_index: usize,
    /// Node's first_disc_bit
    first_disc_bit: u16,
    /// Node's number of children
    num_children: usize,
}

impl<H: Hasher> HOTTree<H> {
    /// Return the first element greater than or equal to the given key
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte query key
    ///
    /// # Returns
    ///
    /// - `Ok(Some((key, value)))`: Found lower_bound
    /// - `Ok(None)`: Query key is greater than all elements, or tree is empty
    /// - `Err(_)`: Storage error
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// let db = Arc::new(kvdb_memorydb::create(1));
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// // tree.insert(...)
    /// // tree.commit(0)?;
    /// // let result = tree.lower_bound(&key)?;
    /// ```
    pub fn lower_bound(&self, key: &[u8; 32]) -> Result<Option<([u8; 32], Vec<u8>)>> {
        // Handle empty tree
        let root_ref = match (&self.root_id, &self.root_ref) {
            (_, Some(ref r)) => r.clone(),
            (Some(id), None) => NodeRef::Real(*id),
            (None, None) => return Ok(None),
        };

        // ===== Phase 1: Search Phase =====
        let (path, leaf_key, leaf_value) = self.search_with_path(&root_ref, key)?;

        // ===== Phase 2: Check for exact match =====
        if &leaf_key == key {
            return Ok(Some((leaf_key, leaf_value)));
        }

        // ===== Phase 3: Adjustment Phase =====
        // Calculate difference bit
        let diff_bit = match find_first_differing_bit(key, &leaf_key) {
            Some(d) => d,
            None => return Ok(Some((leaf_key, leaf_value))), // Same key (theoretically won't reach here)
        };

        // Find fork point: backtrack to level where diff_bit >= first_disc_bit
        let fork_depth = self.find_fork_depth(&path, diff_bit);

        // Get query_key's value at difference bit
        let query_bit_value = extract_bit(key, diff_bit);

        // Decide target based on query_bit_value
        if query_bit_value {
            // k0[d] = 1: k0 > all elements in affected subtree
            // Need to find successor, but ensure result is indeed >= query_key
            // (because affected subtree may span multiple siblings)
            self.find_first_ge(key, &path, fork_depth)
        } else {
            // k0[d] = 0: k0 < all elements in affected subtree
            // Target is minimum element of affected subtree
            self.descend_to_minimum_from_fork(&path, fork_depth)
        }
    }

    /// Search and record path
    ///
    /// Returns (path, leaf key, leaf value)
    fn search_with_path(
        &self,
        root_ref: &NodeRef,
        key: &[u8; 32],
    ) -> Result<(Vec<PathEntry>, [u8; 32], Vec<u8>)> {
        let mut path = Vec::new();
        let mut current_ref = root_ref.clone();

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;
                    return Ok((path, leaf.key, leaf.value.clone()));
                }
                NodeRef::Real(node_id) => {
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                    let result = node.search(key);

                    path.push(PathEntry {
                        node_ref: current_ref.clone(),
                        child_index: result.index,
                        first_disc_bit: node.first_disc_bit,
                        num_children: node.len(),
                    });

                    current_ref = node.children[result.index];
                }
                NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                    let leaf = self.get_pending_leaf(*tid).ok_or(StoreError::NotFound)?;
                    return Ok((path, leaf.key, leaf.value.clone()));
                }
                NodeRef::Temp(tid) => {
                    let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                    let result = node.search(key);

                    path.push(PathEntry {
                        node_ref: current_ref.clone(),
                        child_index: result.index,
                        first_disc_bit: node.first_disc_bit,
                        num_children: node.len(),
                    });

                    current_ref = node.children[result.index];
                }
            }
        }
    }

    /// Find fork point depth
    ///
    /// Backtrack path to find deepest level where diff_bit >= first_disc_bit
    fn find_fork_depth(&self, path: &[PathEntry], diff_bit: u16) -> usize {
        // Backtrack from deepest
        for depth in (0..path.len()).rev() {
            if diff_bit >= path[depth].first_disc_bit {
                return depth;
            }
        }
        0 // Default is root node
    }

    /// Descend to minimum leaf from fork point
    ///
    /// When query_key[diff_bit] = 0, query_key < searched leaf
    /// Need to find minimum element in affected subtree
    fn descend_to_minimum_from_fork(
        &self,
        path: &[PathEntry],
        fork_depth: usize,
    ) -> Result<Option<([u8; 32], Vec<u8>)>> {
        debug_assert!(fork_depth < path.len(), "fork_depth should be within path bounds");
        if fork_depth >= path.len() {
            return Ok(None);
        }

        // Get fork node
        let fork_entry = &path[fork_depth];
        let node = self.get_node_from_ref(&fork_entry.node_ref)?;

        // Search path already selected correct child, descend to minimum from that child's subtree
        let child_ref = node.children[fork_entry.child_index];

        self.descend_to_minimum(&child_ref)
    }

    /// Find first depth with right sibling from path
    ///
    /// Returns (depth, next_child_index), or None if none exists
    #[inline]
    fn find_right_sibling_depth(path: &[PathEntry], start_depth: usize) -> Option<(usize, usize)> {
        for depth in (0..=start_depth).rev() {
            let entry = &path[depth];
            if entry.child_index + 1 < entry.num_children {
                return Some((depth, entry.child_index + 1));
            }
        }
        None
    }

    /// Find first element >= query_key
    ///
    /// Unlike find_successor, this method verifies result is indeed >= query_key
    /// Used for handling cases where affected subtree spans multiple siblings
    fn find_first_ge(
        &self,
        query_key: &[u8; 32],
        path: &[PathEntry],
        fork_depth: usize,
    ) -> Result<Option<([u8; 32], Vec<u8>)>> {
        // Starting from fork_depth, check right siblings one by one
        let mut current_depth = fork_depth;
        let mut current_child_index = path[current_depth].child_index;

        loop {
            // Try moving to next sibling
            current_child_index += 1;

            // Check if current depth has more siblings
            if current_child_index < path[current_depth].num_children {
                // Has more siblings, descend to minimum leaf of that sibling
                let node = self.get_node_from_ref(&path[current_depth].node_ref)?;
                let child_ref = node.children[current_child_index];

                if let Some((found_key, found_value)) = self.descend_to_minimum(&child_ref)? {
                    // Check if found key is >= query_key
                    if &found_key >= query_key {
                        return Ok(Some((found_key, found_value)));
                    }
                    // Otherwise continue to next sibling
                    continue;
                }
            }

            // Current depth has no more siblings, backtrack upward
            if current_depth == 0 {
                // Already at root node, no more elements
                return Ok(None);
            }

            current_depth -= 1;
            current_child_index = path[current_depth].child_index;
        }
    }

    /// Descend to minimum leaf from given node reference
    fn descend_to_minimum(&self, node_ref: &NodeRef) -> Result<Option<([u8; 32], Vec<u8>)>> {
        let mut current_ref = node_ref.clone();

        loop {
            match &current_ref {
                NodeRef::Real(node_id) if node_id.is_leaf() => {
                    let leaf = self.get_leaf(node_id)?.ok_or(StoreError::NotFound)?;
                    return Ok(Some((leaf.key, leaf.value.clone())));
                }
                NodeRef::Real(node_id) => {
                    let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                    // Always select first (leftmost) child
                    current_ref = node.children[0];
                }
                NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                    let leaf = self.get_pending_leaf(*tid).ok_or(StoreError::NotFound)?;
                    return Ok(Some((leaf.key, leaf.value.clone())));
                }
                NodeRef::Temp(tid) => {
                    let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                    // Always select first (leftmost) child
                    current_ref = node.children[0];
                }
            }
        }
    }

    /// Get node (supports Real and Temp)
    fn get_node_from_ref(&self, node_ref: &NodeRef) -> Result<PersistentHOTNode> {
        match node_ref {
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                Ok((*node).clone())
            }
            NodeRef::Temp(tid) => {
                let node = self.get_pending_node(*tid).ok_or(StoreError::NotFound)?;
                Ok(node.clone())
            }
        }
    }

    /// Return first element strictly greater than given key
    ///
    /// # Parameters
    ///
    /// - `key`: 32-byte query key
    ///
    /// # Returns
    ///
    /// - `Ok(Some((key, value)))`: Found upper_bound
    /// - `Ok(None)`: Query key is greater than or equal to all elements, or tree is empty
    /// - `Err(_)`: Storage error
    pub fn upper_bound(&self, key: &[u8; 32]) -> Result<Option<([u8; 32], Vec<u8>)>> {
        // upper_bound = lower_bound, then if exact match ++it
        match self.lower_bound(key)? {
            Some((found_key, found_value)) => {
                if &found_key == key {
                    // Exact match, need to find successor
                    self.successor(&found_key)
                } else {
                    Ok(Some((found_key, found_value)))
                }
            }
            None => Ok(None),
        }
    }

    /// Range scan: return all key-value pairs in [start, end) range
    ///
    /// # Parameters
    ///
    /// - `start`: Range start (inclusive)
    /// - `end`: Range end (exclusive)
    ///
    /// # Returns
    ///
    /// List of (key, value) in ascending key order
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// let db = Arc::new(kvdb_memorydb::create(1));
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// // After inserting data...
    /// let start = [0x20; 32];
    /// let end = [0x80; 32];
    /// let results = tree.range_scan(&start, &end).unwrap();
    /// // results contains all elements with key in [0x20, 0x80) range
    /// ```
    pub fn range_scan(
        &self,
        start: &[u8; 32],
        end: &[u8; 32],
    ) -> Result<Vec<([u8; 32], Vec<u8>)>> {
        let mut results = Vec::new();

        // Start from start
        let mut current = self.lower_bound(start)?;

        while let Some((key, value)) = current {
            // Stop when reaching end
            if &key >= end {
                break;
            }
            results.push((key, value));
            // Move to next element
            current = self.successor(&key)?;
        }

        Ok(results)
    }

    /// Range scan (with limit): return at most limit elements
    ///
    /// # Parameters
    ///
    /// - `start`: Range start (inclusive)
    /// - `end`: Range end (exclusive)
    /// - `limit`: Maximum return count
    ///
    /// # Returns
    ///
    /// List of (key, value) in ascending key order, at most limit elements
    pub fn range_scan_limit(
        &self,
        start: &[u8; 32],
        end: &[u8; 32],
        limit: usize,
    ) -> Result<Vec<([u8; 32], Vec<u8>)>> {
        let mut results = Vec::with_capacity(limit.min(1024));

        let mut current = self.lower_bound(start)?;

        while let Some((key, value)) = current {
            if &key >= end || results.len() >= limit {
                break;
            }
            results.push((key, value));
            current = self.successor(&key)?;
        }

        Ok(results)
    }

    /// Find successor element of given key
    ///
    /// Equivalent to ++iterator
    pub fn successor(&self, key: &[u8; 32]) -> Result<Option<([u8; 32], Vec<u8>)>> {
        // First search to key
        let root_ref = match (&self.root_id, &self.root_ref) {
            (_, Some(ref r)) => r.clone(),
            (Some(id), None) => NodeRef::Real(*id),
            (None, None) => return Ok(None),
        };

        let (path, leaf_key, _) = self.search_with_path(&root_ref, key)?;

        // If searched key not equal to target key, target doesn't exist
        if &leaf_key != key {
            return Ok(None);
        }

        // Reuse common find right sibling logic
        if path.is_empty() {
            return Ok(None);
        }

        if let Some((depth, next_child_index)) = Self::find_right_sibling_depth(&path, path.len() - 1) {
            let node = self.get_node_from_ref(&path[depth].node_ref)?;
            let next_child_ref = node.children[next_child_index];
            return self.descend_to_minimum(&next_child_ref);
        }

        // No successor
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::Blake3Hasher;
    use crate::tree::core::HashingMode;
    use std::sync::Arc;

    fn create_test_tree() -> HOTTree<Blake3Hasher> {
        let db = Arc::new(kvdb_memorydb::create(1));
        HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred)
    }

    /// Helper function: create key with specified first byte
    fn key_with_first_byte(byte: u8) -> [u8; 32] {
        let mut key = [0x00; 32];
        key[0] = byte;
        key
    }

    #[test]
    fn test_lower_bound_empty_tree() {
        let tree = create_test_tree();
        let key = [0x10; 32];
        assert!(tree.lower_bound(&key).unwrap().is_none());
    }

    #[test]
    fn test_lower_bound_exact_match() {
        let mut tree = create_test_tree();

        let key = [0x10; 32];
        let value = b"hello".to_vec();
        tree.insert(&key, value.clone()).unwrap();
        tree.commit(0).unwrap();

        let result = tree.lower_bound(&key).unwrap();
        assert!(result.is_some());
        let (found_key, found_value) = result.unwrap();
        assert_eq!(found_key, key);
        assert_eq!(found_value, value);
    }

    #[test]
    fn test_lower_bound_find_larger() {
        let mut tree = create_test_tree();

        // Insert key1 and key3
        let mut key1 = [0x00; 32];
        key1[0] = 0x10;
        let mut key3 = [0x00; 32];
        key3[0] = 0x30;

        tree.insert(&key1, b"value1".to_vec()).unwrap();
        tree.insert(&key3, b"value3".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // Query key2 (between key1 and key3)
        let mut key2 = [0x00; 32];
        key2[0] = 0x20;

        let result = tree.lower_bound(&key2).unwrap();
        assert!(result.is_some());
        let (found_key, _) = result.unwrap();
        assert_eq!(found_key, key3); // Should return key3
    }

    #[test]
    fn test_lower_bound_query_larger_than_all() {
        let mut tree = create_test_tree();

        let mut key1 = [0x00; 32];
        key1[0] = 0x10;
        tree.insert(&key1, b"value1".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // Query value larger than all keys
        let query = [0xFF; 32];
        let result = tree.lower_bound(&query).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_lower_bound_query_smaller_than_all() {
        let mut tree = create_test_tree();

        let mut key1 = [0x00; 32];
        key1[0] = 0x10;
        tree.insert(&key1, b"value1".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // Query value smaller than all keys
        let query = [0x00; 32];
        let result = tree.lower_bound(&query).unwrap();
        assert!(result.is_some());
        let (found_key, _) = result.unwrap();
        assert_eq!(found_key, key1);
    }

    #[test]
    fn test_upper_bound_exact_match() {
        let mut tree = create_test_tree();

        let mut key1 = [0x00; 32];
        key1[0] = 0x10;
        let mut key2 = [0x00; 32];
        key2[0] = 0x20;

        tree.insert(&key1, b"value1".to_vec()).unwrap();
        tree.insert(&key2, b"value2".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // upper_bound(key1) should return key2
        let result = tree.upper_bound(&key1).unwrap();
        assert!(result.is_some());
        let (found_key, _) = result.unwrap();
        assert_eq!(found_key, key2);
    }

    #[test]
    fn test_upper_bound_last_element() {
        let mut tree = create_test_tree();

        let mut key1 = [0x00; 32];
        key1[0] = 0x10;
        tree.insert(&key1, b"value1".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // upper_bound(key1) should return None (no larger element)
        let result = tree.upper_bound(&key1).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_lower_bound_multiple_keys() {
        let mut tree = create_test_tree();

        // Insert multiple keys
        for i in 0u8..10 {
            let mut key = [0x00; 32];
            key[0] = i * 16; // 0x00, 0x10, 0x20, ..., 0x90
            tree.insert(&key, vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Test various queries
        for i in 0u8..10 {
            let mut query = [0x00; 32];
            query[0] = i * 16 + 8; // 0x08, 0x18, 0x28, ...

            let result = tree.lower_bound(&query).unwrap();
            if i < 9 {
                assert!(result.is_some());
                let (found_key, _) = result.unwrap();
                let mut expected = [0x00; 32];
                expected[0] = (i + 1) * 16;
                assert_eq!(found_key, expected, "Query {:02x}, expected {:02x}", query[0], expected[0]);
            } else {
                // 0x98 > 0x90, no larger element
                assert!(result.is_none());
            }
        }
    }

    #[test]
    fn test_lower_bound_diff_bit_zero_case() {
        // Test query_key[diff_bit] = 0 case
        // At this point query_key < search_leaf, need to return minimum element in affected subtree
        let mut tree = create_test_tree();

        // Insert two keys: 0x40 and 0x80
        // Their first difference bit is at bit 0 (MSB)
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x80), b"v80".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // Query 0x30, should return 0x40
        let result = tree.lower_bound(&key_with_first_byte(0x30)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x40));

        // Query 0x50, should return 0x80
        let result = tree.lower_bound(&key_with_first_byte(0x50)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x80));
    }

    #[test]
    fn test_lower_bound_diff_bit_one_case() {
        // Test query_key[diff_bit] = 1 case
        // At this point query_key > search_leaf, need to find successor
        let mut tree = create_test_tree();

        // Insert 0x20, 0x40, 0x60
        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x60), b"v60".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // Query 0x30, should return 0x40
        let result = tree.lower_bound(&key_with_first_byte(0x30)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x40));

        // Query 0x50, should return 0x60
        let result = tree.lower_bound(&key_with_first_byte(0x50)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x60));
    }

    #[test]
    fn test_lower_bound_with_pending_nodes() {
        // Test using lower_bound before commit (Temp nodes)
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x40), b"v40".to_vec()).unwrap();
        // Don't commit, query directly

        let result = tree.lower_bound(&key_with_first_byte(0x30)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x40));
    }

    #[test]
    fn test_successor_basic() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), b"v10".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x30), b"v30".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // 0x10's successor is 0x20
        let result = tree.successor(&key_with_first_byte(0x10)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x20));

        // 0x20's successor is 0x30
        let result = tree.successor(&key_with_first_byte(0x20)).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap().0, key_with_first_byte(0x30));

        // 0x30 has no successor
        let result = tree.successor(&key_with_first_byte(0x30)).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_lower_bound_sorted_order() {
        // Verify lower_bound results are indeed in lexicographic order
        let mut tree = create_test_tree();

        // Insert in random order
        let keys: Vec<u8> = vec![0x50, 0x20, 0x80, 0x10, 0x60, 0x40, 0x70, 0x30];
        for k in &keys {
            tree.insert(&key_with_first_byte(*k), vec![*k]).unwrap();
        }
        tree.commit(0).unwrap();

        // Use lower_bound to traverse all elements, verify order
        let mut current = tree.lower_bound(&[0x00; 32]).unwrap();
        let mut collected = Vec::new();

        while let Some((k, _)) = current {
            collected.push(k[0]);
            current = tree.upper_bound(&k).unwrap();
        }

        let expected: Vec<u8> = vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80];
        assert_eq!(collected, expected);
    }

    #[test]
    fn test_range_scan_basic() {
        let mut tree = create_test_tree();

        // Insert 0x10, 0x20, ..., 0x80
        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Scan [0x20, 0x60)
        let results = tree
            .range_scan(&key_with_first_byte(0x20), &key_with_first_byte(0x60))
            .unwrap();

        assert_eq!(results.len(), 4); // 0x20, 0x30, 0x40, 0x50
        assert_eq!(results[0].0, key_with_first_byte(0x20));
        assert_eq!(results[1].0, key_with_first_byte(0x30));
        assert_eq!(results[2].0, key_with_first_byte(0x40));
        assert_eq!(results[3].0, key_with_first_byte(0x50));
    }

    #[test]
    fn test_range_scan_full_range() {
        let mut tree = create_test_tree();

        for i in 1u8..=5 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Scan full range [0x00, 0xFF)
        let results = tree
            .range_scan(&[0x00; 32], &[0xFF; 32])
            .unwrap();

        assert_eq!(results.len(), 5);
    }

    #[test]
    fn test_range_scan_empty_range() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x50), vec![1]).unwrap();
        tree.commit(0).unwrap();

        // Scan non-existent range [0x60, 0x70)
        let results = tree
            .range_scan(&key_with_first_byte(0x60), &key_with_first_byte(0x70))
            .unwrap();

        assert!(results.is_empty());
    }

    #[test]
    fn test_range_scan_limit() {
        let mut tree = create_test_tree();

        for i in 1u8..=10 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Scan all but limit to 3
        let results = tree
            .range_scan_limit(&[0x00; 32], &[0xFF; 32], 3)
            .unwrap();

        assert_eq!(results.len(), 3);
        assert_eq!(results[0].0, key_with_first_byte(0x10));
        assert_eq!(results[1].0, key_with_first_byte(0x20));
        assert_eq!(results[2].0, key_with_first_byte(0x30));
    }

    #[test]
    fn test_range_scan_with_pending_nodes() {
        let mut tree = create_test_tree();

        for i in 1u8..=5 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        // Don't commit, range scan directly

        let results = tree
            .range_scan(&key_with_first_byte(0x20), &key_with_first_byte(0x50))
            .unwrap();

        assert_eq!(results.len(), 3); // 0x20, 0x30, 0x40
    }

    #[test]
    fn test_lower_bound_affected_subtree_bug() {
        // Test C++ aligned affected subtree logic
        // Scenario: 0x10, 0x11, 0x20, query 0x12
        // 0x10 and 0x11 are in same subtree, 0x12 > both
        // Correct answer is 0x20, not 0x11
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), b"v10".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x11), b"v11".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // lower_bound(0x12) should return 0x20
        let result = tree.lower_bound(&key_with_first_byte(0x12)).unwrap();
        assert!(result.is_some(), "Should find a result");
        let (key, _) = result.unwrap();
        assert_eq!(
            key[0], 0x20,
            "lower_bound(0x12) should be 0x20, got 0x{:02x}",
            key[0]
        );
    }

    #[test]
    fn test_lower_bound_consecutive_keys() {
        // More strict test: consecutive keys
        let mut tree = create_test_tree();

        // Insert 0x10, 0x11, 0x12, 0x13, 0x20
        for i in 0..4 {
            tree.insert(&key_with_first_byte(0x10 + i), vec![i]).unwrap();
        }
        tree.insert(&key_with_first_byte(0x20), b"v20".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // lower_bound(0x14) should return 0x20
        let result = tree.lower_bound(&key_with_first_byte(0x14)).unwrap();
        assert!(result.is_some());
        let (key, _) = result.unwrap();
        assert_eq!(
            key[0], 0x20,
            "lower_bound(0x14) should be 0x20, got 0x{:02x}",
            key[0]
        );

        // lower_bound(0x15) should return 0x20
        let result = tree.lower_bound(&key_with_first_byte(0x15)).unwrap();
        assert!(result.is_some());
        let (key, _) = result.unwrap();
        assert_eq!(key[0], 0x20);
    }

    #[test]
    fn test_lower_bound_codex_review_case() {
        // Test case from Codex review
        // keys: 0x80, 0x90, 0xE0
        // query: 0xA0
        // Expected: lower_bound(0xA0) should return 0xE0
        //
        // This scenario tests diff_bit falling between discriminative bits
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x80), b"v80".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0x90), b"v90".to_vec()).unwrap();
        tree.insert(&key_with_first_byte(0xE0), b"vE0".to_vec()).unwrap();
        tree.commit(0).unwrap();

        // lower_bound(0xA0) should return 0xE0
        let result = tree.lower_bound(&key_with_first_byte(0xA0)).unwrap();
        assert!(result.is_some(), "Should find a result");
        let (key, _) = result.unwrap();
        assert_eq!(
            key[0], 0xE0,
            "lower_bound(0xA0) should be 0xE0, got 0x{:02x}",
            key[0]
        );
    }
}
