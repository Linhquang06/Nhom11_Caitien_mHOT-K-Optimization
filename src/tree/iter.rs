//! HOT Tree Iterator
//!
//! Provides C++-style iterator with efficient sequential traversal and range scanning.
//!
//! # Complexity
//!
//! - Constructor: O(log n) (locate starting leaf)
//! - `next()` operation: Amortized O(1)
//! - Range scan k elements: O(log n + k) (significantly optimized from original O(k × log n))
//!
//! # Design Notes
//!
//! Iterator maintains a path stack from root to current leaf's parent node. `advance()` operation:
//! 1. Try moving right at current level
//! 2. If current level exhausted, backtrack to parent node and continue trying
//! 3. After finding valid position, descend to minimum leaf of that subtree
//!
//! This is consistent with C++ HOT implementation's `operator++` logic.
//!
//! # Note
//!
//! This iterator only supports committed data (Real nodes).

use crate::hash::Hasher;
use crate::node::{NodeId, NodeRef};
use crate::store::{Result, StoreError};

use super::core::HOTTree;

/// Iterator stack entry
///
/// Stores position information for each node on traversal path.
#[derive(Debug, Clone)]
pub struct IterStackEntry {
    /// Current node ID
    pub node_id: NodeId,
    /// Current child node index being visited
    pub current_index: usize,
    /// Total number of children (avoid repeated calculation)
    pub num_children: usize,
}

/// Leaf data (cached)
#[derive(Debug, Clone)]
struct CachedLeaf {
    key: [u8; 32],
    value: Vec<u8>,
}

/// HOT Iterator
///
/// # Lifetime
///
/// Iterator holds immutable reference to tree, tree cannot be modified during iteration.
///
/// # Range Support
///
/// Supports half-open interval `[start, end)` range iteration via `end_key`.
///
/// # Note
///
/// This iterator only supports committed data. To traverse pending data, commit first.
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
/// // tree.commit(0)?;
/// // Iterate all elements
/// for (key, value) in tree.iter() {
///     println!("key: {:?}, value: {:?}", &key[..4], value.len());
/// }
/// // Range iteration
/// let start = [0x20; 32];
/// let end = [0x80; 32];
/// for (key, value) in tree.range(&start, &end) {
///     println!("key in range: {:?}", &key[..4]);
/// }
/// ```
pub struct HOTIterator<'a, H: Hasher> {
    /// Reference to tree
    tree: &'a HOTTree<H>,
    /// Traversal stack (from root to current leaf's parent)
    stack: Vec<IterStackEntry>,
    /// Current leaf (cached)
    current_leaf: Option<CachedLeaf>,
    /// Range end key (exclusive), None means no upper bound
    end_key: Option<[u8; 32]>,
    /// Whether exhausted
    exhausted: bool,
}

impl<'a, H: Hasher> HOTIterator<'a, H> {
    /// Create new iterator, starting from tree's minimum element
    ///
    /// If tree is empty, iterator is immediately in exhausted state.
    ///
    /// # Note
    ///
    /// Only traverses committed data (root_id), does not include pending data.
    pub fn new(tree: &'a HOTTree<H>) -> Self {
        let mut iter = Self {
            tree,
            stack: Vec::with_capacity(32), // Pre-allocate, avoid multiple expansions
            current_leaf: None,
            end_key: None,
            exhausted: false,
        };

        // Get root node ID (only use committed root_id)
        let root_id = match tree.root_id {
            Some(id) => id,
            None => {
                iter.exhausted = true;
                return iter;
            }
        };

        // Descend to minimum leaf
        if let Err(_) = iter.descend_to_minimum(root_id) {
            iter.exhausted = true;
        }

        iter
    }

    /// Start iteration from lower_bound of specified key
    ///
    /// Locate first element >= key.
    pub fn from_key(tree: &'a HOTTree<H>, key: &[u8; 32]) -> Self {
        let mut iter = Self {
            tree,
            stack: Vec::with_capacity(32),
            current_leaf: None,
            end_key: None,
            exhausted: false,
        };

        if let Err(_) = iter.seek_lower_bound(key) {
            iter.exhausted = true;
        }

        iter
    }

    /// Create range iterator [start, end)
    ///
    /// Start from lower_bound of start, end at end (exclusive).
    pub fn range(tree: &'a HOTTree<H>, start: &[u8; 32], end: &[u8; 32]) -> Self {
        let mut iter = Self::from_key(tree, start);
        iter.end_key = Some(*end);
        iter
    }

    /// Descend from given node to minimum leaf
    ///
    /// Descend along left boundary (index = 0) until reaching leaf.
    /// Build path stack simultaneously.
    fn descend_to_minimum(&mut self, start_id: NodeId) -> Result<()> {
        let mut current_id = start_id;

        loop {
            if current_id.is_leaf() {
                // Reached leaf
                let leaf = self
                    .tree
                    .get_leaf(&current_id)?
                    .ok_or(StoreError::NotFound)?;
                self.current_leaf = Some(CachedLeaf {
                    key: leaf.key,
                    value: leaf.value.clone(),
                });
                return Ok(());
            }

            // Internal node
            let node = self
                .tree
                .get_node(&current_id)?
                .ok_or(StoreError::NotFound)?;
            let num_children = node.len();

            self.stack.push(IterStackEntry {
                node_id: current_id,
                current_index: 0, // Always start from leftmost
                num_children,
            });

            // Get first child
            current_id = match node.children[0] {
                NodeRef::Real(id) => id,
                NodeRef::Temp(_) => {
                    return Err(StoreError::InvalidState(
                        "Iterator encountered Temp node - only committed data is supported"
                            .to_string(),
                    ))
                }
            };
        }
    }

    /// Locate key's lower_bound
    ///
    /// Uses logic similar to lower_bound.rs, but simultaneously builds iterator stack.
    fn seek_lower_bound(&mut self, key: &[u8; 32]) -> Result<()> {
        // Get root node ID
        let root_id = match self.tree.root_id {
            Some(id) => id,
            None => {
                self.exhausted = true;
                return Ok(());
            }
        };

        // Search to leaf while recording path
        let (leaf_key, leaf_value) = self.search_with_path(root_id, key)?;

        // Check if exact match or leaf >= key
        if &leaf_key >= key {
            self.current_leaf = Some(CachedLeaf {
                key: leaf_key,
                value: leaf_value,
            });
            return Ok(());
        }

        // Leaf < key, need to advance to successor
        // Stack is already built at this point
        self.current_leaf = Some(CachedLeaf {
            key: leaf_key,
            value: leaf_value,
        });
        self.advance()?;

        // Verify found element is indeed >= key
        while let Some(ref leaf) = self.current_leaf {
            if &leaf.key >= key {
                break;
            }
            self.advance()?;
        }

        Ok(())
    }

    /// Search to leaf and record path
    ///
    /// Returns (leaf key, leaf value)
    fn search_with_path(&mut self, root_id: NodeId, key: &[u8; 32]) -> Result<([u8; 32], Vec<u8>)> {
        let mut current_id = root_id;

        loop {
            if current_id.is_leaf() {
                let leaf = self
                    .tree
                    .get_leaf(&current_id)?
                    .ok_or(StoreError::NotFound)?;
                return Ok((leaf.key, leaf.value.clone()));
            }

            // Internal node
            let node = self
                .tree
                .get_node(&current_id)?
                .ok_or(StoreError::NotFound)?;
            let result = node.search(key);
            let num_children = node.len();

            self.stack.push(IterStackEntry {
                node_id: current_id,
                current_index: result.index,
                num_children,
            });

            // Get next node
            current_id = match node.children[result.index] {
                NodeRef::Real(id) => id,
                NodeRef::Temp(_) => {
                    return Err(StoreError::InvalidState(
                        "Iterator encountered Temp node - only committed data is supported"
                            .to_string(),
                    ))
                }
            };
        }
    }

    /// Advance to next element (C++ operator++ equivalent)
    ///
    /// Algorithm:
    /// 1. Try moving right at current level (current_index + 1)
    /// 2. If current level exhausted (index >= num_children), backtrack to parent
    /// 3. Continue steps 1-2 until valid position found or stack empty
    /// 4. After finding valid position, descend to minimum leaf of that subtree
    fn advance(&mut self) -> Result<()> {
        if self.exhausted {
            return Ok(());
        }

        // Start backtracking from top of stack
        while let Some(mut entry) = self.stack.pop() {
            entry.current_index += 1;

            if entry.current_index < entry.num_children {
                // Found next sibling
                let next_child_id = self.get_child_id(&entry.node_id, entry.current_index)?;

                // Put updated entry back on stack
                self.stack.push(entry);

                // Descend to minimum leaf of that subtree
                return self.descend_to_minimum(next_child_id);
            }
            // Current level exhausted, continue backtracking (entry no longer put back on stack)
        }

        // Stack empty = traversal complete
        self.exhausted = true;
        self.current_leaf = None;
        Ok(())
    }

    /// Get specified child node ID of a node
    fn get_child_id(&self, node_id: &NodeId, index: usize) -> Result<NodeId> {
        let node = self.tree.get_node(node_id)?.ok_or(StoreError::NotFound)?;
        match node.children[index] {
            NodeRef::Real(id) => Ok(id),
            NodeRef::Temp(_) => Err(StoreError::InvalidState(
                "Iterator encountered Temp node - only committed data is supported".to_string(),
            )),
        }
    }

    /// Get current element's key (without consuming iterator)
    pub fn peek_key(&self) -> Option<&[u8; 32]> {
        self.current_leaf.as_ref().map(|l| &l.key)
    }

    /// Check if iterator is exhausted
    pub fn is_exhausted(&self) -> bool {
        self.exhausted
    }
}

impl<'a, H: Hasher> Iterator for HOTIterator<'a, H> {
    type Item = ([u8; 32], Vec<u8>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }

        // Get current leaf
        let leaf = self.current_leaf.take()?;

        // Range check
        if let Some(ref end) = self.end_key {
            if &leaf.key >= end {
                self.exhausted = true;
                return None;
            }
        }

        // Advance to next element
        if self.advance().is_err() {
            self.exhausted = true;
        }

        Some((leaf.key, leaf.value))
    }
}

// ============================================================================
// HOTTree Extension Methods
// ============================================================================

impl<H: Hasher> HOTTree<H> {
    /// Create iterator for all elements
    ///
    /// Starts from minimum element, traverses in ascending key order.
    ///
    /// # Note
    ///
    /// Only traverses committed data. Pending data needs to be committed first.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// let db = Arc::new(kvdb_memorydb::create(1));
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// // tree.insert(...);
    /// // tree.commit(0)?;
    /// for (key, value) in tree.iter() {
    ///     // ...
    /// }
    /// ```
    pub fn iter(&self) -> HOTIterator<'_, H> {
        HOTIterator::new(self)
    }

    /// Iterate from specified key
    ///
    /// Starts from first element >= key.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// let db = Arc::new(kvdb_memorydb::create(1));
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// // tree.insert(...);
    /// // tree.commit(0)?;
    /// let start = [0x50; 32];
    /// for (key, value) in tree.iter_from(&start) {
    ///     // ...
    /// }
    /// ```
    pub fn iter_from(&self, key: &[u8; 32]) -> HOTIterator<'_, H> {
        HOTIterator::from_key(self, key)
    }

    /// Range iteration [start, end)
    ///
    /// Traverses all elements with key in [start, end) range.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use persistent_hot::{HashingMode, HOTTree};
    /// # use persistent_hot::hash::Blake3Hasher;
    /// # use std::sync::Arc;
    /// let db = Arc::new(kvdb_memorydb::create(1));
    /// let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred);
    /// // tree.insert(...);
    /// // tree.commit(0)?;
    /// let start = [0x20; 32];
    /// let end = [0x80; 32];
    /// let items: Vec<_> = tree.range(&start, &end).collect();
    /// ```
    pub fn range(&self, start: &[u8; 32], end: &[u8; 32]) -> HOTIterator<'_, H> {
        HOTIterator::range(self, start, end)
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

    fn key_with_first_byte(byte: u8) -> [u8; 32] {
        let mut key = [0x00; 32];
        key[0] = byte;
        key
    }

    #[test]
    fn test_iterator_empty_tree() {
        let tree = create_test_tree();
        let items: Vec<_> = tree.iter().collect();
        assert!(items.is_empty());
    }

    #[test]
    fn test_iterator_single_element() {
        let mut tree = create_test_tree();
        let key = key_with_first_byte(0x42);
        let value = b"hello".to_vec();
        tree.insert(&key, value.clone()).unwrap();
        tree.commit(0).unwrap();

        let items: Vec<_> = tree.iter().collect();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].0, key);
        assert_eq!(items[0].1, value);
    }

    #[test]
    fn test_iterator_multiple_elements_sorted() {
        let mut tree = create_test_tree();

        // Insert in random order
        let keys_to_insert: Vec<u8> = vec![0x50, 0x20, 0x80, 0x10, 0x60, 0x40, 0x70, 0x30];
        for k in &keys_to_insert {
            tree.insert(&key_with_first_byte(*k), vec![*k]).unwrap();
        }
        tree.commit(0).unwrap();

        // Iteration should return in order
        let items: Vec<_> = tree.iter().collect();
        let collected_keys: Vec<u8> = items.iter().map(|(k, _)| k[0]).collect();

        let expected: Vec<u8> = vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80];
        assert_eq!(collected_keys, expected);
    }

    #[test]
    fn test_iterator_from_key() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Start from 0x30
        let items: Vec<_> = tree.iter_from(&key_with_first_byte(0x30)).collect();
        let collected_keys: Vec<u8> = items.iter().map(|(k, _)| k[0]).collect();

        // Should start from 0x30
        assert_eq!(collected_keys, vec![0x30, 0x40, 0x50, 0x60, 0x70, 0x80]);
    }

    #[test]
    fn test_iterator_from_key_not_exact() {
        let mut tree = create_test_tree();

        // Insert 0x20, 0x40, 0x60
        tree.insert(&key_with_first_byte(0x20), vec![2]).unwrap();
        tree.insert(&key_with_first_byte(0x40), vec![4]).unwrap();
        tree.insert(&key_with_first_byte(0x60), vec![6]).unwrap();
        tree.commit(0).unwrap();

        // Start from 0x30 (not exists), should start from 0x40
        let items: Vec<_> = tree.iter_from(&key_with_first_byte(0x30)).collect();
        let collected_keys: Vec<u8> = items.iter().map(|(k, _)| k[0]).collect();

        assert_eq!(collected_keys, vec![0x40, 0x60]);
    }

    #[test]
    fn test_range_basic() {
        let mut tree = create_test_tree();

        for i in 1u8..=8 {
            tree.insert(&key_with_first_byte(i * 16), vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        // Range [0x30, 0x70)
        let items: Vec<_> = tree
            .range(&key_with_first_byte(0x30), &key_with_first_byte(0x70))
            .collect();
        let collected_keys: Vec<u8> = items.iter().map(|(k, _)| k[0]).collect();

        // Should include 0x30, 0x40, 0x50, 0x60
        assert_eq!(collected_keys, vec![0x30, 0x40, 0x50, 0x60]);
    }

    #[test]
    fn test_range_empty_result() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x10), vec![1]).unwrap();
        tree.insert(&key_with_first_byte(0x80), vec![8]).unwrap();
        tree.commit(0).unwrap();

        // Range [0x20, 0x30) - no matches
        let items: Vec<_> = tree
            .range(&key_with_first_byte(0x20), &key_with_first_byte(0x30))
            .collect();

        assert!(items.is_empty());
    }

    #[test]
    fn test_iterator_matches_range_scan() {
        // Verify iterator results match existing range_scan
        let mut tree = create_test_tree();

        // Insert random data
        for i in 0u8..50 {
            let mut key = [0u8; 32];
            key[0] = i.wrapping_mul(5); // Avoid overflow
            key[1] = i;
            tree.insert(&key, vec![i]).unwrap();
        }
        tree.commit(0).unwrap();

        let start = key_with_first_byte(0x20);
        let end = key_with_first_byte(0xC0);

        // Use existing range_scan
        let old_result = tree.range_scan(&start, &end).unwrap();

        // Use new iterator
        let new_result: Vec<_> = tree.range(&start, &end).collect();

        assert_eq!(old_result.len(), new_result.len());
        for (old, new) in old_result.iter().zip(new_result.iter()) {
            assert_eq!(old.0, new.0);
            assert_eq!(old.1, new.1);
        }
    }

    #[test]
    fn test_iterator_large_tree() {
        let mut tree = create_test_tree();

        // Insert 1000 elements
        for i in 0u32..1000 {
            let mut key = [0u8; 32];
            key[0..4].copy_from_slice(&i.to_be_bytes());
            tree.insert(&key, vec![(i % 256) as u8]).unwrap();
        }
        tree.commit(0).unwrap();

        let items: Vec<_> = tree.iter().collect();
        assert_eq!(items.len(), 1000);

        // Verify order
        for i in 0..999 {
            assert!(items[i].0 < items[i + 1].0, "Should be in sorted order");
        }
    }

    #[test]
    fn test_peek_key() {
        let mut tree = create_test_tree();

        tree.insert(&key_with_first_byte(0x20), vec![2]).unwrap();
        tree.insert(&key_with_first_byte(0x40), vec![4]).unwrap();
        tree.commit(0).unwrap();

        let mut iter = tree.iter();

        // peek should not consume elements
        assert_eq!(iter.peek_key(), Some(&key_with_first_byte(0x20)));
        assert_eq!(iter.peek_key(), Some(&key_with_first_byte(0x20)));

        // next consumes elements
        let (k, _) = iter.next().unwrap();
        assert_eq!(k, key_with_first_byte(0x20));

        // Next peek
        assert_eq!(iter.peek_key(), Some(&key_with_first_byte(0x40)));
    }
}
