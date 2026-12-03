//! Arena-based storage for pending nodes during deferred hashing
//!
//! Advantages:
//! - O(1) direct index access (no hash computation)
//! - Contiguous memory layout, excellent cache locality
//! - clear() retains capacity, avoids repeated allocation

/// Leaf Arena default capacity: 100k (matches random test scale)
pub const DEFAULT_LEAF_CAPACITY: usize = 100_000;

/// Internal node Arena default capacity: 10k (~3k internal nodes needed for 100k leaves)
pub const DEFAULT_NODE_CAPACITY: usize = 10_000;

/// Arena-based storage for pending nodes during deferred hashing
///
/// Use contiguous Vec storage, direct access via index, no hash overhead.
/// No Option wrapping, all slots are valid.
pub struct PendingArena<T> {
    /// Slot storage (direct storage, no Option wrapping)
    slots: Vec<T>,
}

impl<T> PendingArena<T> {
    /// Create an empty Arena
    #[inline]
    pub fn new() -> Self {
        Self { slots: Vec::new() }
    }

    /// Create an Arena with specified capacity
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: Vec::with_capacity(capacity),
        }
    }

    /// Allocate new slot, return index
    ///
    /// Always append to the end, ensure continuity.
    #[inline]
    pub fn alloc(&mut self, value: T) -> usize {
        let index = self.slots.len();
        self.slots.push(value);
        index
    }

    /// Update value at specified index
    ///
    /// Note: index must be a valid allocated slot, otherwise will panic.
    #[inline]
    pub fn insert(&mut self, index: usize, value: T) {
        self.slots[index] = value;
    }

    /// Get reference at specified index
    #[inline]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.slots.get(index)
    }

    /// Get mutable reference at specified index
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.slots.get_mut(index)
    }

    /// Check if specified index exists
    #[inline]
    pub fn contains(&self, index: usize) -> bool {
        index < self.slots.len()
    }

    /// Check if empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Get current element count
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Clear Arena (retain capacity)
    ///
    /// Suitable for reusing Arena between epochs.
    #[inline]
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Drain all elements, return (index, value) iterator
    ///
    /// Consume all elements, retain Vec capacity.
    pub fn drain(&mut self) -> impl Iterator<Item = (usize, T)> + '_ {
        self.slots.drain(..).enumerate()
    }

    /// Get iterator for all elements (non-consuming)
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> + '_ {
        self.slots.iter().enumerate()
    }

    /// Get iterator for all values (non-consuming)
    pub fn values(&self) -> impl Iterator<Item = &T> + '_ {
        self.slots.iter()
    }
}

impl<T> Default for PendingArena<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_basic() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        // Allocate elements
        let idx0 = arena.alloc(10);
        let idx1 = arena.alloc(20);
        let idx2 = arena.alloc(30);

        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);
        assert_eq!(idx2, 2);
        assert_eq!(arena.len(), 3);
        assert!(!arena.is_empty());

        // Get elements
        assert_eq!(arena.get(0), Some(&10));
        assert_eq!(arena.get(1), Some(&20));
        assert_eq!(arena.get(2), Some(&30));
        assert_eq!(arena.get(3), None);

        // contains
        assert!(arena.contains(0));
        assert!(arena.contains(1));
        assert!(!arena.contains(100));
    }

    #[test]
    fn test_arena_insert_update() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        let idx = arena.alloc(10);
        assert_eq!(arena.get(idx), Some(&10));

        // Update existing slot
        arena.insert(idx, 100);
        assert_eq!(arena.get(idx), Some(&100));
        assert_eq!(arena.len(), 1); // len unchanged
    }

    #[test]
    fn test_arena_get_mut() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        let idx = arena.alloc(10);
        if let Some(val) = arena.get_mut(idx) {
            *val = 42;
        }
        assert_eq!(arena.get(idx), Some(&42));
    }

    #[test]
    fn test_arena_clear() {
        let mut arena: PendingArena<i32> = PendingArena::with_capacity(100);

        arena.alloc(10);
        arena.alloc(20);
        arena.alloc(30);
        assert_eq!(arena.len(), 3);

        arena.clear();
        assert_eq!(arena.len(), 0);
        assert!(arena.is_empty());
        assert_eq!(arena.get(0), None);

        // Can continue allocating
        let new_idx = arena.alloc(100);
        assert_eq!(new_idx, 0); // Start again from 0
        assert_eq!(arena.get(0), Some(&100));
    }

    #[test]
    fn test_arena_drain() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        arena.alloc(10);
        arena.alloc(20);
        arena.alloc(30);

        let drained: Vec<(usize, i32)> = arena.drain().collect();
        assert_eq!(drained, vec![(0, 10), (1, 20), (2, 30)]);
        assert!(arena.is_empty());
        assert_eq!(arena.len(), 0);

        // Capacity retained
        let new_idx = arena.alloc(100);
        assert_eq!(new_idx, 0);
    }

    #[test]
    fn test_arena_iter() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        arena.alloc(10);
        arena.alloc(20);
        arena.alloc(30);

        let items: Vec<(usize, &i32)> = arena.iter().collect();
        assert_eq!(items, vec![(0, &10), (1, &20), (2, &30)]);
    }

    #[test]
    fn test_arena_values() {
        let mut arena: PendingArena<i32> = PendingArena::new();

        arena.alloc(10);
        arena.alloc(20);
        arena.alloc(30);

        let values: Vec<&i32> = arena.values().collect();
        assert_eq!(values, vec![&10, &20, &30]);
    }
}
