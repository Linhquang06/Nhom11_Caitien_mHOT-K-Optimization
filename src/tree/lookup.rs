//! Lookup operations

use crate::hash::Hasher;
use crate::node::{NodeId, NodeRef, PersistentHOTNode};
use crate::store::{Result, StoreError};

use super::core::HOTTree;

impl<H: Hasher> HOTTree<H> {
    /// Lookup value for specified key at current version
    ///
    /// Supports lookup from pending nodes (deferred hashing mode).
    /// Checks root_ref first, then falls back to root_id.
    pub fn lookup(&self, key: &[u8; 32]) -> Result<Option<Vec<u8>>> {
        if let Some(ref root_ref) = self.root_ref {
            return self.lookup_by_ref(root_ref, key);
        }
        match self.root_id {
            Some(id) => self.lookup_internal(&id, key),
            None => Ok(None),
        }
    }

    /// Lookup via NodeRef (supports Real and Temp)
    fn lookup_by_ref(&self, node_ref: &NodeRef, key: &[u8; 32]) -> Result<Option<Vec<u8>>> {
        match node_ref {
            NodeRef::Real(node_id) => self.lookup_internal(node_id, key),
            NodeRef::Temp(tid) => self.lookup_temp(*tid, key),
        }
    }

    /// Lookup in Temp node (leaf or internal node)
    fn lookup_temp(&self, tid: u64, key: &[u8; 32]) -> Result<Option<Vec<u8>>> {
        if self.is_temp_leaf(tid) {
            let leaf = self.get_pending_leaf(tid).ok_or(StoreError::NotFound)?;
            return Ok(Self::match_leaf_key(&leaf.key, &leaf.value, key));
        }
        let node = self.get_pending_node(tid).ok_or(StoreError::NotFound)?;
        self.lookup_in_node(node, key)
    }

    /// Internal recursive lookup
    fn lookup_internal(&self, node_id: &NodeId, key: &[u8; 32]) -> Result<Option<Vec<u8>>> {
        let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
        self.lookup_in_node(&node, key)
    }

    /// Search in given node
    fn lookup_in_node(&self, node: &PersistentHOTNode, key: &[u8; 32]) -> Result<Option<Vec<u8>>> {
        let result = node.search(key);
        let child_ref = node.children[result.index];

        match child_ref {
            NodeRef::Real(id) if id.is_internal() => self.lookup_internal(&id, key),
            NodeRef::Real(id) => {
                let leaf = self.get_leaf(&id)?.ok_or(StoreError::NotFound)?;
                Ok(Self::match_leaf_key(&leaf.key, &leaf.value, key))
            }
            NodeRef::Temp(tid) => self.lookup_temp(tid, key),
        }
    }

    /// Match leaf key, return value or None
    #[inline]
    fn match_leaf_key(leaf_key: &[u8; 32], value: &[u8], key: &[u8; 32]) -> Option<Vec<u8>> {
        if leaf_key == key {
            Some(value.to_vec())
        } else {
            None
        }
    }
}
