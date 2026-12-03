//! Commit cache policy tests
//!
//! Verifies that CommitCachePolicy controls cache update behavior during commit

use std::sync::Arc;
use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{CommitCachePolicy, HashingMode, HOTTree};

#[test]
fn commit_cache_policy_none_skips_cache_updates() {
    let db = Arc::new(kvdb_memorydb::create(1));
    let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred)
        .with_commit_cache_policy(CommitCachePolicy::None);

    tree.insert(&[1u8; 32], b"v1".to_vec()).unwrap();
    tree.insert(&[2u8; 32], b"v2".to_vec()).unwrap();
    tree.commit_pending().unwrap();

    // Under None policy, cache should be empty after commit
    assert_eq!(tree.node_cache.borrow().len(), 0);
    assert_eq!(tree.leaf_cache.borrow().len(), 0);
}

#[test]
fn commit_cache_policy_all_updates_caches() {
    let db = Arc::new(kvdb_memorydb::create(1));
    let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred)
        .with_commit_cache_policy(CommitCachePolicy::All);

    tree.insert(&[1u8; 32], b"v1".to_vec()).unwrap();
    tree.insert(&[2u8; 32], b"v2".to_vec()).unwrap();
    tree.commit_pending().unwrap();

    // Under All policy, cache should contain data
    // 2 leaves + 1 internal node (root)
    assert!(tree.leaf_cache.borrow().len() > 0);
    assert!(tree.node_cache.borrow().len() > 0);
}

#[test]
fn commit_cache_policy_nodes_only_skips_leaves() {
    let db = Arc::new(kvdb_memorydb::create(1));
    let mut tree = HOTTree::<Blake3Hasher>::with_mode(db, 0, HashingMode::Deferred)
        .with_commit_cache_policy(CommitCachePolicy::NodesOnly);

    tree.insert(&[1u8; 32], b"v1".to_vec()).unwrap();
    tree.insert(&[2u8; 32], b"v2".to_vec()).unwrap();
    tree.commit_pending().unwrap();

    // Under NodesOnly policy, leaf cache should be empty, node cache should contain data
    assert_eq!(tree.leaf_cache.borrow().len(), 0);
    assert!(tree.node_cache.borrow().len() > 0);
}
