//! Merkle Proof Tests
//!
//! Tests for HOTTree::prove() and HOTProof::verify() correctness

use std::sync::Arc;

use persistent_hot::hash::Blake3Hasher;
use persistent_hot::node::NodeId;
use persistent_hot::tree::{HOTTree, HashingMode};

#[path = "../common/mod.rs"]
mod common;

use common::sample_data::get_sequential_keys;

// ============================================================================
// Helper Functions
// ============================================================================

/// Create test tree with immediate hashing mode
#[cfg(feature = "immediate")]
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::new(db, 0)
}

/// Create test tree with deferred hashing mode
fn create_deferred_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1));
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

// ============================================================================
// Basic Tests
// ============================================================================

/// Test: prove and verify for a single key
#[test]
fn test_prove_and_verify_single_key() {
    let mut tree = create_deferred_tree();
    let key = [1u8; 32];
    let value = b"test_value".to_vec();

    // Insert and commit
    tree.insert(&key, value.clone()).unwrap();
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist after commit");

    // Generate proof
    let proof = tree
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist for inserted key");

    // Verify proof
    assert!(
        proof.verify::<Blake3Hasher>(root_id),
        "proof should verify successfully"
    );

    // Verify proof contains correct key and value
    assert_eq!(proof.key, key);
    assert_eq!(proof.value, value);
}

/// Test: prove and verify for multiple keys
#[test]
fn test_prove_and_verify_multiple_keys() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(20);

    // Insert all keys
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist after commit");

    // Generate and verify proof for each key
    for (i, key) in keys.iter().enumerate() {
        let proof = tree
            .prove(key)
            .expect("prove should not error")
            .expect(&format!("proof should exist for key {}", i));

        assert!(
            proof.verify::<Blake3Hasher>(root_id),
            "proof for key {} should verify successfully",
            i
        );

        assert_eq!(proof.key, *key);
        assert_eq!(proof.value, format!("value_{}", i).into_bytes());
    }
}

/// Test: nonexistent key returns None
#[test]
fn test_prove_nonexistent_key() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10);

    // Insert some keys
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    // Try to prove nonexistent key
    let nonexistent_key = [0xFF; 32];
    let proof = tree
        .prove(&nonexistent_key)
        .expect("prove should not error");

    assert!(
        proof.is_none(),
        "prove should return None for nonexistent key"
    );
}

/// Test: empty tree returns None
#[test]
fn test_prove_empty_tree() {
    let tree = create_deferred_tree();

    // Try to prove any key
    let key = [42u8; 32];
    let proof = tree.prove(&key).expect("prove should not error");

    assert!(proof.is_none(), "prove should return None for empty tree");
}

/// Test: verification fails with wrong root_id
#[test]
fn test_verify_with_wrong_root() {
    let mut tree = create_deferred_tree();
    let key = [1u8; 32];
    let value = b"test_value".to_vec();

    // Insert and commit
    tree.insert(&key, value.clone()).unwrap();
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist after commit");

    // Generate proof
    let proof = tree
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist for inserted key");

    // Verification with correct root should succeed
    assert!(proof.verify::<Blake3Hasher>(root_id));

    // Create a fake root_id
    let fake_root_id = NodeId::internal(0, &[0xDE; 32]);

    // Verification with wrong root should fail
    assert!(
        !proof.verify::<Blake3Hasher>(&fake_root_id),
        "proof should fail verification with wrong root_id"
    );
}

/// Test: old proof becomes invalid after updates
#[test]
fn test_prove_and_verify_after_updates() {
    let mut tree = create_deferred_tree();
    let key = [1u8; 32];

    // First insert and commit
    tree.insert(&key, b"value1".to_vec()).unwrap();
    tree.commit(0).unwrap();

    let root_id_v1 = tree
        .root_id()
        .expect("root_id should exist after first commit")
        .clone();

    // Generate first proof
    let proof_v1 = tree
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist after first insert");

    // Verify v1 proof with v1 root
    assert!(
        proof_v1.verify::<Blake3Hasher>(&root_id_v1),
        "v1 proof should verify with v1 root"
    );

    // Update value and commit
    tree.insert(&key, b"value2".to_vec()).unwrap();
    tree.commit(1).unwrap();

    let root_id_v2 = tree
        .root_id()
        .expect("root_id should exist after second commit")
        .clone();

    // Root should change
    assert_ne!(
        root_id_v1, root_id_v2,
        "root should change after value update"
    );

    // Generate second proof
    let proof_v2 = tree
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist after second insert");

    // Verify v2 proof with v2 root
    assert!(
        proof_v2.verify::<Blake3Hasher>(&root_id_v2),
        "v2 proof should verify with v2 root"
    );

    // v1 proof should fail with v2 root
    assert!(
        !proof_v1.verify::<Blake3Hasher>(&root_id_v2),
        "v1 proof should fail with v2 root"
    );

    // v2 proof should fail with v1 root
    assert!(
        !proof_v2.verify::<Blake3Hasher>(&root_id_v1),
        "v2 proof should fail with v1 root"
    );
}

// ============================================================================
// Immediate hash mode tests (verify both modes behave consistently)
// ============================================================================

/// Test: prove and verify in immediate hashing mode
#[cfg(feature = "immediate")]
#[test]
fn test_prove_and_verify_immediate_mode() {
    let mut tree = create_test_tree();
    let key = [1u8; 32];
    let value = b"test_value".to_vec();

    // Insert (immediate hash mode auto-persists)
    tree.insert(&key, value.clone()).unwrap();

    let root_id = tree.root_id().expect("root_id should exist after insert");

    // Generate proof
    let proof = tree
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist for inserted key");

    // Verify proof
    assert!(
        proof.verify::<Blake3Hasher>(root_id),
        "proof should verify successfully in immediate mode"
    );
}

/// Test: both modes produce same proof verification results
#[cfg(feature = "immediate")]
#[test]
fn test_prove_matches_immediate_and_deferred() {
    let key = [1u8; 32];
    let value = b"test_value".to_vec();

    // Immediate hash mode
    let mut tree1 = create_test_tree();
    tree1.insert(&key, value.clone()).unwrap();
    let root1 = tree1.root_id().cloned();
    let proof1 = tree1
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist");

    // Deferred hash mode
    let mut tree2 = create_deferred_tree();
    tree2.insert(&key, value.clone()).unwrap();
    tree2.commit_pending().unwrap();
    let root2 = tree2.root_id().cloned();
    let proof2 = tree2
        .prove(&key)
        .expect("prove should not error")
        .expect("proof should exist");

    // Roots should match
    assert_eq!(root1, root2, "roots should match between modes");

    // proof structure may differ (different version), but verification results should be consistent
    assert!(proof1.verify::<Blake3Hasher>(root1.as_ref().unwrap()));
    assert!(proof2.verify::<Blake3Hasher>(root2.as_ref().unwrap()));
}

// ============================================================================
// Edge Case Tests
// ============================================================================

/// Test: prove after many keys (triggering overflow)
#[test]
fn test_prove_with_overflow() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(100);

    // Insert 100 keys (trigger overflow)
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Verify all keys can successfully prove and verify
    for (i, key) in keys.iter().enumerate() {
        let proof = tree
            .prove(key)
            .expect("prove should not error")
            .expect(&format!("proof should exist for key {}", i));

        assert!(
            proof.verify::<Blake3Hasher>(root_id),
            "proof for key {} should verify",
            i
        );
    }
}

/// Test: proof path depth (multi-level tree structure)
#[test]
fn test_prove_deep_tree() {
    let mut tree = create_deferred_tree();

    // Insert 1000 keys to create deeper tree
    let keys = get_sequential_keys(1000);
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Sample verification (verify every 100th)
    for i in (0..1000).step_by(100) {
        let proof = tree
            .prove(&keys[i])
            .expect("prove should not error")
            .expect(&format!("proof should exist for key {}", i));

        assert!(
            proof.verify::<Blake3Hasher>(root_id),
            "proof for key {} should verify",
            i
        );

        // Verify path length > 0 (not single-leaf tree)
        assert!(
            !proof.path.is_empty(),
            "proof path should not be empty for deep tree"
        );
    }
}

/// Test: prove after multiple commits
#[test]
fn test_prove_after_multiple_commits() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(50);

    // Insert and commit in batches
    for (i, key) in keys.iter().take(25).enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    for (i, key) in keys.iter().skip(25).enumerate() {
        tree.insert(key, format!("v{}", i + 25).into_bytes())
            .unwrap();
    }
    tree.commit(1).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Verify all keys
    for (i, key) in keys.iter().enumerate() {
        let proof = tree
            .prove(key)
            .expect("prove should not error")
            .expect(&format!("proof should exist for key {}", i));

        assert!(
            proof.verify::<Blake3Hasher>(root_id),
            "proof for key {} should verify after multiple commits",
            i
        );
    }
}

/// Test: proof error handling for Temp nodes
#[test]
fn test_prove_requires_committed_tree() {
    let mut tree = create_deferred_tree();
    let key = [1u8; 32];

    // Insert but don't commit
    tree.insert(&key, b"value".to_vec()).unwrap();

    // prove should return error (because Temp nodes exist)
    let result = tree.prove(&key);

    // Result depends on implementation: may return Err or Ok(None)
    // According to prove.rs implementation, Temp nodes return Err
    match result {
        Err(_) => {
            // Expected behavior: Temp nodes cause error
        }
        Ok(None) => {
            // Acceptable: if implementation chooses to return None
        }
        Ok(Some(_)) => {
            panic!("prove should not return Some for uncommitted tree with Temp nodes");
        }
    }
}

// ============================================================================
// Proof Size Calculation Tests
// ============================================================================

/// Test: proof size calculation
#[test]
fn test_proof_size_calculation() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(1000);

    // Insert 1000 keys
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    // Collect proof size statistics
    let mut sizes = Vec::new();

    for key in keys.iter().take(100) {
        // Sample 100
        let proof = tree
            .prove(key)
            .expect("prove should not error")
            .expect("proof should exist");

        sizes.push(proof.calc_size());
    }

    let avg_size: f64 = sizes.iter().sum::<usize>() as f64 / sizes.len() as f64;

    println!("\n=== Proof Size Analysis (1000 keys, sample 100) ===");
    println!("Average proof size (V2 with Merkle): {:.1} bytes", avg_size);

    // Sanity check: proof should not be too large
    assert!(avg_size < 2000.0, "proof size should be reasonable");
}

/// Test: proof size scaling (V2 with Merkle)
#[test]
fn test_proof_size_scaling() {
    println!("\n=== Proof Size Scaling (V2 with Merkle) ===");
    println!("{:>10} {:>12}", "Keys", "Avg Size");

    for num_keys in [100, 500, 1000, 5000, 10000] {
        let mut tree = create_deferred_tree();
        let keys = get_sequential_keys(num_keys);

        for (i, key) in keys.iter().enumerate() {
            tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
        }
        tree.commit(0).unwrap();

        // Sample and calculate average proof size
        let sample_count = std::cmp::min(50, num_keys);
        let step = num_keys / sample_count;

        let mut total = 0usize;

        for i in (0..num_keys).step_by(step) {
            let proof = tree
                .prove(&keys[i])
                .expect("prove should not error")
                .expect("proof should exist");

            total += proof.calc_size();
        }

        let samples = (num_keys / step) as f64;
        let avg_size = total as f64 / samples;

        println!("{:>10} {:>10.1} B", num_keys, avg_size);
    }
}

// ============================================================================
// Multi-Proof Tests
// ============================================================================

/// Test: multi-proof basic functionality
#[test]
fn test_prove_multi_basic() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(50);

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Batch prove first 10 keys
    let proof_keys: Vec<[u8; 32]> = keys[..10].to_vec();
    let multi_proof = tree
        .prove_multi(&proof_keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");

    // Verify entries count is correct
    assert_eq!(multi_proof.entries.len(), 10);

    // Verify proof is valid
    assert!(
        multi_proof.verify::<Blake3Hasher>(&root_id),
        "multi_proof should verify successfully"
    );
}

/// Test: multi-proof detects tampered proof
#[test]
fn test_verify_detects_tampered_proof() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(20);

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Generate normal multi-proof
    let proof_keys: Vec<[u8; 32]> = keys[..5].to_vec();
    let mut multi_proof = tree
        .prove_multi(&proof_keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");

    // Original proof should verify successfully
    assert!(multi_proof.verify::<Blake3Hasher>(&root_id));

    // Tamper with entry value
    if !multi_proof.entries.is_empty() {
        multi_proof.entries[0].value = b"tampered_value".to_vec();

        // Tampered proof should fail verification
        assert!(
            !multi_proof.verify::<Blake3Hasher>(&root_id),
            "tampered proof should fail verification"
        );
    }
}

/// Test: multi-proof verification fails with wrong root_id
#[test]
fn test_verify_multi_with_wrong_root() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10);

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    let multi_proof = tree
        .prove_multi(&keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");

    // Correct root verifies successfully
    assert!(multi_proof.verify::<Blake3Hasher>(&root_id));

    // Create a fake root_id
    let fake_root_id = NodeId::internal(0, &[0xDE; 32]);

    // Wrong root fails verification
    assert!(
        !multi_proof.verify::<Blake3Hasher>(&fake_root_id),
        "multi_proof should fail verification with wrong root_id"
    );
}

/// Test: multiple keys route to same child
#[test]
fn test_prove_multi_same_child_routing() {
    let mut tree = create_deferred_tree();

    // Create highly similar keys (same prefix), they may route to same path
    let mut keys: Vec<[u8; 32]> = Vec::new();
    for i in 0..10u8 {
        let mut key = [0u8; 32];
        key[0] = 0xAA; // same prefix
        key[31] = i; // different suffix
        keys.push(key);
    }

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("value_{}", i).into_bytes())
            .unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Batch prove all keys
    let multi_proof = tree
        .prove_multi(&keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");

    assert_eq!(multi_proof.entries.len(), 10);
    assert!(
        multi_proof.verify::<Blake3Hasher>(&root_id),
        "multi_proof for similar keys should verify"
    );
}

/// Test: duplicate keys are deduplicated
#[test]
fn test_prove_multi_duplicate_keys() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10);

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Provide keys with duplicates
    let mut duplicate_keys = keys[..5].to_vec();
    duplicate_keys.extend_from_slice(&keys[..3]); // Add duplicates

    let multi_proof = tree
        .prove_multi(&duplicate_keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");

    // Should automatically deduplicate, only return 5 unique entries
    assert_eq!(
        multi_proof.entries.len(),
        5,
        "duplicate keys should be deduplicated"
    );
    assert!(multi_proof.verify::<Blake3Hasher>(&root_id));
}

/// Test: multi-proof with some nonexistent keys
#[test]
fn test_prove_multi_partial_nonexistent() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10);

    // Only insert first 5
    for (i, key) in keys.iter().take(5).enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    // Try to prove all 10 (last 5 don't exist)
    let result = tree
        .prove_multi(&keys)
        .expect("prove_multi should not error");

    assert!(
        result.is_none(),
        "prove_multi should return None when some keys don't exist"
    );
}

/// Test: multi-proof performance on large tree
#[test]
fn test_prove_multi_performance() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10000);

    // Insert 10000 keys
    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Batch prove 100 scattered keys
    let proof_keys: Vec<[u8; 32]> = keys.iter().step_by(100).copied().collect();

    let start = std::time::Instant::now();
    let multi_proof = tree
        .prove_multi(&proof_keys)
        .expect("prove_multi should not error")
        .expect("multi_proof should exist");
    let prove_time = start.elapsed();

    let start = std::time::Instant::now();
    let verify_result = multi_proof.verify::<Blake3Hasher>(&root_id);
    let verify_time = start.elapsed();

    assert!(verify_result, "multi_proof should verify");
    assert_eq!(multi_proof.entries.len(), proof_keys.len());

    println!("\n=== Multi-Proof Performance (10k keys, prove 100) ===");
    println!("Prove time: {:?}", prove_time);
    println!("Verify time: {:?}", verify_time);
    println!("Proof size: {} bytes", multi_proof.calc_size());
    println!("Proof levels: {}", multi_proof.proof_nodes.len());
}

/// Test: multi-proof with empty set
#[test]
fn test_prove_multi_empty_set() {
    let mut tree = create_deferred_tree();
    let keys = get_sequential_keys(10);

    for (i, key) in keys.iter().enumerate() {
        tree.insert(key, format!("v{}", i).into_bytes()).unwrap();
    }
    tree.commit(0).unwrap();

    let root_id = tree.root_id().expect("root_id should exist");

    // Empty set should return valid empty proof
    let multi_proof = tree
        .prove_multi(&[])
        .expect("prove_multi should not error")
        .expect("empty proof should exist");

    assert!(multi_proof.entries.is_empty());
    assert!(multi_proof.proof_nodes.is_empty());

    // Empty proof should verify successfully
    assert!(multi_proof.verify::<Blake3Hasher>(&root_id));
}
