//! String Key Tests
//!
//! Corresponds to string tests in C++ HOTSingleThreadedTest.cpp
//!
//! Note: Rust implementation uses fixed 32-byte keys, simulated here by hashing strings

use std::sync::Arc;
use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HashingMode, HOTTree};

#[path = "../common/mod.rs"]
mod common;

use common::sample_data::get_long_strings;

/// Helper function: Create test tree (Deferred mode)
fn create_test_tree() -> HOTTree<Blake3Hasher> {
    let db = Arc::new(kvdb_memorydb::create(1)); // 1 column: unified node/leaf storage
    HOTTree::with_mode(db, 0, HashingMode::Deferred)
}

/// Helper function: Convert string to 32-byte key
fn string_to_key(s: &str) -> [u8; 32] {
    use blake3::Hasher;
    let mut hasher = Hasher::new();
    hasher.update(s.as_bytes());
    let hash = hasher.finalize();
    let mut key = [0u8; 32];
    key.copy_from_slice(hash.as_bytes());
    key
}

/// Test: short string keys
///
/// Corresponds to C++ testShortStrings
#[test]
fn test_short_strings() {
    let mut tree = create_test_tree();

    let strings = vec![
        "a", "ab", "abc", "abcd", "abcde", "abcdef", "abcdefg", "abcdefgh",
    ];

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: long string keys
///
/// Corresponds to C++ testLongStrings
#[test]
fn test_long_strings() {
    let mut tree = create_test_tree();

    let strings = get_long_strings();

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: strings with similar prefix
///
/// Corresponds to C++ testSimilarPrefixStrings
#[test]
fn test_similar_prefix_strings() {
    let mut tree = create_test_tree();

    let prefix = "common_prefix_";
    let strings: Vec<String> = (0..100).map(|i| format!("{}{:04}", prefix, i)).collect();

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: URL-style strings
///
/// Corresponds to C++ testURLStrings
#[test]
fn test_url_strings() {
    let mut tree = create_test_tree();

    let urls = vec![
        "https://example.com/page1",
        "https://example.com/page2",
        "https://example.com/api/v1/users",
        "https://example.com/api/v1/posts",
        "https://example.com/api/v2/users",
        "https://other.com/path",
        "http://localhost:8080/test",
        "ftp://files.example.com/download",
    ];

    for url in &urls {
        let key = string_to_key(url);
        tree.insert(&key, url.as_bytes().to_vec()).unwrap();
    }

    for url in &urls {
        let key = string_to_key(url);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: file path strings
#[test]
fn test_file_path_strings() {
    let mut tree = create_test_tree();

    let paths = vec![
        "/home/user/documents/file1.txt",
        "/home/user/documents/file2.txt",
        "/home/user/downloads/archive.zip",
        "/var/log/system.log",
        "/etc/config.yaml",
        "/tmp/temp_file",
    ];

    for path in &paths {
        let key = string_to_key(path);
        tree.insert(&key, path.as_bytes().to_vec()).unwrap();
    }

    for path in &paths {
        let key = string_to_key(path);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: UUID strings
#[test]
fn test_uuid_strings() {
    let mut tree = create_test_tree();

    // Simulate UUID format
    let uuids: Vec<String> = (0..100)
        .map(|i| {
            format!(
                "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
                i * 12345,
                i * 11,
                i * 22,
                i * 33,
                i as u64 * 44444
            )
        })
        .collect();

    for uuid in &uuids {
        let key = string_to_key(uuid);
        tree.insert(&key, uuid.as_bytes().to_vec()).unwrap();
    }

    for uuid in &uuids {
        let key = string_to_key(uuid);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: mixed case strings
#[test]
fn test_mixed_case_strings() {
    let mut tree = create_test_tree();

    let strings = vec![
        "Hello",
        "hello",
        "HELLO",
        "HeLLo",
        "hElLO",
        "HelloWorld",
        "helloworld",
        "HELLOWORLD",
    ];

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: Unicode strings
#[test]
fn test_unicode_strings() {
    let mut tree = create_test_tree();

    let strings = vec![
        "Chinese",
        "Japanese",
        "한국어",
        "العربية",
        "🎉🎊",
        "mixed_chinese_test",
        "Ñoño",
        "Ελληνικά",
    ];

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: numeric strings
#[test]
fn test_numeric_strings() {
    let mut tree = create_test_tree();

    // Numeric strings in lexicographic order don't equal numeric order
    let numbers: Vec<String> = (0..1000).map(|i| format!("{}", i)).collect();

    for s in &numbers {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &numbers {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}

/// Test: empty and whitespace strings
#[test]
fn test_empty_and_whitespace_strings() {
    let mut tree = create_test_tree();

    let strings = vec!["", " ", "  ", "\t", "\n", " \t\n ", "   a   "];

    for s in &strings {
        let key = string_to_key(s);
        tree.insert(&key, s.as_bytes().to_vec()).unwrap();
    }

    for s in &strings {
        let key = string_to_key(s);
        assert!(tree.lookup(&key).unwrap().is_some());
    }
}
