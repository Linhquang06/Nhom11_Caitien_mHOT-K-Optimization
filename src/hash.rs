//! Hash function abstraction layer
//!
//! Provides modular hash support for easy switching between blake3 and keccak256.
//! This is important for benchmark fairness: performance differences between algorithms can be evaluated separately.
//!
//! # Relationship with C++ HOT
//! The original HOT does not involve hashing because it is a pure in-memory data structure.
//! The persistent version requires content-addressed storage, where each node's ID is the hash of its content.
//! This also provides a foundation for subsequent Merkleization.

use tiny_keccak::{Hasher as TinyKeccakHasher, Keccak};

/// 32-byte hash output type
pub type HashOutput = [u8; 32];

/// Hash function trait
///
/// All implementations must satisfy:
/// 1. Deterministic: same input produces same output
/// 2. Collision resistant: different inputs are extremely unlikely to produce the same output
/// 3. Fixed 32-byte output
pub trait Hasher: Sized {
    /// Compute hash value of input data
    fn hash(data: &[u8]) -> HashOutput;

    /// Return algorithm name (for logging and debugging)
    fn name() -> &'static str;

    /// Parallel commit threshold
    ///
    /// When the number of nodes in a single layer >= this threshold, use parallel processing; otherwise use serial processing.
    /// Based on benchmark tests:
    /// - Blake3: parallel processing starts showing benefits at 750 nodes (1.33x)
    /// - Keccak256: parallel processing starts showing benefits at 200 nodes (1.38x)
    const PARALLEL_THRESHOLD: usize;

    // ===== Incremental Hash API =====

    /// Create new hasher instance
    fn new_hasher() -> Self;

    /// Incrementally update data
    fn update(&mut self, data: &[u8]);

    /// Finalize hash computation
    fn finalize(self) -> HashOutput;
}

/// Blake3 hash implementation
///
/// Characteristics:
/// - Speed: ~10x faster than SHA-256, ~5x faster than keccak256
/// - Security: 256-bit security level
/// - Hardware acceleration: supports SIMD parallel computation
///
/// Recommended for performance-sensitive scenarios.
pub struct Blake3Hasher {
    inner: blake3::Hasher,
}

impl Hasher for Blake3Hasher {
    /// Blake3 parallel threshold: 750 nodes
    /// Benchmark shows parallel processing achieves 1.33x speedup at 750 nodes
    const PARALLEL_THRESHOLD: usize = 750;

    fn hash(data: &[u8]) -> HashOutput {
        blake3::hash(data).into()
    }

    fn name() -> &'static str {
        "blake3"
    }

    fn new_hasher() -> Self {
        Self {
            inner: blake3::Hasher::new(),
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    fn finalize(self) -> HashOutput {
        self.inner.finalize().into()
    }
}

/// Keccak256 hash implementation
///
/// Characteristics:
/// - Ethereum ecosystem standard (compatible with H256 type)
/// - ZK-SNARK friendly (partial circuit implementations)
/// - Widely verified security
///
/// Recommended for scenarios requiring compatibility with Ethereum toolchain.
pub struct Keccak256Hasher {
    inner: tiny_keccak::Keccak,
}

impl Hasher for Keccak256Hasher {
    /// Keccak256 parallel threshold: 200 nodes
    /// Benchmark shows parallel processing achieves 1.38x speedup at 200 nodes
    const PARALLEL_THRESHOLD: usize = 200;

    fn hash(data: &[u8]) -> HashOutput {
        let mut output = [0u8; 32];
        let mut hasher = Keccak::v256();
        hasher.update(data);
        hasher.finalize(&mut output);
        output
    }

    fn name() -> &'static str {
        "keccak256"
    }

    fn new_hasher() -> Self {
        Self {
            inner: Keccak::v256(),
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    fn finalize(self) -> HashOutput {
        let mut output = [0u8; 32];
        self.inner.finalize(&mut output);
        output
    }
}

