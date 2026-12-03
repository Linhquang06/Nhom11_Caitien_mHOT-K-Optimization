//! Key Distribution Module
//!
//! Provides common key generation utilities for Nurgle analysis experiments.
//! Used by both HOT and MPT analysis tools.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Key distribution type
#[derive(Debug, Clone, Copy)]
pub enum KeyDistribution {
    /// Fully random 256-bit (simulates real Ethereum scenario)
    ///
    /// Ethereum State Trie and Storage Trie both use keccak256(key) as trie key,
    /// which makes all keys uniformly distributed in 256-bit space (DoS prevention design).
    Uniform256,
    /// Hot prefix distribution (hypothetical test scenario, not real Ethereum distribution)
    ///
    /// **Note**: This distribution does not simulate real Ethereum scenarios. Ethereum scatters all keys through keccak256 hashing,
    /// even when multiple users of the same contract access, their storage keys are uniformly distributed.
    ///
    /// This distribution is only used for:
    /// - Comparative testing: observe trie behavior differences when prefixes cluster
    /// - Hypothetical analysis: what if there was no keccak256 scattering
    /// - Non-Ethereum scenarios: some custom blockchains may not use hash as key
    PrefixHot {
        /// Hot prefix length (bits)
        prefix_len: usize,
        /// Number of hot prefixes
        prefix_count: usize,
        /// Hot probability
        hot_prob: f64,
    },
}

impl KeyDistribution {
    /// Return scenario name
    pub fn name(&self) -> &'static str {
        match self {
            KeyDistribution::Uniform256 => "uniform256",
            KeyDistribution::PrefixHot { .. } => "prefix_hot",
        }
    }

    /// Uniform distribution (default)
    pub fn uniform() -> Self {
        KeyDistribution::Uniform256
    }

    /// Hot prefix distribution (default parameters)
    pub fn prefix_hot_default() -> Self {
        KeyDistribution::PrefixHot {
            prefix_len: 12,
            prefix_count: 256,
            hot_prob: 0.8,
        }
    }
}

impl Default for KeyDistribution {
    fn default() -> Self {
        KeyDistribution::Uniform256
    }
}

/// Generate keys with specified distribution
pub fn generate_keys(count: usize, dist: &KeyDistribution, seed: u64) -> Vec<[u8; 32]> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut keys = Vec::with_capacity(count);

    match dist {
        KeyDistribution::Uniform256 => {
            for _ in 0..count {
                keys.push(rng.gen());
            }
        }
        KeyDistribution::PrefixHot {
            prefix_len,
            prefix_count,
            hot_prob,
        } => {
            let prefix_len = *prefix_len;
            let prefix_count = *prefix_count;
            let hot_prob = *hot_prob;

            // Pre-generate hot prefixes
            let mut prefix_rng = StdRng::seed_from_u64(seed + 1000);
            let hot_prefixes: Vec<[u8; 32]> = (0..prefix_count).map(|_| prefix_rng.gen()).collect();

            for _ in 0..count {
                let key: [u8; 32] = if rng.gen::<f64>() < hot_prob {
                    // Select a hot prefix
                    let prefix_idx = rng.gen_range(0..prefix_count);
                    let mut key = hot_prefixes[prefix_idx];
                    // Randomly fill remaining bits
                    let prefix_bytes = (prefix_len + 7) / 8;
                    for byte in &mut key[prefix_bytes..] {
                        *byte = rng.gen();
                    }
                    // Handle non-byte-aligned case
                    if prefix_len % 8 != 0 {
                        let mask = 0xFF << (8 - prefix_len % 8);
                        let random_bits: u8 = rng.gen();
                        key[prefix_bytes - 1] =
                            (key[prefix_bytes - 1] & mask) | (random_bits & !mask);
                    }
                    key
                } else {
                    // Fully random
                    rng.gen()
                };
                keys.push(key);
            }
        }
    }

    keys
}
