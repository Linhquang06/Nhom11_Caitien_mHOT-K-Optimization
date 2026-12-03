//! Node statistics collection module
//!
//! Used for analyzing node packing and LOL optimization feasibility.
//! Enabled through `node-stats` feature.

use std::sync::atomic::{AtomicU64, Ordering};

/// Packing estimate result
#[derive(Debug, Clone)]
pub struct PackingEstimate {
    /// Total number of current nodes
    pub total_nodes: u64,
    /// Number of blocks after layering by height
    pub blocks_by_height: Vec<u64>,
    /// Estimated total number of 4KB blocks needed
    pub blocks_needed: u64,
    /// RocksDB key reduction ratio (1 - blocks/nodes)
    pub reduction_ratio: f64,
}

/// LOL estimate result
#[derive(Debug, Clone)]
pub struct LolEstimate {
    /// Number of LOL candidate nodes (satisfying dense region conditions)
    pub candidates: u64,
    /// Total number of nodes with height=1
    pub total_height1: u64,
    /// Candidate ratio
    pub candidate_ratio: f64,
}

/// Node statistics collector
///
/// Uses atomic operations, supports lock-free collection during parallel commits.
pub struct NodeStats {
    /// Node size distribution (bucket by 128 bytes)
    /// bucket[i] = number of nodes with size in [i*128, (i+1)*128) range
    /// bucket[32] = nodes of 4KB+
    size_buckets: [AtomicU64; 33],

    /// Height distribution
    /// height_counts[h] = number of nodes with height=h
    height_counts: [AtomicU64; 16],

    /// Entries (len) distribution
    /// len_counts[l] = number of nodes with len=l
    len_counts: [AtomicU64; 33],

    /// Total size of nodes corresponding to height (for packing estimation)
    /// height_sizes[h] = sum of serialized sizes of all height=h nodes
    height_sizes: [AtomicU64; 16],

    /// Number of LOL candidate nodes
    lol_candidates: AtomicU64,

    /// Total number of processed internal nodes
    total_internal_nodes: AtomicU64,

    /// Total number of processed leaf nodes
    total_leaves: AtomicU64,
}

impl Default for NodeStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper macro for creating AtomicU64 arrays
macro_rules! atomic_array {
    ($size:expr) => {{
        // Use unsafe to initialize array, because AtomicU64::new is not const fn (in older Rust versions)
        #[allow(clippy::declare_interior_mutable_const)]
        const INIT: AtomicU64 = AtomicU64::new(0);
        [INIT; $size]
    }};
}

impl NodeStats {
    /// Create new statistics collector
    pub fn new() -> Self {
        Self {
            size_buckets: atomic_array!(33),
            height_counts: atomic_array!(16),
            len_counts: atomic_array!(33),
            height_sizes: atomic_array!(16),
            lol_candidates: AtomicU64::new(0),
            total_internal_nodes: AtomicU64::new(0),
            total_leaves: AtomicU64::new(0),
        }
    }

    /// Record an internal node
    ///
    /// # Parameters
    /// - `size`: Serialized byte size
    /// - `height`: Node height
    /// - `len`: Number of entries
    /// - `is_lol_candidate`: Whether it satisfies LOL (dense region) conditions
    pub fn record_internal_node(
        &self,
        size: usize,
        height: u8,
        len: usize,
        is_lol_candidate: bool,
    ) {
        // Size distribution
        let bucket = (size / 128).min(32);
        self.size_buckets[bucket].fetch_add(1, Ordering::Relaxed);

        // Height distribution
        let h = height.min(15) as usize;
        self.height_counts[h].fetch_add(1, Ordering::Relaxed);
        self.height_sizes[h].fetch_add(size as u64, Ordering::Relaxed);

        // Entries distribution
        self.len_counts[len.min(32)].fetch_add(1, Ordering::Relaxed);

        // Total count
        self.total_internal_nodes.fetch_add(1, Ordering::Relaxed);

        // LOL candidates
        if is_lol_candidate {
            self.lol_candidates.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a leaf node
    pub fn record_leaf(&self) {
        self.total_leaves.fetch_add(1, Ordering::Relaxed);
    }

    /// Compute packing estimate
    ///
    /// Assumes packing by height layers, greedily filling 4KB blocks per layer.
    pub fn compute_packing_estimate(&self) -> PackingEstimate {
        const BLOCK_SIZE: u64 = 4096;
        let mut blocks_by_height = Vec::with_capacity(16);
        let mut total_blocks: u64 = 0;

        for h in 0..16 {
            let count = self.height_counts[h].load(Ordering::Relaxed);
            let total_size = self.height_sizes[h].load(Ordering::Relaxed);

            if count == 0 {
                blocks_by_height.push(0);
                continue;
            }

            // Estimate average node size
            let avg_size = total_size / count;

            // Estimate how many nodes can fit per block
            let nodes_per_block = if avg_size > 0 {
                (BLOCK_SIZE / avg_size).max(1)
            } else {
                1
            };

            // Estimate required number of blocks
            let blocks = (count + nodes_per_block - 1) / nodes_per_block;
            blocks_by_height.push(blocks);
            total_blocks += blocks;
        }

        let total_nodes = self.total_internal_nodes.load(Ordering::Relaxed);
        let reduction_ratio = if total_nodes > 0 {
            1.0 - (total_blocks as f64 / total_nodes as f64)
        } else {
            0.0
        };

        PackingEstimate {
            total_nodes,
            blocks_by_height,
            blocks_needed: total_blocks,
            reduction_ratio,
        }
    }

    /// Compute LOL estimate
    pub fn compute_lol_estimate(&self) -> LolEstimate {
        let candidates = self.lol_candidates.load(Ordering::Relaxed);
        let total_height1 = self.height_counts[1].load(Ordering::Relaxed);
        let candidate_ratio = if total_height1 > 0 {
            candidates as f64 / total_height1 as f64
        } else {
            0.0
        };

        LolEstimate {
            candidates,
            total_height1,
            candidate_ratio,
        }
    }

    /// Get size distribution (for reporting)
    pub fn size_distribution(&self) -> Vec<(String, u64)> {
        let mut result = Vec::with_capacity(33);
        for i in 0..32 {
            let count = self.size_buckets[i].load(Ordering::Relaxed);
            if count > 0 {
                result.push((format!("{}-{}B", i * 128, (i + 1) * 128), count));
            }
        }
        let overflow = self.size_buckets[32].load(Ordering::Relaxed);
        if overflow > 0 {
            result.push(("4096+B".to_string(), overflow));
        }
        result
    }

    /// Get height distribution (for reporting)
    pub fn height_distribution(&self) -> Vec<(u8, u64, u64)> {
        let mut result = Vec::with_capacity(16);
        for h in 0..16 {
            let count = self.height_counts[h].load(Ordering::Relaxed);
            let total_size = self.height_sizes[h].load(Ordering::Relaxed);
            if count > 0 {
                result.push((h as u8, count, total_size));
            }
        }
        result
    }

    /// Get entries distribution (for reporting)
    pub fn len_distribution(&self) -> Vec<(usize, u64)> {
        let mut result = Vec::with_capacity(33);
        for len in 0..=32 {
            let count = self.len_counts[len].load(Ordering::Relaxed);
            if count > 0 {
                result.push((len, count));
            }
        }
        result
    }

    /// Get total node count
    pub fn total_nodes(&self) -> (u64, u64) {
        (
            self.total_internal_nodes.load(Ordering::Relaxed),
            self.total_leaves.load(Ordering::Relaxed),
        )
    }

    /// Reset statistics
    pub fn reset(&self) {
        for bucket in &self.size_buckets {
            bucket.store(0, Ordering::Relaxed);
        }
        for count in &self.height_counts {
            count.store(0, Ordering::Relaxed);
        }
        for count in &self.len_counts {
            count.store(0, Ordering::Relaxed);
        }
        for size in &self.height_sizes {
            size.store(0, Ordering::Relaxed);
        }
        self.lol_candidates.store(0, Ordering::Relaxed);
        self.total_internal_nodes.store(0, Ordering::Relaxed);
        self.total_leaves.store(0, Ordering::Relaxed);
    }

    /// Print statistics report
    pub fn print_report(&self) {
        println!("\n========== Node Statistics Report ==========");

        // Total node count
        let (internal, leaves) = self.total_nodes();
        println!("\n--- Node Counts ---");
        println!("Internal nodes: {}", internal);
        println!("Leaf nodes: {}", leaves);

        // Height distribution
        println!("\n--- Height Distribution ---");
        println!("{:>6} {:>10} {:>12} {:>10}", "Height", "Count", "TotalSize", "AvgSize");
        for (h, count, total_size) in self.height_distribution() {
            let avg = if count > 0 { total_size / count } else { 0 };
            println!("{:>6} {:>10} {:>12} {:>10}", h, count, total_size, avg);
        }

        // Entries distribution
        println!("\n--- Entries (len) Distribution ---");
        println!("{:>6} {:>10}", "Len", "Count");
        for (len, count) in self.len_distribution() {
            println!("{:>6} {:>10}", len, count);
        }

        // Size distribution
        println!("\n--- Size Distribution ---");
        for (range, count) in self.size_distribution() {
            println!("{:>12}: {:>10}", range, count);
        }

        // Packing estimate
        let packing = self.compute_packing_estimate();
        println!("\n--- Packing Estimate (4KB blocks, by height) ---");
        println!("Current nodes: {}", packing.total_nodes);
        println!("Estimated blocks: {}", packing.blocks_needed);
        println!(
            "Reduction ratio: {:.1}% (fewer RocksDB keys)",
            packing.reduction_ratio * 100.0
        );

        // LOL estimate
        let lol = self.compute_lol_estimate();
        println!("\n--- LOL (Dense Region) Estimate ---");
        println!("Height=1 nodes: {}", lol.total_height1);
        println!("LOL candidates: {}", lol.candidates);
        println!("Candidate ratio: {:.2}%", lol.candidate_ratio * 100.0);

        println!("\n=============================================");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_stats() {
        let stats = NodeStats::new();

        // Record some nodes
        stats.record_internal_node(200, 1, 5, false);
        stats.record_internal_node(500, 2, 10, false);
        stats.record_internal_node(150, 1, 4, true); // LOL candidate
        stats.record_leaf();
        stats.record_leaf();

        let (internal, leaves) = stats.total_nodes();
        assert_eq!(internal, 3);
        assert_eq!(leaves, 2);

        let lol = stats.compute_lol_estimate();
        assert_eq!(lol.candidates, 1);
        assert_eq!(lol.total_height1, 2);
    }

    #[test]
    fn test_packing_estimate() {
        let stats = NodeStats::new();

        // Simulate 100 nodes in height=1 layer, each 400 bytes
        for _ in 0..100 {
            stats.record_internal_node(400, 1, 8, false);
        }

        let packing = stats.compute_packing_estimate();
        assert_eq!(packing.total_nodes, 100);
        // 4096 / 400 ≈ 10 nodes/block, need ~10 blocks
        assert!(packing.blocks_needed >= 10 && packing.blocks_needed <= 15);
        assert!(packing.reduction_ratio > 0.85); // Should reduce 85%+ keys
    }
}
