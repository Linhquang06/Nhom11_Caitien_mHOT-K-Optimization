//! HOTTree analysis methods
//!
//! Contains tree depth statistics, path analysis, structure analysis
//! (full chain distribution, pushdown vulnerability), and other utility methods.

use std::collections::{HashMap, VecDeque};

use crate::hash::Hasher;
use crate::node::NodeRef;
use crate::store::{Result, StoreError};

use super::core::{HOTTree, PathNodeInfo};

// ============================================================================
// Structure Analysis Result
// ============================================================================

/// HOT tree structure analysis result
///
/// Contains full chain distribution and leaf pushdown vulnerability analysis.
#[derive(Debug, Clone, Default)]
pub struct StructureAnalysisResult {
    // Basic statistics
    /// Total key count
    pub total_keys: usize,
    /// Total internal node count
    pub total_nodes: usize,
    /// Maximum tree depth
    pub max_depth: usize,
    /// Average depth
    pub avg_depth: f64,
    /// Node capacity k
    pub k: usize,

    // Full chain statistics (Full Chain Analysis)
    /// Full chain length distribution: len -> occurrence count
    /// Full chain definition: number of consecutive full nodes (r = k) from leaf to root
    pub full_chain_distribution: HashMap<usize, usize>,
    /// Total full chain count (all chains with len >= 1)
    pub total_full_chains: usize,
    /// Maximum full chain length
    pub max_full_chain_len: usize,

    // Pushdown analysis
    /// Pushdown vulnerable leaf count (leaves in nodes with h > 1)
    pub pushdown_vulnerable_count: usize,
    /// Container height distribution: h -> occurrence count
    pub pushdown_container_height_dist: HashMap<u8, usize>,
    /// Internal node count with h > 1
    pub internal_nodes_h_gt_1: usize,

    // Height gap analysis (g* analysis)
    /// Height gap position g* distribution: g* -> occurrence count
    /// g* = max{i : h(u_i) + 1 < h(u_{i-1})}, or 0 if none exists
    /// g* represents the first "height gap" position found from leaf to root
    pub gap_position_distribution: HashMap<usize, usize>,

    // Internal statistics (for computing averages)
    depth_sum: usize,
    leaf_count: usize,
}

// ============================================================================
// Leaf Path Info (PathMask + Last Prefix Bit)
// ============================================================================

/// Leaf node path information
///
/// Contains PathMask and max(D_path) from root to leaf.
#[derive(Debug, Clone)]
pub struct LeafPathInfo {
    /// Complete key of the leaf
    pub key: [u8; 32],
    /// PathMask: union of extraction_masks from all **ancestor nodes** (excluding leaf's container node) on path from root to leaf
    pub path_mask: [u64; 4],
    /// Exact max(D_path): last discriminative bit the leaf passes through in BiNode tree
    ///
    /// This is the key value in attack analysis: bits to forge = max_d_path + |bits in PathMask > max_d_path|
    pub max_d_path: u16,
    /// Depth of leaf in tree (number of nodes from root)
    pub depth: usize,
}

// ============================================================================
// Pull Up Availability Analysis
// ============================================================================

/// H=2 attack target analysis result
#[derive(Debug, Clone)]
struct H2Target {
    ancestor_full_count: usize,    // Number of full nodes in ancestor chain
    h2_entries: usize,             // h=2's own entries
    h2_slack: usize,               // How many more entries h=2 needs to be full
    h2_gap_size: usize,            // h=2 gap size (last_disc - parent_max_d_path)
    best_h1_first_disc: u16,       // Maximum first_disc_bit among h=1 children
    best_h1_can_consecutive: bool, // Whether this h=1 can form consecutive disc bits
    best_h1_entries: usize,        // Current entries of this h=1
    best_h1_pmdp: u16,             // parent_max_d_path of this h=1
}

/// Node Pull Up availability analysis result
#[derive(Debug, Clone, Default)]
pub struct PullUpAnalysis {
    /// Node count already meeting criteria (max_span >= k)
    pub already_sufficient: usize,
    /// Node count with available BiNode in children
    pub has_pullup_candidate: usize,
    /// Node count with no available BiNode
    pub no_pullup_candidate: usize,
    /// Minimum pull up count distribution
    pub min_pullup_count_dist: HashMap<usize, usize>,
}

impl LeafPathInfo {
    /// Calculate number of valid bits in PathMask (sum of spans)
    pub fn path_mask_size(&self) -> usize {
        self.path_mask.iter().map(|m| m.count_ones() as usize).sum()
    }

    /// Calculate number of bits in PathMask greater than max_d_path
    ///
    /// These are discriminative bits in deeper nodes, requiring additional control.
    pub fn path_mask_bits_after_max_d_path(&self) -> usize {
        let mut count = 0usize;
        for (chunk_idx, &mask) in self.path_mask.iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let base = (chunk_idx * 64) as u16;
            let mut m = mask;
            while m != 0 {
                // u64 bit position (0 = LSB, 63 = MSB)
                let u64_pos = m.trailing_zeros() as u16;
                // Convert to key bit position (MSB-first)
                let key_pos = base + (63 - u64_pos);
                if key_pos > self.max_d_path {
                    count += 1;
                }
                m &= m - 1;
            }
        }
        count
    }

    /// Calculate number of bits to forge (exact value)
    ///
    /// Formula: max_d_path + |bits in PathMask > max_d_path|
    ///
    /// This is the total number of bits the attacker needs to control:
    /// - First max_d_path bits must match victim to reach the correct leaf
    /// - Bits in PathMask > max_d_path are in deeper nodes, requiring additional precise control
    pub fn bits_to_forge(&self) -> usize {
        self.max_d_path as usize + self.path_mask_bits_after_max_d_path()
    }
}

impl<H: Hasher> HOTTree<H> {
    // ========== Depth Statistics Methods ==========

    /// Collect depth distribution of all leaves
    ///
    /// Returns `Vec<u64>`, where `result[i]` = number of leaves at depth i.
    /// Depth definition: path length from leaf to root (root is depth=0).
    ///
    /// # Note
    ///
    /// - Immediate hashing mode: directly traverses committed nodes
    /// - Deferred hashing mode: traverses pending nodes
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<u64>)`: depth histogram
    /// - `Err(_)`: storage error
    pub fn collect_leaf_depths(&self) -> Result<Vec<u64>> {
        // Determine root node reference
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(vec![]),
            },
        };

        let mut depth_counts: Vec<u64> = Vec::new();
        let mut queue: VecDeque<(NodeRef, u32)> = VecDeque::new();
        queue.push_back((root_ref, 0));

        while let Some((node_ref, depth)) = queue.pop_front() {
            match &node_ref {
                NodeRef::Real(id) if id.is_leaf() => {
                    if depth as usize >= depth_counts.len() {
                        depth_counts.resize(depth as usize + 1, 0);
                    }
                    depth_counts[depth as usize] += 1;
                }
                NodeRef::Real(node_id) => {
                    let node = self
                        .get_node(node_id)?
                        .ok_or_else(|| StoreError::NotFound)?;
                    // Only traverse valid children (fix: previously traversing all 32 slots caused INVALID_TEMP_ID to be misidentified as leaf)
                    for i in 0..node.len() {
                        queue.push_back((node.children[i], depth + 1));
                    }
                }
                NodeRef::Temp(tid) => {
                    if self.is_temp_leaf(*tid) {
                        if depth as usize >= depth_counts.len() {
                            depth_counts.resize(depth as usize + 1, 0);
                        }
                        depth_counts[depth as usize] += 1;
                    } else if let Some(node) = self.get_pending_node(*tid) {
                        // Only traverse valid children
                        for i in 0..node.len() {
                            queue.push_back((node.children[i], depth + 1));
                        }
                    }
                }
            }
        }

        Ok(depth_counts)
    }

    // ========== Path Analysis Methods ==========

    /// Get detailed information of each node on the path from root to key
    ///
    /// # Returns
    ///
    /// - `Ok(Some(Vec<PathNodeInfo>))`: entry count and height of each node on the path
    /// - `Ok(None)`: key does not exist
    /// - `Err(_)`: storage error
    pub fn path_analysis(&self, key: &[u8; 32]) -> Result<Option<Vec<PathNodeInfo>>> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(None),
            },
        };

        let mut path_info = Vec::new();
        let mut current_ref = root_ref;

        loop {
            match &current_ref {
                NodeRef::Real(id) if id.is_leaf() => {
                    let leaf = self.get_leaf(id)?.ok_or_else(|| StoreError::NotFound)?;
                    if &leaf.key == key {
                        return Ok(Some(path_info));
                    } else {
                        return Ok(None);
                    }
                }
                NodeRef::Real(node_id) => {
                    let node = self
                        .get_node(node_id)?
                        .ok_or_else(|| StoreError::NotFound)?;
                    let result = node.search(key);
                    path_info.push(PathNodeInfo {
                        node_ref: current_ref,
                        matched_index: result.index,
                    });
                    current_ref = node.children[result.index];
                }
                NodeRef::Temp(tid) => {
                    // Determine if leaf or internal node based on LEAF_FLAG
                    if self.is_temp_leaf(*tid) {
                        if let Some(leaf) = self.get_pending_leaf(*tid) {
                            if &leaf.key == key {
                                return Ok(Some(path_info));
                            } else {
                                return Ok(None);
                            }
                        }
                        return Err(StoreError::NotFound);
                    }
                    if let Some(node) = self.get_pending_node(*tid) {
                        let result = node.search(key);
                        path_info.push(PathNodeInfo {
                            node_ref: current_ref,
                            matched_index: result.index,
                        });
                        current_ref = node.children[result.index];
                    } else {
                        return Err(StoreError::NotFound);
                    }
                }
            }
        }
    }

    /// Collect span (number of discriminative bits) distribution of all internal nodes
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<u64>)`: span histogram, where `result[i]` = number of nodes with span i
    /// - `Err(_)`: storage error
    ///
    /// # Usage
    ///
    /// For analyzing SIMD optimization potential:
    /// - span <= 8: can use u8 partial keys (single AVX2)
    /// - span 9-16: can use u16 partial keys (two AVX2)
    /// - span 17-31: requires u32 partial keys (four AVX2)
    pub fn collect_span_distribution(&self) -> Result<Vec<u64>> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(vec![]),
            },
        };

        let mut span_counts: Vec<u64> = vec![0; 33]; // span 0-32
        let mut queue: VecDeque<NodeRef> = VecDeque::new();
        queue.push_back(root_ref);

        while let Some(node_ref) = queue.pop_front() {
            match &node_ref {
                NodeRef::Real(id) if id.is_leaf() => {
                    // Leaf nodes are not counted
                }
                NodeRef::Real(node_id) => {
                    let node = self
                        .get_node(node_id)?
                        .ok_or_else(|| StoreError::NotFound)?;
                    let span = node.span() as usize;
                    if span < span_counts.len() {
                        span_counts[span] += 1;
                    }
                    // Only traverse valid children
                    for i in 0..node.len() {
                        queue.push_back(node.children[i]);
                    }
                }
                NodeRef::Temp(tid) => {
                    if self.is_temp_leaf(*tid) {
                        // Leaf nodes are not counted
                    } else if let Some(node) = self.get_pending_node(*tid) {
                        let span = node.span() as usize;
                        if span < span_counts.len() {
                            span_counts[span] += 1;
                        }
                        // Only traverse valid children
                        for i in 0..node.len() {
                            queue.push_back(node.children[i]);
                        }
                    }
                }
            }
        }

        Ok(span_counts)
    }

    /// Collect all leaf keys
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<[u8; 32]>)`: keys of all leaves
    /// - `Err(_)`: storage error
    ///
    /// # Note
    ///
    /// For large trees, this method consumes significant memory. Consider using with sampling.
    pub fn collect_leaf_keys(&self) -> Result<Vec<[u8; 32]>> {
        // Determine root node reference
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(vec![]),
            },
        };

        let mut keys = Vec::new();
        let mut queue: VecDeque<NodeRef> = VecDeque::new();
        queue.push_back(root_ref);

        while let Some(node_ref) = queue.pop_front() {
            match &node_ref {
                NodeRef::Real(id) if id.is_leaf() => {
                    let leaf = self.get_leaf(id)?.ok_or_else(|| StoreError::NotFound)?;
                    keys.push(leaf.key);
                }
                NodeRef::Real(node_id) => {
                    let node = self
                        .get_node(node_id)?
                        .ok_or_else(|| StoreError::NotFound)?;
                    // Only traverse valid children
                    for i in 0..node.len() {
                        queue.push_back(node.children[i]);
                    }
                }
                NodeRef::Temp(tid) => {
                    // Determine if leaf or internal node based on LEAF_FLAG
                    if self.is_temp_leaf(*tid) {
                        if let Some(leaf) = self.get_pending_leaf(*tid) {
                            keys.push(leaf.key);
                        }
                    } else if let Some(node) = self.get_pending_node(*tid) {
                        // Only traverse valid children
                        for i in 0..node.len() {
                            queue.push_back(node.children[i]);
                        }
                    }
                }
            }
        }

        Ok(keys)
    }

    // ========== Structure Analysis Methods (Full Chain & Pushdown) ==========

    /// Analyze tree structure, obtain full chain distribution and pushdown vulnerability
    ///
    /// # Features
    ///
    /// 1. **Full chain analysis**: Statistics of consecutive full node (r = k) chain lengths from leaf to root
    /// 2. **Pushdown identification**: Find leaves in nodes with h > 1, these leaves can trigger pushdown via single insertion
    ///
    /// # Parameters
    ///
    /// - `k`: Node capacity (typically 32)
    ///
    /// # Returns
    ///
    /// - `Ok(StructureAnalysisResult)`: Analysis result
    /// - `Err(_)`: Storage error
    pub fn analyze_structure(&self, k: usize) -> Result<StructureAnalysisResult> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(StructureAnalysisResult::default()),
            },
        };

        let mut result = StructureAnalysisResult::default();
        result.k = k;

        // DFS traversal, tracking path
        self.traverse_for_structure_analysis(
            &root_ref,
            Vec::new(), // path: Vec<(entry_count, height)>
            0,          // current depth
            &mut result,
        )?;

        // Calculate statistics
        if result.leaf_count > 0 {
            result.avg_depth = result.depth_sum as f64 / result.leaf_count as f64;
        }

        // Calculate full chain statistics
        result.total_full_chains = result
            .full_chain_distribution
            .iter()
            .filter(|(&len, _)| len >= 1)
            .map(|(_, &count)| count)
            .sum();
        result.max_full_chain_len = result
            .full_chain_distribution
            .keys()
            .cloned()
            .max()
            .unwrap_or(0);

        Ok(result)
    }

    /// DFS traversal helper function
    fn traverse_for_structure_analysis(
        &self,
        node_ref: &NodeRef,
        path: Vec<(usize, u8)>, // (entry_count, height)
        depth: usize,
        result: &mut StructureAnalysisResult,
    ) -> Result<()> {
        match node_ref {
            NodeRef::Real(id) if id.is_leaf() => {
                // Single leaf node (root is leaf case)
                result.total_keys += 1;
                result.leaf_count += 1;
                result.depth_sum += depth;
                result.max_depth = result.max_depth.max(depth);
                // No parent node, full chain length is 0
                *result.full_chain_distribution.entry(0).or_insert(0) += 1;
                Ok(())
            }
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                self.process_internal_node_for_analysis(&node, path, depth, result)
            }
            NodeRef::Temp(tid) => {
                if self.is_temp_leaf(*tid) {
                    // Pending leaf node
                    result.total_keys += 1;
                    result.leaf_count += 1;
                    result.depth_sum += depth;
                    result.max_depth = result.max_depth.max(depth);
                    *result.full_chain_distribution.entry(0).or_insert(0) += 1;
                    Ok(())
                } else if let Some(node) = self.get_pending_node(*tid) {
                    self.process_internal_node_for_analysis(node, path, depth, result)
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    /// Process internal node
    fn process_internal_node_for_analysis(
        &self,
        node: &crate::node::PersistentHOTNode,
        path: Vec<(usize, u8)>,
        depth: usize,
        result: &mut StructureAnalysisResult,
    ) -> Result<()> {
        result.total_nodes += 1;
        let entry_count = node.len();
        let height = node.height;
        let k = result.k;

        // Update current path
        let mut current_path = path;
        current_path.push((entry_count, height));

        // Internal node with h > 1 statistics
        if height > 1 {
            result.internal_nodes_h_gt_1 += 1;
        }

        // Only traverse valid child nodes
        for i in 0..entry_count {
            let child = &node.children[i];
            if self.is_leaf_entry(child) {
                // Leaf entry processing
                result.total_keys += 1;
                result.leaf_count += 1;
                result.depth_sum += depth + 1;
                result.max_depth = result.max_depth.max(depth + 1);

                if height > 1 {
                    // Leaf in node with h > 1 - Pushdown vulnerable
                    result.pushdown_vulnerable_count += 1;
                    *result
                        .pushdown_container_height_dist
                        .entry(height)
                        .or_insert(0) += 1;
                }

                // Analyze full chain
                self.analyze_full_chain(&current_path, k, result);
            } else {
                // Child node pointer - recursive traversal
                self.traverse_for_structure_analysis(
                    child,
                    current_path.clone(),
                    depth + 1,
                    result,
                )?;
            }
        }

        Ok(())
    }

    /// Check if NodeRef is a leaf entry
    fn is_leaf_entry(&self, node_ref: &NodeRef) -> bool {
        match node_ref {
            NodeRef::Real(node_id) => node_id.is_leaf(),
            NodeRef::Temp(tid) => self.is_temp_leaf(*tid),
        }
    }

    /// Analyze full chain length and height gap position g* for a single path
    fn analyze_full_chain(
        &self,
        path: &[(usize, u8)], // (entry_count, height)
        k: usize,
        result: &mut StructureAnalysisResult,
    ) {
        if path.is_empty() {
            *result.full_chain_distribution.entry(0).or_insert(0) += 1;
            *result.gap_position_distribution.entry(0).or_insert(0) += 1;
            return;
        }

        // 1. Count consecutive full nodes from leaf to root
        let mut full_chain_len = 0;
        for i in (0..path.len()).rev() {
            let r_i = path[i].0;
            if r_i == k {
                full_chain_len += 1;
            } else {
                break;
            }
        }
        *result
            .full_chain_distribution
            .entry(full_chain_len)
            .or_insert(0) += 1;

        // 2. Calculate height gap position g*
        // g* = max{i : h(u_i) + 1 < h(u_{i-1})}
        // Traverse from leaf to root, find first height gap
        let mut g_star = 0;
        for i in 1..path.len() {
            let h_i = path[i].1; // Current node height
            let h_prev = path[i - 1].1; // Parent node height
                                        // Height gap condition: h(u_i) + 1 < h(u_{i-1})
            if (h_i as usize + 1) < h_prev as usize {
                g_star = i;
            }
        }
        *result.gap_position_distribution.entry(g_star).or_insert(0) += 1;
    }

    /// Get full chain length for specified key path
    ///
    /// # Returns
    ///
    /// - `Ok(Some(len))`: Full chain length
    /// - `Ok(None)`: Key does not exist
    /// - `Err(_)`: Storage error
    pub fn get_full_chain_length(&self, key: &[u8; 32], k: usize) -> Result<Option<usize>> {
        let path = match self.path_analysis(key)? {
            Some(p) => p,
            None => return Ok(None),
        };

        let mut full_chain_len = 0;
        for i in (0..path.len()).rev() {
            let node = self
                .get_node_by_ref(&path[i].node_ref)?
                .ok_or(StoreError::NotFound)?;
            if node.len() == k {
                full_chain_len += 1;
            } else {
                break;
            }
        }

        Ok(Some(full_chain_len))
    }

    /// Check if specified key can trigger leaf pushdown
    ///
    /// # Returns
    ///
    /// - `Ok(Some(true))`: Can trigger pushdown (leaf's container node has h > 1)
    /// - `Ok(Some(false))`: Cannot trigger pushdown
    /// - `Ok(None)`: Key does not exist
    /// - `Err(_)`: Storage error
    pub fn can_trigger_pushdown(&self, key: &[u8; 32]) -> Result<Option<bool>> {
        let path = match self.path_analysis(key)? {
            Some(p) => p,
            None => return Ok(None),
        };

        if path.is_empty() {
            // Leaf is root node
            return Ok(Some(false));
        }

        // Get leaf's parent node
        let leaf_parent = self
            .get_node_by_ref(&path.last().unwrap().node_ref)?
            .ok_or(StoreError::NotFound)?;

        Ok(Some(leaf_parent.height > 1))
    }

    /// Get height gap position g* for specified key
    ///
    /// g* = max{i : h(u_i) + 1 < h(u_{i-1})}, or 0 if none exists
    ///
    /// # Description
    ///
    /// - g* = 0 means no gap, overflow needs to propagate from root
    /// - g* > 0 means there's a gap at depth g*, overflow only needs to propagate from g* to leaf
    ///
    /// # Returns
    ///
    /// - `Ok(Some(g_star))`: Height gap position
    /// - `Ok(None)`: key does not exist
    /// - `Err(_)`: Storage error
    pub fn get_gap_position(&self, key: &[u8; 32]) -> Result<Option<usize>> {
        let path = match self.path_analysis(key)? {
            Some(p) => p,
            None => return Ok(None),
        };

        if path.is_empty() {
            return Ok(Some(0));
        }

        // Collect height of each node on path
        let mut heights: Vec<u8> = Vec::with_capacity(path.len());
        for info in &path {
            let node = self
                .get_node_by_ref(&info.node_ref)?
                .ok_or(StoreError::NotFound)?;
            heights.push(node.height);
        }

        // Calculate g*
        let mut g_star = 0;
        for i in 1..heights.len() {
            let h_i = heights[i];
            let h_prev = heights[i - 1];
            if (h_i as usize + 1) < h_prev as usize {
                g_star = i;
            }
        }

        Ok(Some(g_star))
    }

    // ========== Leaf Path Info Collection Methods ==========

    /// Collect path information for all leaves (PathMask and max(D_path))
    ///
    /// For each leaf, compute:
    /// - `path_mask`: Union of extraction_masks from all **ancestor nodes** (from root to leaf)
    /// - `max_d_path`: Last discriminative bit the leaf passes through in BiNode tree (exact value)
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<LeafPathInfo>)`: Path information for all leaves
    /// - `Err(_)`: Storage error
    pub fn collect_leaf_path_info(&self) -> Result<Vec<LeafPathInfo>> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(vec![]),
            },
        };

        let mut results = Vec::new();
        // path_masks[i] = accumulated PathMask when reaching depth i
        self.collect_leaf_path_info_recursive(
            &root_ref,
            [0u64; 4], // Initial PathMask is empty
            0,         // Depth
            &mut results,
        )?;

        Ok(results)
    }

    /// Recursively collect leaf path information
    fn collect_leaf_path_info_recursive(
        &self,
        node_ref: &NodeRef,
        path_mask: [u64; 4], // Currently accumulated PathMask (excluding current node)
        depth: usize,
        results: &mut Vec<LeafPathInfo>,
    ) -> Result<()> {
        match node_ref {
            // Single leaf node (case where root is leaf)
            NodeRef::Real(id) if id.is_leaf() => {
                let leaf = self.get_leaf(id)?.ok_or(StoreError::NotFound)?;
                results.push(LeafPathInfo {
                    key: leaf.key,
                    path_mask,
                    max_d_path: 0, // Root leaf has no parent node
                    depth,
                });
                Ok(())
            }
            // Internal node
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                self.process_node_for_path_info(&node, path_mask, depth, results)
            }
            // Pending leaf
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                if let Some(leaf) = self.get_pending_leaf(*tid) {
                    results.push(LeafPathInfo {
                        key: leaf.key,
                        path_mask,
                        max_d_path: 0,
                        depth,
                    });
                }
                Ok(())
            }
            // Pending internal node
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    self.process_node_for_path_info(node, path_mask, depth, results)
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    /// Process internal node to collect leaf path information
    fn process_node_for_path_info(
        &self,
        node: &crate::node::PersistentHOTNode,
        path_mask: [u64; 4],
        depth: usize,
        results: &mut Vec<LeafPathInfo>,
    ) -> Result<()> {
        // Update PathMask: add current node's extraction_masks
        let mut new_path_mask = path_mask;
        for i in 0..4 {
            new_path_mask[i] |= node.extraction_masks[i];
        }

        // Traverse all valid children
        for i in 0..node.len() {
            let child = &node.children[i];
            if self.is_leaf_entry(child) {
                // Direct leaf: compute exact max(D_path)
                let max_d_path = node.compute_max_d_path(i).unwrap_or(0);

                match child {
                    NodeRef::Real(id) => {
                        let leaf = self.get_leaf(id)?.ok_or(StoreError::NotFound)?;
                        results.push(LeafPathInfo {
                            key: leaf.key,
                            path_mask, // Ancestor mask (excluding current node)
                            max_d_path,
                            depth: depth + 1,
                        });
                    }
                    NodeRef::Temp(tid) => {
                        if let Some(leaf) = self.get_pending_leaf(*tid) {
                            results.push(LeafPathInfo {
                                key: leaf.key,
                                path_mask,
                                max_d_path,
                                depth: depth + 1,
                            });
                        }
                    }
                }
            } else {
                // Child node: recursively traverse (pass updated PathMask)
                self.collect_leaf_path_info_recursive(
                    child,
                    new_path_mask, // Includes current node's PathMask
                    depth + 1,
                    results,
                )?;
            }
        }

        Ok(())
    }

    /// Get path information for specified key
    ///
    /// # Returns
    ///
    /// - `Ok(Some(LeafPathInfo))`: Path information when key exists
    /// - `Ok(None)`: key does not exist
    /// - `Err(_)`: Storage error
    pub fn get_leaf_path_info(&self, key: &[u8; 32]) -> Result<Option<LeafPathInfo>> {
        let path = match self.path_analysis(key)? {
            Some(p) => p,
            None => return Ok(None),
        };

        // Calculate PathMask (union of all ancestor nodes' masks)
        let mut path_mask = [0u64; 4];
        for info in &path {
            let node = self
                .get_node_by_ref(&info.node_ref)?
                .ok_or(StoreError::NotFound)?;
            for i in 0..4 {
                path_mask[i] |= node.extraction_masks[i];
            }
        }

        // Get information about leaf's container node
        if path.is_empty() {
            // Root is leaf
            return Ok(Some(LeafPathInfo {
                key: *key,
                path_mask: [0u64; 4],
                max_d_path: 0,
                depth: 0,
            }));
        }

        let leaf_parent_info = path.last().unwrap();
        let leaf_parent = self
            .get_node_by_ref(&leaf_parent_info.node_ref)?
            .ok_or(StoreError::NotFound)?;

        // Compute exact max(D_path)
        let matched_index = leaf_parent_info.matched_index;
        let max_d_path = leaf_parent.compute_max_d_path(matched_index).unwrap_or(0);

        // PathMask excludes leaf's container node
        let mut ancestor_path_mask = [0u64; 4];
        for (i, info) in path.iter().enumerate() {
            if i < path.len() - 1 {
                let node = self
                    .get_node_by_ref(&info.node_ref)?
                    .ok_or(StoreError::NotFound)?;
                for j in 0..4 {
                    ancestor_path_mask[j] |= node.extraction_masks[j];
                }
            }
        }

        Ok(Some(LeafPathInfo {
            key: *key,
            path_mask: ancestor_path_mask,
            max_d_path,
            depth: path.len(),
        }))
    }

    /// Print leaf path information statistics summary in readable format
    pub fn print_leaf_path_info_summary(&self) -> Result<()> {
        let infos = self.collect_leaf_path_info()?;

        if infos.is_empty() {
            eprintln!("Tree is empty.");
            return Ok(());
        }

        eprintln!("=== Leaf Path Info Summary ===");
        eprintln!("Total leaves: {}", infos.len());

        // PathMask size distribution
        let mut path_mask_sizes: Vec<usize> =
            infos.iter().map(|info| info.path_mask_size()).collect();
        path_mask_sizes.sort();

        let min_size = path_mask_sizes[0];
        let max_size = *path_mask_sizes.last().unwrap();
        let median_size = path_mask_sizes[path_mask_sizes.len() / 2];
        let avg_size: f64 =
            path_mask_sizes.iter().sum::<usize>() as f64 / path_mask_sizes.len() as f64;

        eprintln!("\nPathMask size distribution:");
        eprintln!("  Min: {}", min_size);
        eprintln!("  Max: {}", max_size);
        eprintln!("  Median: {}", median_size);
        eprintln!("  Average: {:.2}", avg_size);

        // max_d_path distribution
        let mut d_paths: Vec<u16> = infos.iter().map(|info| info.max_d_path).collect();
        d_paths.sort();

        eprintln!("\nmax(D_path) distribution:");
        eprintln!("  Min: {}", d_paths[0]);
        eprintln!("  Max: {}", *d_paths.last().unwrap());
        eprintln!("  Median: {}", d_paths[d_paths.len() / 2]);

        // bits_to_forge distribution
        let mut forge_bits: Vec<usize> = infos.iter().map(|info| info.bits_to_forge()).collect();
        forge_bits.sort();

        eprintln!("\nBits to forge distribution:");
        eprintln!("  Min: {}", forge_bits[0]);
        eprintln!("  Max: {}", *forge_bits.last().unwrap());
        eprintln!("  Median: {}", forge_bits[forge_bits.len() / 2]);
        eprintln!(
            "  Average: {:.2}",
            forge_bits.iter().sum::<usize>() as f64 / forge_bits.len() as f64
        );

        Ok(())
    }

    // ========== Max Span for Normal Insert Statistics ==========

    /// Collect max_span_for_normal_insert values for all internal nodes
    ///
    /// For each internal node, compute `last_disc_bit - parent_max_d_path`,
    /// i.e., the maximum span achievable through normal insert.
    ///
    /// # Returns
    ///
    /// - `Ok(Vec<usize>)`: max_span_for_normal_insert values for all internal nodes
    /// - `Err(_)`: Storage error
    pub fn collect_max_span_for_normal_insert(&self) -> Result<Vec<usize>> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(vec![]),
            },
        };

        let mut results = Vec::new();
        // Root node's parent_max_d_path is set to 0 (no parent node)
        self.collect_max_span_recursive(&root_ref, 0, &mut results)?;

        Ok(results)
    }

    /// Recursively collect max_span_for_normal_insert
    fn collect_max_span_recursive(
        &self,
        node_ref: &NodeRef,
        parent_max_d_path: u16,
        results: &mut Vec<usize>,
    ) -> Result<()> {
        match node_ref {
            NodeRef::Real(id) if id.is_leaf() => Ok(()), // Skip leaf nodes
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                self.process_node_for_max_span(&node, parent_max_d_path, results)
            }
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => Ok(()), // Skip pending leaves
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    self.process_node_for_max_span(node, parent_max_d_path, results)
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    /// Process single node's max_span_for_normal_insert
    fn process_node_for_max_span(
        &self,
        node: &crate::node::PersistentHOTNode,
        parent_max_d_path: u16,
        results: &mut Vec<usize>,
    ) -> Result<()> {
        // Record current node's max_span_for_normal_insert
        let max_span = node.max_span_for_normal_insert(parent_max_d_path);
        results.push(max_span);

        // Recursively process each child node
        for i in 0..node.len() {
            let child = &node.children[i];
            if !self.is_leaf_entry(child) {
                // Child is internal node, compute current node's max_d_path for it
                let child_max_d_path = node.compute_max_d_path(i).unwrap_or(0);
                self.collect_max_span_recursive(child, child_max_d_path, results)?;
            }
        }

        Ok(())
    }

    // ========== Pull Up Availability Analysis ==========

    /// Analyze whether each node can extend to sufficient max_span through Pull Up
    ///
    /// For each internal node, check:
    /// 1. Whether current max_span = last_disc - parent_max_d_path >= k
    /// 2. If insufficient, whether child nodes have disc_bit >= parent_max_d_path + k
    ///
    /// # Parameters
    ///
    /// - `k`: Node capacity (typically 32)
    pub fn analyze_pullup_availability(&self, k: usize) -> Result<PullUpAnalysis> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(PullUpAnalysis::default()),
            },
        };

        let mut result = PullUpAnalysis::default();
        // Root node's parent_max_d_path = 0
        self.analyze_pullup_recursive(&root_ref, 0, k, &mut result)?;

        Ok(result)
    }

    fn analyze_pullup_recursive(
        &self,
        node_ref: &NodeRef,
        parent_max_d_path: u16,
        k: usize,
        result: &mut PullUpAnalysis,
    ) -> Result<()> {
        match node_ref {
            NodeRef::Real(id) if id.is_leaf() => Ok(()),
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                self.process_node_for_pullup(&node, parent_max_d_path, k, result)
            }
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => Ok(()),
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    self.process_node_for_pullup(node, parent_max_d_path, k, result)
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    /// Get root node (if exists)
    ///
    /// # Returns
    ///
    /// - `Ok(Some(node))`: Root node
    /// - `Ok(None)`: Tree is empty
    /// - `Err(_)`: Storage error
    pub fn get_root_node(&self) -> Result<Option<crate::node::PersistentHOTNode>> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => return Ok(None),
            },
        };

        match root_ref {
            NodeRef::Real(id) if id.is_leaf() => {
                // Root is leaf, not an internal node
                Ok(None)
            }
            NodeRef::Real(node_id) => {
                let node = self.get_node(&node_id)?.ok_or(StoreError::NotFound)?;
                Ok(Some((*node).clone()))
            }
            NodeRef::Temp(tid) if self.is_temp_leaf(tid) => {
                // Root is pending leaf
                Ok(None)
            }
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(tid) {
                    Ok(Some(node.clone()))
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    fn process_node_for_pullup(
        &self,
        node: &crate::node::PersistentHOTNode,
        parent_max_d_path: u16,
        k: usize,
        result: &mut PullUpAnalysis,
    ) -> Result<()> {
        let disc_bits = node.discriminative_bits();
        let _last_disc = disc_bits.last().cloned().unwrap_or(0);
        let max_span = node.max_span_for_normal_insert(parent_max_d_path);
        let target = parent_max_d_path as usize + k;

        // Check if current node already meets criteria
        if max_span >= k {
            result.already_sufficient += 1;
        } else {
            // Need extension, check if child nodes have available BiNode
            let mut best_pullup_count: Option<usize> = None;

            for i in 0..node.len() {
                let child = &node.children[i];
                if self.is_leaf_entry(child) {
                    continue;
                }

                // Get child node
                let child_node = match child {
                    NodeRef::Real(id) => self.get_node(id)?.ok_or(StoreError::NotFound)?,
                    NodeRef::Temp(tid) => match self.get_pending_node(*tid) {
                        Some(n) => std::sync::Arc::new(n.clone()),
                        None => continue,
                    },
                };

                let child_disc_bits = child_node.discriminative_bits();

                // Check if child node's disc_bits has any >= target
                for (pos, &d) in child_disc_bits.iter().enumerate() {
                    if d as usize >= target {
                        // Needs (pos + 1) pull ups
                        let pullup_count = pos + 1;
                        best_pullup_count =
                            Some(best_pullup_count.map_or(pullup_count, |b| b.min(pullup_count)));
                        break; // Found first satisfying one
                    }
                }
            }

            if let Some(count) = best_pullup_count {
                result.has_pullup_candidate += 1;
                *result.min_pullup_count_dist.entry(count).or_insert(0) += 1;
            } else {
                result.no_pullup_candidate += 1;
            }
        }

        // Recursively process child nodes
        for i in 0..node.len() {
            let child = &node.children[i];
            if !self.is_leaf_entry(child) {
                let child_max_d_path = node.compute_max_d_path(i).unwrap_or(0);
                self.analyze_pullup_recursive(child, child_max_d_path, k, result)?;
            }
        }

        Ok(())
    }

    // ========== Height Gap Analysis ==========

    /// Analyze entries distribution of h=1 nodes (leaf containers)
    pub fn analyze_h1_nodes(&self) -> Result<()> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => {
                    println!("Tree is empty.");
                    return Ok(());
                }
            },
        };

        println!("\n=== H=1 Nodes Analysis (Leaf Containers) ===\n");

        let mut total_h1_nodes = 0;
        let mut entries_dist: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut span_dist: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut full_nodes = 0;
        let mut near_full_nodes = 0; // 30-31 entries
        let mut total_leaves = 0;

        // Recursively traverse and collect h=1 nodes
        self.collect_h1_stats(
            &root_ref,
            &mut total_h1_nodes,
            &mut entries_dist,
            &mut span_dist,
            &mut full_nodes,
            &mut near_full_nodes,
            &mut total_leaves,
        )?;

        println!("Total h=1 nodes: {}", total_h1_nodes);
        println!("Total leaves in h=1 nodes: {}", total_leaves);
        println!(
            "Full nodes (32 entries): {} ({:.1}%)",
            full_nodes,
            100.0 * full_nodes as f64 / total_h1_nodes.max(1) as f64
        );
        println!(
            "Near-full nodes (30-31 entries): {} ({:.1}%)",
            near_full_nodes,
            100.0 * near_full_nodes as f64 / total_h1_nodes.max(1) as f64
        );

        // Entries distribution
        println!("\nEntries distribution:");
        let mut entries_vec: Vec<_> = entries_dist.iter().collect();
        entries_vec.sort_by_key(|(e, _)| std::cmp::Reverse(*e));
        for (entries, count) in entries_vec.iter().take(15) {
            let bar_len = **count * 50 / total_h1_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            let marker = if **entries == crate::config::K {
                " ← FULL"
            } else if **entries >= 30 {
                " ← near full"
            } else {
                ""
            };
            println!(
                "  {:>2} entries: {:>6} nodes {:}{}",
                entries, count, bar, marker
            );
        }

        // Span distribution
        println!("\nSpan distribution:");
        let mut span_vec: Vec<_> = span_dist.iter().collect();
        span_vec.sort_by_key(|(s, _)| *s);
        for (span, count) in span_vec {
            let bar_len = *count * 50 / total_h1_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            println!("  span={:>2}: {:>6} nodes {:}", span, count, bar);
        }

        // Attack analysis
        println!("\n--- Attack Surface ---");
        let attack_targets = full_nodes + near_full_nodes;
        println!(
            "High-value targets (entries >= 30): {} nodes",
            attack_targets
        );
        println!("If we can overflow these, Pull Up will propagate upward.");

        // Analyze h=1 nodes' parent_max_d_path and max_span
        println!("\n--- H=1 Nodes: parent_max_d_path Analysis ---");
        let mut pmdp_dist: std::collections::HashMap<u16, usize> = std::collections::HashMap::new();
        let mut max_span_dist: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut remaining_capacity: std::collections::HashMap<i32, usize> =
            std::collections::HashMap::new(); // max_span - (entries - 1)

        self.collect_h1_pmdp(
            &root_ref,
            0,
            &mut pmdp_dist,
            &mut max_span_dist,
            &mut remaining_capacity,
        )?;

        println!("\nparent_max_d_path distribution:");
        let mut pmdp_vec: Vec<_> = pmdp_dist.iter().collect();
        pmdp_vec.sort_by_key(|(p, _)| *p);
        for (pmdp, count) in pmdp_vec.iter().take(15) {
            let bar_len = **count * 40 / total_h1_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            println!("  pmdp={:>3}: {:>6} nodes {:}", pmdp, count, bar);
        }

        println!("\nmax_span_for_normal_insert distribution:");
        let mut ms_vec: Vec<_> = max_span_dist.iter().collect();
        ms_vec.sort_by_key(|(s, _)| std::cmp::Reverse(*s));
        for (ms, count) in ms_vec.iter().take(15) {
            let bar_len = **count * 40 / total_h1_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            println!("  max_span={:>3}: {:>6} nodes {:}", ms, count, bar);
        }

        println!("\nRemaining capacity (max_span - current_span) distribution:");
        println!("  (negative = already exceeded theoretical max via overflow)");
        let mut rc_vec: Vec<_> = remaining_capacity.iter().collect();
        rc_vec.sort_by_key(|(r, _)| std::cmp::Reverse(*r));
        for (rc, count) in rc_vec.iter().take(15) {
            let bar_len = **count * 40 / total_h1_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            let marker = if **rc <= 0 {
                " ← no room for normal insert"
            } else {
                ""
            };
            println!(
                "  remaining={:>3}: {:>6} nodes {:}{}",
                rc, count, bar, marker
            );
        }

        // Analyze h=2 attack targets
        println!("\n--- H=2 Attack Target Analysis ---");
        self.analyze_h2_attack_targets(&root_ref)?;

        // Analyze ancestor chain of full h=1 nodes
        println!("\n--- Ancestor Chain Analysis for Full H=1 Nodes ---");
        let mut chain_lengths: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut parent_full_count = 0;
        let mut parent_near_full_count = 0;

        self.analyze_full_h1_ancestors(
            &root_ref,
            &mut vec![],
            &mut chain_lengths,
            &mut parent_full_count,
            &mut parent_near_full_count,
        )?;

        println!("Full h=1 nodes with FULL parent: {}", parent_full_count);
        println!(
            "Full h=1 nodes with near-full parent (30-31): {}",
            parent_near_full_count
        );

        println!("\nFull chain length distribution (from full h=1 nodes):");
        let mut chain_vec: Vec<_> = chain_lengths.iter().collect();
        chain_vec.sort_by_key(|(len, _)| *len);
        for (len, count) in chain_vec {
            let desc = match *len {
                0 => "h=1 not full",
                1 => "only h=1 full",
                2 => "h=1,h=2 full",
                3 => "h=1,h=2,h=3 full",
                4 => "h=1→h=4 full",
                5 => "h=1→root full!",
                _ => "deep chain",
            };
            println!("  chain={}: {:>5} ({:})", len, count, desc);
        }

        Ok(())
    }

    /// Analyze ancestor chain of full h=1 nodes
    fn analyze_full_h1_ancestors(
        &self,
        node_ref: &NodeRef,
        path: &mut Vec<usize>, // Ancestor entries count
        chain_lengths: &mut std::collections::HashMap<usize, usize>,
        parent_full: &mut usize,
        parent_near_full: &mut usize,
    ) -> Result<()> {
        let node = match self.get_node_by_ref_internal(node_ref)? {
            Some(n) => n,
            None => return Ok(()), // leaf
        };

        path.push(node.len());

        if node.height == 1 {
            // This is h=1 node
            if node.len() == crate::config::K {
                // Full node, analyze ancestor chain
                // Calculate how many consecutive full nodes going upward
                let mut chain_len = 1; // Including self
                for &ancestor_entries in path.iter().rev().skip(1) {
                    if ancestor_entries == crate::config::K {
                        chain_len += 1;
                    } else {
                        break;
                    }
                }
                *chain_lengths.entry(chain_len).or_insert(0) += 1;

                // Check parent
                if path.len() >= 2 {
                    let parent_entries = path[path.len() - 2];
                    if parent_entries == 32 {
                        *parent_full += 1;
                    } else if parent_entries >= 30 {
                        *parent_near_full += 1;
                    }
                }
            }
        } else {
            // Recursively traverse child nodes
            for i in 0..node.len() {
                self.analyze_full_h1_ancestors(
                    &node.children[i],
                    path,
                    chain_lengths,
                    parent_full,
                    parent_near_full,
                )?;
            }
        }

        path.pop();
        Ok(())
    }

    /// Analyze h=2 attack targets
    fn analyze_h2_attack_targets(&self, root_ref: &NodeRef) -> Result<()> {
        let mut targets: Vec<H2Target> = Vec::new();

        // Recursively collect h=2 targets
        self.collect_h2_targets(root_ref, &mut vec![], 0, &mut targets)?;

        // Sort by attack value: prioritize ancestor full, h2 near full, h1 first_disc large
        targets.sort_by(|a, b| {
            b.ancestor_full_count
                .cmp(&a.ancestor_full_count)
                .then(a.h2_slack.cmp(&b.h2_slack))
                .then(b.best_h1_first_disc.cmp(&a.best_h1_first_disc))
        });

        println!("Found {} h=2 nodes", targets.len());
        println!("\nTop 10 attack targets (sorted by: ancestor_full_count DESC, h2_slack ASC, h1_first_disc DESC):\n");

        for (i, t) in targets.iter().take(10).enumerate() {
            println!(
                "#{}: ancestor_full={}, h2_entries={}, h2_slack={}, h2_gap={}",
                i + 1,
                t.ancestor_full_count,
                t.h2_entries,
                t.h2_slack,
                t.h2_gap_size
            );
            println!(
                "    best_h1: first_disc={}, entries={}, pmdp={}, can_consecutive={}",
                t.best_h1_first_disc, t.best_h1_entries, t.best_h1_pmdp, t.best_h1_can_consecutive
            );

            // Calculate fill strategy
            let h1_fill_needed = 32 - t.best_h1_entries;
            let consecutive_range = t.best_h1_pmdp + 1..t.best_h1_pmdp + 33;
            println!(
                "    Strategy: fill h=1 with {} keys in range [{}, {}]",
                h1_fill_needed,
                consecutive_range.start,
                consecutive_range.end - 1
            );
            println!();
        }

        // Statistics
        let full_ancestor_targets = targets
            .iter()
            .filter(|t| t.ancestor_full_count >= 2)
            .count();
        let near_full_h2 = targets.iter().filter(|t| t.h2_slack <= 5).count();
        println!("Summary:");
        println!("  h=2 with ancestor_full >= 2: {}", full_ancestor_targets);
        println!("  h=2 with slack <= 5 (near full): {}", near_full_h2);

        // Analyze one complete path
        println!("\n--- Full Path Analysis (Root to Best H=1) ---");
        self.trace_best_attack_path(root_ref)?;

        Ok(())
    }

    /// Trace best attack path (from root to optimal h=1)
    fn trace_best_attack_path(&self, root_ref: &NodeRef) -> Result<()> {
        let root = match self.get_node_by_ref_internal(root_ref)? {
            Some(n) => n,
            None => return Ok(()),
        };

        println!(
            "\nRoot: height={}, entries={}, slack={}",
            root.height,
            root.len(),
            crate::config::K - root.len()
        );
        println!("      disc_bits={:?}", root.discriminative_bits());

        // Choose a path leading to full nodes
        let mut path_entries: Vec<(u8, usize, Vec<u16>)> =
            vec![(root.height, root.len(), root.discriminative_bits())];
        let mut current_ref = root_ref.clone();
        let mut current_pmdp = 0u16;

        loop {
            let node = match self.get_node_by_ref_internal(&current_ref)? {
                Some(n) => n,
                None => break,
            };

            if node.height == 1 {
                // Found h=1, print information
                println!(
                    "\n  h=1: entries={}, slack={}",
                    node.len(),
                    crate::config::K - node.len()
                );
                println!("       disc_bits={:?}", node.discriminative_bits());
                println!("       pmdp={}", current_pmdp);
                println!(
                    "       first_disc={}",
                    node.first_discriminative_bit().unwrap_or(0)
                );
                break;
            }

            // Find fullest child node
            let mut best_idx = 0;
            let mut best_entries = 0;
            for i in 0..node.len() {
                if let Some(child) = self.get_node_by_ref_internal(&node.children[i])? {
                    if child.len() >= best_entries {
                        best_entries = child.len();
                        best_idx = i;
                    }
                }
            }

            let child_pmdp = node.compute_max_d_path(best_idx).unwrap_or(current_pmdp);

            if let Some(child) = self.get_node_by_ref_internal(&node.children[best_idx])? {
                println!(
                    "\n  h={}: entries={}, slack={}",
                    child.height,
                    child.len(),
                    crate::config::K - child.len()
                );
                println!("       disc_bits={:?}", child.discriminative_bits());
                path_entries.push((child.height, child.len(), child.discriminative_bits()));
                current_ref = node.children[best_idx].clone();
                current_pmdp = child_pmdp;
            } else {
                break;
            }
        }

        // Calculate attack cost
        println!("\n--- Attack Cost Analysis ---");
        let mut _total_overflow_to_root = 0;
        for (h, entries, _) in path_entries.iter().rev() {
            if *entries == crate::config::K {
                _total_overflow_to_root += 1;
                println!("  h={} is FULL → will overflow", h);
            } else {
                println!(
                    "  h={} has slack {} → stops here",
                    h,
                    crate::config::K - entries
                );
                break;
            }
        }

        let root_slack = crate::config::K - root.len();
        println!("\nTo increase tree height:");
        println!(
            "  Root slack: {} (need {} more overflow chains to fill)",
            root_slack, root_slack
        );
        println!("  Each full overflow chain: h=1 → h=2 → h=3 → h=4 → Root (+1 entry)");

        Ok(())
    }

    fn collect_h2_targets(
        &self,
        node_ref: &NodeRef,
        ancestor_entries: &mut Vec<usize>,
        parent_max_d_path: u16,
        targets: &mut Vec<H2Target>,
    ) -> Result<()> {
        let node = match self.get_node_by_ref_internal(node_ref)? {
            Some(n) => n,
            None => return Ok(()),
        };

        ancestor_entries.push(node.len());

        if node.height == 2 {
            // This is h=2 node, analyze it
            let ancestor_full_count = ancestor_entries.iter().filter(|&&e| e == 32).count();
            let h2_entries = node.len();
            let h2_slack = 32 - h2_entries;

            let disc_bits = node.discriminative_bits();
            let last_disc = disc_bits.last().cloned().unwrap_or(0);
            let h2_gap_size = if last_disc > parent_max_d_path {
                (last_disc - parent_max_d_path) as usize
            } else {
                0
            };

            // Find best h=1 child
            let mut best_h1_first_disc = 0u16;
            let mut best_h1_can_consecutive = false;
            let mut best_h1_entries = 0usize;
            let mut best_h1_pmdp = 0u16;

            for i in 0..node.len() {
                let child_ref = &node.children[i];
                let child_pmdp = node.compute_max_d_path(i).unwrap_or(parent_max_d_path);

                if let Some(child) = self.get_node_by_ref_internal(child_ref)? {
                    if child.height == 1 {
                        let child_disc = child.discriminative_bits();
                        let first_disc = child_disc.first().cloned().unwrap_or(0);

                        // Check if can form consecutive disc bits
                        // Requires: child_pmdp + 32 <= 256 (always satisfied)
                        // And: current disc_bits can be extended to consecutive
                        let can_consecutive = child_pmdp + 32 <= 255;

                        if first_disc > best_h1_first_disc {
                            best_h1_first_disc = first_disc;
                            best_h1_can_consecutive = can_consecutive;
                            best_h1_entries = child.len();
                            best_h1_pmdp = child_pmdp;
                        }
                    }
                }
            }

            targets.push(H2Target {
                ancestor_full_count,
                h2_entries,
                h2_slack,
                h2_gap_size,
                best_h1_first_disc,
                best_h1_can_consecutive,
                best_h1_entries,
                best_h1_pmdp,
            });
        } else if node.height > 2 {
            // Recursive
            for i in 0..node.len() {
                let child_pmdp = node.compute_max_d_path(i).unwrap_or(parent_max_d_path);
                self.collect_h2_targets(&node.children[i], ancestor_entries, child_pmdp, targets)?;
            }
        }

        ancestor_entries.pop();
        Ok(())
    }

    fn collect_h1_pmdp(
        &self,
        node_ref: &NodeRef,
        parent_max_d_path: u16,
        pmdp_dist: &mut std::collections::HashMap<u16, usize>,
        max_span_dist: &mut std::collections::HashMap<usize, usize>,
        remaining_dist: &mut std::collections::HashMap<i32, usize>,
    ) -> Result<()> {
        let node = match self.get_node_by_ref_internal(node_ref)? {
            Some(n) => n,
            None => return Ok(()), // leaf
        };

        if node.height == 1 {
            // Record parent_max_d_path
            *pmdp_dist.entry(parent_max_d_path).or_insert(0) += 1;

            // Calculate max_span_for_normal_insert
            let max_span = node.max_span_for_normal_insert(parent_max_d_path);
            *max_span_dist.entry(max_span).or_insert(0) += 1;

            // Calculate remaining capacity: max_span - current_span
            // current_span = entries - 1 (because entries = 2^span when full)
            let current_span = node.span() as i32;
            let remaining = max_span as i32 - current_span;
            *remaining_dist.entry(remaining).or_insert(0) += 1;
        } else {
            // Recursively traverse child nodes, update parent_max_d_path
            for i in 0..node.len() {
                let child_max_d_path = node.compute_max_d_path(i).unwrap_or(parent_max_d_path);
                self.collect_h1_pmdp(
                    &node.children[i],
                    child_max_d_path,
                    pmdp_dist,
                    max_span_dist,
                    remaining_dist,
                )?;
            }
        }

        Ok(())
    }

    fn collect_h1_stats(
        &self,
        node_ref: &NodeRef,
        total: &mut usize,
        entries_dist: &mut std::collections::HashMap<usize, usize>,
        span_dist: &mut std::collections::HashMap<u32, usize>,
        full: &mut usize,
        near_full: &mut usize,
        total_leaves: &mut usize,
    ) -> Result<()> {
        let node = match self.get_node_by_ref_internal(node_ref)? {
            Some(n) => n,
            None => return Ok(()), // leaf
        };

        if node.height == 1 {
            // This is h=1 node
            *total += 1;
            let entries = node.len();
            let span = node.span();
            *entries_dist.entry(entries).or_insert(0) += 1;
            *span_dist.entry(span).or_insert(0) += 1;
            if entries == 32 {
                *full += 1;
            } else if entries >= 30 {
                *near_full += 1;
            }
            // Count leaf nodes
            *total_leaves += entries;
        } else {
            // Recursively traverse child nodes
            for i in 0..node.len() {
                self.collect_h1_stats(
                    &node.children[i],
                    total,
                    entries_dist,
                    span_dist,
                    full,
                    near_full,
                    total_leaves,
                )?;
            }
        }

        Ok(())
    }

    /// Print statistics of third level nodes
    pub fn print_third_level_stats(&self) -> Result<()> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => {
                    println!("Tree is empty.");
                    return Ok(());
                }
            },
        };

        // Get root node
        let root = self.get_node_by_ref_internal(&root_ref)?;
        let root = match root {
            Some(n) => n,
            None => {
                println!("Root is a leaf.");
                return Ok(());
            }
        };

        println!("\n=== Third Level Nodes Statistics ===\n");

        let mut total_nodes = 0;
        let mut total_leaves = 0;
        let mut entries_dist: std::collections::HashMap<usize, usize> =
            std::collections::HashMap::new();
        let mut span_dist: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut full_nodes = 0;
        let mut min_first_disc = u16::MAX;
        let mut max_last_disc = 0u16;

        // Traverse second level
        for i in 0..root.len() {
            let level2_ref = &root.children[i];
            let level2 = match self.get_node_by_ref_internal(level2_ref)? {
                Some(n) => n,
                None => continue, // leaf
            };

            // Traverse third level
            for j in 0..level2.len() {
                let level3_ref = &level2.children[j];

                match level3_ref {
                    NodeRef::Real(id) if id.is_leaf() => {
                        total_leaves += 1;
                    }
                    NodeRef::Real(node_id) => {
                        let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                        total_nodes += 1;
                        let entries = node.len();
                        let span = node.span();
                        *entries_dist.entry(entries).or_insert(0) += 1;
                        *span_dist.entry(span).or_insert(0) += 1;
                        if entries == 32 {
                            full_nodes += 1;
                        }
                        if let Some(first) = node.first_discriminative_bit() {
                            min_first_disc = min_first_disc.min(first);
                        }
                        let disc_bits = node.discriminative_bits();
                        if let Some(&last) = disc_bits.last() {
                            max_last_disc = max_last_disc.max(last);
                        }
                    }
                    NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                        total_leaves += 1;
                    }
                    NodeRef::Temp(tid) => {
                        if let Some(node) = self.get_pending_node(*tid) {
                            total_nodes += 1;
                            let entries = node.len();
                            let span = node.span();
                            *entries_dist.entry(entries).or_insert(0) += 1;
                            *span_dist.entry(span).or_insert(0) += 1;
                            if entries == 32 {
                                full_nodes += 1;
                            }
                            if let Some(first) = node.first_discriminative_bit() {
                                min_first_disc = min_first_disc.min(first);
                            }
                            let disc_bits = node.discriminative_bits();
                            if let Some(&last) = disc_bits.last() {
                                max_last_disc = max_last_disc.max(last);
                            }
                        }
                    }
                }
            }
        }

        println!("Total internal nodes: {}", total_nodes);
        println!("Total leaf entries: {}", total_leaves);
        println!(
            "Full nodes (32 entries): {} ({:.1}%)",
            full_nodes,
            100.0 * full_nodes as f64 / total_nodes as f64
        );

        if min_first_disc != u16::MAX {
            println!("Disc bit range: [{}, {}]", min_first_disc, max_last_disc);
        }

        // Entries distribution
        println!("\nEntries distribution:");
        let mut entries_vec: Vec<_> = entries_dist.iter().collect();
        entries_vec.sort_by_key(|(e, _)| *e);
        for (entries, count) in entries_vec.iter().rev().take(10) {
            let bar_len = **count * 40 / total_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            println!("  {:>2} entries: {:>4} nodes {:}", entries, count, bar);
        }

        // Span distribution
        println!("\nSpan distribution:");
        let mut span_vec: Vec<_> = span_dist.iter().collect();
        span_vec.sort_by_key(|(s, _)| *s);
        for (span, count) in span_vec {
            let bar_len = *count * 40 / total_nodes.max(1);
            let bar: String = "█".repeat(bar_len);
            println!("  span={:>2}: {:>4} nodes {:}", span, count, bar);
        }

        Ok(())
    }

    /// Internal helper: get node via NodeRef (returns None if leaf)
    fn get_node_by_ref_internal(
        &self,
        node_ref: &NodeRef,
    ) -> Result<Option<std::sync::Arc<crate::node::PersistentHOTNode>>> {
        match node_ref {
            NodeRef::Real(id) if id.is_leaf() => Ok(None),
            NodeRef::Real(node_id) => {
                let node = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                Ok(Some(node))
            }
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => Ok(None),
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    Ok(Some(std::sync::Arc::new(node.clone())))
                } else {
                    Err(StoreError::NotFound)
                }
            }
        }
    }

    /// Print BiNode structure of second level nodes (root's children)
    pub fn print_second_level_structure(&self) -> Result<()> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => {
                    println!("Tree is empty.");
                    return Ok(());
                }
            },
        };

        // Get root node
        let root = match &root_ref {
            NodeRef::Real(id) if id.is_leaf() => {
                println!("Root is a leaf, no children.");
                return Ok(());
            }
            NodeRef::Real(node_id) => self.get_node(node_id)?.ok_or(StoreError::NotFound)?,
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                println!("Root is a leaf, no children.");
                return Ok(());
            }
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    std::sync::Arc::new(node.clone())
                } else {
                    return Err(StoreError::NotFound);
                }
            }
        };

        println!("\n=== Second Level Nodes (Root's Children) ===\n");

        for i in 0..root.len() {
            let child_ref = &root.children[i];
            let sparse_key = root.sparse_partial_keys[i];

            println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
            println!(
                "Child [{}] (sparse_key={:0width$b})",
                i,
                sparse_key,
                width = root.span() as usize
            );
            println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");

            match child_ref {
                NodeRef::Real(id) if id.is_leaf() => {
                    println!("  -> Leaf\n");
                }
                NodeRef::Real(node_id) => {
                    let child = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                    child.print_binode_structure();
                    println!();
                }
                NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                    println!("  -> Leaf (temp)\n");
                }
                NodeRef::Temp(tid) => {
                    if let Some(child) = self.get_pending_node(*tid) {
                        child.print_binode_structure();
                        println!();
                    }
                }
            }
        }

        Ok(())
    }

    /// Print root node's child heights and check for height gap
    ///
    /// Height gap definition: h(child) + 1 < h(parent)
    /// i.e., child's height + 1 is less than parent's height
    pub fn print_root_children_heights(&self) -> Result<()> {
        let root_ref = match self.root_ref {
            Some(r) => r,
            None => match self.root_id {
                Some(id) => NodeRef::Real(id),
                None => {
                    println!("Tree is empty.");
                    return Ok(());
                }
            },
        };

        // Get root node
        let root = match &root_ref {
            NodeRef::Real(id) if id.is_leaf() => {
                println!("Root is a leaf, no children.");
                return Ok(());
            }
            NodeRef::Real(node_id) => self.get_node(node_id)?.ok_or(StoreError::NotFound)?,
            NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => {
                println!("Root is a leaf, no children.");
                return Ok(());
            }
            NodeRef::Temp(tid) => {
                if let Some(node) = self.get_pending_node(*tid) {
                    std::sync::Arc::new(node.clone())
                } else {
                    return Err(StoreError::NotFound);
                }
            }
        };

        let root_height = root.height;
        println!("\n=== Root Children Heights ===");
        println!("Root height: {}", root_height);
        println!("Root entries: {}\n", root.len());

        let mut has_height_gap = false;
        let mut child_heights = Vec::new();

        for i in 0..root.len() {
            let child_ref = &root.children[i];
            let sparse_key = root.sparse_partial_keys[i];

            let (child_height, is_leaf) = match child_ref {
                NodeRef::Real(id) if id.is_leaf() => (0u8, true),
                NodeRef::Real(node_id) => {
                    let child = self.get_node(node_id)?.ok_or(StoreError::NotFound)?;
                    (child.height, false)
                }
                NodeRef::Temp(tid) if self.is_temp_leaf(*tid) => (0u8, true),
                NodeRef::Temp(tid) => {
                    if let Some(child) = self.get_pending_node(*tid) {
                        (child.height, false)
                    } else {
                        continue;
                    }
                }
            };

            child_heights.push(child_height);

            // Check height gap: h(child) + 1 < h(root)
            let gap = (child_height as usize + 1) < root_height as usize;
            let gap_indicator = if gap { " <- HEIGHT GAP!" } else { "" };

            if gap {
                has_height_gap = true;
            }

            println!(
                "  Entry[{}] sparse_key={:0width$b} ({}) -> {} height={}{}",
                i,
                sparse_key,
                sparse_key,
                if is_leaf { "Leaf" } else { "Node" },
                child_height,
                gap_indicator,
                width = root.span() as usize
            );
        }

        println!();
        if has_height_gap {
            println!("⚠️  Height gap exists! Some children have h(child) + 1 < h(root)");
            println!("    This creates intermediate node opportunity during insertion.");
        } else {
            println!("✓ No height gap. All children have h(child) + 1 == h(root)");
        }

        // Print statistics
        if !child_heights.is_empty() {
            let min_h = *child_heights.iter().min().unwrap();
            let max_h = *child_heights.iter().max().unwrap();
            println!("\n  Child height range: [{}, {}]", min_h, max_h);
            println!("  Expected child height for no gap: {}", root_height - 1);
        }

        Ok(())
    }
}
