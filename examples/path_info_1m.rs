//! Leaf path information statistics for 1M keys
//!
//! Run: cargo run --example path_info_1m --release

use std::sync::Arc;
use std::time::Instant;
use persistent_hot::hash::Blake3Hasher;
use persistent_hot::tree::{HashingMode, HOTTree};

fn main() {
    let db = Arc::new(kvdb_memorydb::create(1));
    let mut tree: HOTTree<Blake3Hasher> = HOTTree::with_mode(db, 0, HashingMode::Deferred);

    let n = 1_000_000;
    eprintln!("Inserting {} keys...", n);

    let start = Instant::now();

    // Use deterministic random number generation
    let mut rng_state: u64 = 12345;
    for i in 0..n {
        let mut key = [0u8; 32];
        // Simple xorshift64 random number generation
        for j in 0..4 {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            let bytes = rng_state.to_le_bytes();
            key[j*8..(j+1)*8].copy_from_slice(&bytes);
        }
        tree.insert(&key, b"v".to_vec()).unwrap();

        if (i + 1) % 100_000 == 0 {
            eprintln!("  Inserted {} keys...", i + 1);
        }
    }

    let insert_time = start.elapsed();
    eprintln!("Insert time: {:.2}s", insert_time.as_secs_f64());

    eprintln!("\nCollecting leaf path info...");
    let start = Instant::now();
    let infos = tree.collect_leaf_path_info().unwrap();
    let collect_time = start.elapsed();
    eprintln!("Collect time: {:.2}s", collect_time.as_secs_f64());

    assert_eq!(infos.len(), n);

    // Statistics PathMask size distribution
    let mut path_mask_sizes: Vec<usize> = infos.iter()
        .map(|info| info.path_mask_size())
        .collect();
    path_mask_sizes.sort();

    let min_size = path_mask_sizes[0];
    let max_size = *path_mask_sizes.last().unwrap();
    let median_size = path_mask_sizes[path_mask_sizes.len() / 2];
    let p99_size = path_mask_sizes[(path_mask_sizes.len() as f64 * 0.99) as usize];
    let avg_size: f64 = path_mask_sizes.iter().sum::<usize>() as f64 / path_mask_sizes.len() as f64;

    // max_d_path distribution
    let mut d_paths: Vec<u16> = infos.iter()
        .map(|info| info.max_d_path)
        .collect();
    d_paths.sort();

    // Depth distribution
    let mut depths: Vec<usize> = infos.iter()
        .map(|info| info.depth)
        .collect();
    depths.sort();

    // Bits to forge distribution
    let mut bits_to_forge: Vec<usize> = infos.iter()
        .map(|info| info.bits_to_forge())
        .collect();
    bits_to_forge.sort();

    // Bits in PathMask > max_d_path
    let mut extra_bits: Vec<usize> = infos.iter()
        .map(|info| info.path_mask_bits_after_max_d_path())
        .collect();
    extra_bits.sort();

    println!("\n========== 1M Keys Path Info Statistics ==========");
    println!("\nPathMask size distribution:");
    println!("  Min:    {}", min_size);
    println!("  Max:    {}", max_size);
    println!("  Median: {}", median_size);
    println!("  P99:    {}", p99_size);
    println!("  Avg:    {:.2}", avg_size);

    println!("\nmax(D_path) distribution:");
    println!("  Min:    {}", d_paths[0]);
    println!("  Max:    {}", *d_paths.last().unwrap());
    println!("  Median: {}", d_paths[d_paths.len() / 2]);
    println!("  P99:    {}", d_paths[(d_paths.len() as f64 * 0.99) as usize]);

    println!("\nDepth distribution:");
    println!("  Min:    {}", depths[0]);
    println!("  Max:    {}", *depths.last().unwrap());
    println!("  Median: {}", depths[depths.len() / 2]);

    println!("\n========== Attack Analysis ==========");

    println!("\nPathMask bits AFTER max_d_path (extra bits to control):");
    println!("  Min:    {}", extra_bits[0]);
    println!("  Max:    {}", *extra_bits.last().unwrap());
    println!("  Median: {}", extra_bits[extra_bits.len() / 2]);
    println!("  P99:    {}", extra_bits[(extra_bits.len() as f64 * 0.99) as usize]);

    println!("\nBits to forge (max_d_path + extra_bits):");
    println!("  Min:    {}", bits_to_forge[0]);
    println!("  Max:    {}", *bits_to_forge.last().unwrap());
    println!("  Median: {}", bits_to_forge[bits_to_forge.len() / 2]);
    println!("  P99:    {}", bits_to_forge[(bits_to_forge.len() as f64 * 0.99) as usize]);
    println!("  Avg:    {:.2}", bits_to_forge.iter().sum::<usize>() as f64 / bits_to_forge.len() as f64);

    // 52-bit limit check
    let over_52 = bits_to_forge.iter().filter(|&&b| b > 52).count();
    println!("\n52-bit limit check:");
    println!("  Leaves requiring > 52 bits: {} ({:.4}%)",
        over_52,
        over_52 as f64 / infos.len() as f64 * 100.0
    );

    // Bits to forge distribution histogram
    println!("\nBits to forge histogram:");
    let mut forge_histogram: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &b in &bits_to_forge {
        *forge_histogram.entry(b).or_insert(0) += 1;
    }
    let mut forge_sizes: Vec<_> = forge_histogram.keys().cloned().collect();
    forge_sizes.sort();
    for size in forge_sizes {
        let count = forge_histogram[&size];
        let pct = count as f64 / n as f64 * 100.0;
        println!("  {:3}: {:7} ({:5.2}%)", size, count, pct);
    }

    // PathMask size distribution histogram
    println!("\nPathMask size histogram:");
    let mut histogram: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for &size in &path_mask_sizes {
        *histogram.entry(size).or_insert(0) += 1;
    }
    let mut sizes: Vec<_> = histogram.keys().cloned().collect();
    sizes.sort();
    for size in sizes {
        let count = histogram[&size];
        let pct = count as f64 / n as f64 * 100.0;
        println!("  {:3}: {:7} ({:5.2}%)", size, count, pct);
    }

    // ========== Max Span for Normal Insert ==========
    println!("\n========== Max Span for Normal Insert ==========");

    eprintln!("\nCollecting max_span_for_normal_insert...");
    let start = Instant::now();
    let mut max_spans = tree.collect_max_span_for_normal_insert().unwrap();
    let collect_time = start.elapsed();
    eprintln!("Collect time: {:.2}s", collect_time.as_secs_f64());

    let node_count = max_spans.len();
    println!("\nTotal internal nodes: {}", node_count);

    if !max_spans.is_empty() {
        // First element is root node's max_span (pre-order traversal)
        println!("\nRoot node max_span: {}", max_spans[0]);
        max_spans.sort();
        let min_span = max_spans[0];
        let max_span = *max_spans.last().unwrap();
        let median_span = max_spans[max_spans.len() / 2];
        let p99_span = max_spans[(max_spans.len() as f64 * 0.99) as usize];
        let avg_span: f64 = max_spans.iter().sum::<usize>() as f64 / max_spans.len() as f64;

        println!("\nmax_span_for_normal_insert distribution:");
        println!("  Min:    {}", min_span);
        println!("  Max:    {}", max_span);
        println!("  Median: {}", median_span);
        println!("  P99:    {}", p99_span);
        println!("  Avg:    {:.2}", avg_span);

        // Histogram
        println!("\nmax_span histogram:");
        let mut span_histogram: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for &s in &max_spans {
            *span_histogram.entry(s).or_insert(0) += 1;
        }
        let mut span_values: Vec<_> = span_histogram.keys().cloned().collect();
        span_values.sort();
        for span in span_values {
            let count = span_histogram[&span];
            let pct = count as f64 / node_count as f64 * 100.0;
            println!("  {:3}: {:7} ({:5.2}%)", span, count, pct);
        }
    }

    // ========== Pull Up Availability Analysis ==========
    println!("\n========== Pull Up Availability Analysis (k=32) ==========");

    eprintln!("\nAnalyzing pull up availability...");
    let start = Instant::now();
    let pullup = tree.analyze_pullup_availability(32).unwrap();
    let analyze_time = start.elapsed();
    eprintln!("Analyze time: {:.2}s", analyze_time.as_secs_f64());

    let total_nodes = pullup.already_sufficient + pullup.has_pullup_candidate + pullup.no_pullup_candidate;
    println!("\nTotal internal nodes analyzed: {}", total_nodes);

    println!("\nNode classification:");
    println!("  Already sufficient (max_span >= 32): {} ({:.2}%)",
        pullup.already_sufficient,
        pullup.already_sufficient as f64 / total_nodes as f64 * 100.0
    );
    println!("  Has pullup candidate: {} ({:.2}%)",
        pullup.has_pullup_candidate,
        pullup.has_pullup_candidate as f64 / total_nodes as f64 * 100.0
    );
    println!("  No pullup candidate: {} ({:.2}%)",
        pullup.no_pullup_candidate,
        pullup.no_pullup_candidate as f64 / total_nodes as f64 * 100.0
    );

    if !pullup.min_pullup_count_dist.is_empty() {
        println!("\nMinimum pull up count distribution (for nodes needing expansion):");
        let mut counts: Vec<_> = pullup.min_pullup_count_dist.keys().cloned().collect();
        counts.sort();
        for count in counts {
            let num = pullup.min_pullup_count_dist[&count];
            let pct = num as f64 / pullup.has_pullup_candidate as f64 * 100.0;
            println!("  {:3} pullups: {:7} ({:5.2}%)", count, num, pct);
        }
    }
}
