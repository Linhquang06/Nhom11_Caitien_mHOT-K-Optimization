//! HashMap vs FxHashMap Performance Comparison (NodeId)
//!
//! Run: cargo run --example hashmap_bench --release -p persistent-hot

use std::collections::HashMap;
use std::time::Instant;

// Add FxHashMap
use rustc_hash::FxHashMap;

// Use current NodeId definition
use persistent_hot::node::NodeId;

const NUM_ENTRIES: usize = 100_000;
const NUM_LOOKUPS: usize = 1_000_000;

fn main() {
    println!("=== HashMap vs FxHashMap Performance Comparison (NodeId) ===\n");
    println!("Config: {} entries, {} lookups\n", NUM_ENTRIES, NUM_LOOKUPS);

    // Generate test data
    let node_ids: Vec<NodeId> = (0..NUM_ENTRIES as u64)
        .map(|i| {
            let mut hash = [0u8; 32];
            hash[0..8].copy_from_slice(&i.to_le_bytes());
            hash[8..16].copy_from_slice(&(i * 31).to_le_bytes());
            hash[16..24].copy_from_slice(&(i * 97).to_le_bytes());
            hash[24..32].copy_from_slice(&(i * 127).to_le_bytes());
            NodeId::internal(i, &hash)
        })
        .collect();

    // Generate lookup sequence (random access pattern)
    let lookup_indices: Vec<usize> = (0..NUM_LOOKUPS)
        .map(|i| (i * 7 + i / 3) % NUM_ENTRIES)
        .collect();

    // ========== std::HashMap Test ==========
    println!("--- std::HashMap (SipHash) ---");

    // Insert test
    let start = Instant::now();
    let mut std_map: HashMap<NodeId, u64> = HashMap::with_capacity(NUM_ENTRIES);
    for (i, id) in node_ids.iter().enumerate() {
        std_map.insert(*id, i as u64);
    }
    let std_insert_time = start.elapsed();
    println!("Insert {} entries: {:?}", NUM_ENTRIES, std_insert_time);

    // Lookup test
    let start = Instant::now();
    let mut std_sum: u64 = 0;
    for &idx in &lookup_indices {
        if let Some(&v) = std_map.get(&node_ids[idx]) {
            std_sum = std_sum.wrapping_add(v);
        }
    }
    let std_lookup_time = start.elapsed();
    println!("Lookup {} times: {:?}", NUM_LOOKUPS, std_lookup_time);
    println!("Checksum: {}\n", std_sum);

    // ========== FxHashMap Test ==========
    println!("--- FxHashMap (rustc-hash) ---");

    // Insert test
    let start = Instant::now();
    let mut fx_map: FxHashMap<NodeId, u64> = FxHashMap::default();
    fx_map.reserve(NUM_ENTRIES);
    for (i, id) in node_ids.iter().enumerate() {
        fx_map.insert(*id, i as u64);
    }
    let fx_insert_time = start.elapsed();
    println!("Insert {} entries: {:?}", NUM_ENTRIES, fx_insert_time);

    // Lookup test
    let start = Instant::now();
    let mut fx_sum: u64 = 0;
    for &idx in &lookup_indices {
        if let Some(&v) = fx_map.get(&node_ids[idx]) {
            fx_sum = fx_sum.wrapping_add(v);
        }
    }
    let fx_lookup_time = start.elapsed();
    println!("Lookup {} times: {:?}", NUM_LOOKUPS, fx_lookup_time);
    println!("Checksum: {}\n", fx_sum);

    // ========== Results Comparison ==========
    println!("=== Performance Comparison ===");
    let insert_speedup = std_insert_time.as_nanos() as f64 / fx_insert_time.as_nanos() as f64;
    let lookup_speedup = std_lookup_time.as_nanos() as f64 / fx_lookup_time.as_nanos() as f64;

    println!(
        "Insert: std={:?}, fx={:?}, speedup={:.2}x",
        std_insert_time, fx_insert_time, insert_speedup
    );
    println!(
        "Lookup: std={:?}, fx={:?}, speedup={:.2}x",
        std_lookup_time, fx_lookup_time, lookup_speedup
    );

    // Verify correctness
    assert_eq!(std_sum, fx_sum, "Checksum mismatch!");
    println!("\nChecksum matched, test passed");
}
