//! compute_node_id Full Pipeline Performance Analysis
//!
//! Breakdown measurement: How much time does serialization + hashing each take
//!
//! Run: cargo run --example compute_node_id_bench --release -p persistent-hot --features parallel-commit

use std::time::Instant;

use persistent_hot::node::{NodeId, NodeRef, PersistentHOTNode};
use persistent_hot::{Blake3Hasher, Hasher, Keccak256Hasher};

#[cfg(feature = "parallel-commit")]
use rayon::prelude::*;

const NODE_COUNTS: &[usize] = &[1000, 5000, 10000, 50000];
const ITERATIONS: usize = 3;

fn main() {
    println!("=== compute_node_id Full Pipeline Performance Analysis ===\n");

    // 1. Single operation breakdown
    println!("## 1. Single Operation Breakdown (average of 1000 runs)\n");
    bench_breakdown();

    // 2. Complete compute_node_id serial vs parallel
    println!("\n## 2. compute_node_id Serial vs Parallel\n");
    bench_compute_node_id();

    // 3. Simulate realistic commit scenario
    println!("\n## 3. Simulate Realistic Commit Scenario (with child replacement)\n");
    bench_realistic_commit();

    println!("Test completed");
}

/// Breakdown measurement: Serialization vs Hashing
fn bench_breakdown() {
    // Create nodes of different sizes
    let small_node = create_node(2); // 2 children
    let medium_node = create_node(16); // 16 children
    let large_node = create_node(persistent_hot::config::K); // K children (full node)

    println!(
        "| Node Size | Serialize | Blake3 | Keccak | Total(B3) | Total(K) | Serialize Ratio(B3) |"
    );
    println!(
        "|-----------|-----------|--------|--------|-----------|----------|---------------------|"
    );

    let full_label = format!("{} children", persistent_hot::config::K);
    for (name, node) in [
        ("2 children", &small_node),
        ("16 children", &medium_node),
        (full_label.as_str(), &large_node),
    ] {
        let count = 1000;

        // Serialization time
        let start = Instant::now();
        for _ in 0..count {
            std::hint::black_box(node.to_bytes().unwrap());
        }
        let serialize_ns = start.elapsed().as_nanos() / count;

        // Get serialized bytes
        let bytes = node.to_bytes().unwrap();

        // Blake3 hash time
        let start = Instant::now();
        for _ in 0..count {
            std::hint::black_box(Blake3Hasher::hash(&bytes));
        }
        let blake3_ns = start.elapsed().as_nanos() / count;

        // Keccak hash time
        let start = Instant::now();
        for _ in 0..count {
            std::hint::black_box(Keccak256Hasher::hash(&bytes));
        }
        let keccak_ns = start.elapsed().as_nanos() / count;

        // Complete compute_node_id time
        let start = Instant::now();
        for _ in 0..count {
            std::hint::black_box(node.compute_node_id::<Blake3Hasher>(0));
        }
        let total_b3_ns = start.elapsed().as_nanos() / count;

        let start = Instant::now();
        for _ in 0..count {
            std::hint::black_box(node.compute_node_id::<Keccak256Hasher>(0));
        }
        let total_k_ns = start.elapsed().as_nanos() / count;

        let serialize_ratio = serialize_ns as f64 / total_b3_ns as f64 * 100.0;

        println!(
            "| {:>10} | {:>4} ns | {:>4} ns | {:>4} ns | {:>8} ns | {:>7} ns | {:>12.1}% |",
            name, serialize_ns, blake3_ns, keccak_ns, total_b3_ns, total_k_ns, serialize_ratio
        );
    }

    println!("\n**Conclusion**: Serialization accounts for approximately X% of Blake3 total time, Y% of Keccak total time");
}

/// compute_node_id serial vs parallel
fn bench_compute_node_id() {
    println!("### Blake3\n");
    println!("| Nodes | Serial | Parallel | Speedup |");
    println!("|-------|--------|----------|---------|");

    for &count in NODE_COUNTS {
        let nodes = create_nodes(count);
        let (seq, par) = bench_compute::<Blake3Hasher>(&nodes);
        let speedup = seq as f64 / par as f64;
        println!(
            "| {:>6} | {:>6} us | {:>6} us | {:>5.2}x |",
            count, seq, par, speedup
        );
    }

    println!("\n### Keccak256\n");
    println!("| Nodes | Serial | Parallel | Speedup |");
    println!("|-------|--------|----------|---------|");

    for &count in NODE_COUNTS {
        let nodes = create_nodes(count);
        let (seq, par) = bench_compute::<Keccak256Hasher>(&nodes);
        let speedup = seq as f64 / par as f64;
        println!(
            "| {:>6} | {:>6} us | {:>6} us | {:>5.2}x |",
            count, seq, par, speedup
        );
    }
}

/// Simulate realistic commit: replace child + compute_node_id
fn bench_realistic_commit() {
    println!("| Nodes | B3 Serial | B3 Parallel | B3 Speedup | K256 Serial | K256 Parallel | K256 Speedup |");
    println!("|-------|-----------|-------------|------------|-------------|---------------|--------------|");

    for &count in NODE_COUNTS {
        // Create nodes with Temp children
        let nodes = create_nodes_with_temp_children(count);
        // Create temp_to_real mapping
        let temp_to_real = create_temp_to_real_map(count);

        let (b3_seq, b3_par) = bench_realistic::<Blake3Hasher>(&nodes, &temp_to_real);
        let (k_seq, k_par) = bench_realistic::<Keccak256Hasher>(&nodes, &temp_to_real);

        let b3_speedup = b3_seq as f64 / b3_par as f64;
        let k_speedup = k_seq as f64 / k_par as f64;

        println!(
            "| {:>6} | {:>5} us | {:>5} us | {:>5.2}x | {:>7} us | {:>7} us | {:>7.2}x |",
            count, b3_seq, b3_par, b3_speedup, k_seq, k_par, k_speedup
        );
    }
}

// ============ Helper Functions ============

fn create_node(num_children: usize) -> PersistentHOTNode {
    let mut node = PersistentHOTNode::empty(2);
    // Add some discriminative bits
    node.extraction_masks = [0x8000_0000_0000_0001, 0, 0, 0];

    for i in 0..num_children {
        let child_id = NodeId::internal(0, &[(i as u8); 32]);
        node.push_entry(i as persistent_hot::config::PKey, NodeRef::Real(child_id));
    }
    node
}

fn create_nodes(count: usize) -> Vec<PersistentHOTNode> {
    (0..count)
        .map(|i| {
            let num_children = (i % 30) + 2; // 2-31 children
            create_node(num_children)
        })
        .collect()
}

fn create_nodes_with_temp_children(count: usize) -> Vec<PersistentHOTNode> {
    (0..count)
        .map(|i| {
            let mut node = PersistentHOTNode::empty(2);
            node.extraction_masks = [0x8000_0000_0000_0001, 0, 0, 0];

            let num_children = (i % 30) + 2;
            for j in 0..num_children {
                // Half are Temp, half are Real
                let child_ref = if j % 2 == 0 {
                    NodeRef::Temp(j as u64)
                } else {
                    let child_id = NodeId::internal(0, &[(j as u8); 32]);
                    NodeRef::Real(child_id)
                };
                node.push_entry(j as persistent_hot::config::PKey, child_ref);
            }
            node
        })
        .collect()
}

fn create_temp_to_real_map(count: usize) -> std::collections::HashMap<u64, NodeId> {
    let mut map = std::collections::HashMap::new();
    for i in 0..(count * 16) {
        // Assume each node has an average of 16 Temp children
        let id = NodeId::internal(0, &[(i as u8); 32]);
        map.insert(i as u64, id);
    }
    map
}

fn bench_compute<H: Hasher + Sync>(nodes: &[PersistentHOTNode]) -> (u128, u128) {
    // Serial
    let mut seq_times = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let _: Vec<_> = nodes.iter().map(|n| n.compute_node_id::<H>(0)).collect();
        seq_times.push(start.elapsed());
    }
    let seq_avg = seq_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128;

    // Parallel
    #[cfg(feature = "parallel-commit")]
    let par_avg = {
        let mut par_times = Vec::with_capacity(ITERATIONS);
        for _ in 0..ITERATIONS {
            let start = Instant::now();
            let _: Vec<_> = nodes
                .par_iter()
                .map(|n| n.compute_node_id::<H>(0))
                .collect();
            par_times.push(start.elapsed());
        }
        par_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128
    };

    #[cfg(not(feature = "parallel-commit"))]
    let par_avg = seq_avg;

    (seq_avg, par_avg)
}

fn bench_realistic<H: Hasher + Sync>(
    nodes: &[PersistentHOTNode],
    temp_to_real: &std::collections::HashMap<u64, NodeId>,
) -> (u128, u128) {
    // Serial: replace children + compute
    let mut seq_times = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        let start = Instant::now();
        let _: Vec<_> = nodes
            .iter()
            .map(|n| {
                let mut node = n.clone();
                // Replace Temp -> Real
                for child in &mut node.children {
                    if let NodeRef::Temp(tid) = child {
                        if let Some(real_id) = temp_to_real.get(tid) {
                            *child = NodeRef::Real(real_id.clone());
                        }
                    }
                }
                node.compute_node_id::<H>(0)
            })
            .collect();
        seq_times.push(start.elapsed());
    }
    let seq_avg = seq_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128;

    // Parallel
    #[cfg(feature = "parallel-commit")]
    let par_avg = {
        let mut par_times = Vec::with_capacity(ITERATIONS);
        for _ in 0..ITERATIONS {
            let start = Instant::now();
            let _: Vec<_> = nodes
                .par_iter()
                .map(|n| {
                    let mut node = n.clone();
                    for child in &mut node.children {
                        if let NodeRef::Temp(tid) = child {
                            if let Some(real_id) = temp_to_real.get(tid) {
                                *child = NodeRef::Real(real_id.clone());
                            }
                        }
                    }
                    node.compute_node_id::<H>(0)
                })
                .collect();
            par_times.push(start.elapsed());
        }
        par_times.iter().map(|d| d.as_micros()).sum::<u128>() / ITERATIONS as u128
    };

    #[cfg(not(feature = "parallel-commit"))]
    let par_avg = seq_avg;

    (seq_avg, par_avg)
}
