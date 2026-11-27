//! Greedy DAG extraction: agreement with a straightforward implementation, and long chains.

use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

use egraph_tw_extraction::extract::extraction_from_nodes;
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::greedy::greedy_dag;
use egraph_tw_extraction::{EGraph, EGraphBuilder, Extraction, NodeIdx};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Greedy DAG extraction that stores every derivation set as a sorted vector.
fn reference_greedy(egraph: &EGraph) -> Option<Extraction> {
    struct CostSet {
        nodes: Vec<NodeIdx>,
        total: f64,
    }
    let mut best: Vec<Option<CostSet>> = (0..egraph.num_classes()).map(|_| None).collect();
    let mut queue: VecDeque<NodeIdx> = VecDeque::new();
    let mut queued = vec![false; egraph.num_nodes()];
    for n in egraph.node_indices() {
        if egraph.node(n).child_classes().is_empty() {
            queue.push_back(n);
            queued[n.index()] = true;
        }
    }
    let mut mark = vec![false; egraph.num_nodes()];
    while let Some(n) = queue.pop_front() {
        queued[n.index()] = false;
        let node = egraph.node(n);
        let class = node.class();
        if node.child_classes().contains(&class) {
            continue;
        }
        let Some(children) = node
            .child_classes()
            .iter()
            .map(|c| best[c.index()].as_ref())
            .collect::<Option<Vec<&CostSet>>>()
        else {
            continue;
        };
        let current = best[class.index()]
            .as_ref()
            .map_or(f64::INFINITY, |s| s.total);
        let lower = children.iter().map(|s| s.total).fold(0.0, f64::max);
        if lower >= current {
            continue;
        }
        let mut nodes = vec![n];
        mark[n.index()] = true;
        for set in &children {
            for &m in &set.nodes {
                if !mark[m.index()] {
                    mark[m.index()] = true;
                    nodes.push(m);
                }
            }
        }
        for &m in &nodes {
            mark[m.index()] = false;
        }
        nodes.sort_unstable();
        let total: f64 = nodes.iter().map(|&m| egraph.node(m).cost()).sum();
        if total < current {
            best[class.index()] = Some(CostSet { nodes, total });
            for &p in egraph.class(class).parents() {
                if !queued[p.index()] {
                    queued[p.index()] = true;
                    queue.push_back(p);
                }
            }
        }
    }
    let mut selected = Vec::new();
    for &r in egraph.roots() {
        selected.extend_from_slice(&best[r.index()].as_ref()?.nodes);
    }
    selected.sort_unstable();
    selected.dedup();
    extraction_from_nodes(egraph, &selected)
}

/// A copy of `eg` with every cost replaced by `cost(node index, old cost)`.
fn with_costs(eg: &EGraph, mut cost: impl FnMut(usize, f64) -> f64) -> EGraph {
    let mut b = EGraphBuilder::new();
    for n in eg.node_indices() {
        let node = eg.node(n);
        b.add_node(
            eg.node_id(n),
            node.op(),
            eg.class_id(node.class()),
            cost(n.index(), node.cost()),
            node.child_nodes().iter().map(|&m| eg.node_id(m)),
        );
    }
    for &r in eg.roots() {
        b.add_root(eg.class_id(r));
    }
    b.build().unwrap()
}

/// The chain of extraction-gym's `constructed` instance: e-class `i` holds a leaf of cost
/// `100 i` and, for `i > 0`, an e-node of cost 10 over e-class `i - 1`. The e-classes are
/// added in a shuffled order. Greedy improves e-class `i` up to `i` times.
fn chain(len: usize, seed: u64, leaf_cost: impl Fn(usize) -> f64) -> EGraph {
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let mut b = EGraphBuilder::new();
    for i in order {
        let class = format!("class{i}");
        b.add_node(
            format!("node1_{i}"),
            format!("consti{i}"),
            &class,
            leaf_cost(i),
            Vec::<String>::new(),
        );
        if i > 0 {
            b.add_node(
                format!("node2_{i}"),
                format!("nonconsti{i}"),
                &class,
                10.0,
                [format!("node1_{}", i - 1)],
            );
        }
    }
    b.add_root(format!("class{}", len - 1));
    b.build().unwrap()
}

fn assert_same(eg: &EGraph, ctx: &str) {
    let expected = reference_greedy(eg);
    let actual = greedy_dag(eg);
    assert_eq!(
        actual.as_ref().map(|e| e.to_json_string(eg)),
        expected.as_ref().map(|e| e.to_json_string(eg)),
        "{ctx}"
    );
    assert_eq!(actual, expected, "{ctx}");
}

#[test]
fn matches_reference_on_fixtures() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut compared = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "json") {
            let eg = EGraph::from_path(&path).unwrap();
            assert_same(&eg, &path.display().to_string());
            compared += 1;
        }
    }
    assert!(compared >= 10);
}

#[test]
fn matches_reference_on_random_egraphs() {
    for seed in 0..3000u64 {
        let config = GeneratorConfig::random(seed, 4 + (seed % 12) as usize);
        let eg = random_egraph(&config, seed);
        assert_same(&eg, &format!("seed {seed}, integer costs"));
        // Non-integer costs: rounding depends on the summation order.
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let fractional = with_costs(&eg, |_, c| c * 0.1 + rng.random_range(0.0..0.3));
        assert_same(&fractional, &format!("seed {seed}, fractional costs"));
    }
    // Larger e-graphs and chains, whose list arenas are compacted.
    for seed in 0..10u64 {
        let config = GeneratorConfig {
            num_classes: 100 + 50 * seed as usize,
            ..GeneratorConfig::random(seed, 1)
        };
        let eg = random_egraph(&config, seed);
        assert_same(&eg, &format!("large, seed {seed}"));
        assert_same(
            &with_costs(&eg, |_, c| c * 0.1),
            &format!("large, seed {seed}, fractional costs"),
        );
    }
    for (seed, len) in [(0, 300), (1, 600)] {
        assert_same(
            &chain(len, seed, |i| 100.0 * i as f64),
            &format!("chain {seed}"),
        );
        assert_same(
            &chain(len, seed, |i| 100.0 * i as f64 + 0.1),
            &format!("fractional chain {seed}"),
        );
    }
}

#[test]
fn long_chain_is_fast() {
    // About 4 million improvements, with sets of up to 4000 e-nodes: copying the child's set
    // at each improvement took minutes.
    let len = 4000;
    let eg = chain(len, 1, |i| 100.0 * i as f64);
    let start = Instant::now();
    let ex = greedy_dag(&eg).unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(20),
        "{:?}",
        start.elapsed()
    );
    ex.check(&eg).unwrap();
    assert_eq!(ex.dag_cost(&eg), 10.0 * (len - 1) as f64);
    eprintln!("chain of {len}: {:?}", start.elapsed());
}
