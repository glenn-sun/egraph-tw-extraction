//! Greedy DAG extraction: agreement with a straightforward implementation, long chains and
//! deadlines.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egraph_tw_extraction::extract::extraction_from_nodes;
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::greedy::{Limit, greedy_dag, greedy_dag_until};
use egraph_tw_extraction::{
    Decomposer, DecomposerChoice, EGraph, EGraphBuilder, Extraction, GreedyInput, GreedyStatus,
    NodeIdx, SimplifyOptions, SolveOptions, Status, TreeDecomposition, UndirectedGraph, solve,
};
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

/// Like [`chain`], but the non-leaf e-node of e-class `i > 1` has e-classes `i - 1` and `i - 2`
/// as children, so every improvement is a union of two large overlapping sets.
fn ladder(len: usize, seed: u64) -> EGraph {
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let mut b = EGraphBuilder::new();
    for i in order {
        let class = format!("class{i}");
        b.add_node(
            format!("leaf{i}"),
            format!("leaf{i}"),
            &class,
            100.0 * i as f64,
            Vec::<String>::new(),
        );
        if i > 1 {
            b.add_node(
                format!("pair{i}"),
                format!("pair{i}"),
                &class,
                10.0,
                [format!("leaf{}", i - 1), format!("leaf{}", i - 2)],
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
    for (seed, len) in [(0, 200), (1, 400)] {
        assert_same(&ladder(len, seed), &format!("ladder {seed}"));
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
    let ex = greedy_dag_until(&eg, Some(start + Duration::from_secs(20)), None)
        .expect("greedy finishes in seconds")
        .unwrap();
    ex.check(&eg).unwrap();
    assert_eq!(ex.dag_cost(&eg), 10.0 * (len - 1) as f64);
    eprintln!("chain of {len}: {:?}", start.elapsed());
}

#[test]
fn deadline_stops_greedy() {
    // Non-integer costs take the copying path, which is slow on long chains.
    let eg = chain(4000, 1, |i| 100.0 * i as f64 + 0.5);
    let start = Instant::now();
    let result = greedy_dag_until(&eg, Some(start + Duration::from_millis(50)), None);
    assert_eq!(result, Err(Limit::Deadline));
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "{:?}",
        start.elapsed()
    );
    // Expensive unions: the overshoot stays small.
    let eg = ladder(4000, 1);
    for millis in [20, 100] {
        let start = Instant::now();
        let deadline = start + Duration::from_millis(millis);
        let result = greedy_dag_until(&eg, Some(deadline), None);
        let overshoot = Instant::now().saturating_duration_since(deadline);
        assert_eq!(result, Err(Limit::Deadline));
        assert!(
            overshoot < Duration::from_millis(20),
            "{overshoot:?} after {millis} ms"
        );
    }
    // A small e-graph finishes before the first check, even after its deadline.
    let eg = chain(10, 1, |i| 100.0 * i as f64);
    assert!(greedy_dag_until(&eg, Some(start), None).unwrap().is_some());
}

fn load_fixture(name: &str) -> EGraph {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.json"));
    EGraph::from_path(path).unwrap()
}

/// A decomposer that puts every vertex into one bag.
struct SingleBag;

impl Decomposer for SingleBag {
    fn name(&self) -> &'static str {
        "single-bag"
    }

    fn decompose(
        &self,
        graph: &UndirectedGraph,
    ) -> egraph_tw_extraction::Result<TreeDecomposition> {
        Ok(TreeDecomposition::single_bag(graph))
    }
}

#[test]
fn greedy_runs_only_when_needed() {
    let eg = load_fixture("fuzz_12");
    // By default the decomposition is narrow enough to run unpruned: greedy does not run.
    let sol = solve(&eg, &SolveOptions::default()).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.stats.greedy, GreedyStatus::NotRun);
    assert!(sol.greedy.is_none() && sol.stats.pruning_bound.is_none());
    // Pruning every attempt: greedy runs first on the input e-graph and gives the bound.
    let sol = solve(
        &eg,
        &SolveOptions {
            greedy_on: GreedyInput::Original,
            prune_min_width: None,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.stats.greedy, GreedyStatus::Found);
    assert!(sol.greedy.is_some() && sol.stats.pruning_bound.is_some());
    // On the converted e-graph it gives the bound too, but is not mapped back.
    let sol = solve(
        &eg,
        &SolveOptions {
            prune_min_width: None,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.stats.greedy, GreedyStatus::Found);
    assert!(sol.greedy.is_none() && sol.stats.pruning_bound.is_some());
    // No pruning and an optimum: greedy does not run.
    let no_prune = SolveOptions {
        prune: false,
        ..SolveOptions::default()
    };
    let sol = solve(&eg, &no_prune).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.stats.greedy, GreedyStatus::NotRun);
    assert!(sol.greedy.is_none() && sol.stats.greedy_cost.is_none());
    // No pruning and no optimum: greedy runs for the fallback.
    let sol = solve(
        &eg,
        &SolveOptions {
            simplify: SimplifyOptions::none(),
            decomposer: DecomposerChoice::Custom(Arc::new(SingleBag)),
            ..no_prune
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::WidthTooLarge);
    assert_eq!(sol.stats.greedy, GreedyStatus::Found);
    assert!(sol.greedy.is_some() && sol.stats.greedy_cost.is_some());
}

#[test]
fn slow_greedy_leaves_the_dp_unpruned() {
    // Greedy is slow on this chain (non-integer costs); the DP is not (width 1). Greedy runs
    // on the input e-graph before every (pruned) attempt; by default it would not run at all.
    let eg = chain(4000, 1, |i| 100.0 * i as f64 + 0.5);
    let start = Instant::now();
    let sol = solve(
        &eg,
        &SolveOptions {
            timeout: Some(Duration::from_secs(2)),
            greedy_on: GreedyInput::Original,
            prune_min_width: None,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "{:?}",
        start.elapsed()
    );
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.dag_cost, Some(0.5 + 10.0 * 3999.0));
    assert_eq!(sol.stats.greedy, GreedyStatus::Deadline);
    assert!(sol.greedy.is_none() && sol.stats.pruning_bound.is_none());
    // Greedy stopped within its share of the time limit.
    assert!(sol.stats.times.greedy < 1.0, "{}", sol.stats.times.greedy);
}
