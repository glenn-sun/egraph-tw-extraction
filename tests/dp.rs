//! Randomized checks of the dynamic program and the pipeline against brute force.
//!
//! - On random e-graphs: [`solve`] gives the optimum of the exhaustive extraction search, with
//!   and without simplification, with each simplification rule alone, with and without
//!   pruning, with the default policy (whose fast path is a min-fill decomposition), goatd
//!   alone, arboretum, min-fill, min-degree and random (deliberately non-minimal) tree
//!   decompositions;
//!   and the same with cycles allowed against the cyclic-allowed search. Every extraction passes
//!   its check and its DAG cost equals the DP's optimum (the pipeline checks both and fails
//!   with an internal error otherwise). Allowing cycles never costs more, and costs the same on
//!   acyclic e-graphs.
//! - On random general circuits, raw and simplified: [`dp::solve`] gives the minimum cost of
//!   a relaxed evaluation, computed by enumerating all sets of vertices, for many random nice
//!   tree decomposition shapes.
//! - Determinism, limits (deadline, memory cap, width) and the fixtures.
//!
//! The default sweeps run a few thousand cases; larger sweeps are `#[ignore]`d.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use egraph_tw_extraction::brute_force::{solve_egraph, solve_egraph_allow_cycles};
use egraph_tw_extraction::decompose::{
    Decomposer, EliminationHeuristic, TreeDecomposition, UndirectedGraph,
};
use egraph_tw_extraction::dp::{self, DpOptions, DpOutcome, Limit};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::simplify::simplify;
use egraph_tw_extraction::{
    Circuit, DecomposerChoice, EGraph, Error, Gate, GoatdPolicy, NiceTreeDecomposition, NodeIdx,
    Provenance, Reachability, Rule, Sccs, SimplifyOptions, Solution, SolveOptions, Status,
    VertexId, solve,
};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

// ---------------------------------------------------------------------------------------------
// Random tree decompositions
// ---------------------------------------------------------------------------------------------

/// A deliberately bad tree decomposition: the elimination game on a random vertex order, then
/// random edge contractions (bag unions), random redundant leaf bags (subsets of a neighbour)
/// and a random bag order (which changes the root bag and the order of children).
fn random_decomposition(graph: &UndirectedGraph, rng: &mut ChaCha8Rng) -> TreeDecomposition {
    let n = graph.num_vertices();
    if n == 0 {
        return TreeDecomposition::new(Vec::new(), Vec::new());
    }
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.shuffle(rng);
    let mut position = vec![0usize; n];
    for (i, &v) in order.iter().enumerate() {
        position[v as usize] = i;
    }
    let mut adjacency: Vec<Vec<u32>> = (0..n as u32)
        .map(|v| graph.neighbours(v).to_vec())
        .collect();
    let mut bags: Vec<Vec<u32>> = Vec::with_capacity(n);
    // The bag of each vertex is bag `position[v]`.
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for (i, &v) in order.iter().enumerate() {
        let mut later: Vec<u32> = adjacency[v as usize]
            .iter()
            .copied()
            .filter(|&w| position[w as usize] > i)
            .collect();
        later.sort_unstable();
        later.dedup();
        // Make the later neighbours a clique.
        for &a in &later {
            for &b in &later {
                if a != b && !adjacency[a as usize].contains(&b) {
                    adjacency[a as usize].push(b);
                }
            }
        }
        parent[i] = later.iter().map(|&w| position[w as usize]).min();
        let mut bag = later;
        bag.push(v);
        bag.sort_unstable();
        bags.push(bag);
    }
    // Link the elimination forest's roots into a chain.
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut last_root: Option<usize> = None;
    for (i, &p) in parent.iter().enumerate() {
        match p {
            Some(p) => edges.push((i, p)),
            None => {
                if let Some(r) = last_root {
                    edges.push((r, i));
                }
                last_root = Some(i);
            }
        }
    }
    // Contract random edges: the union of two adjacent bags replaces both.
    let contractions = rng.random_range(0..=edges.len() / 3);
    for _ in 0..contractions {
        if edges.is_empty() {
            break;
        }
        let (a, b) = edges.swap_remove(rng.random_range(0..edges.len()));
        let mut union = bags[a].clone();
        union.extend_from_slice(&bags[b]);
        union.sort_unstable();
        union.dedup();
        bags[a] = union;
        bags[b].clear();
        for e in &mut edges {
            if e.0 == b {
                e.0 = a;
            }
            if e.1 == b {
                e.1 = a;
            }
        }
    }
    // Drop the emptied bags and renumber.
    let mut renumber = vec![usize::MAX; bags.len()];
    let mut kept = Vec::new();
    for (i, bag) in bags.into_iter().enumerate() {
        if !bag.is_empty() {
            renumber[i] = kept.len();
            kept.push(bag);
        }
    }
    let mut bags = kept;
    let mut edges: Vec<(usize, usize)> = edges
        .into_iter()
        .map(|(a, b)| (renumber[a], renumber[b]))
        .collect();
    // Redundant leaf bags: random subsets of a random bag, attached to it.
    for _ in 0..rng.random_range(0..=3) {
        let host = rng.random_range(0..bags.len());
        let subset: Vec<u32> = bags[host]
            .iter()
            .copied()
            .filter(|_| rng.random_bool(0.6))
            .collect();
        bags.push(subset);
        edges.push((host, bags.len() - 1));
    }
    // Random bag order.
    let mut perm: Vec<usize> = (0..bags.len()).collect();
    perm.shuffle(rng);
    let mut shuffled = vec![Vec::new(); bags.len()];
    for (i, bag) in bags.into_iter().enumerate() {
        shuffled[perm[i]] = bag;
    }
    let edges = edges.into_iter().map(|(a, b)| (perm[a], perm[b])).collect();
    let td = TreeDecomposition::new(shuffled, edges);
    td.validate(graph).expect("random decomposition is valid");
    td
}

/// A [`Decomposer`] that returns a [`random_decomposition`] for a fixed seed.
struct RandomDecomposer(u64);

impl Decomposer for RandomDecomposer {
    fn name(&self) -> &'static str {
        "random"
    }

    fn decompose(
        &self,
        graph: &UndirectedGraph,
    ) -> egraph_tw_extraction::Result<TreeDecomposition> {
        Ok(random_decomposition(
            graph,
            &mut ChaCha8Rng::seed_from_u64(self.0),
        ))
    }
}

fn random_choice(seed: u64) -> DecomposerChoice {
    DecomposerChoice::Custom(Arc::new(RandomDecomposer(seed)))
}

// ---------------------------------------------------------------------------------------------
// E-graphs against brute force
// ---------------------------------------------------------------------------------------------

/// Simplification configurations: none, all, and each rule alone.
fn simplifications(allow_cycles: bool) -> Vec<(String, SimplifyOptions)> {
    let mut out = vec![
        ("none".to_owned(), SimplifyOptions::none()),
        ("all".to_owned(), SimplifyOptions::all()),
    ];
    for r in Rule::ALL {
        if !(allow_cycles && r == Rule::RemoveLoneOrLoops) {
            out.push((format!("only {r}"), SimplifyOptions::only(r)));
        }
    }
    out
}

fn run(eg: &EGraph, options: &SolveOptions, ctx: &str) -> Solution {
    match solve(eg, options) {
        Ok(s) => s,
        Err(e) => panic!("{e}\n{ctx}"),
    }
}

/// Checks a solution against the optimum `opt` (`None`: no solution exists).
fn check_solution(eg: &EGraph, sol: &Solution, opt: Option<f64>, allow_cycles: bool, ctx: &str) {
    match opt {
        None => {
            assert_eq!(sol.status, Status::Infeasible, "{ctx}");
            assert!(sol.extraction.is_none(), "{ctx}");
        }
        Some(opt) => {
            assert_eq!(sol.status, Status::Optimal, "{ctx}");
            let ex = sol.extraction.as_ref().expect("an optimal extraction");
            if allow_cycles {
                ex.check_allow_cycles(eg).unwrap();
            } else {
                ex.check(eg).unwrap();
            }
            // Costs are small integers, so sums are exact.
            assert_eq!(sol.dag_cost, Some(opt), "{ctx}");
            assert_eq!(ex.dag_cost(eg), opt, "{ctx}");
            let dp = sol.stats.dp.as_ref().expect("the DP ran");
            assert!(dp.bags > 0 && dp.total_states > 0, "{ctx}");
        }
    }
}

/// Whether the e-graph's class graph (an edge from each class to the child classes of its
/// e-nodes) has a directed cycle.
fn has_cycle(eg: &EGraph) -> bool {
    let n = eg.num_classes();
    // Kahn's algorithm on the class graph.
    let mut indegree = vec![0usize; n];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in eg.class_indices() {
        let mut children: Vec<usize> = eg
            .class(c)
            .nodes()
            .iter()
            .flat_map(|&m| eg.node(m).child_classes().iter().map(|d| d.index()))
            .collect();
        children.sort_unstable();
        children.dedup();
        for d in children {
            indegree[d] += 1;
            succ[c.index()].push(d);
        }
    }
    let mut stack: Vec<usize> = (0..n).filter(|&c| indegree[c] == 0).collect();
    let mut seen = 0;
    while let Some(c) = stack.pop() {
        seen += 1;
        for &d in &succ[c] {
            indegree[d] -= 1;
            if indegree[d] == 0 {
                stack.push(d);
            }
        }
    }
    seen < n
}

fn egraph_sweep(seeds: std::ops::Range<u64>, max_classes: usize) {
    let mut solved = 0;
    for seed in seeds {
        let config = GeneratorConfig::random(seed, max_classes);
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}\n{}", eg.to_json_string());
        let opt = solve_egraph(&eg).unwrap().map(|s| s.cost);
        let cyclic_opt = solve_egraph_allow_cycles(&eg).unwrap().map(|s| s.cost);
        solved += usize::from(opt.is_some());

        for allow_cycles in [false, true] {
            let expected = if allow_cycles { cyclic_opt } else { opt };
            let mut costs = Vec::new();
            for (name, simplify) in simplifications(allow_cycles) {
                // Random decompositions for every configuration, with and without pruning,
                // and with reachability between all true bag vertices.
                for (k, prune, reachability) in [
                    (0, true, Reachability::Scc),
                    (1, false, Reachability::Scc),
                    (2, true, Reachability::All),
                ] {
                    let options = SolveOptions {
                        simplify: simplify.clone(),
                        decomposer: random_choice(seed * 31 + k),
                        allow_cycles,
                        reachability,
                        prune,
                        ..SolveOptions::default()
                    };
                    let c = format!(
                        "{name}, random td {k}, prune {prune}, reach {reachability:?}, \
                         cycles {allow_cycles}, {ctx}"
                    );
                    let sol = run(&eg, &options, &c);
                    check_solution(&eg, &sol, expected, allow_cycles, &c);
                    costs.push(sol.dag_cost);
                }
            }
            // The real backends, with and without simplification. goatd's smallest budget
            // still costs a few milliseconds, so goatd alone runs on a subset of the seeds;
            // the default policy usually stops after its fast path.
            let mut backends = vec![
                ("arboretum", DecomposerChoice::Arboretum),
                ("default", DecomposerChoice::default()),
                (
                    "min-fill",
                    DecomposerChoice::Elimination(EliminationHeuristic::MinFill),
                ),
                (
                    "min-degree",
                    DecomposerChoice::Elimination(EliminationHeuristic::MinDegree),
                ),
            ];
            if seed % 8 == 0 {
                backends.push((
                    "goatd",
                    DecomposerChoice::Goatd(GoatdPolicy::fixed(Duration::from_micros(200))),
                ));
            }
            for (bname, decomposer) in backends {
                for simplify in [SimplifyOptions::none(), SimplifyOptions::all()] {
                    let options = SolveOptions {
                        simplify,
                        decomposer: decomposer.clone(),
                        allow_cycles,
                        ..SolveOptions::default()
                    };
                    let c = format!("{bname}, cycles {allow_cycles}, {ctx}");
                    let sol = run(&eg, &options, &c);
                    check_solution(&eg, &sol, expected, allow_cycles, &c);
                }
            }
            assert!(costs.iter().all(|&c| c == expected), "{ctx}");
        }
        // Allowing cycles never costs more, and costs the same without cycles.
        if let Some(o) = opt {
            let c = cyclic_opt.expect("an acyclic extraction is also a cyclic one");
            assert!(c <= o, "{ctx}");
            if !has_cycle(&eg) {
                assert_eq!(c, o, "{ctx}");
            }
        }
    }
    assert!(solved > 0);
}

#[test]
fn egraphs_tiny() {
    egraph_sweep(0..700, 3);
}

#[test]
fn egraphs_small() {
    egraph_sweep(1000..1700, 5);
}

#[test]
fn egraphs_medium() {
    egraph_sweep(5000..5300, 7);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn egraphs_large_sweep() {
    egraph_sweep(100_000..120_000, 7);
}

// ---------------------------------------------------------------------------------------------
// General circuits against a relaxed-evaluation brute force
// ---------------------------------------------------------------------------------------------

/// A random circuit: a few variables and gates with random inputs, including self-loops and
/// cycles; the root gets one to three inputs.
fn random_circuit(rng: &mut ChaCha8Rng) -> Circuit {
    let mut c = Circuit::new();
    let num_vars = rng.random_range(1..=5);
    let num_gates = rng.random_range(1..=7);
    let mut vertices: Vec<VertexId> = (0..num_vars)
        .map(|i| {
            let cost = f64::from(rng.random_range(0..=5u32));
            c.add_variable(cost, Provenance::variable(NodeIdx(i)))
        })
        .collect();
    let gates: Vec<VertexId> = (0..num_gates)
        .map(|_| {
            let g = if rng.random_bool(0.5) {
                Gate::And
            } else {
                Gate::Or
            };
            c.add_gate(g, Provenance::none())
        })
        .collect();
    vertices.extend(&gates);
    for &g in &gates {
        for _ in 0..rng.random_range(0..=3) {
            let u = vertices[rng.random_range(0..vertices.len())];
            c.add_edge(u, g);
        }
    }
    for _ in 0..rng.random_range(1..=3) {
        let u = vertices[rng.random_range(0..vertices.len())];
        c.add_edge(u, c.root());
    }
    c.validate().unwrap();
    c
}

/// The minimum cost of a relaxed evaluation of `c` (`docs/dp.md` §1.2), by enumerating every
/// set of vertices that contains the root: AND gates in the set need all inputs in it, OR
/// gates some input, and (unless `allow_cycles`) the set must induce an acyclic subgraph.
fn relaxed_optimum(c: &Circuit, allow_cycles: bool) -> Option<f64> {
    let others: Vec<VertexId> = c.vertices().filter(|&v| v != c.root()).collect();
    assert!(others.len() <= 16, "too many vertices for enumeration");
    let mut best: Option<f64> = None;
    let mut truth = vec![false; c.id_bound()];
    for mask in 0u32..(1 << others.len()) {
        truth.iter_mut().for_each(|t| *t = false);
        truth[c.root().index()] = true;
        for (i, v) in others.iter().enumerate() {
            truth[v.index()] = mask >> i & 1 == 1;
        }
        let closed = c.vertices().filter(|v| truth[v.index()]).all(|v| {
            let mut inputs = c.inputs(v).iter().map(|u| truth[u.index()]);
            match c.gate(v) {
                Gate::Variable => true,
                Gate::And => inputs.all(|t| t),
                Gate::Or => inputs.any(|t| t),
            }
        });
        if !closed || (!allow_cycles && !c.is_acyclic_evaluation(&truth)) {
            continue;
        }
        let cost = c.evaluation_cost(&truth);
        if best.is_none_or(|b| cost < b) {
            best = Some(cost);
        }
    }
    best
}

/// Runs the DP on a compacted circuit with a random decomposition.
fn dp_on_circuit(
    c: &Circuit,
    td_seed: u64,
    options: &DpOptions,
) -> egraph_tw_extraction::Result<DpOutcome> {
    let graph = UndirectedGraph::from_circuit(c).unwrap();
    let td = random_decomposition(&graph, &mut ChaCha8Rng::seed_from_u64(td_seed));
    let nice = NiceTreeDecomposition::new(&graph, &td, c.root().0).unwrap();
    nice.validate(&graph).unwrap();
    let colouring = nice.bit_colouring().unwrap();
    let sccs = Sccs::new(c);
    Ok(dp::solve(c, &sccs, &nice, &colouring, options)?.outcome)
}

fn check_dp_outcome(
    c: &Circuit,
    outcome: DpOutcome,
    opt: Option<f64>,
    allow_cycles: bool,
    ctx: &str,
) {
    match (outcome, opt) {
        (DpOutcome::NoSolution, None) => {}
        (
            DpOutcome::Optimal {
                cost,
                true_vertices,
            },
            Some(o),
        ) => {
            assert_eq!(cost, o, "{ctx}");
            let mut truth = vec![false; c.id_bound()];
            for v in true_vertices {
                truth[v.index()] = true;
            }
            assert_eq!(c.evaluation_cost(&truth), o, "{ctx}");
            assert!(allow_cycles || c.is_acyclic_evaluation(&truth), "{ctx}");
        }
        (outcome, opt) => panic!("DP gave {outcome:?}, expected {opt:?}\n{ctx}"),
    }
}

fn circuit_sweep(seeds: std::ops::Range<u64>) {
    let mut feasible = 0;
    for seed in seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let raw = random_circuit(&mut rng);
        for allow_cycles in [false, true] {
            // The raw circuit, and the circuit simplified by all rules.
            let mut circuits = vec![("raw", raw.clone())];
            let mut s = raw.clone();
            let mut o = SimplifyOptions::all();
            o.allow_cycles = allow_cycles;
            if simplify(&mut s, &o).is_ok() {
                circuits.push(("simplified", s));
            }
            for (name, mut c) in circuits {
                c.compact();
                let opt = relaxed_optimum(&c, allow_cycles);
                feasible += usize::from(opt.is_some());
                for k in 0..6 {
                    let options = DpOptions {
                        allow_cycles,
                        // Pruning with the optimum itself as the bound must not lose it.
                        bound: opt.filter(|_| k % 2 == 1),
                        reachability: if k < 4 {
                            Reachability::Scc
                        } else {
                            Reachability::All
                        },
                        ..DpOptions::default()
                    };
                    let ctx = format!(
                        "seed {seed}, {name}, td {k}, {:?}, cycles {allow_cycles}\n{c:?}",
                        options.reachability
                    );
                    let outcome = dp_on_circuit(&c, seed * 7 + k, &options)
                        .unwrap_or_else(|e| panic!("{e}\n{ctx}"));
                    check_dp_outcome(&c, outcome, opt, allow_cycles, &ctx);
                }
            }
        }
    }
    assert!(feasible > 0);
}

#[test]
fn circuits_against_relaxed_brute_force() {
    circuit_sweep(0..1500);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn circuits_large_sweep() {
    circuit_sweep(1_000_000..1_050_000);
}

#[test]
fn self_loops_and_two_cycles() {
    // root <- o (OR) with a self-loop and an input from x (cost 3); o <-> a (AND) 2-cycle with
    // y (cost 1).
    let mut c = Circuit::new();
    let o = c.add_gate(Gate::Or, Provenance::none());
    let a = c.add_gate(Gate::And, Provenance::none());
    let x = c.add_variable(3.0, Provenance::variable(NodeIdx(0)));
    let y = c.add_variable(1.0, Provenance::variable(NodeIdx(1)));
    c.add_edge(o, c.root());
    c.add_edge(o, o);
    c.add_edge(x, o);
    c.add_edge(a, o);
    c.add_edge(o, a);
    c.add_edge(y, a);
    for seed in 0..20 {
        // Acyclic: o has a self-loop, so it can never be true; the root is unreachable.
        let acyclic = dp_on_circuit(&c, seed, &DpOptions::default()).unwrap();
        check_dp_outcome(&c, acyclic, None, false, "acyclic");
        // Cyclic: o justifies itself through the self-loop at cost 0.
        let options = DpOptions {
            allow_cycles: true,
            ..DpOptions::default()
        };
        let cyclic = dp_on_circuit(&c, seed, &options).unwrap();
        check_dp_outcome(&c, cyclic, Some(0.0), true, "cyclic");
    }
    // Without the self-loop: acyclically o needs x (cost 3), since o <-> a is a 2-cycle.
    c.remove_edge(o, o);
    for seed in 0..20 {
        let acyclic = dp_on_circuit(&c, seed, &DpOptions::default()).unwrap();
        check_dp_outcome(&c, acyclic, Some(3.0), false, "acyclic");
    }
}

// ---------------------------------------------------------------------------------------------
// Fixtures, determinism and limits
// ---------------------------------------------------------------------------------------------

fn fixture_paths() -> Vec<std::path::PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    paths
}

/// The statistics as JSON with every timing removed.
fn stats_without_times(sol: &Solution) -> serde_json::Value {
    fn strip(v: &mut serde_json::Value) {
        match v {
            serde_json::Value::Object(m) => {
                m.remove("seconds");
                m.remove("times");
                m.values_mut().for_each(strip);
            }
            serde_json::Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = serde_json::to_value(&sol.stats).unwrap();
    strip(&mut v);
    v
}

#[test]
fn fixtures_are_solved_consistently() {
    for path in fixture_paths() {
        let eg = EGraph::from_path(&path).unwrap();
        let ctx = path.display().to_string();
        let mut costs = Vec::new();
        for (simplify, decomposer) in [
            (SimplifyOptions::all(), DecomposerChoice::default()),
            (SimplifyOptions::none(), DecomposerChoice::default()),
            (SimplifyOptions::all(), DecomposerChoice::Arboretum),
            (
                SimplifyOptions::all(),
                DecomposerChoice::Goatd(GoatdPolicy {
                    fast_path: false,
                    ..GoatdPolicy::default()
                }),
            ),
            (
                SimplifyOptions::all(),
                DecomposerChoice::Elimination(EliminationHeuristic::MinDegree),
            ),
            (SimplifyOptions::all(), random_choice(1)),
        ] {
            let options = SolveOptions {
                simplify,
                decomposer,
                ..SolveOptions::default()
            };
            let sol = run(&eg, &options, &ctx);
            assert_eq!(sol.status, Status::Optimal, "{ctx}");
            let ex = sol.extraction.as_ref().unwrap();
            ex.check(&eg).unwrap();
            assert!(sol.dag_cost.unwrap() <= sol.stats.greedy_cost.unwrap() + 1e-9);
            costs.push(sol.dag_cost.unwrap());
        }
        let first = costs[0];
        assert!(
            costs
                .iter()
                .all(|&c| (c - first).abs() <= 1e-9 * first.max(1.0)),
            "{ctx}: {costs:?}"
        );
        // Cycles allowed: never more expensive.
        let options = SolveOptions {
            allow_cycles: true,
            ..SolveOptions::default()
        };
        let cyclic = run(&eg, &options, &ctx);
        assert_eq!(cyclic.status, Status::Optimal, "{ctx}");
        cyclic
            .extraction
            .as_ref()
            .unwrap()
            .check_allow_cycles(&eg)
            .unwrap();
        assert!(cyclic.dag_cost.unwrap() <= first + 1e-9, "{ctx}");
    }
}

#[test]
fn solving_is_deterministic() {
    let mut cases: Vec<EGraph> = fixture_paths()
        .iter()
        .map(|p| EGraph::from_path(p).unwrap())
        .collect();
    for seed in 0..30 {
        cases.push(random_egraph(&GeneratorConfig::random(seed, 7), seed));
    }
    for eg in &cases {
        for allow_cycles in [false, true] {
            let options = SolveOptions {
                allow_cycles,
                ..SolveOptions::default()
            };
            let a = solve(eg, &options).unwrap();
            let b = solve(eg, &options).unwrap();
            assert_eq!(a.status, b.status);
            assert_eq!(a.extraction, b.extraction);
            assert_eq!(a.dag_cost.map(f64::to_bits), b.dag_cost.map(f64::to_bits));
            assert_eq!(stats_without_times(&a), stats_without_times(&b));
        }
    }
}

#[test]
fn limits_stop_cleanly() {
    let eg = EGraph::from_path(&fixture_paths()[0]).unwrap();
    // A zero timeout: simplification stops at once and the DP reports the deadline.
    let options = SolveOptions {
        timeout: Some(Duration::ZERO),
        ..SolveOptions::default()
    };
    let sol = solve(&eg, &options).unwrap();
    assert_eq!(sol.status, Status::Timeout);
    assert!(sol.extraction.is_none());
    assert_eq!(sol.stats.dp_limit, Some(Limit::Deadline));
    assert!(sol.greedy.is_some());
    // A one-byte memory limit, with the default policy (which tries larger decomposition
    // budgets before giving up).
    let options = SolveOptions {
        memory_limit: Some(1),
        ..SolveOptions::default()
    };
    let sol = solve(&eg, &options).unwrap();
    assert_eq!(sol.status, Status::OutOfMemory);
    assert!(sol.extraction.is_none());
    assert_eq!(sol.stats.dp_limit, Some(Limit::Memory));
    // Random e-graphs under random small memory caps: optimal or out of memory, never a panic.
    // (A single goatd run: by default, running out of memory triggers larger decomposition
    // budgets, which would only make this test slow.)
    let single = DecomposerChoice::Goatd(GoatdPolicy::fixed(Duration::from_millis(1)));
    for seed in 0..200u64 {
        let eg = random_egraph(&GeneratorConfig::random(seed, 7), seed);
        let full = solve(&eg, &SolveOptions::default()).unwrap();
        let options = SolveOptions {
            memory_limit: Some(1000 + (seed as usize * 97) % 20_000),
            decomposer: single.clone(),
            ..SolveOptions::default()
        };
        let capped = solve(&eg, &options).unwrap();
        match capped.status {
            Status::OutOfMemory => {}
            s => {
                assert_eq!(s, full.status);
                assert_eq!(capped.dag_cost, full.dag_cost);
            }
        }
    }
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
fn width_above_63_is_reported() {
    // A root class with 40 leaf e-nodes: the raw circuit has 82 vertices.
    let mut b = egraph_tw_extraction::EGraphBuilder::new();
    for i in 0..40 {
        b.add_node(format!("n{i}"), "leaf", "c", 1.0, Vec::<String>::new());
    }
    b.add_root("c");
    let eg = b.build().unwrap();
    let options = SolveOptions {
        simplify: SimplifyOptions::none(),
        decomposer: DecomposerChoice::Custom(Arc::new(SingleBag)),
        ..SolveOptions::default()
    };
    let sol = solve(&eg, &options).unwrap();
    assert_eq!(sol.status, Status::WidthTooLarge);
    assert_eq!(sol.stats.decomposition.as_ref().unwrap().width, 81);
    // The DP itself rejects such a decomposition with an error.
    let c = egraph_tw_extraction::Conversion::new(&eg).circuit;
    let graph = UndirectedGraph::from_circuit(&c).unwrap();
    let nice =
        NiceTreeDecomposition::new(&graph, &TreeDecomposition::single_bag(&graph), c.root().0)
            .unwrap();
    assert!(matches!(
        nice.bit_colouring(),
        Err(Error::WidthTooLarge { width: 81, .. })
    ));
    // A narrow decomposition solves it.
    let sol = solve(&eg, &SolveOptions::default()).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.dag_cost, Some(1.0));
}

#[test]
fn infeasible_egraphs() {
    // A = f(A): no acyclic extraction, but a cyclic one of cost 1.
    let eg = EGraph::from_json_str(
        r#"{"nodes": {"f": {"op": "f", "children": ["f"], "eclass": "A", "cost": 1}},
            "root_eclasses": ["A"]}"#,
    )
    .unwrap();
    for simplify in [SimplifyOptions::none(), SimplifyOptions::all()] {
        let options = SolveOptions {
            simplify: simplify.clone(),
            ..SolveOptions::default()
        };
        let sol = solve(&eg, &options).unwrap();
        assert_eq!(sol.status, Status::Infeasible);
        assert!(sol.greedy.is_none());
        let options = SolveOptions {
            simplify,
            allow_cycles: true,
            ..SolveOptions::default()
        };
        let sol = solve(&eg, &options).unwrap();
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.dag_cost, Some(1.0));
        assert_eq!(sol.tree_cost, Some(f64::INFINITY));
    }
}

#[cfg(feature = "ilp")]
#[test]
fn fixtures_match_the_ilp() {
    use egraph_tw_extraction::ilp;
    for path in fixture_paths() {
        let eg = EGraph::from_path(&path).unwrap();
        let sol = solve(&eg, &SolveOptions::default()).unwrap();
        let conv = egraph_tw_extraction::Conversion::new(&eg);
        let ilp_options = ilp::IlpOptions {
            time_limit: Some(Duration::from_secs(20)),
            ..ilp::IlpOptions::default()
        };
        let ilp = ilp::solve_circuit(&conv.circuit, &ilp_options).unwrap();
        if ilp.status == ilp::IlpStatus::Optimal {
            let opt = ilp.objective.unwrap();
            let dp = sol.dag_cost.unwrap();
            assert!(
                (dp - opt).abs() <= 1e-6 * opt.max(1.0),
                "{}: {dp} vs {opt}",
                path.display()
            );
        }
    }
}

#[test]
fn goatd_policy_escalates_when_the_dp_runs_out_of_work() {
    let mut escalated = 0;
    for path in fixture_paths() {
        let eg = EGraph::from_path(&path).unwrap();
        let reference = solve(&eg, &SolveOptions::default()).unwrap();
        // An allowance of one candidate per millisecond: goatd runs with 1, 10 and 100 ms
        // until a DP attempt finishes within 10, 100 or (last) unlimited candidates.
        let policy = GoatdPolicy {
            max: Duration::from_millis(100),
            dp_candidates_per_ms: 1,
            fast_path: false,
            ..GoatdPolicy::default()
        };
        let options = SolveOptions {
            decomposer: DecomposerChoice::Goatd(policy),
            ..SolveOptions::default()
        };
        let sol = solve(&eg, &options).unwrap();
        let ctx = path.display().to_string();
        assert_eq!(sol.status, Status::Optimal, "{ctx}");
        assert_eq!(sol.dag_cost, reference.dag_cost, "{ctx}");
        let runs = &sol.stats.decomposition.as_ref().unwrap().runs;
        let attempts = &sol.stats.dp_attempts;
        assert_eq!(runs.len(), attempts.len(), "{ctx}");
        let (last, earlier) = attempts.split_last().unwrap();
        assert!(earlier.iter().all(|a| a.result == "work-limit"), "{ctx}");
        assert_eq!(last.result, "optimal", "{ctx}");
        let budgets = [0.001, 0.01, 0.1];
        let allowances = [Some(10), Some(100), None];
        for (i, (run, attempt)) in runs.iter().zip(attempts).enumerate() {
            assert_eq!(run.budget, Some(budgets[i]), "{ctx}");
            assert_eq!(attempt.max_candidates, allowances[i], "{ctx}");
            // The kept decomposition is the narrowest so far.
            let narrowest = runs[..=i].iter().map(|r| r.width).min().unwrap();
            assert_eq!(attempt.width, narrowest, "{ctx}");
        }
        escalated += usize::from(attempts.len() == 3);
    }
    assert!(escalated > 0);
}

#[test]
fn fast_path_is_taken_or_handed_to_goatd() {
    let mut accepted = 0;
    for path in fixture_paths() {
        let eg = EGraph::from_path(&path).unwrap();
        let ctx = path.display().to_string();
        let sol = solve(&eg, &SolveOptions::default()).unwrap();
        let without = SolveOptions {
            decomposer: DecomposerChoice::Goatd(GoatdPolicy {
                fast_path: false,
                ..GoatdPolicy::default()
            }),
            ..SolveOptions::default()
        };
        let reference = solve(&eg, &without).unwrap();
        assert_eq!(sol.status, Status::Optimal, "{ctx}");
        assert_eq!(sol.dag_cost, reference.dag_cost, "{ctx}");
        assert_eq!(
            reference.stats.decomposition.as_ref().unwrap().lower_bound,
            None
        );
        let d = sol.stats.decomposition.as_ref().unwrap();
        let lb = d.lower_bound.expect("the fast path computes a lower bound");
        assert!(d.runs.iter().all(|r| r.width >= lb), "{ctx}: {d:?}");
        let first = &d.runs[0];
        assert!(["min-fill", "min-degree"].contains(&first.backend), "{ctx}");
        assert_eq!(first.budget, None, "{ctx}");
        let attempts = &sol.stats.dp_attempts;
        if first.width == lb {
            // Optimal width: no goatd run and no work limit.
            assert_eq!(d.runs.len(), 1, "{ctx}");
            assert_eq!(attempts.len(), 1, "{ctx}");
            assert_eq!(attempts[0].max_candidates, None, "{ctx}");
            accepted += 1;
        } else if attempts.len() > 1 {
            // The DP needed more than the first goatd budget's allowance.
            assert_eq!(attempts[0].max_candidates, Some(10_000), "{ctx}");
            assert_eq!(attempts[0].result, "work-limit", "{ctx}");
            assert_eq!(d.runs[1].backend, "goatd", "{ctx}");
        }
    }
    assert!(accepted > 0);
}
