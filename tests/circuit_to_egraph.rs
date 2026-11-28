//! Randomized and fixture checks of the circuit-to-e-graph converter.
//!
//! - Random e-graphs, simplified with all rules, no rules and each rule alone, in both modes:
//!   the converted e-graph has the same optimum as the original (brute force on both), its
//!   optimal extraction maps back to an optimal one, and its greedy and random valid
//!   extractions map back to valid ones that cost no more.
//! - Random general circuits (not from e-graphs): the optimum of the converted e-graph equals
//!   justOPT (or justOPT° with cycles allowed) of the circuit, and the variables an optimal
//!   extraction carries justify the root.
//! - The fixtures: our DP finds the same optimum on the converted e-graph as on the original.
//!
//! Larger sweeps are `#[ignore]`d.

use std::path::PathBuf;

use egraph_tw_extraction::brute_force::{
    greatest_supported, solve_circuit_allow_cycles, solve_circuit_justification, solve_egraph,
    solve_egraph_allow_cycles,
};
use egraph_tw_extraction::circuit_to_egraph::{Converted, circuit_to_egraph};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::greedy::greedy_dag;
use egraph_tw_extraction::simplify::simplify;
use egraph_tw_extraction::{
    Circuit, Conversion, EGraph, Error, Extraction, Gate, NodeIdx, Provenance, Rule,
    SimplifyOptions, SolveOptions, Status, VertexId, solve,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// All rules, no rules, and each rule alone.
fn configurations(allow_cycles: bool) -> Vec<(String, SimplifyOptions)> {
    let mut out = vec![
        ("all".to_owned(), SimplifyOptions::all()),
        ("none".to_owned(), SimplifyOptions::none()),
    ];
    for r in Rule::ALL {
        if allow_cycles && r == Rule::RemoveLoneOrLoops {
            continue;
        }
        out.push((format!("only {r}"), SimplifyOptions::only(r)));
    }
    for (_, o) in &mut out {
        o.allow_cycles = allow_cycles;
    }
    out
}

/// A random closed extraction: from the roots, a random e-node for every e-class reached. It
/// passes `check_allow_cycles`, and `check` if it happens to be acyclic.
fn random_extraction(eg: &EGraph, rng: &mut ChaCha8Rng) -> Extraction {
    let mut ex = Extraction::new(eg);
    let mut stack = eg.roots().to_vec();
    while let Some(c) = stack.pop() {
        if ex.get(c).is_some() {
            continue;
        }
        let nodes = eg.class(c).nodes();
        let n = nodes[rng.random_range(0..nodes.len())];
        ex.choose(c, n);
        stack.extend(eg.node(n).child_classes().iter().copied());
    }
    ex
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Maps `ex` (valid on the converted e-graph) back and checks that the result is valid on
/// `eg` and costs at most `ex`'s DAG cost. Returns the mapped cost.
fn check_map_back(
    eg: &EGraph,
    conv: &Converted,
    ex: &Extraction,
    allow_cycles: bool,
    ctx: &str,
) -> f64 {
    let back = conv
        .map_back(eg, ex, allow_cycles)
        .unwrap_or_else(|| panic!("map-back found no extraction\n{ctx}"));
    if allow_cycles {
        back.check_allow_cycles(eg).expect(ctx);
    } else {
        back.check(eg).expect(ctx);
    }
    let cost = back.dag_cost(eg);
    let conv_cost = ex.dag_cost(&conv.egraph);
    assert!(
        cost <= conv_cost + 1e-9,
        "mapped back cost {cost} > {conv_cost}\n{ctx}"
    );
    cost
}

#[derive(Default, Debug)]
struct Counts {
    egraphs: usize,
    cases: usize,
    feasible: usize,
    mapped_optimal: usize,
    mapped_greedy: usize,
    mapped_random: usize,
}

#[allow(clippy::too_many_arguments)]
fn egraph_case(
    name: &str,
    eg: &EGraph,
    raw: &Circuit,
    options: &SimplifyOptions,
    opt: Option<f64>,
    rng: &mut ChaCha8Rng,
    counts: &mut Counts,
    ctx: &str,
) {
    let allow_cycles = options.allow_cycles;
    counts.cases += 1;
    let mut c = raw.clone();
    match simplify(&mut c, options) {
        Ok(_) => {}
        Err(Error::Unsatisfiable) => {
            assert!(
                !allow_cycles && opt.is_none(),
                "simplify: unsatisfiable\n{ctx}"
            );
            return;
        }
        Err(e) => panic!("{e}\n{ctx}"),
    }
    let conv = match circuit_to_egraph(&c) {
        Ok(conv) => conv,
        Err(e) => panic!("conversion failed: {e}\n{ctx}"),
    };
    let ctx = &format!("{ctx}\nconverted:\n{}", conv.egraph.to_json_string());
    let e2 = &conv.egraph;
    // The simplifier never leaves OR gates without inputs.
    assert_eq!(conv.stats.fixed_false, 0, "{ctx}");
    if name == "none" {
        // Without simplification, the converted e-graph is the original up to renaming.
        assert_eq!(
            (e2.num_classes(), e2.num_nodes()),
            (eg.num_classes(), eg.num_nodes()),
            "{ctx}"
        );
        assert_eq!(conv.stats.forwarding_nodes, 0, "{ctx}");
    }

    // (a) Same optimum.
    let sol = if allow_cycles {
        solve_egraph_allow_cycles(e2).expect(ctx)
    } else {
        solve_egraph(e2).expect(ctx)
    };
    assert_eq!(sol.as_ref().map(|s| s.cost), opt, "optimum\n{ctx}");
    let Some(sol) = sol else { return };
    counts.feasible += 1;

    // (b) The optimal extraction maps back to an optimal one.
    let cost = check_map_back(eg, &conv, &sol.extraction, allow_cycles, ctx);
    assert_eq!(Some(cost), opt, "{ctx}");
    counts.mapped_optimal += 1;

    // (c) Other valid extractions map back to valid ones that cost no more.
    if !allow_cycles {
        let g = greedy_dag(e2).expect(ctx);
        g.check(e2).expect(ctx);
        check_map_back(eg, &conv, &g, false, ctx);
        counts.mapped_greedy += 1;
    }
    for _ in 0..4 {
        let ex = random_extraction(e2, rng);
        ex.check_allow_cycles(e2).expect(ctx);
        if allow_cycles || ex.check(e2).is_ok() {
            check_map_back(eg, &conv, &ex, allow_cycles, ctx);
            counts.mapped_random += 1;
        }
    }
}

fn egraph_sweep(seeds: std::ops::Range<u64>, max_classes: usize) -> Counts {
    let acyclic = configurations(false);
    let cyclic = configurations(true);
    let mut counts = Counts::default();
    for seed in seeds {
        let config = GeneratorConfig::random(seed, max_classes);
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}\n{}", eg.to_json_string());
        let raw = Conversion::new(&eg).circuit;
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5eed);
        counts.egraphs += 1;
        let opt = solve_egraph(&eg).unwrap().map(|s| s.cost);
        for (name, options) in &acyclic {
            let ctx = format!("{name}, {ctx}");
            egraph_case(name, &eg, &raw, options, opt, &mut rng, &mut counts, &ctx);
        }
        let cyclic_opt = solve_egraph_allow_cycles(&eg).unwrap().map(|s| s.cost);
        for (name, options) in &cyclic {
            let ctx = format!("cyclic {name}, {ctx}");
            egraph_case(
                name,
                &eg,
                &raw,
                options,
                cyclic_opt,
                &mut rng,
                &mut counts,
                &ctx,
            );
        }
    }
    eprintln!("{counts:?}");
    counts
}

#[test]
fn egraphs_small() {
    let c = egraph_sweep(0..2000, 4);
    assert!(c.feasible > 0 && c.mapped_greedy > 0 && c.mapped_random > 0);
}

#[test]
fn egraphs_medium() {
    egraph_sweep(20_000..20_400, 6);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn egraphs_large_sweep() {
    egraph_sweep(200_000..220_000, 6);
}

/// A random circuit, as in `tests/simplify.rs`: variables with their own e-node provenance and
/// gates with random inputs (possibly none), including self-loops, cycles, variables with
/// several outputs and vertices that do not reach the root.
fn random_circuit(rng: &mut ChaCha8Rng) -> Circuit {
    let mut c = Circuit::new();
    let num_vars = rng.random_range(1..=6);
    let num_gates = rng.random_range(1..=8);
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
    for _ in 0..rng.random_range(0..=3) {
        let u = vertices[rng.random_range(0..vertices.len())];
        c.add_edge(u, c.root());
    }
    c.validate().unwrap();
    c
}

/// The variables of `c` carried by the chosen e-nodes of `ex` (variable `i` selects e-node
/// `i`), as an assignment, and their cost.
fn carried_variables(c: &Circuit, conv: &Converted, ex: &Extraction) -> (Vec<bool>, f64) {
    let selected = conv.selected_original_nodes(ex);
    let mut assignment = vec![false; c.id_bound()];
    let mut cost = 0.0;
    for x in c.variables() {
        if c.provenance(x)
            .selects()
            .iter()
            .all(|n| selected.contains(n))
        {
            assignment[x.index()] = true;
            cost += c.cost(x);
        }
    }
    (assignment, cost)
}

fn circuit_sweep(seeds: std::ops::Range<u64>) -> usize {
    let mut feasible = 0;
    for seed in seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let c = random_circuit(&mut rng);
        let just = solve_circuit_justification(&c).unwrap().map(|s| s.cost);
        let cyclic = solve_circuit_allow_cycles(&c).unwrap().map(|s| s.cost);
        let ctx = format!("seed {seed}\n{c:?}");
        let conv = match circuit_to_egraph(&c) {
            Ok(conv) => conv,
            Err(Error::Unsatisfiable) => {
                assert_eq!((just, cyclic), (None, None), "{ctx}");
                continue;
            }
            Err(e) => panic!("{e}\n{ctx}"),
        };
        let ctx = &format!("{ctx}\nconverted:\n{}", conv.egraph.to_json_string());
        let e2 = &conv.egraph;
        let sol = solve_egraph(e2).expect(ctx);
        assert_eq!(sol.as_ref().map(|s| s.cost), just, "justOPT\n{ctx}");
        if let Some(sol) = sol {
            feasible += 1;
            // The carried variables justify the root, at the extraction's cost.
            let (assignment, cost) = carried_variables(&c, &conv, &sol.extraction);
            assert!(c.least_fixpoint(&assignment)[c.root().index()], "{ctx}");
            assert!(close(cost, sol.cost), "{ctx}");
        }
        let sol = solve_egraph_allow_cycles(e2).expect(ctx);
        assert_eq!(sol.as_ref().map(|s| s.cost), cyclic, "justOPT°\n{ctx}");
        if let Some(sol) = sol {
            let (assignment, cost) = carried_variables(&c, &conv, &sol.extraction);
            assert!(
                greatest_supported(&c, &assignment)[c.root().index()],
                "{ctx}"
            );
            assert!(close(cost, sol.cost), "{ctx}");
        }
    }
    feasible
}

#[test]
fn general_circuits() {
    assert!(circuit_sweep(0..4000) > 0);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn general_circuits_large_sweep() {
    circuit_sweep(1_000_000..1_100_000);
}

// ---------------------------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------------------------

/// Fixture name and its optimal DAG cost (as in `tests/fixtures.rs`).
const FIXTURES: &[(&str, f64)] = &[
    ("egg_integ_one", 1.0),
    ("egg_integ_sin", 2.0),
    ("egg_lambda_if_simple", 1.0),
    ("egg_lambda_under", 3.0),
    ("egg_math_diff_same", 1.0),
    ("egg_math_simplify_const", 1.0),
    ("fuzz_7", 48.057617642731756),
    ("fuzz_10", 112.73662859393256),
    ("fuzz_11", 24.171544730088257),
    ("fuzz_12", 115.532456438086),
];

fn load_fixture(name: &str) -> EGraph {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "tests",
        "fixtures",
        &format!("{name}.json"),
    ]
    .iter()
    .collect();
    EGraph::from_path(&path).unwrap_or_else(|e| panic!("loading {name}: {e}"))
}

/// The circuit of `eg`, simplified with `options` and converted into an e-graph.
fn simplify_to_egraph(eg: &EGraph, options: &SimplifyOptions) -> Converted {
    let mut c = Conversion::new(eg).circuit;
    simplify(&mut c, options).unwrap();
    circuit_to_egraph(&c).unwrap()
}

#[test]
fn fixtures_dp_optimum_is_preserved() {
    for &(name, optimum) in FIXTURES {
        let eg = load_fixture(name);
        for rules in ["all", "none"] {
            let options = SimplifyOptions::from_rule_list(rules).unwrap();
            let converted = simplify_to_egraph(&eg, &options);
            let e2 = &converted.egraph;
            let ctx = format!("{name}, rules {rules}");
            let dp = solve(e2, &SolveOptions::default()).unwrap();
            assert_eq!(dp.status, Status::Optimal, "{ctx}");
            assert!(close(dp.dag_cost.unwrap(), optimum), "{ctx}: {dp:?}");
            let ex = dp.extraction.as_ref().unwrap();
            let back = check_map_back(&eg, &converted, ex, false, &ctx);
            assert!(close(back, optimum), "{ctx}: mapped back {back}");
            if rules == "all" {
                eprintln!(
                    "{name}: {} classes / {} nodes -> {} / {}",
                    eg.num_classes(),
                    eg.num_nodes(),
                    e2.num_classes(),
                    e2.num_nodes()
                );
            }
        }
        // Cyclic-allowed: the DP's optimum is the same on both.
        let options = SimplifyOptions {
            allow_cycles: true,
            ..SimplifyOptions::all()
        };
        let converted = simplify_to_egraph(&eg, &options);
        let cyclic = SolveOptions {
            allow_cycles: true,
            ..SolveOptions::default()
        };
        let a = solve(&eg, &cyclic).unwrap();
        let b = solve(&converted.egraph, &cyclic).unwrap();
        assert_eq!((a.status, b.status), (Status::Optimal, Status::Optimal));
        assert!(close(a.dag_cost.unwrap(), b.dag_cost.unwrap()), "{name}");
        let back = check_map_back(&eg, &converted, b.extraction.as_ref().unwrap(), true, name);
        assert!(close(back, a.dag_cost.unwrap()), "{name}");
    }
}
