//! Randomized checks of the simplifier against the brute-force oracles.
//!
//! - On random e-graphs: the optimum of the e-graph equals validOPT and justOPT of the
//!   simplified circuit, for all rules, each rule alone and each rule left out, and the
//!   extraction read back through provenance is valid and optimal. The same holds for
//!   cyclic-allowed extraction (`allow_cycles`).
//! - On random general circuits (not from e-graphs, so validOPT and justOPT can differ): every
//!   rule on its own satisfies the two obligations of `docs/simplification.md`, down
//!   (validOPT does not increase) and up (an optimal justification of the result lifts to the
//!   input through provenance).
//!
//! The default sweeps run a few thousand cases in total; larger sweeps are `#[ignore]`d.

use egraph_tw_extraction::brute_force::{
    solve_circuit, solve_circuit_allow_cycles, solve_circuit_justification, solve_egraph,
    solve_egraph_allow_cycles,
};
use egraph_tw_extraction::extract::{extraction_from_nodes, extraction_from_nodes_allow_cycles};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::simplify::{check_disjoint_selects, simplify};
use egraph_tw_extraction::{
    Circuit, Conversion, EGraph, Error, Gate, NodeIdx, Provenance, Rule, SimplifyOptions, VertexId,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// All rules, each rule alone, and each rule left out.
fn configurations(allow_cycles: bool) -> Vec<(String, SimplifyOptions)> {
    let mut out = vec![("all".to_owned(), SimplifyOptions::all())];
    for r in Rule::ALL {
        if allow_cycles && r == Rule::RemoveLoneOrLoops {
            continue;
        }
        out.push((format!("only {r}"), SimplifyOptions::only(r)));
        out.push((format!("without {r}"), SimplifyOptions::without(r)));
    }
    for (_, o) in &mut out {
        o.allow_cycles = allow_cycles;
    }
    out
}

/// A canonical description of a circuit, to check determinism.
fn signature(c: &Circuit) -> String {
    c.vertices()
        .map(|v| {
            format!(
                "{v}:{:?}:{}:{:?}:{:?}\n",
                c.gate(v),
                c.cost(v),
                c.inputs(v),
                c.provenance(v)
            )
        })
        .collect()
}

/// Simplifies a copy of the raw circuit of `eg` with `options` and checks everything against
/// the acyclic optimum `opt`.
fn check_acyclic(
    eg: &EGraph,
    raw: &Circuit,
    options: &SimplifyOptions,
    opt: Option<f64>,
    ctx: &str,
) {
    let mut c = raw.clone();
    let stats = match simplify(&mut c, options) {
        Ok(stats) => stats,
        Err(Error::Unsatisfiable) => {
            assert_eq!(opt, None, "simplify reported unsatisfiable\n{ctx}");
            return;
        }
        Err(e) => panic!("{e}\n{ctx}"),
    };
    c.validate().unwrap();
    check_disjoint_selects(&c).unwrap();
    assert!(stats.converged, "{ctx}");
    assert_eq!(stats.after, c.stats(), "{ctx}");
    let valid = solve_circuit(&c).unwrap();
    let just = solve_circuit_justification(&c).unwrap();
    assert_eq!(valid.as_ref().map(|s| s.cost), opt, "validOPT\n{ctx}");
    assert_eq!(just.as_ref().map(|s| s.cost), opt, "justOPT\n{ctx}");
    let (Some(valid), Some(just), Some(opt)) = (valid, just, opt) else {
        return;
    };
    for eval in [&valid.evaluation, &just.vertices] {
        let nodes = c.selected_nodes(eval);
        let ex = extraction_from_nodes(eg, &nodes).expect(ctx);
        ex.check(eg).unwrap();
        assert_eq!(ex.dag_cost(eg), opt, "{ctx}");
    }
}

/// As [`check_acyclic`], for cyclic-allowed extraction with optimum `opt`.
fn check_cyclic(eg: &EGraph, raw: &Circuit, options: &SimplifyOptions, opt: f64, ctx: &str) {
    let mut c = raw.clone();
    simplify(&mut c, options).expect(ctx);
    c.validate().unwrap();
    check_disjoint_selects(&c).unwrap();
    let sol = solve_circuit_allow_cycles(&c).unwrap().expect(ctx);
    assert_eq!(sol.cost, opt, "{ctx}");
    let nodes = c.selected_nodes(&sol.vertices);
    let ex = extraction_from_nodes_allow_cycles(eg, &nodes).expect(ctx);
    ex.check_allow_cycles(eg).unwrap();
    assert_eq!(ex.dag_cost(eg), opt, "{ctx}");
}

fn egraph_sweep(seeds: std::ops::Range<u64>, max_classes: usize) {
    let configs = configurations(false);
    let cyclic_configs = configurations(true);
    let (mut solvable, mut shrunk) = (0, 0);
    for seed in seeds {
        let config = GeneratorConfig::random(seed, max_classes);
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}\n{}", eg.to_json_string());
        let raw = Conversion::new(&eg).circuit;
        let opt = solve_egraph(&eg).unwrap().map(|s| s.cost);
        solvable += usize::from(opt.is_some());
        for (name, options) in &configs {
            check_acyclic(&eg, &raw, options, opt, &format!("{name}, {ctx}"));
        }
        let cyclic_opt = solve_egraph_allow_cycles(&eg).unwrap().unwrap().cost;
        assert!(opt.is_none_or(|o| cyclic_opt <= o), "{ctx}");
        for (name, options) in &cyclic_configs {
            check_cyclic(
                &eg,
                &raw,
                options,
                cyclic_opt,
                &format!("cyclic {name}, {ctx}"),
            );
        }

        // Determinism, and that simplification does something.
        let mut a = raw.clone();
        let mut b = raw.clone();
        let ra = simplify(&mut a, &SimplifyOptions::all()).is_ok();
        let rb = simplify(&mut b, &SimplifyOptions::all()).is_ok();
        assert_eq!(ra, rb);
        if ra {
            assert_eq!(signature(&a), signature(&b), "{ctx}");
            shrunk += usize::from(a.num_vertices() < raw.num_vertices());
        }
    }
    assert!(solvable > 0 && shrunk > 0);
}

#[test]
fn egraphs_small() {
    egraph_sweep(0..1500, 4);
}

#[test]
fn egraphs_medium() {
    egraph_sweep(10_000..10_300, 6);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn egraphs_large_sweep() {
    egraph_sweep(100_000..120_000, 6);
}

/// A random circuit: a few variables (each with its own e-node provenance) and gates with
/// random inputs, including self-loops, cycles and parallel structure; the root gets one to
/// three inputs.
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
    for _ in 0..rng.random_range(1..=3) {
        let u = vertices[rng.random_range(0..vertices.len())];
        c.add_edge(u, c.root());
    }
    c.validate().unwrap();
    c
}

/// Whether the root of `c` is derivable when exactly the variables of `c` whose provenance is
/// covered by `nodes` are true (least fixpoint, or greatest supported set if `cyclic`).
fn lifts(c: &Circuit, nodes: &[NodeIdx], cyclic: bool) -> (bool, f64) {
    let mut assignment = vec![false; c.id_bound()];
    let mut cost = 0.0;
    for x in c.variables() {
        if c.provenance(x).selects().iter().all(|n| nodes.contains(n)) {
            assignment[x.index()] = true;
            cost += c.cost(x);
        }
    }
    let vertices = if cyclic {
        egraph_tw_extraction::brute_force::greatest_supported(c, &assignment)
    } else {
        c.least_fixpoint(&assignment)
    };
    (vertices[c.root().index()], cost)
}

fn le(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (_, None) => true,
        (None, Some(_)) => false,
        (Some(a), Some(b)) => a <= b,
    }
}

fn circuit_obligations(seeds: std::ops::Range<u64>) {
    let mut applied = [0usize; 8];
    for seed in seeds {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let c = random_circuit(&mut rng);
        let valid = solve_circuit(&c).unwrap().map(|s| s.cost);
        let just = solve_circuit_justification(&c).unwrap().map(|s| s.cost);
        let cyclic = solve_circuit_allow_cycles(&c).unwrap().map(|s| s.cost);
        let mut options: Vec<(Option<Rule>, bool)> = vec![(None, false), (None, true)];
        for r in Rule::ALL {
            options.push((Some(r), false));
            if r != Rule::RemoveLoneOrLoops {
                options.push((Some(r), true));
            }
        }
        for (rule, allow_cycles) in options {
            let mut o = rule.map_or_else(SimplifyOptions::all, SimplifyOptions::only);
            o.allow_cycles = allow_cycles;
            let ctx = format!("seed {seed}, rule {rule:?}, allow_cycles {allow_cycles}\n{c:?}");
            let mut s = c.clone();
            match simplify(&mut s, &o) {
                Ok(_) => {}
                Err(Error::Unsatisfiable) => {
                    // Only rule 6 fixes vertices to false, and it proves validOPT = ∞ (on a
                    // general circuit justOPT may still be finite).
                    assert!(!allow_cycles, "{ctx}");
                    assert_eq!(valid, None, "{ctx}");
                    continue;
                }
                Err(e) => panic!("{e}\n{ctx}"),
            }
            s.validate().unwrap();
            check_disjoint_selects(&s).unwrap();
            if s.num_vertices() < c.num_vertices() || s.num_edges() != c.num_edges() {
                applied[rule.map_or(0, |r| r.number() as usize)] += 1;
            }
            if allow_cycles {
                let sol = solve_circuit_allow_cycles(&s).unwrap();
                // Down and up in cyclic justification semantics: the optimum is unchanged.
                assert_eq!(sol.as_ref().map(|s| s.cost), cyclic, "{ctx}");
                if let Some(sol) = sol {
                    let (ok, cost) = lifts(&c, &s.selected_nodes(&sol.vertices), true);
                    assert!(ok && cost <= sol.cost, "up\n{ctx}");
                }
            } else {
                let valid2 = solve_circuit(&s).unwrap().map(|s| s.cost);
                let just2 = solve_circuit_justification(&s).unwrap();
                // Down: validOPT does not increase.
                assert!(le(valid2, valid), "down: {valid2:?} > {valid:?}\n{ctx}");
                // Up: justOPT does not decrease, via a lift through provenance.
                assert!(le(just, just2.as_ref().map(|s| s.cost)), "up\n{ctx}");
                if let Some(j) = just2 {
                    let (ok, cost) = lifts(&c, &s.selected_nodes(&j.vertices), false);
                    assert!(ok && cost <= j.cost, "up lift\n{ctx}");
                }
            }
        }
    }
    // Every rule fired on some random circuit.
    assert!(applied.iter().all(|&n| n > 0), "{applied:?}");
}

#[test]
fn circuits_obligations() {
    circuit_obligations(0..3000);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn circuits_obligations_large_sweep() {
    circuit_obligations(1_000_000..1_100_000);
}

/// The pattern that kept cyclic-allowed simplification of `egg/lambda_fib` from converging:
/// one OR gate `u` with many disjoint factorable groups `AND(x, w_i)`, `AND(y, w_i)`, where each
/// `w_i` lies on a cycle. Factoring each gate at most once per round, every round factored one
/// group of `u` (and contracted the leftovers), so the rounds grew with the number of groups
/// and hit `max_rounds`. After `interleaved_factoring_rounds` rounds, factoring handles all
/// groups of a gate in one pass.
fn many_groups(groups: u32) -> Circuit {
    let mut c = Circuit::new();
    let mut next = 0;
    let mut var = |c: &mut Circuit, cost: f64| {
        next += 1;
        c.add_variable(cost, Provenance::variable(NodeIdx(next - 1)))
    };
    let u = c.add_gate(Gate::Or, Provenance::none());
    for i in 0..groups {
        // w_i = AND(s_i, t_i) with t_i = OR(z_i, w_i): a two-cycle through w_i.
        let s = var(&mut c, 1.0);
        let z = var(&mut c, 2.0);
        let w = c.add_gate(Gate::And, Provenance::none());
        let t = c.add_gate(Gate::Or, Provenance::none());
        c.add_edge(s, w);
        c.add_edge(t, w);
        c.add_edge(z, t);
        c.add_edge(w, t);
        for cost in [f64::from(i % 3), 3.0] {
            let x = var(&mut c, cost);
            let v = c.add_gate(Gate::And, Provenance::none());
            c.add_edge(x, v);
            c.add_edge(w, v);
            c.add_edge(v, u);
        }
    }
    c.add_edge(u, c.root());
    c.validate().unwrap();
    c
}

#[test]
fn factoring_many_groups_converges() {
    for allow_cycles in [false, true] {
        let mut options =
            SimplifyOptions::from_rule_list("contract-indegree-one,factoring").unwrap();
        options.allow_cycles = allow_cycles;
        let ctx = format!("allow_cycles {allow_cycles}");
        // Small enough for the brute-force oracles: the optimum is unchanged, with either
        // schedule.
        for interleaved in [0, 100] {
            options.interleaved_factoring_rounds = interleaved;
            let c = many_groups(3);
            let mut s = c.clone();
            assert!(simplify(&mut s, &options).unwrap().converged, "{ctx}");
            if allow_cycles {
                assert_eq!(
                    solve_circuit_allow_cycles(&s).unwrap().map(|x| x.cost),
                    solve_circuit_allow_cycles(&c).unwrap().map(|x| x.cost),
                    "{ctx}"
                );
            } else {
                assert_eq!(
                    solve_circuit(&s).unwrap().map(|x| x.cost),
                    solve_circuit(&c).unwrap().map(|x| x.cost),
                    "{ctx}"
                );
            }
        }
        // 1500 groups: with the default options, one group per round would not converge
        // within the default 1000 rounds.
        options.interleaved_factoring_rounds =
            SimplifyOptions::default().interleaved_factoring_rounds;
        let mut s = many_groups(1500);
        let stats = simplify(&mut s, &options).unwrap();
        assert!(stats.converged, "{ctx}: {stats:?}");
        assert!(
            stats.rounds <= options.interleaved_factoring_rounds + 3,
            "{ctx}: {stats:?}"
        );
        assert_eq!(
            stats.rule(Rule::Factoring).unwrap().applications,
            1500,
            "{ctx}"
        );
        // Exhaustive from the first round: a handful of rounds.
        options.interleaved_factoring_rounds = 0;
        let mut s = many_groups(1500);
        let stats = simplify(&mut s, &options).unwrap();
        assert!(stats.converged && stats.rounds <= 3, "{ctx}: {stats:?}");
    }
}
