//! Randomized cross-checks between the reference solvers, the conversion and the greedy
//! extractor, and invariants of the circuit data structure.

use egraph_tw_extraction::brute_force::{solve_circuit, solve_egraph};
use egraph_tw_extraction::extract::extraction_from_evaluation;
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::greedy::greedy_dag;
use egraph_tw_extraction::{Circuit, Conversion, Gate, Sccs, VertexId};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const CASES: u64 = 3000;

/// The e-graph optimum equals the circuit optimum of its conversion, every solution is valid,
/// and greedy is valid and no better than the optimum.
#[test]
fn egraph_and_circuit_brute_force_agree() {
    let (mut solvable, mut cyclic, mut greedy_worse, mut unsat_with_nodes) = (0, 0, 0, 0);
    for seed in 0..CASES {
        let config = GeneratorConfig::random(seed, 5);
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}, config {config:?}\n{}", eg.to_json_string());
        let conv = Conversion::new(&eg);
        let circuit = &conv.circuit;
        circuit.validate().unwrap();

        let esol = solve_egraph(&eg).unwrap();
        let csol = solve_circuit(circuit).unwrap();
        let greedy = greedy_dag(&eg);
        if Sccs::new(circuit).stats().vertices_on_cycles > 0 {
            cyclic += 1;
        }
        assert_eq!(esol.is_some(), csol.is_some(), "{ctx}");
        assert_eq!(esol.is_some(), greedy.is_some(), "{ctx}");
        let (Some(esol), Some(csol), Some(greedy)) = (esol, csol, greedy) else {
            if eg.num_nodes() > 1 {
                unsat_with_nodes += 1;
            }
            continue;
        };
        solvable += 1;

        // Costs are small integers, so exact comparison is fine.
        assert_eq!(esol.cost, csol.cost, "{ctx}");

        esol.extraction.check(&eg).unwrap();
        assert_eq!(esol.extraction.dag_cost(&eg), esol.cost, "{ctx}");
        let eval = conv.evaluation_of(&eg, &esol.extraction);
        assert!(circuit.is_valid_evaluation(&eval), "{ctx}");
        assert!(circuit.is_acyclic_evaluation(&eval), "{ctx}");
        assert!(eval[circuit.root().index()], "{ctx}");
        assert_eq!(circuit.evaluation_cost(&eval), esol.cost, "{ctx}");

        let ceval = &csol.evaluation;
        assert!(circuit.is_valid_evaluation(ceval), "{ctx}");
        assert!(circuit.is_acyclic_evaluation(ceval), "{ctx}");
        assert!(ceval[circuit.root().index()], "{ctx}");
        assert_eq!(circuit.evaluation_cost(ceval), csol.cost, "{ctx}");
        let ex = extraction_from_evaluation(&eg, circuit, ceval).expect(&ctx);
        ex.check(&eg).unwrap();
        assert_eq!(ex.dag_cost(&eg), esol.cost, "{ctx}");

        greedy.check(&eg).unwrap();
        assert!(greedy.dag_cost(&eg) >= esol.cost, "{ctx}");
        if greedy.dag_cost(&eg) > esol.cost {
            greedy_worse += 1;
        }
        assert!(greedy.tree_cost(&eg) >= greedy.dag_cost(&eg), "{ctx}");
    }
    // Make sure the generator produces a healthy mix.
    eprintln!(
        "{solvable} solvable, {cyclic} cyclic, {greedy_worse} greedy suboptimal, {unsat_with_nodes} unsat"
    );
    assert!(solvable > CASES / 2, "only {solvable} solvable cases");
    assert!(cyclic > CASES / 4, "only {cyclic} cases with cycles");
    assert!(greedy_worse > 0, "greedy is always optimal");
    assert!(unsat_with_nodes > 0, "no unsolvable cases");
}

/// Extractions built from arbitrary satisfying acyclic evaluations (not just optimal ones) are
/// valid and no more expensive than the evaluation.
#[test]
fn extraction_from_any_acyclic_evaluation() {
    let mut checked = 0;
    for seed in 0..500 {
        let config = GeneratorConfig::random(seed + 1_000_000, 4);
        let eg = random_egraph(&config, seed);
        let conv = Conversion::new(&eg);
        let circuit = &conv.circuit;
        let vars: Vec<VertexId> = circuit.variables().collect();
        if vars.len() > 10 {
            continue;
        }
        let mut assignment = vec![false; circuit.id_bound()];
        for mask in 0u32..(1 << vars.len()) {
            for (i, v) in vars.iter().enumerate() {
                assignment[v.index()] = mask >> i & 1 == 1;
            }
            let eval = circuit.least_fixpoint(&assignment);
            if !eval[circuit.root().index()] || !circuit.is_acyclic_evaluation(&eval) {
                continue;
            }
            let ex = extraction_from_evaluation(&eg, circuit, &eval).expect("derivable");
            ex.check(&eg).unwrap();
            assert!(ex.dag_cost(&eg) <= circuit.evaluation_cost(&eval));
            checked += 1;
        }
    }
    assert!(checked > 1000, "only {checked} evaluations checked");
}

/// Brute-force reachability: whether `v` can reach itself in one or more steps.
fn on_cycle(c: &Circuit, v: VertexId) -> bool {
    let mut seen = vec![false; c.id_bound()];
    let mut stack: Vec<VertexId> = c.outputs(v).to_vec();
    while let Some(u) = stack.pop() {
        if u == v {
            return true;
        }
        if !std::mem::replace(&mut seen[u.index()], true) {
            stack.extend_from_slice(c.outputs(u));
        }
    }
    false
}

fn reaches(c: &Circuit, from: VertexId, to: VertexId) -> bool {
    let mut seen = vec![false; c.id_bound()];
    let mut stack = vec![from];
    while let Some(u) = stack.pop() {
        if u == to {
            return true;
        }
        if !std::mem::replace(&mut seen[u.index()], true) {
            stack.extend_from_slice(c.outputs(u));
        }
    }
    false
}

/// Random mutations keep the circuit consistent, and SCCs match brute-force reachability.
#[test]
fn circuit_mutations_and_sccs() {
    for seed in 0..300 {
        let config = GeneratorConfig::random(seed + 2_000_000, 6);
        let eg = random_egraph(&config, seed);
        let mut c = Conversion::new(&eg).circuit;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..rng.random_range(0..12) {
            let live: Vec<VertexId> = c.vertices().collect();
            let pick = |rng: &mut ChaCha8Rng| live[rng.random_range(0..live.len())];
            let (u, v) = (pick(&mut rng), pick(&mut rng));
            match rng.random_range(0..6) {
                0 if c.gate(v) != Gate::Variable && u != c.root() => {
                    c.add_edge(u, v);
                }
                1 => {
                    c.remove_edge(u, v);
                }
                2 if u != c.root() => c.remove_vertex(u),
                3 => {
                    // Contract an edge between two non-root gates, keeping its target (as when
                    // merging gates of the same type).
                    let gates = |x: VertexId| c.gate(x) != Gate::Variable && x != c.root();
                    if let Some(&w) = c.inputs(v).iter().find(|&&w| w != v && gates(w))
                        && gates(v)
                    {
                        c.contract_edge(w, v, v);
                    }
                }
                4 if u != c.root() => {
                    let _ = c.fix_false(u);
                }
                5 => {
                    let before = c.stats();
                    let map = c.compact();
                    assert_eq!(c.stats(), before);
                    assert_eq!(map.iter().filter(|m| m.is_some()).count(), before.vertices);
                }
                _ => {}
            }
            c.validate().unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        }

        let sccs = Sccs::new(&c);
        let live: Vec<VertexId> = c.vertices().collect();
        for &u in &live {
            assert_eq!(sccs.on_cycle(u), on_cycle(&c, u), "seed {seed}, {u}");
            let others = live
                .iter()
                .any(|&w| w != u && reaches(&c, u, w) && reaches(&c, w, u));
            assert_eq!(sccs.in_nontrivial_scc(u), others, "seed {seed}, {u}");
            for &w in &live {
                let same = reaches(&c, u, w) && reaches(&c, w, u);
                assert_eq!(sccs.same_component(u, w), same, "seed {seed}, {u} {w}");
            }
            for &w in c.outputs(u) {
                assert!(sccs.component(u) >= sccs.component(w));
            }
        }
        let n_edges = c.undirected_edges().count();
        let mut pairs: Vec<_> = c.undirected_edges().collect();
        pairs.sort();
        pairs.dedup();
        assert_eq!(pairs.len(), n_edges);
        assert!(
            pairs
                .iter()
                .all(|&(a, b)| a < b && (c.has_edge(a, b) || c.has_edge(b, a)))
        );
    }
}
