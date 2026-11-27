//! End-to-end checks on small e-graphs from extraction-gym.

use std::path::PathBuf;

use egraph_tw_extraction::brute_force::solve_egraph;
use egraph_tw_extraction::greedy::greedy_dag;
use egraph_tw_extraction::{Conversion, EGraph, Extraction, Sccs, SolveOptions, Status, solve};

/// Fixture name and its optimal DAG cost (cross-checked against an independent solver).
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

fn load(name: &str) -> EGraph {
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

fn assert_close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 1e-9 * b.abs().max(1.0),
        "{what}: {a} != {b}"
    );
}

#[test]
fn fixtures_load_convert_and_extract() {
    for &(name, optimum) in FIXTURES {
        let eg = load(name);
        let conv = Conversion::new(&eg);
        conv.circuit.validate().unwrap();
        let stats = conv.circuit.stats();
        assert_eq!(stats.or_gates, eg.num_classes(), "{name}");
        assert_eq!(stats.variables, eg.num_nodes(), "{name}");
        let _ = Sccs::new(&conv.circuit).stats();

        let greedy = greedy_dag(&eg).unwrap_or_else(|| panic!("{name}: greedy found nothing"));
        greedy.check(&eg).unwrap();
        let greedy_cost = greedy.dag_cost(&eg);
        assert!(
            greedy_cost >= optimum - 1e-9,
            "{name}: greedy below optimum"
        );
        assert!(greedy.tree_cost(&eg) >= greedy_cost - 1e-9);

        let json = greedy.to_json_string(&eg);
        assert_eq!(Extraction::from_json_str(&eg, &json).unwrap(), greedy);

        let sol = solve_egraph(&eg)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: brute force found nothing"));
        sol.extraction.check(&eg).unwrap();
        assert_close(sol.cost, optimum, name);
        assert_close(sol.extraction.dag_cost(&eg), optimum, name);
        // The pipeline finds the same optimum.
        let dp = solve(&eg, &SolveOptions::default()).unwrap();
        assert_eq!(dp.status, Status::Optimal, "{name}");
        assert_close(dp.dag_cost.unwrap(), optimum, name);

        let eval = conv.evaluation_of(&eg, &sol.extraction);
        assert!(conv.circuit.is_valid_evaluation(&eval), "{name}");
        assert!(conv.circuit.is_acyclic_evaluation(&eval), "{name}");
        assert!(eval[conv.circuit.root().index()], "{name}");
    }
}

#[test]
fn egraph_json_round_trip() {
    for &(name, _) in FIXTURES {
        let eg = load(name);
        let again = EGraph::from_json_str(&eg.to_json_string()).unwrap();
        assert_eq!(again.num_nodes(), eg.num_nodes());
        assert_eq!(again.num_classes(), eg.num_classes());
        assert_eq!(again.roots(), eg.roots());
        for n in eg.node_indices() {
            assert_eq!(again.node_id(n), eg.node_id(n));
            assert_eq!(again.node(n).children(), eg.node(n).children());
            assert_eq!(again.node(n).cost(), eg.node(n).cost());
        }
    }
}

#[test]
fn acyclic_optimum_differs_from_cyclic_optimum() {
    let json = r#"{
        "nodes": {
            "x":   { "op": "x",  "children": [],             "eclass": "x",   "cost": 1 },
            "shr": { "op": ">>", "children": ["shl", "one"], "eclass": "x",   "cost": 0 },
            "mul": { "op": "*",  "children": ["x", "two"],   "eclass": "r",   "cost": 4 },
            "shl": { "op": "<<", "children": ["x", "one"],   "eclass": "r",   "cost": 1 },
            "two": { "op": "2",  "children": [],             "eclass": "two", "cost": 1 },
            "one": { "op": "1",  "children": [],             "eclass": "one", "cost": 1 }
        },
        "root_eclasses": ["r"]
    }"#;
    let egraph = EGraph::from_json_str(json).unwrap();

    let solution = solve(&egraph, &SolveOptions::default()).unwrap();
    assert_eq!(solution.status, Status::Optimal);
    assert_eq!(solution.dag_cost, Some(3.0));
    let extraction = solution.extraction.as_ref().unwrap();
    let chosen = |class: &str| {
        let class = egraph.find_class(class).unwrap();
        egraph.node_id(extraction.get(class).unwrap())
    };
    assert_eq!(chosen("r"), "shl");
    assert_eq!(chosen("x"), "x");

    let options = SolveOptions {
        allow_cycles: true,
        ..SolveOptions::default()
    };
    let cyclic = solve(&egraph, &options).unwrap();
    assert_eq!(cyclic.dag_cost, Some(2.0));
}
