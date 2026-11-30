//! Instances shared by the integration tests.

#![allow(dead_code)]

use std::path::PathBuf;

use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::{EGraph, EGraphBuilder};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Small extraction-gym instances and their optimal DAG costs.
pub const GYM: &[(&str, f64)] = &[
    ("egg/diff_power_simple", 4.0),
    ("egg/integ_one", 1.0),
    ("egg/integ_sin", 2.0),
    ("egg/integ_x", 2.0),
    ("egg/lambda_if_simple", 1.0),
    ("egg/lambda_under", 3.0),
    ("egg/math_diff_same", 1.0),
    ("egg/math_powers", 5.0),
    ("egg/math_simplify_add", 3.0),
    ("egg/math_simplify_const", 1.0),
    ("dummy_examples/ab_add", 7.0),
    ("dummy_examples/choice", 37.0),
    ("dummy_examples/loop", 5.0),
];

/// The path of the extraction-gym instance `name`, such as `egg/integ_one`.
pub fn gym_path(name: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let gym = root.join("extraction-gym");
    assert!(
        gym.join("data").is_dir(),
        "this test needs extraction-gym: run `git clone \
         https://github.com/egraphs-good/extraction-gym` in the repository root ({})",
        root.display()
    );
    gym.join("data").join(format!("{name}.json"))
}

pub fn load_gym(name: &str) -> EGraph {
    EGraph::from_path(gym_path(name)).unwrap_or_else(|e| panic!("loading {name}: {e}"))
}

/// Random e-graphs with non-integer costs, cheaper cyclic extractions and non-optimal greedy ones.
pub fn fractional_egraphs() -> Vec<(String, EGraph)> {
    [15, 43, 161, 323]
        .into_iter()
        .map(|seed| {
            let config = GeneratorConfig {
                num_classes: 6 + (seed % 4) as usize,
                max_nodes_per_class: 6,
                cycle_probability: 0.4,
                ..GeneratorConfig::default()
            };
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let eg = with_costs(&random_egraph(&config, seed), |_, c| {
                // Few enough digits that JSON parsing is exact.
                (c * 1e6 + f64::from(rng.random_range(1..1_000_000u32))) / 1e6
            });
            (format!("fractional_{seed}"), eg)
        })
        .collect()
}

/// [`GYM`] and [`fractional_egraphs`].
pub fn small_egraphs() -> Vec<(String, EGraph)> {
    let gym = GYM
        .iter()
        .map(|&(name, _)| (name.to_owned(), load_gym(name)));
    gym.chain(fractional_egraphs()).collect()
}

/// `eg` with e-node `i`'s cost `c` replaced by `cost(i, c)`.
pub fn with_costs(eg: &EGraph, mut cost: impl FnMut(usize, f64) -> f64) -> EGraph {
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
