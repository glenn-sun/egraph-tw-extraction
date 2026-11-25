//! Seeded random generation of small e-graphs, for testing.
//!
//! E-classes are numbered `0..num_classes`. By default an e-node's children are drawn from
//! e-classes with smaller numbers, which keeps the e-graph acyclic; the knobs in
//! [`GeneratorConfig`] add back edges (cycles), self-loops, shared subterms and zero costs.
//! Costs are small integers, so sums of costs are exact in `f64` and solvers can be compared
//! with `==`. Generation is deterministic for a given configuration and seed (it uses ChaCha8,
//! whose output is stable across platforms and versions).

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::egraph::{EGraph, EGraphBuilder};

/// Parameters for [`random_egraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct GeneratorConfig {
    /// Number of e-classes (at least 1).
    pub num_classes: usize,
    /// Each e-class gets between 1 and this many e-nodes (at least 1).
    pub max_nodes_per_class: usize,
    /// Each e-node gets between 0 and this many children (before deduplication).
    pub max_children: usize,
    /// Probability that a child is drawn from all e-classes rather than from those with smaller
    /// numbers, creating cycles.
    pub cycle_probability: f64,
    /// Probability that a child is the e-node's own e-class.
    pub self_loop_probability: f64,
    /// Probability that a child reuses an e-class already used as a child, creating shared
    /// subterms.
    pub sharing_probability: f64,
    /// Number of root e-classes (at least 1, at most `num_classes`).
    pub num_roots: usize,
    /// Probability that an e-node costs 0.
    pub zero_cost_probability: f64,
    /// Non-zero costs are drawn uniformly from `1..=max_cost` (at least 1).
    pub max_cost: u32,
    /// If set, the first e-node of every e-class only has children with smaller numbers, so an
    /// acyclic extraction always exists.
    pub guarantee_satisfiable: bool,
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self {
            num_classes: 5,
            max_nodes_per_class: 3,
            max_children: 3,
            cycle_probability: 0.2,
            self_loop_probability: 0.05,
            sharing_probability: 0.3,
            num_roots: 1,
            zero_cost_probability: 0.2,
            max_cost: 10,
            guarantee_satisfiable: true,
        }
    }
}

impl GeneratorConfig {
    /// A configuration with every knob drawn at random from a range suitable for exhaustive
    /// testing (at most `max_classes` e-classes), from the given seed.
    pub fn random(seed: u64, max_classes: usize) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let num_classes = rng.random_range(1..=max_classes.max(1));
        Self {
            num_classes,
            max_nodes_per_class: rng.random_range(1..=3),
            max_children: rng.random_range(1..=3),
            cycle_probability: rng.random_range(0.0..0.6),
            self_loop_probability: rng.random_range(0.0..0.25),
            sharing_probability: rng.random_range(0.0..0.6),
            num_roots: rng.random_range(1..=num_classes.min(3)),
            zero_cost_probability: rng.random_range(0.0..0.5),
            max_cost: rng.random_range(1..=10),
            guarantee_satisfiable: rng.random_bool(0.8),
        }
    }
}

/// Generates a random e-graph from `config` and `seed`.
///
/// E-node ids are `n0, n1, ...` and e-class ids `c0, c1, ...`. A child e-class is referenced
/// through a random e-node of it.
///
/// # Panics
/// If the configuration violates the bounds documented on [`GeneratorConfig`].
pub fn random_egraph(config: &GeneratorConfig, seed: u64) -> EGraph {
    let k = config.num_classes;
    assert!(k >= 1, "need at least one e-class");
    assert!(
        config.max_nodes_per_class >= 1,
        "need at least one e-node per e-class"
    );
    assert!(
        (1..=k).contains(&config.num_roots),
        "need 1..=num_classes roots"
    );
    assert!(config.max_cost >= 1, "max_cost must be at least 1");

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // Decide the e-nodes of every e-class first, so children can refer to any e-class.
    let mut class_nodes: Vec<Vec<usize>> = Vec::with_capacity(k);
    let mut num_nodes = 0;
    for _ in 0..k {
        let m = rng.random_range(1..=config.max_nodes_per_class);
        class_nodes.push((num_nodes..num_nodes + m).collect());
        num_nodes += m;
    }

    let mut builder = EGraphBuilder::new();
    let mut used_children: Vec<usize> = Vec::new();
    for (class, nodes) in class_nodes.iter().enumerate() {
        for (j, &node) in nodes.iter().enumerate() {
            let acyclic_only = j == 0 && config.guarantee_satisfiable;
            let num_children = rng.random_range(0..=config.max_children);
            let mut children = Vec::with_capacity(num_children);
            for _ in 0..num_children {
                let child = if acyclic_only {
                    if class == 0 {
                        None
                    } else {
                        Some(pick_lower(&mut rng, class, &used_children, config))
                    }
                } else if rng.random_bool(config.self_loop_probability) {
                    Some(class)
                } else if rng.random_bool(config.cycle_probability) {
                    Some(rng.random_range(0..k))
                } else if class == 0 {
                    None
                } else {
                    Some(pick_lower(&mut rng, class, &used_children, config))
                };
                if let Some(child) = child {
                    used_children.push(child);
                    let members = &class_nodes[child];
                    let rep = members[rng.random_range(0..members.len())];
                    children.push(format!("n{rep}"));
                }
            }
            let cost = if rng.random_bool(config.zero_cost_probability) {
                0.0
            } else {
                f64::from(rng.random_range(1..=config.max_cost))
            };
            builder.add_node(
                format!("n{node}"),
                format!("op{node}"),
                format!("c{class}"),
                cost,
                children,
            );
        }
    }

    // Roots: the last e-class, plus distinct random others.
    let mut roots = vec![k - 1];
    while roots.len() < config.num_roots {
        let r = rng.random_range(0..k);
        if !roots.contains(&r) {
            roots.push(r);
        }
    }
    for r in roots {
        builder.add_root(format!("c{r}"));
    }
    builder.build().expect("generated e-graphs are well-formed")
}

/// A child e-class with a smaller number than `class` (which is at least 1).
fn pick_lower(
    rng: &mut ChaCha8Rng,
    class: usize,
    used: &[usize],
    config: &GeneratorConfig,
) -> usize {
    if rng.random_bool(config.sharing_probability) {
        let lower: Vec<usize> = used.iter().copied().filter(|&c| c < class).collect();
        if !lower.is_empty() {
            return lower[rng.random_range(0..lower.len())];
        }
    }
    rng.random_range(0..class)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic() {
        let config = GeneratorConfig::default();
        let a = random_egraph(&config, 42).to_json_string();
        let b = random_egraph(&config, 42).to_json_string();
        assert_eq!(a, b);
        assert_ne!(a, random_egraph(&config, 43).to_json_string());
    }

    #[test]
    fn respects_config() {
        for seed in 0..200 {
            let config = GeneratorConfig::random(seed, 6);
            let eg = random_egraph(&config, seed);
            assert_eq!(eg.num_classes(), config.num_classes);
            assert_eq!(eg.roots().len(), config.num_roots);
            for n in eg.node_indices() {
                let node = eg.node(n);
                assert!(node.children().len() <= config.max_children);
                assert!(
                    node.cost() == node.cost().round() && node.cost() <= config.max_cost as f64
                );
            }
            if config.guarantee_satisfiable {
                assert!(crate::greedy::greedy_dag(&eg).is_some());
            }
        }
    }
}
