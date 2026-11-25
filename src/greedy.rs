//! Greedy DAG extraction.
//!
//! A simple heuristic in the spirit of extraction-gym's `greedy-dag` extractors, used as a
//! baseline and as an upper bound for exact search. For every e-class it maintains the cheapest
//! known *derivation set*: a set of e-nodes from which the e-class is derivable (see
//! [`crate::extract`]), costed by the sum of its distinct e-nodes. The set for e-class `C` via
//! e-node `n` is `{n}` together with the sets of `n`'s child e-classes. Sets are improved by a
//! worklist until no e-class gets cheaper. Finally the union of the roots' sets is turned into
//! an acyclic extraction with [`extraction_from_nodes`], which can only lower the cost.
//!
//! Unlike extractors that track one choice per e-class, a derivation set stays derivable no
//! matter how the sets of other e-classes change later, so the result is always valid.

use std::collections::VecDeque;

use crate::egraph::{EGraph, Extraction, NodeIdx};
use crate::extract::extraction_from_nodes;

#[derive(Clone)]
struct CostSet {
    /// Sorted, distinct e-nodes.
    nodes: Vec<NodeIdx>,
    total: f64,
}

/// Greedy DAG extraction (see the [module docs](self)).
///
/// The result passes [`Extraction::check`]. Returns `None` if no acyclic extraction exists
/// (some root e-class is not derivable from the whole e-graph).
pub fn greedy_dag(egraph: &EGraph) -> Option<Extraction> {
    let mut best: Vec<Option<CostSet>> = vec![None; egraph.num_classes()];
    let mut queue: VecDeque<NodeIdx> = VecDeque::new();
    let mut queued = vec![false; egraph.num_nodes()];
    for n in egraph.node_indices() {
        if egraph.node(n).child_classes().is_empty() {
            queue.push_back(n);
            queued[n.index()] = true;
        }
    }
    // Scratch marks for set unions.
    let mut mark = vec![false; egraph.num_nodes()];

    while let Some(n) = queue.pop_front() {
        queued[n.index()] = false;
        let node = egraph.node(n);
        let class = node.class();
        // An e-node with its own e-class as a child can never be the first to derive it.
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
        // The union costs at least as much as its most expensive part.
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
    let extraction = extraction_from_nodes(egraph, &selected)
        .expect("the union of the roots' derivation sets derives every root");
    Some(extraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_subterms() {
        // R = f(A, B); A = a | p(C); B = b | q(C); C = c. Costs make sharing C worthwhile:
        // a + b = 6 versus p + q + c = 1 + 1 + 3 = 5.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["a", "b"], "eclass": "R", "cost": 0},
                "a": {"op": "a", "eclass": "A", "cost": 3},
                "p": {"op": "p", "children": ["c"], "eclass": "A", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 3},
                "q": {"op": "q", "children": ["c"], "eclass": "B", "cost": 1},
                "c": {"op": "c", "eclass": "C", "cost": 3}
            }, "root_eclasses": ["R"]}"#,
        )
        .unwrap();
        let ex = greedy_dag(&eg).unwrap();
        ex.check(&eg).unwrap();
        // Greedy picks the locally cheapest sets (a, b), since p(C) alone costs 4 > 3.
        assert_eq!(ex.dag_cost(&eg), 6.0);
    }

    #[test]
    fn unsatisfiable() {
        let eg = EGraph::from_json_str(
            r#"{"nodes": {"g": {"op": "g", "children": ["g"], "eclass": "A"}},
                "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        assert!(greedy_dag(&eg).is_none());
    }
}
