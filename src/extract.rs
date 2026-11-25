//! Turning a set of selected e-nodes into an extraction.
//!
//! A solver for the circuit produces an evaluation, whose true variables select a set `S` of
//! e-nodes ([`Circuit::selected_nodes`]). `S` may contain more than one e-node per e-class (for
//! example, extra zero-cost e-nodes), so it is not directly an extraction.
//! [`extraction_from_nodes`] picks one e-node per needed e-class from `S`:
//!
//! 1. Compute the least fixpoint of *derivable* e-classes: an e-class is derivable if some
//!    e-node of `S` in it has all its child e-classes derivable. The *rank* of an e-class is the
//!    round of this fixpoint iteration in which it first becomes derivable (e-classes with a leaf
//!    e-node in `S` have rank 0).
//! 2. Walk down from the roots, and for each e-class reached pick an e-node of `S` in it whose
//!    child e-classes all have strictly smaller rank (one exists by definition of the rank).
//!
//! Ranks strictly decrease along chosen edges, so the result is acyclic; it uses only e-nodes of
//! `S`, at most one per e-class, so its cost is at most the total cost of `S`. When `S` comes
//! from a valid, satisfying, acyclic evaluation of the e-graph's circuit, every root is
//! derivable, because the true vertices can be ordered topologically.

use crate::circuit::Circuit;
use crate::egraph::{ClassIdx, EGraph, Extraction, NodeIdx};

/// The derivation rank of every e-class with respect to the selected e-nodes (`None` if not
/// derivable). `selected` is indexed by [`NodeIdx`]. See the [module docs](self).
pub fn derivation_ranks(egraph: &EGraph, selected: &[bool]) -> Vec<Option<u32>> {
    assert_eq!(selected.len(), egraph.num_nodes());
    let mut rank: Vec<Option<u32>> = vec![None; egraph.num_classes()];
    // For each selected e-node, the number of its distinct child e-classes not yet derivable.
    let mut missing: Vec<usize> = egraph
        .node_indices()
        .map(|n| egraph.node(n).child_classes().len())
        .collect();
    let mut current: Vec<ClassIdx> = Vec::new();
    for n in egraph.node_indices().filter(|n| selected[n.index()]) {
        let c = egraph.node(n).class();
        if missing[n.index()] == 0 && rank[c.index()].is_none() {
            rank[c.index()] = Some(0);
            current.push(c);
        }
    }
    let mut level = 0;
    while !current.is_empty() {
        level += 1;
        let mut next = Vec::new();
        for &c in &current {
            for &p in egraph.class(c).parents() {
                if !selected[p.index()] {
                    continue;
                }
                missing[p.index()] -= 1;
                let pc = egraph.node(p).class();
                if missing[p.index()] == 0 && rank[pc.index()].is_none() {
                    rank[pc.index()] = Some(level);
                    next.push(pc);
                }
            }
        }
        current = next;
    }
    rank
}

/// Picks an acyclic extraction from the selected e-nodes `nodes` (see the [module docs](self)).
///
/// Among the admissible e-nodes of an e-class it picks the cheapest, breaking ties by index.
/// The result contains exactly the e-classes reachable from the roots, passes
/// [`Extraction::check`], and has [`Extraction::dag_cost`] at most the total cost of `nodes`.
/// Returns `None` if some root e-class is not derivable from `nodes`.
pub fn extraction_from_nodes(egraph: &EGraph, nodes: &[NodeIdx]) -> Option<Extraction> {
    let mut selected = vec![false; egraph.num_nodes()];
    for &n in nodes {
        selected[n.index()] = true;
    }
    let rank = derivation_ranks(egraph, &selected);
    if egraph.roots().iter().any(|r| rank[r.index()].is_none()) {
        return None;
    }

    let mut extraction = Extraction::new(egraph);
    let mut stack: Vec<ClassIdx> = egraph.roots().to_vec();
    while let Some(c) = stack.pop() {
        if extraction.get(c).is_some() {
            continue;
        }
        let r = rank[c.index()].expect("reached e-classes are derivable");
        let admissible = |n: &NodeIdx| {
            selected[n.index()]
                && egraph
                    .node(*n)
                    .child_classes()
                    .iter()
                    .all(|d| rank[d.index()].is_some_and(|rd| rd < r))
        };
        let best = egraph
            .class(c)
            .nodes()
            .iter()
            .copied()
            .filter(admissible)
            .min_by(|a, b| {
                egraph
                    .node(*a)
                    .cost()
                    .total_cmp(&egraph.node(*b).cost())
                    .then(a.cmp(b))
            })
            .expect("a derivable e-class has an admissible e-node");
        extraction.choose(c, best);
        stack.extend(egraph.node(best).child_classes().iter().copied());
    }
    Some(extraction)
}

/// [`extraction_from_nodes`] applied to the e-nodes selected by an evaluation of a circuit
/// whose provenance refers to `egraph` (see [`Circuit::selected_nodes`]).
pub fn extraction_from_evaluation(
    egraph: &EGraph,
    circuit: &Circuit,
    eval: &[bool],
) -> Option<Extraction> {
    extraction_from_nodes(egraph, &circuit.selected_nodes(eval))
}

/// The e-classes *supported* by the selected e-nodes, for cyclic-allowed extraction: the
/// greatest set `D` of e-classes such that every e-class in `D` has a selected e-node all of
/// whose child e-classes are in `D`. `selected` is indexed by [`NodeIdx`]; the result by
/// [`ClassIdx`].
///
/// Computed by starting from all e-classes and repeatedly dropping e-classes without such an
/// e-node. Every set with the defining property is contained in the result.
pub fn supported_classes(egraph: &EGraph, selected: &[bool]) -> Vec<bool> {
    assert_eq!(selected.len(), egraph.num_nodes());
    let mut supported = vec![true; egraph.num_classes()];
    // For each e-class, the number of selected e-nodes not yet known to have a dropped child.
    let mut good = vec![0usize; egraph.num_classes()];
    let mut bad_node = vec![false; egraph.num_nodes()];
    for n in egraph.node_indices().filter(|n| selected[n.index()]) {
        good[egraph.node(n).class().index()] += 1;
    }
    let mut dropped: Vec<ClassIdx> = egraph
        .class_indices()
        .filter(|c| good[c.index()] == 0)
        .collect();
    for c in &dropped {
        supported[c.index()] = false;
    }
    while let Some(c) = dropped.pop() {
        for &p in egraph.class(c).parents() {
            if !selected[p.index()] || std::mem::replace(&mut bad_node[p.index()], true) {
                continue;
            }
            let pc = egraph.node(p).class();
            good[pc.index()] -= 1;
            if good[pc.index()] == 0 && supported[pc.index()] {
                supported[pc.index()] = false;
                dropped.push(pc);
            }
        }
    }
    supported
}

/// Picks a possibly cyclic extraction from the selected e-nodes `nodes`, for cyclic-allowed
/// extraction: walks down from the roots and, for each e-class reached, picks the cheapest
/// selected e-node (ties by index) whose child e-classes are all
/// [supported](supported_classes).
///
/// The result contains exactly the e-classes reachable from the roots, passes
/// [`Extraction::check_allow_cycles`], and has [`Extraction::dag_cost`] at most the total cost
/// of `nodes`. Returns `None` if some root e-class is not supported.
pub fn extraction_from_nodes_allow_cycles(
    egraph: &EGraph,
    nodes: &[NodeIdx],
) -> Option<Extraction> {
    let mut selected = vec![false; egraph.num_nodes()];
    for &n in nodes {
        selected[n.index()] = true;
    }
    let supported = supported_classes(egraph, &selected);
    if egraph.roots().iter().any(|r| !supported[r.index()]) {
        return None;
    }
    let mut extraction = Extraction::new(egraph);
    let mut stack: Vec<ClassIdx> = egraph.roots().to_vec();
    while let Some(c) = stack.pop() {
        if extraction.get(c).is_some() {
            continue;
        }
        let best = egraph
            .class(c)
            .nodes()
            .iter()
            .copied()
            .filter(|n| {
                selected[n.index()]
                    && egraph
                        .node(*n)
                        .child_classes()
                        .iter()
                        .all(|d| supported[d.index()])
            })
            .min_by(|a, b| {
                egraph
                    .node(*a)
                    .cost()
                    .total_cmp(&egraph.node(*b).cost())
                    .then(a.cmp(b))
            })
            .expect("a supported e-class has a supported selected e-node");
        extraction.choose(c, best);
        stack.extend(egraph.node(best).child_classes().iter().copied());
    }
    Some(extraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_lower_rank_and_drops_extra_nodes() {
        // A = a | g(A) | h(B); B = b. Selecting everything must not choose the cycle g(A).
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "g": {"op": "g", "children": ["g"], "eclass": "A", "cost": 0},
                "h": {"op": "h", "children": ["b"], "eclass": "A", "cost": 1},
                "a": {"op": "a", "eclass": "A", "cost": 5},
                "b": {"op": "b", "eclass": "B", "cost": 0}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let all: Vec<NodeIdx> = eg.node_indices().collect();
        let rank = derivation_ranks(&eg, &[true; 4]);
        assert_eq!(rank, vec![Some(0), Some(0)]);
        // Rank of A is 0 (via a), so only the leaf `a` is admissible.
        let ex = extraction_from_nodes(&eg, &all).unwrap();
        ex.check(&eg).unwrap();
        assert_eq!(ex.get(ClassIdx(0)), Some(NodeIdx(2)));
        assert_eq!(ex.len(), 1);

        // Without `a`, A has rank 1 via h(B).
        let ex = extraction_from_nodes(&eg, &[NodeIdx(0), NodeIdx(1), NodeIdx(3)]).unwrap();
        ex.check(&eg).unwrap();
        assert_eq!(ex.dag_cost(&eg), 1.0);

        // Only the cycle: not derivable.
        assert!(extraction_from_nodes(&eg, &[NodeIdx(0)]).is_none());
    }

    #[test]
    fn cyclic_extraction_from_nodes() {
        // A = g(A) | h(B); B = b. Selecting only g supports A through its own cycle.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "g": {"op": "g", "children": ["g"], "eclass": "A", "cost": 0},
                "h": {"op": "h", "children": ["b"], "eclass": "A", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 0}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let ex = extraction_from_nodes_allow_cycles(&eg, &[NodeIdx(0)]).unwrap();
        ex.check_allow_cycles(&eg).unwrap();
        assert!(ex.check(&eg).is_err());
        assert_eq!(ex.dag_cost(&eg), 0.0);
        // h without b is unsupported.
        assert!(extraction_from_nodes_allow_cycles(&eg, &[NodeIdx(1)]).is_none());
        let ex = extraction_from_nodes_allow_cycles(&eg, &[NodeIdx(1), NodeIdx(2)]).unwrap();
        ex.check(&eg).unwrap();
    }
}
