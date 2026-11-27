//! Turning a set of selected e-nodes into an extraction.

use crate::circuit::Circuit;
use crate::egraph::{ClassIdx, EGraph, Extraction, NodeIdx};

/// The derivation rank of every e-class (`None` if not derivable).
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

/// Picks an acyclic extraction from the selected e-nodes `nodes`.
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

/// [`extraction_from_nodes`] applied to the e-nodes selected by `eval`.
pub fn extraction_from_evaluation(
    egraph: &EGraph,
    circuit: &Circuit,
    eval: &[bool],
) -> Option<Extraction> {
    extraction_from_nodes(egraph, &circuit.selected_nodes(eval))
}

/// The e-classes supported by the selected e-nodes.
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

/// Picks a possibly cyclic extraction from the selected e-nodes `nodes`.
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
