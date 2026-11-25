//! Helpers shared by the export and ILP tests.

#![allow(dead_code)]

use egraph_tw_extraction::{ClassIdx, EGraph, Extraction, NodeIdx};

/// The largest e-graph [`cyclic_optimum`] accepts.
pub const MAX_CYCLIC_NODES: usize = 16;

/// The greatest fixpoint of e-classes *supported* by the selected e-nodes: every e-class in the
/// set has a selected e-node whose child e-classes are all in the set.
pub fn supported_classes(egraph: &EGraph, selected: &[bool]) -> Vec<bool> {
    let mut supported = vec![false; egraph.num_classes()];
    for n in egraph.node_indices().filter(|n| selected[n.index()]) {
        supported[egraph.node(n).class().index()] = true;
    }
    loop {
        let next: Vec<bool> = egraph
            .class_indices()
            .map(|c| {
                supported[c.index()]
                    && egraph.class(c).nodes().iter().any(|&n| {
                        selected[n.index()]
                            && egraph
                                .node(n)
                                .child_classes()
                                .iter()
                                .all(|d| supported[d.index()])
                    })
            })
            .collect();
        if next == supported {
            return supported;
        }
        supported = next;
    }
}

/// The minimum cost of a cyclic-allowed extraction (cycles permitted), by enumerating all sets
/// of e-nodes: a set works if the roots are supported by it. `None` if no set works.
pub fn cyclic_optimum(egraph: &EGraph) -> Option<f64> {
    let n = egraph.num_nodes();
    assert!(n <= MAX_CYCLIC_NODES, "too many e-nodes for enumeration");
    let mut best: Option<f64> = None;
    for mask in 0u32..(1 << n) {
        let selected: Vec<bool> = (0..n).map(|i| mask >> i & 1 == 1).collect();
        let cost: f64 = egraph
            .node_indices()
            .filter(|i| selected[i.index()])
            .map(|i| egraph.node(i).cost())
            .sum();
        if best.is_some_and(|b| cost >= b) {
            continue;
        }
        let supported = supported_classes(egraph, &selected);
        if egraph.roots().iter().all(|r| supported[r.index()]) {
            best = Some(cost);
        }
    }
    best
}

/// [`Extraction::check`] without the acyclicity test: every root is chosen, chosen e-nodes are
/// in their e-classes, and every child e-class of a reachable chosen e-node is chosen.
pub fn check_allowing_cycles(egraph: &EGraph, ex: &Extraction) -> Result<(), String> {
    for (c, n) in ex.iter() {
        if egraph.node(n).class() != c {
            return Err(format!("{n} chosen for wrong class {c}"));
        }
    }
    for &r in egraph.roots() {
        if ex.get(r).is_none() {
            return Err(format!("root {r} not chosen"));
        }
    }
    for c in ex.reachable_classes(egraph) {
        let n: NodeIdx = ex.get(c).unwrap();
        for &d in egraph.node(n).child_classes() {
            let d: ClassIdx = d;
            if ex.get(d).is_none() {
                return Err(format!("child {d} of {n} not chosen"));
            }
        }
    }
    Ok(())
}
