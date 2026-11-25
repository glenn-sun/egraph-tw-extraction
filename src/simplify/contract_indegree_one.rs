//! Rule 2, contract indegree one.
//!
//! A vertex `u` other than the root whose only input is a vertex `v != u` computes the
//! identity of `v` (AND and OR of a single input). The edge `v -> u` is contracted into `v`,
//! which keeps its gate type and its inputs and gains `u`'s outputs and provenance.
//!
//! Side conditions: `u` is not the root (the root must stay a vertex without outputs), and the
//! single input is not `u` itself (a vertex whose only input is a self-loop is not an identity;
//! in acyclic mode rule 6 fixes it to false instead).
//!
//! A contraction can lower the in-degree of `v`'s outputs (parallel edges collapse), so those
//! are put back on the worklist.

use super::{Scratch, Worklist};
use crate::circuit::{Circuit, VertexId};

/// The single input of `u`, if `u` qualifies.
fn single_input(circuit: &Circuit, u: VertexId) -> Option<VertexId> {
    if u == circuit.root() || !circuit.is_alive(u) {
        return None;
    }
    match circuit.inputs(u) {
        &[v] if v != u => Some(v),
        _ => None,
    }
}

/// Contracts until no vertex qualifies; returns the number of contractions.
pub(super) fn run(circuit: &mut Circuit, _scratch: &mut Scratch) -> u64 {
    let mut worklist = Worklist::of_all(circuit);
    let mut count = 0;
    while let Some(u) = worklist.pop() {
        let Some(v) = single_input(circuit, u) else {
            continue;
        };
        circuit.contract_edge(v, u, v);
        count += 1;
        for &w in circuit.outputs(v) {
            worklist.push(w);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::circuit::Gate;

    #[test]
    fn contracts_chains_into_the_input() {
        // root <- o1 (OR) <- a (AND) <- x; o1's only input is a, a's only input is x.
        let mut b = Builder::new();
        let x = b.var(3.0);
        let y = b.var(1.0);
        let a = b.and(&[x]);
        let o1 = b.or(&[a]);
        let o2 = b.or(&[a, y]);
        let root = b.root();
        b.edge(o1, root);
        b.edge(o2, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default()), 2);
        c.validate().unwrap();
        assert_eq!(optima(&c), before);
        // Everything collapsed into x, which keeps the gate type and the provenance of a, o1.
        assert_eq!(c.gate(x), Gate::Variable);
        assert_eq!(c.outputs(x), &[root, o2]);
        assert_eq!(c.provenance(x).or_classes().len(), 2);
        assert_eq!(c.provenance(x).selects().len(), 1);
    }

    #[test]
    fn skips_root_and_self_loops() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let o = b.or(&[x]);
        let s = b.or(&[]);
        b.edge(s, s); // only input is itself
        let a = b.and(&[o, s]);
        let root = b.root();
        b.edge(a, root); // root has a single input
        let mut c = b.c;
        // Only o qualifies (contracted into x). a then has inputs x and s.
        assert_eq!(run(&mut c, &mut Scratch::default()), 1);
        c.validate().unwrap();
        assert!(c.is_alive(s) && c.has_self_loop(s));
        assert_eq!(c.inputs(root), &[a]);
        assert_eq!(c.inputs(a), &[x, s]);
    }

    #[test]
    fn two_cycle_becomes_self_loop() {
        // u's only input is v, and u -> v: contracting gives v a self-loop.
        let mut b = Builder::new();
        let x = b.var(1.0);
        let v = b.or(&[x]);
        let u = b.and(&[v]);
        b.edge(u, v);
        let root = b.root();
        b.edge(v, root);
        let w = b.and(&[x]); // keeps v's OR from being contracted into x
        b.edge(w, v);
        let mut c = b.c;
        let before = optima(&c);
        run(&mut c, &mut Scratch::default());
        c.validate().unwrap();
        assert!(!c.is_alive(u));
        assert!(c.has_self_loop(v));
        assert_eq!(optima(&c), before);
    }

    #[test]
    fn collapsed_parallel_edges_are_revisited() {
        // u has inputs v and t, where t's only input is v: contracting t makes u indegree one.
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(1.0);
        let v = b.or(&[x, y]);
        let t = b.and(&[v]);
        let u = b.and(&[v, t]);
        let root = b.root();
        b.edge(u, root);
        b.edge(v, root);
        let mut c = b.c;
        assert_eq!(run(&mut c, &mut Scratch::default()), 2);
        c.validate().unwrap();
        assert_eq!(c.inputs(root), &[v]);
    }
}
