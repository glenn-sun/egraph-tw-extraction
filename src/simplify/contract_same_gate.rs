//! Rule 3, contract same gate.
//!
//! A gate `v` whose only output is a gate `u != v` of the same type (both AND or both OR) is
//! merged into `u`, by associativity: `u = g(rest, g(in(v))) = g(rest ∪ in(v))`. The merged
//! vertex keeps `u`'s id, so `u` may be the root (contracting into the root is fine; the root
//! keeps its type and still has no outputs). `v` is never the root, which has no outputs.
//!
//! A contraction can lower the out-degree of `u`'s inputs (parallel edges collapse), so those
//! are put back on the worklist.

use super::{Scratch, Worklist};
use crate::circuit::{Circuit, Gate, VertexId};

/// The single output of `v` if `v` qualifies.
fn same_gate_output(circuit: &Circuit, v: VertexId) -> Option<VertexId> {
    if !circuit.is_alive(v) || v == circuit.root() {
        return None;
    }
    let g = circuit.gate(v);
    if g == Gate::Variable {
        return None;
    }
    match circuit.outputs(v) {
        &[u] if u != v && circuit.gate(u) == g => Some(u),
        _ => None,
    }
}

/// Contracts until no gate qualifies; returns the number of contractions.
pub(super) fn run(circuit: &mut Circuit, _scratch: &mut Scratch) -> u64 {
    let mut worklist = Worklist::of_all(circuit);
    let mut count = 0;
    while let Some(v) = worklist.pop() {
        let Some(u) = same_gate_output(circuit, v) else {
            continue;
        };
        circuit.contract_edge(v, u, u);
        count += 1;
        worklist.push(u);
        for &w in circuit.inputs(u) {
            worklist.push(w);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    #[test]
    fn merges_same_gate_chains_into_the_root() {
        // root <- a1 <- a2 (all AND, single outputs), plus OR chain o1 <- o2.
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(2.0);
        let z = b.var(4.0);
        let a2 = b.and(&[x, y]);
        let o2 = b.or(&[y, z]);
        let o1 = b.or(&[o2, x]);
        let a1 = b.and(&[a2, o1]);
        let root = b.root();
        b.edge(a1, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default()), 3);
        c.validate().unwrap();
        assert_eq!(optima(&c), before);
        assert!(!c.is_alive(a1) && !c.is_alive(a2) && !c.is_alive(o2));
        assert_eq!(c.inputs(root), &[x, y, o1]);
        assert_eq!(c.inputs(o1), &[x, y, z]);
        // The root collected the provenance of the merged gates.
        assert_eq!(c.provenance(root).or_classes().len(), 2);
    }

    #[test]
    fn skips_mixed_gates_and_shared_vertices() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(1.0);
        let o = b.or(&[x, y]);
        let a = b.and(&[o]);
        let shared = b.and(&[x, y]);
        let a3 = b.and(&[shared, a]);
        let root = b.root();
        b.edge(a3, root);
        b.edge(shared, root);
        let mut c = b.c;
        // o -> a is mixed; shared has two outputs at first. a merges into a3 and a3 into the
        // root; then shared's two edges collapse into one to the root, and it merges too.
        assert_eq!(run(&mut c, &mut Scratch::default()), 3);
        c.validate().unwrap();
        assert!(c.is_alive(o));
        assert_eq!(c.inputs(root), &[x, y, o]);
    }

    #[test]
    fn two_cycle_becomes_self_loop() {
        // v's only output is u, and u -> v (both OR).
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(2.0);
        let v = b.or(&[x]);
        let u = b.or(&[v, y]);
        b.edge(u, v);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default()), 1);
        c.validate().unwrap();
        assert!(c.has_self_loop(u));
        assert_eq!(optima(&c), before);
    }

    #[test]
    fn skips_self_loop_only_output() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let v = b.and(&[x]);
        b.edge(v, v);
        let mut c = b.c;
        assert_eq!(run(&mut c, &mut Scratch::default()), 0);
    }
}
