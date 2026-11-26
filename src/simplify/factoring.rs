//! Rule 5, factoring (called `distributivity` in the original prototype).
//!
//! Let `u` be an AND gate with inputs `v_1, ..., v_k` (`k >= 2`) that are OR gates whose only
//! output is `u` and that share an input `w`. Then
//! `(w ∨ y_1) ∧ … ∧ (w ∨ y_k) = w ∨ (y_1 ∧ … ∧ y_k)`, where `y_i` is the OR of the other inputs
//! of `v_i`. The rule deletes the edges `w -> v_i` and `v_i -> u` and adds two fresh gates: an
//! AND gate `a` with inputs `v_1, ..., v_k`, and an OR gate `b` with inputs `w` and `a`, which
//! becomes an input of `u`. The dual rule swaps AND and OR.
//!
//! The single-output condition is essential: `v_i` loses the input `w`, which would change the
//! value seen by any other output of `v_i`.
//!
//! For each `u` the rule picks the shared input `w` with the most such `v_i` (ties go to the
//! smallest id). If some `v_i` is an OR gate left without inputs (it had only `w`), it is the
//! constant false, and it is fixed to false right away, which also removes `a`.
//!
//! Scheduling: one pass is a single sweep over the gates that exist at its start; the fresh
//! gates `a` and `b` are only considered in the next round, after the contraction rules have
//! run. In the first [`SimplifyOptions::interleaved_factoring_rounds`] rounds (100 by default)
//! each gate is factored at most once per pass, as in the original prototype: the other rules
//! then run between two factorings at the same gate, which gives smaller circuits on the
//! benchmarks. In later rounds each gate is factored until it has no group left. Otherwise a
//! gate with `g` disjoint groups would need `g` rounds, and simplification of `egg/lambda_fib`
//! with cycles allowed, which has gates with hundreds of groups, ran into the round limit.
//!
//! Repeating at the same gate cannot involve a fresh gate: the new `b` has inputs `w` and `a`,
//! every factorable input of `u` with input `w` was in the group, and `a`'s only output is `b`.
//! Each factoring at `u` lowers its in-degree by `k - 1 >= 1`, so the repetition ends. Repeated
//! factoring on its own terminates: `Σ_u Σ_w max(0, c_u(w) - 1)`, where `c_u(w)` is the number
//! of factorable inputs of `u` that have `w` as an input, drops by at least `k - 1 >= 1` per
//! application.
//!
//! [`SimplifyOptions::interleaved_factoring_rounds`]: super::SimplifyOptions::interleaved_factoring_rounds

use std::collections::BTreeMap;

use super::{Scratch, fix_false};
use crate::circuit::{Circuit, Gate, Provenance, VertexId};
use crate::error::Result;

fn opposite(g: Gate) -> Option<Gate> {
    match g {
        Gate::And => Some(Gate::Or),
        Gate::Or => Some(Gate::And),
        Gate::Variable => None,
    }
}

/// The shared input `w` and the inputs `v_i` of `u` to factor, if any.
fn factorable(circuit: &Circuit, u: VertexId) -> Option<(VertexId, Vec<VertexId>)> {
    let target = opposite(circuit.gate(u))?;
    let mut by_shared: BTreeMap<VertexId, Vec<VertexId>> = BTreeMap::new();
    for &v in circuit.inputs(u) {
        if v != circuit.root() && circuit.gate(v) == target && circuit.outputs(v) == [u] {
            for &w in circuit.inputs(v) {
                by_shared.entry(w).or_default().push(v);
            }
        }
    }
    // The largest group; on ties the smallest w (BTreeMap order, strict comparison).
    let mut best: Option<(VertexId, Vec<VertexId>)> = None;
    for (w, vs) in by_shared {
        if vs.len() >= 2 && best.as_ref().is_none_or(|(_, b)| vs.len() > b.len()) {
            best = Some((w, vs));
        }
    }
    best
}

/// One sweep over the gates that exist at its start, in id order: each is factored once, or,
/// if `exhaustive`, until it has no group left. The fresh gates are considered in the next
/// round, after the contraction rules have run. Returns the number of factorings.
pub(super) fn run(circuit: &mut Circuit, scratch: &mut Scratch, exhaustive: bool) -> Result<u64> {
    let vertices: Vec<VertexId> = circuit.vertices().collect();
    let mut count = 0;
    for u in vertices {
        while circuit.is_alive(u) {
            let Some((w, vs)) = factorable(circuit, u) else {
                break;
            };
            factor(circuit, u, w, &vs, scratch)?;
            count += 1;
            if !exhaustive {
                break;
            }
        }
    }
    Ok(count)
}

/// Factors `w` out of the inputs `vs` of `u` (see the module docs).
fn factor(
    circuit: &mut Circuit,
    u: VertexId,
    w: VertexId,
    vs: &[VertexId],
    scratch: &mut Scratch,
) -> Result<()> {
    let g = circuit.gate(u);
    let target = opposite(g).expect("u is a gate");
    for &v in vs {
        circuit.remove_edge(v, u);
        circuit.remove_edge(w, v);
    }
    let a = circuit.add_gate(g, Provenance::none());
    let b = circuit.add_gate(target, Provenance::none());
    for &v in vs {
        circuit.add_edge(v, a);
    }
    circuit.add_edge(a, b);
    circuit.add_edge(w, b);
    circuit.add_edge(b, u);
    for &v in vs {
        if circuit.is_alive(v) && target == Gate::Or && circuit.inputs(v).is_empty() {
            fix_false(circuit, v, scratch)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    #[test]
    fn factors_shared_input() {
        // u = (w ∨ y1) ∧ (w ∨ y2) ∧ s, v_i single-output.
        let mut b = Builder::new();
        let w = b.var(1.0);
        let y1 = b.var(3.0);
        let y2 = b.var(3.0);
        let s = b.var(1.0);
        let v1 = b.or(&[w, y1]);
        let v2 = b.or(&[w, y2]);
        let u = b.and(&[v1, v2, s]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(before, (Some(2.0), Some(2.0)));
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 1);
        c.validate().unwrap();
        assert_eq!(optima(&c), before);
        assert_eq!(c.inputs(v1), &[y1]);
        let bnew = *c.inputs(u).iter().find(|&&x| x != s).unwrap();
        assert_eq!(c.gate(bnew), Gate::Or);
        assert!(c.has_edge(w, bnew));
        let anew = *c.inputs(bnew).iter().find(|&&x| x != w).unwrap();
        assert_eq!(c.gate(anew), Gate::And);
        assert_eq!(c.inputs(anew), &[v1, v2]);
    }

    #[test]
    fn dual_and_nested() {
        // u = OR((w ∧ p ∧ y1), (w ∧ p ∧ y2)): factor w, then p at the new OR gate.
        let mut b = Builder::new();
        let w = b.var(1.0);
        let p = b.var(1.0);
        let y1 = b.var(2.0);
        let y2 = b.var(5.0);
        let v1 = b.and(&[w, p, y1]);
        let v2 = b.and(&[w, p, y2]);
        let u = b.or(&[v1, v2]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        // The second factoring happens at a fresh gate, in the next pass.
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 1);
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 1);
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 0);
        c.validate().unwrap();
        assert_eq!(optima(&c), before);
        assert_eq!(c.inputs(v1), &[y1]);
    }

    #[test]
    fn single_input_or_becomes_false() {
        // u = (w) ∧ (w ∨ y): v1 = OR(w) only. After factoring v1 is empty, fixed false.
        let mut b = Builder::new();
        let w = b.var(2.0);
        let y = b.var(1.0);
        let v1 = b.or(&[w]);
        let v2 = b.or(&[w, y]);
        let u = b.and(&[v1, v2]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 1);
        c.validate().unwrap();
        assert!(!c.is_alive(v1));
        assert_eq!(optima(&c), before);
    }

    /// The preprint does not require the `v_i` to have a single output. If `v_1` also feeds
    /// the root, factoring changes what the root sees.
    #[test]
    fn preprint_counterexample_shared_v() {
        // root = u ∧ v1, u = (w ∨ y1) ∧ (w ∨ y2), v1 = w ∨ y1. OPT = 1 (w).
        let mut b = Builder::new();
        let w = b.var(1.0);
        let y1 = b.var(10.0);
        let y2 = b.var(10.0);
        let v1 = b.or(&[w, y1]);
        let v2 = b.or(&[w, y2]);
        let u = b.and(&[v1, v2]);
        let root = b.root();
        b.edge(u, root);
        b.edge(v1, root);
        let mut c = b.c.clone();
        assert_eq!(optima(&c), (Some(1.0), Some(1.0)));
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 0);
        // Factoring anyway: v1 becomes y1, so the root needs y1. OPT becomes 11.
        let mut bad = b.c;
        for v in [v1, v2] {
            bad.remove_edge(v, u);
            bad.remove_edge(w, v);
        }
        let a = bad.add_gate(Gate::And, Provenance::none());
        let bb = bad.add_gate(Gate::Or, Provenance::none());
        bad.add_edge(v1, a);
        bad.add_edge(v2, a);
        bad.add_edge(a, bb);
        bad.add_edge(w, bb);
        bad.add_edge(bb, u);
        assert_eq!(optima(&bad), (Some(11.0), Some(11.0)));
    }

    #[test]
    fn shared_input_may_be_u() {
        // u = (u ∨ y1) ∧ (u ∨ y2) ∧ s: w = u itself.
        let mut b = Builder::new();
        let y1 = b.var(1.0);
        let y2 = b.var(2.0);
        let s = b.var(1.0);
        let v1 = b.or(&[y1]);
        let v2 = b.or(&[y2]);
        let u = b.and(&[v1, v2, s]);
        b.edge(u, v1);
        b.edge(u, v2);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default(), false).unwrap(), 1);
        c.validate().unwrap();
        assert_eq!(optima(&c), before);
    }
}
