//! Rule 6, remove lone OR loops. Sound only for acyclic extraction; [`super::simplify`] never
//! runs it with `allow_cycles`.
//!
//! A vertex `v` is false in every valid acyclic evaluation if
//!
//! - (a) `v` has a self-loop (a true self-loop is a cycle), or
//! - (b) `v` is an AND gate on a cycle `v -> c -> y_1 -> ... -> y_m -> v` (`m >= 0`) whose
//!   vertices other than `c` are all AND gates: if `v` is true, its input `y_m` is true, and so
//!   on back to `y_1` and its input `c`, so the whole cycle is true.
//!
//! The preprint's rule is (b) with `c` an OR gate ("a cycle with a single OR"); (b) also allows
//! `c` to be an AND gate (an all-AND cycle) and (a) adds self-loops. Such a `v` is *fixed to
//! false*: it is removed together with everything that becomes false with it (AND gates with a
//! false input, OR gates with only false inputs), while OR gates with other inputs just lose the
//! edge. Deleting only `v` (as the original prototype did) is unsound when `v` has an AND
//! output: that AND gate would lose a constant-false input.
//!
//! The search for (b) runs from every gate `c` in a cyclic strongly connected component, with
//! a breadth-first search forward from `c` through AND gates of the same component that visits
//! at most `limit` vertices. Removing vertices never creates new cycles, so one sweep suffices
//! (up to the search limit). Every fix is justified on the current circuit: after each one the
//! search from `c` restarts.

use super::{Scratch, fix_false};
use crate::circuit::{Circuit, Gate, VertexId};
use crate::error::Result;
use crate::scc::Sccs;

/// Fixes such vertices to false; returns how many were fixed (not counting propagation).
///
/// # Errors
/// [`crate::Error::Unsatisfiable`] if the root would become false.
pub(super) fn run(circuit: &mut Circuit, scratch: &mut Scratch, limit: usize) -> Result<u64> {
    let mut count = 0;
    let self_loops: Vec<VertexId> = circuit
        .vertices()
        .filter(|&v| circuit.has_self_loop(v))
        .collect();
    for v in self_loops {
        if circuit.is_alive(v) {
            fix_false(circuit, v, scratch)?;
            count += 1;
        }
    }

    // Components only split as vertices are removed, so "same component" in this (possibly
    // stale) decomposition is a necessary condition for being on a common cycle now.
    let sccs = Sccs::new(circuit);
    let starts: Vec<VertexId> = circuit
        .vertices()
        .filter(|&c| circuit.gate(c) != Gate::Variable && sccs.is_cyclic(c))
        .collect();
    for c in starts {
        while circuit.is_alive(c) {
            let Some(v) = find_and_cycle(circuit, &sccs, c, scratch, limit) else {
                break;
            };
            fix_false(circuit, v, scratch)?;
            count += 1;
        }
    }
    Ok(count)
}

/// An AND gate `v` with an edge `v -> c` that is reachable from `c` through AND gates only.
fn find_and_cycle(
    circuit: &Circuit,
    sccs: &Sccs,
    c: VertexId,
    scratch: &mut Scratch,
    limit: usize,
) -> Option<VertexId> {
    let Scratch { marks, stack } = scratch;
    marks.clear(circuit.id_bound());
    stack.clear();
    marks.insert(c);
    stack.push(c);
    let mut head = 0;
    while head < stack.len() {
        let x = stack[head];
        head += 1;
        for &y in circuit.outputs(x) {
            if circuit.gate(y) != Gate::And || !sccs.same_component(c, y) || marks.contains(y) {
                continue;
            }
            if stack.len() > limit {
                return None; // `limit` vertices besides `c` visited already
            }
            marks.insert(y);
            if circuit.has_edge(y, c) {
                return Some(y);
            }
            stack.push(y);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::error::Error;

    #[test]
    fn lone_or_loop_is_fixed_false() {
        // u = OR(a, v2); v1 = AND(u, x1); v2 = AND(v1, x2). Cycle u -> v1 -> v2 -> u.
        let mut b = Builder::new();
        let x1 = b.var(1.0);
        let x2 = b.var(1.0);
        let xa = b.var(5.0);
        let a = b.and(&[xa]);
        let u = b.or(&[a]);
        let v1 = b.and(&[u, x1]);
        let v2 = b.and(&[v1, x2]);
        b.edge(v2, u);
        let root = b.root();
        b.edge(u, root);
        b.edge(v1, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default(), 100).unwrap(), 1);
        c.validate().unwrap();
        assert!(!c.is_alive(v2));
        assert_eq!(c.inputs(u), &[a]);
        assert_eq!(optima(&c).0, before.0);
    }

    /// The preprint deletes `v_n`; if `v_n` has an AND output, that output loses a
    /// constant-false input and can become true.
    #[test]
    fn plain_deletion_counterexample() {
        // u = OR(v1), v1 = AND(u, x1): u and v1 can only be true on the cycle u -> v1 -> u.
        // z = AND(v1, x2), r = OR(z, e), root = AND(r). So z is false and OPT = c(e) = 10.
        let mut b = Builder::new();
        let x1 = b.var(1.0);
        let x2 = b.var(1.0);
        let e = b.var(10.0);
        let u = b.or(&[]);
        let v1 = b.and(&[u, x1]);
        b.edge(v1, u);
        let z = b.and(&[v1, x2]);
        let r = b.or(&[z, e]);
        let root = b.root();
        b.edge(r, root);
        let mut c = b.c.clone();
        assert_eq!(optima(&c), (Some(10.0), Some(10.0)));
        run(&mut c, &mut Scratch::default(), 100).unwrap();
        c.validate().unwrap();
        assert!(!c.is_alive(v1) && !c.is_alive(u) && !c.is_alive(z));
        assert_eq!(c.inputs(r), &[e]);
        assert_eq!(optima(&c), (Some(10.0), Some(10.0)));
        // Plain deletion makes z = AND(x2), so the optimum drops to 1.
        let mut bad = b.c;
        bad.remove_vertex(v1);
        assert_eq!(optima(&bad), (Some(1.0), Some(1.0)));
    }

    /// On a general circuit the rule may lower validOPT (it removes cycles that made valid
    /// evaluations infeasible); justOPT is preserved. Here `x` forces the self-looped `s` true.
    #[test]
    fn may_lower_valid_optimum() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let s = b.or(&[x]);
        b.edge(s, s);
        let o = b.or(&[s, x]);
        let root = b.root();
        b.edge(o, root);
        let mut c = b.c;
        assert_eq!(optima(&c), (None, Some(1.0)));
        run(&mut c, &mut Scratch::default(), 100).unwrap();
        assert_eq!(optima(&c), (Some(1.0), Some(1.0)));
    }

    #[test]
    fn self_loops_and_and_cycles() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(2.0);
        // s = OR(s, x): only input besides itself; self-loop.
        let s = b.or(&[x]);
        b.edge(s, s);
        // t = OR(t): only input is itself.
        let t = b.or(&[]);
        b.edge(t, t);
        // a1 <-> a2 all-AND cycle.
        let a1 = b.and(&[y]);
        let a2 = b.and(&[a1]);
        b.edge(a2, a1);
        let o = b.or(&[s, t, a2, x]);
        let root = b.root();
        b.edge(o, root);
        let mut c = b.c;
        // x forces s true, closing its self-loop: no valid acyclic evaluation, but a
        // justification (o witnessed by x) of cost 1.
        assert_eq!(optima(&c), (None, Some(1.0)));
        run(&mut c, &mut Scratch::default(), 100).unwrap();
        c.validate().unwrap();
        for v in [s, t, a1, a2] {
            assert!(!c.is_alive(v));
        }
        assert_eq!(c.inputs(o), &[x]);
        assert_eq!(optima(&c), (Some(1.0), Some(1.0)));
    }

    #[test]
    fn two_ors_on_a_cycle_are_kept() {
        // u1 -> a1 -> u2 -> a2 -> u1 with two OR gates: no vertex is forced false.
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(1.0);
        let u1 = b.or(&[x]);
        let a1 = b.and(&[u1]);
        let u2 = b.or(&[a1, y]);
        let a2 = b.and(&[u2]);
        b.edge(a2, u1);
        let root = b.root();
        b.edge(u1, root);
        b.edge(u2, root);
        let mut c = b.c;
        assert_eq!(run(&mut c, &mut Scratch::default(), 100).unwrap(), 0);
    }

    #[test]
    fn root_false_is_unsatisfiable() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let a = b.and(&[x]);
        b.edge(a, a);
        let root = b.root();
        b.edge(a, root);
        let mut c = b.c;
        assert!(matches!(
            run(&mut c, &mut Scratch::default(), 100),
            Err(Error::Unsatisfiable)
        ));
        c.validate().unwrap();
        assert!(c.is_alive(a));
    }
}
