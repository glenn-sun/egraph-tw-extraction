//! Rule 4, same gate no shortcut (called `same_gate_is_tree` in the original prototype).
//!
//! An edge `w -> u` into a gate `u` (with `w != u`) is deleted if the current circuit has another
//! path `w -> x_1 -> ... -> x_k -> u` with `k >= 1` whose intermediate vertices `x_i` are
//! distinct, differ from `w` and `u`, and all have the gate type of `u`. (`w` itself may have
//! any type.) For AND, `w` false forces every `x_i` false and hence another input of `u`
//! false; for OR, `w` true forces `x_k` true. Either way `u` does not need the direct edge.
//!
//! Each deletion is justified by a path in the circuit as it is at that moment, never by a path
//! found before an earlier deletion: deleting two edges with stale paths is unsound (two
//! same-gate inputs of `u` that feed each other would each justify deleting the other's edge).
//!
//! The path search is a breadth-first search from `w` through vertices of `u`'s type that visits
//! at most `limit` vertices; if it gives up, the edge is kept. Deleting edges never creates new
//! such paths, so one sweep over all edges reaches the fixpoint (up to the search limit).

use super::Scratch;
use crate::circuit::{Circuit, Gate, VertexId};

/// Deletes shortcut edges; returns the number of deleted edges.
pub(super) fn run(circuit: &mut Circuit, scratch: &mut Scratch, limit: usize) -> u64 {
    let mut count = 0;
    let vertices: Vec<VertexId> = circuit.vertices().collect();
    for u in vertices {
        let g = circuit.gate(u);
        if g == Gate::Variable {
            continue;
        }
        let inputs = circuit.inputs(u).to_vec();
        for w in inputs {
            if w == u {
                continue;
            }
            // The last intermediate x_k is an input of u of u's type other than w.
            let has_candidate_end = circuit
                .inputs(u)
                .iter()
                .any(|&x| x != w && x != u && circuit.gate(x) == g);
            if !has_candidate_end {
                continue;
            }
            if has_other_path(circuit, w, u, scratch, limit) {
                circuit.remove_edge(w, u);
                count += 1;
            }
        }
    }
    count
}

/// Whether there is a path `w -> x_1 -> ... -> x_k -> u` (`k >= 1`) with all `x_i` of `u`'s gate
/// type and different from `w` and `u`, found by visiting at most `limit` vertices.
fn has_other_path(
    circuit: &Circuit,
    w: VertexId,
    u: VertexId,
    scratch: &mut Scratch,
    limit: usize,
) -> bool {
    let g = circuit.gate(u);
    let Scratch { marks, stack } = scratch;
    marks.clear(circuit.id_bound());
    stack.clear();
    marks.insert(w);
    marks.insert(u);
    let mut head = 0;
    let mut visited = 0;
    let mut visit = |x: VertexId, stack: &mut Vec<VertexId>| -> Option<bool> {
        if circuit.gate(x) != g || marks.contains(x) {
            return None;
        }
        if visited >= limit {
            return Some(false);
        }
        marks.insert(x);
        visited += 1;
        if circuit.has_edge(x, u) {
            return Some(true);
        }
        stack.push(x);
        None
    };
    for &x in circuit.outputs(w) {
        if let Some(found) = visit(x, stack) {
            return found;
        }
    }
    while head < stack.len() {
        let x = stack[head];
        head += 1;
        for &y in circuit.outputs(x) {
            if let Some(found) = visit(y, stack) {
                return found;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;
    use crate::brute_force::solve_circuit_allow_cycles;

    #[test]
    fn deletes_implied_edges() {
        // u = AND(w, x1, y), x1 = AND(w, z): the edge w -> u is implied by w -> x1 -> u.
        let mut b = Builder::new();
        let w = b.var(1.0);
        let z = b.var(2.0);
        let y = b.var(4.0);
        let x1 = b.and(&[w, z]);
        let u = b.and(&[w, x1, y]);
        let root = b.root();
        b.edge(u, root);
        b.edge(x1, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default(), 100), 2); // w -> u and x1 -> root
        c.validate().unwrap();
        assert!(!c.has_edge(w, u));
        assert_eq!(optima(&c), before);
    }

    #[test]
    fn or_paths_through_several_gates() {
        // u = OR(w, x2), x2 = OR(x1), x1 = OR(w, q): w -> x1 -> x2 -> u.
        let mut b = Builder::new();
        let w = b.var(1.0);
        let q = b.var(3.0);
        let x1 = b.or(&[w, q]);
        let x2 = b.or(&[x1]);
        let u = b.or(&[w, x2]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        let before = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default(), 100), 1);
        assert!(!c.has_edge(w, u));
        assert_eq!(optima(&c), before);
        // With a search limit of 1, the path x1 -> x2 is too long to be found.
        let mut b = Builder::new();
        let w = b.var(1.0);
        let x1 = b.or(&[w]);
        let x2 = b.or(&[x1]);
        let u = b.or(&[w, x2]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        assert_eq!(run(&mut c, &mut Scratch::default(), 1), 0);
        assert!(c.has_edge(w, u));
    }

    /// The preprint's statement only constrains `w` and `x_1, ..., x_{k-1}`, not `x_k`. With
    /// `x_k` an OR gate feeding an AND, deleting the edge is unsound.
    #[test]
    fn preprint_counterexample_last_intermediate_of_other_type() {
        // u = AND(v, w1), w1 = OR(v, y), v = AND(xv). u = v ∧ (v ∨ y) = v, cost 10.
        // Deleting v -> u would give u = v ∨ y, cost 1.
        let mut b = Builder::new();
        let xv = b.var(10.0);
        let y = b.var(1.0);
        let v = b.and(&[xv]);
        let w1 = b.or(&[v, y]);
        let u = b.and(&[v, w1]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c.clone();
        assert_eq!(optima(&c), (Some(10.0), Some(10.0)));
        assert_eq!(run(&mut c, &mut Scratch::default(), 100), 0);
        let mut bad = b.c;
        bad.remove_edge(v, u);
        assert_eq!(optima(&bad), (Some(1.0), Some(1.0)));
    }

    /// Two same-gate inputs of `u` that feed each other: each edge is implied by the other's
    /// path, but deleting both at once (with stale paths) would make `u` independent of them.
    #[test]
    fn stale_paths_are_not_used() {
        // u = AND(w1, w2, s); w1 = AND(w2, p); w2 = AND(w1, q). In acyclic semantics w1, w2 are
        // always false, so u (the root's only input) is false and there is no solution.
        let mut b = Builder::new();
        let p = b.var(1.0);
        let q = b.var(1.0);
        let s = b.var(1.0);
        let w1 = b.and(&[p]);
        let w2 = b.and(&[w1, q]);
        b.edge(w2, w1);
        let u = b.and(&[w1, w2, s]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c.clone();
        assert_eq!(optima(&c), (None, None));
        let cyclic = solve_circuit_allow_cycles(&c).unwrap().unwrap().cost;
        assert_eq!(cyclic, 3.0);
        assert_eq!(run(&mut c, &mut Scratch::default(), 100), 1);
        c.validate().unwrap();
        assert_eq!(c.inputs(u).len(), 2);
        assert_eq!(optima(&c), (None, None));
        assert_eq!(solve_circuit_allow_cycles(&c).unwrap().unwrap().cost, 3.0);
        // Batch deletion with stale paths would leave u = AND(s).
        let mut bad = b.c;
        bad.remove_edge(w1, u);
        bad.remove_edge(w2, u);
        assert_eq!(optima(&bad), (Some(1.0), Some(1.0)));
    }

    /// A self-loop on `w` is not a path `w -> w -> u` (intermediates must differ from `w`).
    #[test]
    fn self_loop_is_not_a_path() {
        // u = AND(v, t, s), v = AND(v, p) (self-loop), t = AND(p). v is never true acyclically.
        let mut b = Builder::new();
        let p = b.var(1.0);
        let s = b.var(1.0);
        let v = b.and(&[p]);
        b.edge(v, v);
        let t = b.and(&[p]);
        let u = b.and(&[v, t, s]);
        let root = b.root();
        b.edge(u, root);
        let mut c = b.c;
        assert_eq!(run(&mut c, &mut Scratch::default(), 100), 0);
        assert_eq!(optima(&c), (None, None));
    }
}
