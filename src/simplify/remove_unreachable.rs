//! Rule 1, remove unreachable: delete every vertex that has no directed path to the root.
//!
//! Every input of a kept vertex is kept (it reaches the root through that vertex), so kept
//! vertices keep all their inputs and their gate functions are unchanged. One backward search
//! from the root finds all of them, so a single pass reaches the fixpoint.

use super::Scratch;
use crate::circuit::Circuit;

/// Removes the vertices that cannot reach the root; returns how many were removed.
pub(super) fn run(circuit: &mut Circuit, scratch: &mut Scratch) -> u64 {
    let Scratch { marks, stack } = scratch;
    marks.clear(circuit.id_bound());
    stack.clear();
    let root = circuit.root();
    marks.insert(root);
    stack.push(root);
    while let Some(v) = stack.pop() {
        for &u in circuit.inputs(v) {
            if marks.insert(u) {
                stack.push(u);
            }
        }
    }
    let dead: Vec<_> = circuit.vertices().filter(|&v| !marks.contains(v)).collect();
    for &v in &dead {
        circuit.remove_vertex(v);
    }
    dead.len() as u64
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    #[test]
    fn removes_vertices_without_path_to_root() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(2.0);
        let a = b.and(&[x]);
        let dead_and = b.and(&[x, y]);
        let dead_or = b.or(&[dead_and]);
        b.edge(dead_or, dead_and); // a dead cycle
        let lone = b.var(0.0);
        let root = b.root();
        b.edge(a, root);
        let mut c = b.c;
        let (valid, just) = optima(&c);
        assert_eq!(run(&mut c, &mut Scratch::default()), 4);
        c.validate().unwrap();
        assert!(c.is_alive(x) && c.is_alive(a));
        for v in [y, dead_and, dead_or, lone] {
            assert!(!c.is_alive(v));
        }
        assert_eq!(optima(&c), (valid, just));
        assert_eq!(run(&mut c, &mut Scratch::default()), 0);
    }
}
