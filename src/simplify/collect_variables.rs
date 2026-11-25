//! Rule 7, collect variables.
//!
//! Two variables with the same non-empty set of outputs, all of which are AND gates, are merged
//! into one variable whose cost is the sum and whose provenance is the union. Every output needs
//! both, so an optimal solution sets them both true or both false.
//!
//! Variables are grouped by their (sorted) output lists in one sweep; each group is merged into
//! its smallest id. Merging does not change any variable's outputs, so one sweep suffices.

use std::collections::HashMap;

use crate::circuit::{Circuit, Gate, VertexId};

/// Merges variables; returns the number of variables merged away.
pub(super) fn run(circuit: &mut Circuit) -> u64 {
    let variables: Vec<VertexId> = circuit.variables().collect();
    let mut first: HashMap<Vec<VertexId>, VertexId> = HashMap::new();
    let mut count = 0;
    for x in variables {
        let outputs = circuit.outputs(x);
        if outputs.is_empty() || !outputs.iter().all(|&o| circuit.gate(o) == Gate::And) {
            continue;
        }
        if let Some(&keep) = first.get(outputs) {
            debug_assert_ne!(keep, circuit.root());
            circuit.merge_vertex(keep, x);
            count += 1;
        } else {
            first.insert(outputs.to_vec(), x);
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    #[test]
    fn merges_variables_with_same_and_outputs() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(2.0);
        let z = b.var(4.0);
        let p = b.var(8.0);
        let q = b.var(16.0);
        let a1 = b.and(&[x, y, z]);
        let a2 = b.and(&[x, y, p]);
        let o = b.or(&[p, q]);
        let w = b.var(1.0);
        b.edge(q, a1);
        let root = b.root();
        b.edge(a1, root);
        b.edge(a2, root);
        b.edge(o, root);
        // w has no outputs: left for rule 1.
        let mut c = b.c;
        let before = optima(&c);
        // x and y share {a1, a2}; p and q have an OR output; z and q differ.
        assert_eq!(run(&mut c), 1);
        c.validate().unwrap();
        assert!(!c.is_alive(y) && c.is_alive(w));
        assert_eq!(c.cost(x), 3.0);
        assert_eq!(c.provenance(x).selects().len(), 2);
        assert_eq!(optima(&c), before);
        assert_eq!(run(&mut c), 0);
    }
}
