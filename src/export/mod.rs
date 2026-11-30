//! Export of the simplified problem, and map-back of solutions found by other solvers.

mod egraph;
mod lp;
mod model;
mod wcnf;

use crate::circuit::{Circuit, Gate};
use crate::dp::pruning_bound;
use crate::egraph::{EGraph, Extraction};
use crate::error::{Error, Result};
use crate::extract::{extraction_from_nodes, extraction_from_nodes_allow_cycles};

pub use egraph::{Converted, ConvertedStats, circuit_to_egraph, read_egraph, write_egraph};
pub use lp::{LpStats, read_lp, write_lp};
pub use wcnf::{WcnfStats, read_wcnf, write_wcnf};

/// Options of the exports and of reading their solutions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportOptions {
    /// Allow cycles.
    pub allow_cycles: bool,
    /// The number of decimals kept in WCNF when the costs are not all integers.
    pub wcnf_decimals: u32,
}

impl Default for ExportOptions {
    /// Acyclic, 6 decimals.
    fn default() -> Self {
        Self {
            allow_cycles: false,
            wcnf_decimals: 6,
        }
    }
}

/// Whether the true vertices of `eval` are a solution of the exported LP and WCNF.
// The root is true, a true AND gate has only true inputs, a true OR gate has a true input, and
// (unless `allow_cycles`) the true vertices induce no cycle. False gates are unconstrained.
pub fn is_relaxed_evaluation(circuit: &Circuit, eval: &[bool], allow_cycles: bool) -> bool {
    assert_eq!(
        eval.len(),
        circuit.id_bound(),
        "evaluation has the wrong length"
    );
    if !eval[circuit.root().index()] {
        return false;
    }
    let closed = circuit
        .vertices()
        .filter(|v| eval[v.index()])
        .all(|v| match circuit.gate(v) {
            Gate::Variable => true,
            Gate::And => circuit.inputs(v).iter().all(|u| eval[u.index()]),
            Gate::Or => circuit.inputs(v).iter().any(|u| eval[u.index()]),
        });
    closed && (allow_cycles || circuit.is_acyclic_evaluation(eval))
}

/// Maps a solution's true vertices of `circuit` to a checked extraction of `original`.
// Only the variables matter: the roots must be derivable from the e-nodes they select (with
// cycles allowed, supported by them). So `eval` need not be optimal, nor closed at the gates.
pub fn map_back(
    original: &EGraph,
    circuit: &Circuit,
    eval: &[bool],
    allow_cycles: bool,
) -> Result<Extraction> {
    let nodes = circuit.selected_nodes(eval);
    let extraction = if allow_cycles {
        extraction_from_nodes_allow_cycles(original, &nodes)
    } else {
        extraction_from_nodes(original, &nodes)
    };
    checked(
        original,
        extraction,
        circuit.evaluation_cost(eval),
        allow_cycles,
    )
}

/// Checks a mapped-back extraction: valid, and no more expensive than the solution.
fn checked(
    original: &EGraph,
    extraction: Option<Extraction>,
    solution_cost: f64,
    allow_cycles: bool,
) -> Result<Extraction> {
    let extraction = extraction.ok_or_else(|| {
        invalid(if allow_cycles {
            "the selected e-nodes give no extraction of the roots"
        } else {
            "the selected e-nodes give no acyclic extraction of the roots"
        })
    })?;
    if allow_cycles {
        extraction.check_allow_cycles(original)
    } else {
        extraction.check(original)
    }
    .map_err(|e| Error::Internal(format!("the mapped-back extraction fails its check: {e}")))?;
    let cost = extraction.dag_cost(original);
    if cost > pruning_bound(solution_cost) {
        return Err(Error::Internal(format!(
            "the mapped-back extraction costs {cost}, more than the solution's {solution_cost}"
        )));
    }
    Ok(extraction)
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidSolution(message.into())
}

/// The e-graph of [`sample`]'s e-nodes.
#[cfg(test)]
fn sample_egraph() -> EGraph {
    let mut b = crate::egraph::EGraphBuilder::new();
    b.add_node("x \\\"1", "x", "X", 2.0, Vec::<String>::new());
    b.add_node("y", "y", "Y", 0.5, Vec::<String>::new());
    b.add_root("X");
    b.build().unwrap()
}

/// A circuit for the unit tests: root <- o (OR) <- a (AND) <- x; a <-> o2 (OR) is a cycle, o2 is
/// also fed by y; s is an AND gate with a self-loop.
#[cfg(test)]
fn sample() -> Circuit {
    use crate::circuit::Provenance;
    use crate::egraph::NodeIdx;
    let mut c = Circuit::new();
    let o = c.add_gate(Gate::Or, Provenance::none());
    let a = c.add_gate(Gate::And, Provenance::none());
    let x = c.add_variable(2.0, Provenance::variable(NodeIdx(0)));
    let o2 = c.add_gate(Gate::Or, Provenance::none());
    let y = c.add_variable(0.5, Provenance::variable(NodeIdx(1)));
    let s = c.add_gate(Gate::And, Provenance::none());
    c.add_edge(o, c.root());
    c.add_edge(a, o);
    c.add_edge(x, a);
    c.add_edge(o2, a);
    c.add_edge(a, o2);
    c.add_edge(y, o2);
    c.add_edge(s, s);
    c.add_edge(s, o);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relaxed_evaluation_definition() {
        let c = sample();
        let mut t = vec![false; c.id_bound()];
        assert!(!is_relaxed_evaluation(&c, &t, false));
        // root, o, a, x, o2, y: closed, but a <-> o2 is a cycle.
        t[..6].fill(true);
        assert!(!is_relaxed_evaluation(&c, &t, false));
        assert!(is_relaxed_evaluation(&c, &t, true));
        // root, o, s: s supports o through its self-loop, which is only allowed in cyclic mode.
        let mut s = vec![false; c.id_bound()];
        s[0] = true;
        s[1] = true;
        s[6] = true;
        assert!(!is_relaxed_evaluation(&c, &s, false));
        assert!(is_relaxed_evaluation(&c, &s, true));
    }
}
