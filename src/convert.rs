//! Conversion of an e-graph into a circuit.
//!
//! This is the construction of Appendix A of *E-Graphs as Circuits, and Optimal Extraction via
//! Treewidth* (Sun, Zhang, Ni, 2024), plus a root AND gate:
//!
//! - each e-class `C` becomes an OR gate `∨_C`;
//! - each e-node `n` becomes an AND gate `∧_n` together with a fresh variable `x_n` of cost
//!   `cost(n)`, with an edge `x_n -> ∧_n`;
//! - edges are flipped relative to the e-graph: `∧_n -> ∨_C` for the e-class `C` of `n`, and
//!   `∨_D -> ∧_n` for every child e-class `D` of `n`;
//! - the root AND gate has an input `∨_R` for every root e-class `R`.
//!
//! Satisfying acyclic evaluations of the circuit correspond to acyclic extractions of the
//! e-graph with the same cost (minimal ones correspond bijectively).

use crate::circuit::{Circuit, Gate, Provenance, VertexId};
use crate::egraph::{ClassIdx, EGraph, Extraction, NodeIdx};

/// The circuit of an e-graph, with the maps from e-classes and e-nodes to their vertices.
#[derive(Clone, Debug)]
pub struct Conversion {
    /// The circuit.
    pub circuit: Circuit,
    /// The OR gate `∨_C` of each e-class, indexed by [`ClassIdx`].
    pub class_or: Vec<VertexId>,
    /// The AND gate `∧_n` of each e-node, indexed by [`NodeIdx`].
    pub node_and: Vec<VertexId>,
    /// The variable `x_n` of each e-node, indexed by [`NodeIdx`].
    pub node_var: Vec<VertexId>,
}

impl Conversion {
    /// Converts `egraph` into a circuit.
    ///
    /// Vertex ids are assigned in a fixed order: the root, then the OR gates in e-class order,
    /// then for each e-node in order its variable and its AND gate.
    pub fn new(egraph: &EGraph) -> Self {
        let mut circuit = Circuit::new();
        let class_or: Vec<VertexId> = egraph
            .class_indices()
            .map(|c| circuit.add_gate(Gate::Or, Provenance::or_gate(c)))
            .collect();
        let mut node_var = Vec::with_capacity(egraph.num_nodes());
        let mut node_and = Vec::with_capacity(egraph.num_nodes());
        for n in egraph.node_indices() {
            node_var.push(circuit.add_variable(egraph.node(n).cost(), Provenance::variable(n)));
            node_and.push(circuit.add_gate(Gate::And, Provenance::and_gate(n)));
        }
        for n in egraph.node_indices() {
            let node = egraph.node(n);
            let and = node_and[n.index()];
            circuit.add_edge(node_var[n.index()], and);
            circuit.add_edge(and, class_or[node.class().index()]);
            for &child in node.child_classes() {
                circuit.add_edge(class_or[child.index()], and);
            }
        }
        for &r in egraph.roots() {
            circuit.add_edge(class_or[r.index()], circuit.root());
        }
        debug_assert_eq!(circuit.validate(), Ok(()));
        Self {
            circuit,
            class_or,
            node_and,
            node_var,
        }
    }

    /// The OR gate of e-class `c`.
    pub fn or_of(&self, c: ClassIdx) -> VertexId {
        self.class_or[c.index()]
    }

    /// The AND gate of e-node `n`.
    pub fn and_of(&self, n: NodeIdx) -> VertexId {
        self.node_and[n.index()]
    }

    /// The variable of e-node `n`.
    pub fn var_of(&self, n: NodeIdx) -> VertexId {
        self.node_var[n.index()]
    }

    /// The evaluation corresponding to an extraction (restricted to the e-classes reachable
    /// from the roots): `x_n` and `∧_n` are true iff `n` is chosen, `∨_C` is true iff `C` is in
    /// the domain, and the root is true iff every root e-class is.
    ///
    /// For an extraction that passes [`Extraction::check`] this is a valid, satisfying, acyclic
    /// evaluation with cost equal to [`Extraction::dag_cost`].
    pub fn evaluation_of(&self, egraph: &EGraph, extraction: &Extraction) -> Vec<bool> {
        let mut eval = vec![false; self.circuit.id_bound()];
        for c in extraction.reachable_classes(egraph) {
            let n = extraction
                .get(c)
                .expect("reachable classes are in the domain");
            eval[self.or_of(c).index()] = true;
            eval[self.and_of(n).index()] = true;
            eval[self.var_of(n).index()] = true;
        }
        eval[self.circuit.root().index()] =
            egraph.roots().iter().all(|&r| eval[self.or_of(r).index()]);
        eval
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appendix_a_construction() {
        // A = f(B, B) | g(A); B = b. Root A.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["b", "b"], "eclass": "A", "cost": 1},
                "g": {"op": "g", "children": ["f"], "eclass": "A", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 3}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let conv = Conversion::new(&eg);
        let c = &conv.circuit;
        c.validate().unwrap();
        let s = c.stats();
        assert_eq!(
            (s.vertices, s.variables, s.and_gates, s.or_gates),
            (9, 3, 4, 2)
        );
        // 3 variable edges + 3 AND->OR + 2 child edges (f's repeated child counts once) + 1 root.
        assert_eq!(s.edges, 9);
        let (a, b) = (ClassIdx(0), ClassIdx(1));
        let (f, g, bn) = (NodeIdx(0), NodeIdx(1), NodeIdx(2));
        assert_eq!(c.inputs(c.root()), &[conv.or_of(a)]);
        assert_eq!(c.inputs(conv.and_of(f)), &[conv.or_of(b), conv.var_of(f)]);
        assert_eq!(c.inputs(conv.and_of(g)), &[conv.or_of(a), conv.var_of(g)]);
        assert_eq!(c.inputs(conv.or_of(a)), &[conv.and_of(f), conv.and_of(g)]);
        assert_eq!(c.cost(conv.var_of(bn)), 3.0);
        assert_eq!(c.provenance(conv.var_of(g)).selects(), &[g]);

        let mut ex = Extraction::new(&eg);
        ex.choose(a, f);
        ex.choose(b, bn);
        let eval = conv.evaluation_of(&eg, &ex);
        assert!(c.is_valid_evaluation(&eval));
        assert!(c.is_acyclic_evaluation(&eval));
        assert!(eval[c.root().index()]);
        assert_eq!(c.evaluation_cost(&eval), ex.dag_cost(&eg));
    }
}
