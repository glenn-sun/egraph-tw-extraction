//! The model shared by the LP and WCNF exports.

use std::io::{self, Write};

use crate::circuit::{Circuit, Gate, VertexId};
use crate::egraph::EGraph;
use crate::scc::{SccId, Sccs};

// A solution is a set of true vertices such that the root is true, a true AND gate has only true
// inputs, a true OR gate has a true input, and (unless cycles are allowed) the true vertices
// induce no cycle; it minimizes the cost of its variables. Vertices with a self-loop are fixed
// to false. Other cycles stay inside one SCC, where the true vertices get levels that increase
// strictly along every edge.

/// A cyclic part of the circuit on which acyclicity is enforced: the vertices of one cyclic SCC
/// (after deleting self-loop vertices) and the edges between them.
#[derive(Clone, Debug)]
pub(super) struct OrderedComponent {
    /// Members, sorted by vertex id.
    pub members: Vec<VertexId>,
    /// Edges `(u, w)` with both endpoints in `members`, sorted.
    pub edges: Vec<(VertexId, VertexId)>,
}

/// The solver-independent model shared by the LP and WCNF exports.
#[derive(Clone, Debug)]
pub(super) struct Model {
    /// The live vertices in increasing id order; vertex `vertices[i]` is model variable `i`.
    pub vertices: Vec<VertexId>,
    /// Model variable of each vertex id (`u32::MAX` for removed vertices).
    position: Vec<u32>,
    /// The root (fixed to true).
    pub root: VertexId,
    /// Vertices fixed to false: those with a self-loop (empty with `allow_cycles`).
    pub forced_false: Vec<VertexId>,
    /// `(g, u)` for every input `u != g` of every AND gate `g`: `x_g ⇒ x_u`.
    pub and_inputs: Vec<(VertexId, VertexId)>,
    /// `(g, inputs)` for every OR gate `g`: `x_g ⇒ ∨ inputs`. Self-loop inputs are left out;
    /// with `allow_cycles` an OR gate with a self-loop has no constraint and is not listed.
    pub or_inputs: Vec<(VertexId, Vec<VertexId>)>,
    /// `(v, cost)` for every variable with a positive cost.
    pub costs: Vec<(VertexId, f64)>,
    /// The parts on which acyclicity is enforced (empty with `allow_cycles`).
    pub components: Vec<OrderedComponent>,
}

impl Model {
    /// Builds the model of `circuit`.
    pub fn new(circuit: &Circuit, allow_cycles: bool) -> Self {
        let vertices: Vec<VertexId> = circuit.vertices().collect();
        let mut position = vec![u32::MAX; circuit.id_bound()];
        for (i, v) in vertices.iter().enumerate() {
            position[v.index()] = i as u32;
        }
        let forced_false: Vec<VertexId> = if allow_cycles {
            Vec::new()
        } else {
            vertices
                .iter()
                .copied()
                .filter(|&v| circuit.has_self_loop(v))
                .collect()
        };
        let mut and_inputs = Vec::new();
        let mut or_inputs = Vec::new();
        let mut costs = Vec::new();
        for &v in &vertices {
            match circuit.gate(v) {
                Gate::Variable => {
                    if circuit.cost(v) > 0.0 {
                        costs.push((v, circuit.cost(v)));
                    }
                }
                Gate::And => {
                    and_inputs.extend(
                        circuit
                            .inputs(v)
                            .iter()
                            .filter(|&&u| u != v)
                            .map(|&u| (v, u)),
                    );
                }
                Gate::Or => {
                    if allow_cycles && circuit.has_self_loop(v) {
                        continue; // x_v ⇒ x_v ∨ … is a tautology
                    }
                    let inputs = circuit.inputs(v).iter().copied().filter(|&u| u != v);
                    or_inputs.push((v, inputs.collect()));
                }
            }
        }
        let components = if allow_cycles {
            Vec::new()
        } else {
            ordered_components(circuit, &forced_false)
        };
        Self {
            vertices,
            position,
            root: circuit.root(),
            forced_false,
            and_inputs,
            or_inputs,
            costs,
            components,
        }
    }

    /// The model variable (0-based) of vertex `v`.
    #[inline]
    pub fn position(&self, v: VertexId) -> usize {
        let p = self.position[v.index()];
        debug_assert_ne!(p, u32::MAX, "{v} is not a live vertex");
        p as usize
    }
}

/// The cyclic SCCs of `circuit` with the vertices `removed` (the self-loop vertices) deleted.
fn ordered_components(circuit: &Circuit, removed: &[VertexId]) -> Vec<OrderedComponent> {
    let mut reduced = circuit.clone();
    for &v in removed {
        reduced.remove_vertex(v);
    }
    let sccs = &Sccs::new(&reduced);
    let reduced = &reduced;
    let mut components: Vec<OrderedComponent> = (0..sccs.num_components())
        .map(|c| SccId(c as u32))
        .filter(|&c| sccs.contains_cycle(c))
        .map(|c| {
            let members = sccs.members(c).to_vec();
            let edges = members
                .iter()
                .flat_map(|&u| {
                    reduced
                        .outputs(u)
                        .iter()
                        .filter(move |&&w| sccs.component(w) == c)
                        .map(move |&w| (u, w))
                })
                .collect();
            OrderedComponent { members, edges }
        })
        .collect();
    // Deterministic order independent of the SCC numbering: by smallest member.
    components.sort_by_key(|c| c.members[0]);
    components
}

/// Writes the original e-nodes that each variable selects, one per comment line, as JSON strings.
pub(super) fn write_selected_nodes<W: Write>(
    out: &mut W,
    circuit: &Circuit,
    original: &EGraph,
    comment: &str,
    name: impl Fn(VertexId) -> String,
) -> io::Result<()> {
    writeln!(out, "{comment} Selected e-nodes of the original e-graph:")?;
    for v in circuit.variables() {
        // One e-node per line: some LP readers crash on very long lines.
        for &n in circuit.provenance(v).selects() {
            let id = serde_json::to_string(original.node_id(n))?;
            writeln!(out, "{comment} {}: {id}", name(v))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::sample;
    use super::*;

    #[test]
    fn model_shape() {
        let c = sample();
        let m = Model::new(&c, false);
        assert_eq!(m.forced_false, vec![VertexId(6)]);
        assert_eq!(m.components.len(), 1);
        assert_eq!(m.components[0].members, vec![VertexId(2), VertexId(4)]);
        assert_eq!(
            m.components[0].edges,
            vec![(VertexId(2), VertexId(4)), (VertexId(4), VertexId(2))]
        );
        let m = Model::new(&c, true);
        assert!(m.forced_false.is_empty() && m.components.is_empty());
        // The self-loop AND gate keeps no implication to itself.
        assert!(m.and_inputs.iter().all(|&(g, u)| g != u));
    }
}
