//! Conversion of a circuit into an e-graph, with a map back to the original e-graph.

use std::io::{BufWriter, Read, Write};

use indexmap::IndexMap;
use serde::Serialize;
use serde_json::Value;

use super::{ExportOptions, checked, invalid};
use crate::circuit::{Circuit, Gate, VertexId};
use crate::egraph::{EGraph, EGraphBuilder, Extraction, NodeIdx};
use crate::error::Result;
use crate::extract::{extraction_from_nodes, extraction_from_nodes_allow_cycles};

// Every live vertex except the root gets a home in the e-graph:
//
// - an OR gate `o` becomes an e-class `[o]`, with one e-node per input `u`: `u`'s own e-node
//   if `u` is inlined into `o`, and otherwise a zero-cost forwarding e-node with child `[u]`;
// - an AND gate `a` becomes an e-node `n_a` whose children are the e-classes of its inputs,
//   costing the variables folded into it. If its only output is an OR gate it is inlined
//   there; otherwise it is the only e-node of its own e-class `[a]`;
// - a variable whose only output is a non-root AND gate is folded into that gate's e-node.
//   Otherwise it is a leaf e-node of its cost: inlined into its only output if that is an OR
//   gate, and in its own e-class otherwise (so all its outputs share it).
//
// Each variable is carried by exactly one e-node, so the DAG cost of an extraction is the cost
// of the variables its chosen e-nodes carry. OR gates without inputs (constant false; the
// simplifier never leaves any) are fixed to false first, since an e-class cannot be empty.
//
// Each e-node records the original e-nodes its variables select, and an extraction maps back
// through the ranked walk over the selected e-nodes reachable from the roots.

/// Sizes of a converted e-graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ConvertedStats {
    /// Number of e-classes.
    pub classes: usize,
    /// Number of e-nodes.
    pub nodes: usize,
    /// E-classes of OR gates.
    pub or_classes: usize,
    /// Wrapper e-classes of AND gates (AND gates not inlined into an OR gate's e-class).
    pub and_classes: usize,
    /// E-classes of variables (variables that are neither folded nor inlined).
    pub variable_classes: usize,
    /// Zero-cost forwarding e-nodes.
    pub forwarding_nodes: usize,
    /// Variables folded into the e-node of their only output, an AND gate.
    pub folded_variables: usize,
    /// Vertices fixed to false before conversion (OR gates without inputs and what they force).
    pub fixed_false: usize,
}

/// A circuit converted into an e-graph, with the original e-nodes each e-node stands for.
#[derive(Clone, Debug)]
pub struct Converted {
    /// The converted e-graph.
    pub egraph: EGraph,
    /// The original e-nodes selected by the variables of each e-node, sorted and distinct.
    pub selects: Vec<Vec<NodeIdx>>,
    /// Sizes of the converted e-graph.
    pub stats: ConvertedStats,
}

/// Where a vertex lives in the converted e-graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Home {
    /// The root: no e-node or e-class of its own.
    Root,
    /// Its own e-class `[v]` (OR gates, wrapper AND gates, variables with their own class).
    OwnClass,
    /// An e-node of the e-class of this OR gate (an AND gate or a variable).
    InlinedInto(VertexId),
    /// Folded into the e-node of this AND gate (a variable).
    FoldedInto(VertexId),
}

fn class_name(v: VertexId) -> String {
    format!("c{}", v.0)
}

/// The id of the e-node of a non-OR vertex.
fn node_name(circuit: &Circuit, v: VertexId) -> String {
    match circuit.gate(v) {
        Gate::And => format!("a{}", v.0),
        Gate::Variable => format!("x{}", v.0),
        Gate::Or => unreachable!("OR gates have no e-node of their own"),
    }
}

fn forward_name(o: VertexId, u: VertexId) -> String {
    format!("f{}_{}", o.0, u.0)
}

/// Converts a valid circuit into an e-graph (an error if the root is constant false).
// E-class ids are `c<v>`, e-node ids `a<v>` (AND gates), `x<v>` (variables) and `f<o>_<u>`
// (forwarding e-nodes) for vertex ids `<v>`; a root without inputs becomes a single root
// e-class `t` with a zero-cost leaf `t`.
pub fn circuit_to_egraph(circuit: &Circuit) -> Result<Converted> {
    debug_assert_eq!(circuit.validate(), Ok(()));
    let mut stats = ConvertedStats::default();
    let empty_or = |c: &Circuit| {
        c.vertices()
            .find(|&v| c.gate(v) == Gate::Or && c.inputs(v).is_empty())
    };
    let cleaned;
    let circuit = if empty_or(circuit).is_some() {
        let mut c = circuit.clone();
        while let Some(v) = empty_or(&c) {
            stats.fixed_false += c.fix_false(v)?.len();
        }
        cleaned = c;
        &cleaned
    } else {
        circuit
    };
    let root = circuit.root();

    let mut home = vec![Home::OwnClass; circuit.id_bound()];
    home[root.index()] = Home::Root;
    for v in circuit.vertices().filter(|&v| v != root) {
        let outputs = circuit.outputs(v);
        let only = (outputs.len() == 1).then(|| outputs[0]);
        home[v.index()] = match (circuit.gate(v), only) {
            (Gate::And | Gate::Variable, Some(o)) if circuit.gate(o) == Gate::Or => {
                Home::InlinedInto(o)
            }
            (Gate::Variable, Some(a)) if a != root && circuit.gate(a) == Gate::And => {
                Home::FoldedInto(a)
            }
            _ => Home::OwnClass,
        };
    }

    // The id of the e-node of `u` inside the e-class of the OR gate `o`.
    let or_member = |o: VertexId, u: VertexId| {
        if home[u.index()] == Home::InlinedInto(o) {
            node_name(circuit, u)
        } else {
            forward_name(o, u)
        }
    };
    // The e-node through which children refer to the e-class `[u]` of a vertex with its own
    // e-class: the first e-node of that e-class.
    let representative = |u: VertexId| {
        debug_assert_eq!(home[u.index()], Home::OwnClass);
        if circuit.gate(u) == Gate::Or {
            or_member(u, circuit.inputs(u)[0])
        } else {
            node_name(circuit, u)
        }
    };

    let mut builder = EGraphBuilder::new();
    let mut selects: Vec<Vec<NodeIdx>> = Vec::new();
    // Adds the e-node of the AND gate or variable `v` to e-class `class`.
    let add_member = |builder: &mut EGraphBuilder,
                      selects: &mut Vec<Vec<NodeIdx>>,
                      stats: &mut ConvertedStats,
                      v: VertexId,
                      class: String| {
        let mut sel: Vec<NodeIdx> = circuit.provenance(v).selects().to_vec();
        let mut cost = circuit.cost(v);
        let mut children = Vec::new();
        if circuit.gate(v) == Gate::And {
            for &u in circuit.inputs(v) {
                if home[u.index()] == Home::FoldedInto(v) {
                    cost += circuit.cost(u);
                    sel.extend_from_slice(circuit.provenance(u).selects());
                    stats.folded_variables += 1;
                } else {
                    children.push(representative(u));
                }
            }
        }
        sel.sort_unstable();
        sel.dedup();
        let op = if circuit.gate(v) == Gate::And {
            "and"
        } else {
            "var"
        };
        builder.add_node(node_name(circuit, v), op, class, cost, children);
        selects.push(sel);
    };

    for v in circuit.vertices() {
        match (home[v.index()], circuit.gate(v)) {
            (Home::OwnClass, Gate::Or) => {
                stats.or_classes += 1;
                for &u in circuit.inputs(v) {
                    if home[u.index()] == Home::InlinedInto(v) {
                        add_member(&mut builder, &mut selects, &mut stats, u, class_name(v));
                    } else {
                        stats.forwarding_nodes += 1;
                        builder.add_node(
                            forward_name(v, u),
                            "fwd",
                            class_name(v),
                            0.0,
                            [representative(u)],
                        );
                        selects.push(Vec::new());
                    }
                }
            }
            (Home::OwnClass, gate) => {
                if gate == Gate::And {
                    stats.and_classes += 1;
                } else {
                    stats.variable_classes += 1;
                }
                add_member(&mut builder, &mut selects, &mut stats, v, class_name(v));
            }
            (Home::Root | Home::InlinedInto(_) | Home::FoldedInto(_), _) => {}
        }
    }
    let root_inputs = circuit.inputs(root);
    if root_inputs.is_empty() {
        builder.add_node("t", "true", "t", 0.0, Vec::<String>::new());
        builder.add_root("t");
        selects.push(Vec::new());
    }
    for &u in root_inputs {
        builder.add_root(class_name(u));
    }
    let egraph = builder.build()?;
    debug_assert_eq!(selects.len(), egraph.num_nodes());
    stats.classes = egraph.num_classes();
    stats.nodes = egraph.num_nodes();
    Ok(Converted {
        egraph,
        selects,
        stats,
    })
}

impl Converted {
    /// The original e-nodes selected by the reachable chosen e-nodes of `extraction`, sorted.
    pub fn selected_original_nodes(&self, extraction: &Extraction) -> Vec<NodeIdx> {
        let mut nodes: Vec<NodeIdx> = extraction
            .reachable_classes(&self.egraph)
            .into_iter()
            .flat_map(|c| {
                let n = extraction.get(c).expect("reachable classes are chosen");
                self.selects[n.index()].iter().copied()
            })
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    }

    /// Maps an extraction of the converted e-graph back to an extraction of `original`.
    // For a valid extraction of an e-graph converted from a simplification (in the same mode)
    // of `original`'s circuit, the result is `Some`, valid on `original`, and no more
    // expensive; `None` means the selected e-nodes do not derive the roots.
    pub fn map_back(
        &self,
        original: &EGraph,
        extraction: &Extraction,
        allow_cycles: bool,
    ) -> Option<Extraction> {
        let nodes = self.selected_original_nodes(extraction);
        if allow_cycles {
            extraction_from_nodes_allow_cycles(original, &nodes)
        } else {
            extraction_from_nodes(original, &nodes)
        }
    }
}

/// The written e-graph: egraph-serialize JSON with `selects` added to every e-node.
#[derive(Serialize)]
struct WrittenEGraph<'a> {
    nodes: IndexMap<&'a str, WrittenNode<'a>>,
    root_eclasses: Vec<&'a str>,
}

#[derive(Serialize)]
struct WrittenNode<'a> {
    op: &'a str,
    children: Vec<&'a str>,
    eclass: &'a str,
    cost: f64,
    /// Original e-node ids.
    selects: Vec<&'a str>,
}

/// Writes the problem of `circuit` as an e-graph in JSON, with the original e-nodes it selects.
pub fn write_egraph<W: Write>(
    circuit: &Circuit,
    original: &EGraph,
    out: W,
) -> Result<ConvertedStats> {
    let converted = circuit_to_egraph(circuit)?;
    let eg = &converted.egraph;
    let nodes = eg.node_indices().map(|n| {
        let node = eg.node(n);
        let written = WrittenNode {
            op: node.op(),
            children: node.child_nodes().iter().map(|&c| eg.node_id(c)).collect(),
            eclass: eg.class_id(node.class()),
            cost: node.cost(),
            selects: converted.selects[n.index()]
                .iter()
                .map(|&m| original.node_id(m))
                .collect(),
        };
        (eg.node_id(n), written)
    });
    let written = WrittenEGraph {
        nodes: nodes.collect(),
        root_eclasses: eg.roots().iter().map(|&r| eg.class_id(r)).collect(),
    };
    let mut out = BufWriter::new(out);
    serde_json::to_writer_pretty(&mut out, &written)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(converted.stats)
}

/// Reads an extraction of [`write_egraph`]'s e-graph (JSON) and maps it back.
// Either an object with the choices in a field `choices`, or the choices themselves.
pub fn read_egraph(
    original: &EGraph,
    circuit: &Circuit,
    options: &ExportOptions,
    input: impl Read,
) -> Result<Extraction> {
    let allow_cycles = options.allow_cycles;
    let value: Value = serde_json::from_reader(std::io::BufReader::new(input))?;
    let choices = match value.get("choices") {
        Some(choices) if !choices.is_string() => choices,
        _ => &value,
    };
    let choices = choices
        .as_object()
        .ok_or_else(|| invalid("the choices are not an object {e-class id: e-node id}"))?;
    let mut pairs = Vec::with_capacity(choices.len());
    for (class, node) in choices {
        let node = node
            .as_str()
            .ok_or_else(|| invalid(format!("the choice of e-class {class:?} is not an id")))?;
        pairs.push((class.as_str(), node));
    }
    let converted = circuit_to_egraph(circuit)?;
    let extraction = Extraction::from_ids(&converted.egraph, pairs)?;
    if allow_cycles {
        extraction.check_allow_cycles(&converted.egraph)?;
    } else {
        extraction.check(&converted.egraph)?;
    }
    checked(
        original,
        converted.map_back(original, &extraction, allow_cycles),
        extraction.dag_cost(&converted.egraph),
        allow_cycles,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Provenance;
    use crate::convert::Conversion;
    use crate::egraph::ClassIdx;
    use crate::error::Error;

    #[test]
    fn raw_circuit_converts_to_an_isomorphic_egraph() {
        // A = f(B, B) | g(A); B = b. Root A.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["b", "b"], "eclass": "A", "cost": 1},
                "g": {"op": "g", "children": ["f"], "eclass": "A", "cost": 2},
                "b": {"op": "b", "eclass": "B", "cost": 3}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let conv = Conversion::new(&eg);
        let out = circuit_to_egraph(&conv.circuit).unwrap();
        let e2 = &out.egraph;
        assert_eq!((e2.num_classes(), e2.num_nodes()), (2, 3));
        assert_eq!(out.stats.forwarding_nodes, 0);
        assert_eq!(out.stats.folded_variables, 3);
        // Each AND gate's e-node carries its variable's cost and selects its e-node.
        for n in eg.node_indices() {
            let id = format!("a{}", conv.and_of(n).0);
            let m = e2.find_node(&id).unwrap();
            assert_eq!(e2.node(m).cost(), eg.node(n).cost());
            assert_eq!(out.selects[m.index()], vec![n]);
            assert_eq!(
                e2.node(m).child_classes().len(),
                eg.node(n).child_classes().len()
            );
        }
        assert_eq!(e2.roots().len(), 1);
    }

    #[test]
    fn shared_variables_get_their_own_class() {
        // root = AND(o1, o2); o1 = OR(AND(x, y)); o2 = OR(AND(x), z). x has two outputs.
        let mut c = Circuit::new();
        let x = c.add_variable(5.0, Provenance::variable(NodeIdx(0)));
        let y = c.add_variable(1.0, Provenance::variable(NodeIdx(1)));
        let z = c.add_variable(7.0, Provenance::variable(NodeIdx(2)));
        let a1 = c.add_gate(Gate::And, Provenance::none());
        let a2 = c.add_gate(Gate::And, Provenance::none());
        let o1 = c.add_gate(Gate::Or, Provenance::none());
        let o2 = c.add_gate(Gate::Or, Provenance::none());
        for (u, v) in [(x, a1), (y, a1), (x, a2), (a1, o1), (a2, o2), (z, o2)] {
            c.add_edge(u, v);
        }
        c.add_edge(o1, c.root());
        c.add_edge(o2, c.root());
        let out = circuit_to_egraph(&c).unwrap();
        let eg = &out.egraph;
        // Classes: [o1], [o2], [x]. Nodes: a1 (cost 1, child [x]) and a2 (cost 0, child [x])
        // inlined, z a leaf in [o2], x a leaf in [x].
        assert_eq!((eg.num_classes(), eg.num_nodes()), (3, 4));
        assert_eq!(out.stats.variable_classes, 1);
        let a1n = eg.find_node(&format!("a{}", a1.0)).unwrap();
        assert_eq!(eg.node(a1n).cost(), 1.0);
        assert_eq!(out.selects[a1n.index()], vec![NodeIdx(1)]);
        let xc = eg.find_class(&format!("c{}", x.0)).unwrap();
        assert_eq!(eg.node(a1n).child_classes(), &[xc]);
        // Choosing a1 and a2 counts x once: 5 + 1.
        let mut ex = Extraction::new(eg);
        ex.choose(eg.find_class(&format!("c{}", o1.0)).unwrap(), a1n);
        let a2n = eg.find_node(&format!("a{}", a2.0)).unwrap();
        ex.choose(eg.find_class(&format!("c{}", o2.0)).unwrap(), a2n);
        ex.choose(xc, eg.class(xc).nodes()[0]);
        ex.check(eg).unwrap();
        assert_eq!(ex.dag_cost(eg), 6.0);
        assert_eq!(
            out.selected_original_nodes(&ex),
            vec![NodeIdx(0), NodeIdx(1)]
        );
    }

    #[test]
    fn and_chains_or_chains_and_empty_root() {
        // root = AND(a); a = AND(b, x); b = AND(o); o = OR(p, y); p = OR(y2).
        let mut c = Circuit::new();
        let x = c.add_variable(1.0, Provenance::variable(NodeIdx(0)));
        let y = c.add_variable(2.0, Provenance::variable(NodeIdx(1)));
        let y2 = c.add_variable(3.0, Provenance::variable(NodeIdx(2)));
        let a = c.add_gate(Gate::And, Provenance::none());
        let b = c.add_gate(Gate::And, Provenance::none());
        let o = c.add_gate(Gate::Or, Provenance::none());
        let p = c.add_gate(Gate::Or, Provenance::none());
        for (u, v) in [(b, a), (x, a), (o, b), (p, o), (y, o), (y2, p)] {
            c.add_edge(u, v);
        }
        c.add_edge(a, c.root());
        let out = circuit_to_egraph(&c).unwrap();
        let eg = &out.egraph;
        // [a] and [b] are wrappers, [o] has the forwarding e-node to [p] and the leaf y.
        assert_eq!(out.stats.and_classes, 2);
        assert_eq!(out.stats.forwarding_nodes, 1);
        assert_eq!((eg.num_classes(), eg.num_nodes()), (4, 5));
        assert_eq!(eg.roots(), &[eg.find_class(&format!("c{}", a.0)).unwrap()]);

        // An empty root becomes a single "true" root class.
        let c = Circuit::new();
        let out = circuit_to_egraph(&c).unwrap();
        assert_eq!((out.egraph.num_classes(), out.egraph.num_nodes()), (1, 1));
        assert_eq!(out.egraph.roots(), &[ClassIdx(0)]);
    }

    #[test]
    fn empty_or_gates_are_fixed_false() {
        // root = AND(o); o = OR(AND(e, x), y); e = OR() is constant false.
        let mut c = Circuit::new();
        let x = c.add_variable(1.0, Provenance::variable(NodeIdx(0)));
        let y = c.add_variable(4.0, Provenance::variable(NodeIdx(1)));
        let e = c.add_gate(Gate::Or, Provenance::none());
        let a = c.add_gate(Gate::And, Provenance::none());
        let o = c.add_gate(Gate::Or, Provenance::none());
        for (u, v) in [(e, a), (x, a), (a, o), (y, o)] {
            c.add_edge(u, v);
        }
        c.add_edge(o, c.root());
        let out = circuit_to_egraph(&c).unwrap();
        assert_eq!(out.stats.fixed_false, 2);
        assert_eq!((out.egraph.num_classes(), out.egraph.num_nodes()), (2, 2));

        let mut c = Circuit::new();
        let e = c.add_gate(Gate::Or, Provenance::none());
        c.add_edge(e, c.root());
        assert!(matches!(circuit_to_egraph(&c), Err(Error::Unsatisfiable)));
    }
}
