//! Optimal acyclic e-graph extraction via treewidth.
//!
//! This crate implements the approach of *E-Graphs as Circuits, and Optimal Extraction via
//! Treewidth* (Sun, Zhang, Ni, 2024, [arXiv:2408.17042](https://arxiv.org/abs/2408.17042)).
//! An e-graph is converted into a cyclic monotone circuit of AND/OR gates, one OR gate per
//! e-class and one AND gate with a cost-carrying variable per e-node, so that minimum-cost
//! acyclic evaluations of the circuit correspond to optimal acyclic extractions. The circuit is
//! shrunk by simplification rules, and a dynamic program over a nice tree decomposition of its
//! underlying undirected graph finds a minimum-cost evaluation in time `2^O(w²) · n` for a
//! decomposition of width `w`.
//!
//! The whole pipeline is [`solve()`]: e-graph, circuit, simplification, tree decomposition,
//! dynamic program, extraction, check. Its result is an optimal acyclic extraction for
//! non-negative additive costs whenever the status is [`Status::Optimal`]. The other statuses
//! (no acyclic extraction exists, timeout, decomposition width above 63, memory limit) come
//! with no optimal extraction, only the greedy one in [`Solution::greedy`].
//!
//! # Example
//!
//! The root e-class `r` contains `x * 2` and `x << 1`; the e-class of `x` also contains
//! `(x << 1) >> 1`, at cost 0. Choosing it for `x` would make the extraction cyclic, so the
//! optimal acyclic extraction is `x << 1` with the leaf `x`, at DAG cost 3. With cycles
//! allowed ([`SolveOptions::allow_cycles`], the setting of Goharshady, Lam and Parreaux,
//! OOPSLA 2024), the cyclic extraction of cost 2 is optimal instead.
//!
//! ```
//! use egraph_tw_extraction::{EGraph, SolveOptions, Status, solve};
//!
//! // egraph-serialize JSON: e-nodes by id, children are e-node ids.
//! let json = r#"{
//!     "nodes": {
//!         "x":   { "op": "x",  "children": [],             "eclass": "x",   "cost": 1 },
//!         "shr": { "op": ">>", "children": ["shl", "one"], "eclass": "x",   "cost": 0 },
//!         "mul": { "op": "*",  "children": ["x", "two"],   "eclass": "r",   "cost": 4 },
//!         "shl": { "op": "<<", "children": ["x", "one"],   "eclass": "r",   "cost": 1 },
//!         "two": { "op": "2",  "children": [],             "eclass": "two", "cost": 1 },
//!         "one": { "op": "1",  "children": [],             "eclass": "one", "cost": 1 }
//!     },
//!     "root_eclasses": ["r"]
//! }"#;
//! let egraph = EGraph::from_json_str(json)?;
//!
//! let solution = solve(&egraph, &SolveOptions::default())?;
//! assert_eq!(solution.status, Status::Optimal);
//! assert_eq!(solution.dag_cost, Some(3.0));
//! let extraction = solution.extraction.as_ref().unwrap();
//! let chosen = |class: &str| {
//!     let class = egraph.find_class(class).unwrap();
//!     egraph.node_id(extraction.get(class).unwrap())
//! };
//! assert_eq!(chosen("r"), "shl");
//! assert_eq!(chosen("x"), "x");
//!
//! let options = SolveOptions { allow_cycles: true, ..SolveOptions::default() };
//! let cyclic = solve(&egraph, &options)?;
//! assert_eq!(cyclic.dag_cost, Some(2.0));
//! # Ok::<(), egraph_tw_extraction::Error>(())
//! ```
//!
//! [`EGraph::from_path`] reads a file instead. The command-line tool (`egraph-tw-extraction
//! --help`) wraps [`solve()`] and writes extraction-gym's result format.
//!
//! Modules:
//!
//! - [`mod@solve`]: the end-to-end pipeline ([`solve()`], [`SolveOptions`], [`Solution`]).
//! - [`egraph`]: loading e-graphs ([`EGraph`]), extractions ([`Extraction`]) with validity check,
//!   DAG cost and tree cost.
//! - [`circuit`]: the circuit representation ([`Circuit`]) with provenance back to the e-graph.
//! - [`convert`]: e-graph to circuit ([`Conversion`]).
//! - [`scc`]: strongly connected components of a circuit ([`Sccs`]).
//! - [`simplify`]: the circuit simplification rules ([`simplify::simplify`]).
//! - [`export`]: the minimum-cost evaluation problem as an LP file or a WCNF (MaxSAT) file.
//! - `ilp` (with the `ilp` cargo feature): solving that problem exactly with HiGHS.
//! - [`decompose`]: tree decompositions of a circuit's underlying undirected graph
//!   ([`Decomposer`], with the goatd, arboretum, min-fill/min-degree elimination and PACE `.td`
//!   backends), and a treewidth lower bound.
//! - [`nice`]: nice tree decompositions in post-order and the bit-position colouring
//!   ([`NiceTreeDecomposition`]).
//! - [`dp`]: the dynamic program over a nice tree decomposition ([`dp::solve`]).
//! - [`extract`]: turning a set of selected e-nodes into an acyclic extraction.
//! - [`greedy`]: a greedy DAG extraction, used as a baseline and upper bound.
//! - [`memory`]: a counting global allocator, for a hard memory limit.
//! - [`brute_force`]: exhaustive reference solvers for tiny instances.
//! - [`generate`]: seeded random e-graphs for testing.
//! - [`error`]: the error type ([`Error`]) and extraction check failures ([`CheckError`]).

#![warn(missing_docs)]

pub mod brute_force;
pub mod circuit;
pub mod convert;
pub mod decompose;
pub mod dp;
pub mod egraph;
pub mod error;
pub mod export;
pub mod extract;
pub mod generate;
pub mod greedy;
#[cfg(feature = "ilp")]
pub mod ilp;
pub mod memory;
pub mod nice;
pub mod scc;
pub mod simplify;
pub mod solve;

pub use circuit::{Circuit, CircuitStats, Gate, Provenance, VertexId};
pub use convert::Conversion;
pub use decompose::{Decomposer, TreeDecomposition, UndirectedGraph};
pub use dp::Reachability;
pub use egraph::{Class, ClassIdx, EGraph, EGraphBuilder, Extraction, Node, NodeIdx};
pub use error::{CheckError, Error, Result};
pub use nice::{BagKind, Colouring, NiceTreeDecomposition};
pub use scc::{SccId, SccStats, Sccs};
pub use simplify::{Rule, SimplifyOptions, SimplifyStats};
pub use solve::{
    DecomposeReport, DecomposerChoice, GoatdPolicy, Solution, SolveOptions, SolveStats, Status,
    decompose_only, solve,
};
