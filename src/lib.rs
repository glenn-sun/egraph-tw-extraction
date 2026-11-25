//! Optimal acyclic e-graph extraction via treewidth.
//!
//! This crate implements the approach of *E-Graphs as Circuits, and Optimal Extraction via
//! Treewidth* (Sun, Zhang, Ni, 2024): an e-graph is converted into a cyclic monotone circuit
//! of AND/OR gates whose minimum-cost satisfying acyclic evaluations correspond to optimal
//! acyclic extractions.
//!
//! Modules:
//!
//! - [`egraph`]: loading e-graphs ([`EGraph`]), extractions ([`Extraction`]) with validity check,
//!   DAG cost and tree cost.
//! - [`circuit`]: the circuit representation ([`Circuit`]) with provenance back to the e-graph.
//! - [`convert`]: e-graph to circuit ([`Conversion`]).
//! - [`scc`]: strongly connected components of a circuit ([`Sccs`]).
//! - [`simplify`]: the circuit simplification rules ([`simplify::simplify`]).
//! - [`export`]: the minimum-cost evaluation problem as an LP file or a WCNF (MaxSAT) file.
//! - `ilp` (with the `ilp` cargo feature): solving that problem exactly with HiGHS.
//! - [`decompose`]: tree decompositions of a circuit's underlying undirected graph
//!   ([`Decomposer`], with the goatd, arboretum and PACE `.td` backends).
//! - [`nice`]: nice tree decompositions in post-order and the bit-position colouring
//!   ([`NiceTreeDecomposition`]).
//! - [`extract`]: turning a set of selected e-nodes into an acyclic extraction.
//! - [`greedy`]: a greedy DAG extraction, used as a baseline and upper bound.
//! - [`brute_force`]: exhaustive reference solvers for tiny instances.
//! - [`generate`]: seeded random e-graphs for testing.

#![warn(missing_docs)]

pub mod brute_force;
pub mod circuit;
pub mod convert;
pub mod decompose;
pub mod egraph;
pub mod error;
pub mod export;
pub mod extract;
pub mod generate;
pub mod greedy;
#[cfg(feature = "ilp")]
pub mod ilp;
pub mod nice;
pub mod scc;
pub mod simplify;

pub use circuit::{Circuit, CircuitStats, Gate, Provenance, VertexId};
pub use convert::Conversion;
pub use decompose::{Decomposer, TreeDecomposition, UndirectedGraph};
pub use egraph::{Class, ClassIdx, EGraph, EGraphBuilder, Extraction, Node, NodeIdx};
pub use error::{CheckError, Error, Result};
pub use nice::{BagKind, Colouring, NiceTreeDecomposition};
pub use scc::{SccId, SccStats, Sccs};
pub use simplify::{Rule, SimplifyOptions, SimplifyStats};
