//! Optimal acyclic e-graph extraction via treewidth.

#![warn(missing_docs)]

pub mod brute_force;
pub mod circuit;
pub mod circuit_to_egraph;
pub mod convert;
pub mod decompose;
pub mod dp;
pub mod egraph;
pub mod error;
pub mod extract;
pub mod generate;
pub mod greedy;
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
    DecomposeReport, DecomposerChoice, GoatdPolicy, GreedyInput, GreedyStatus, Solution,
    SolveOptions, SolveStats, Status, decompose_only, solve,
};
