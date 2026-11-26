//! Error types.

use thiserror::Error;

/// Errors produced by this crate.
#[derive(Debug, Error)]
pub enum Error {
    /// Reading an input file failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// The input is not well-formed JSON, or does not have the expected shape.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    /// A node lists a child id that is not the id of any node.
    #[error("node {node:?} has unknown child {child:?}")]
    UnknownChild {
        /// The id of the node with the bad child.
        node: String,
        /// The unknown child id.
        child: String,
    },

    /// A root e-class id does not name the e-class of any node.
    #[error("root e-class {0:?} has no nodes")]
    UnknownRootClass(String),

    /// A node has a negative, NaN or infinite cost.
    #[error("node {node:?} has invalid cost {cost} (costs must be finite and non-negative)")]
    InvalidCost {
        /// The id of the offending node.
        node: String,
        /// The offending cost.
        cost: f64,
    },

    /// A node id was used twice.
    #[error("duplicate node id {0:?}")]
    DuplicateNode(String),

    /// The e-graph has no root e-classes.
    #[error("the e-graph has no root e-classes")]
    NoRoots,

    /// An extraction refers to an e-class or e-node that does not exist.
    #[error("extraction refers to unknown {kind} {id:?}")]
    UnknownId {
        /// Either `"e-class"` or `"e-node"`.
        kind: &'static str,
        /// The unknown id.
        id: String,
    },

    /// An extraction is not valid for its e-graph.
    #[error("invalid extraction: {0}")]
    InvalidExtraction(#[from] CheckError),

    /// The problem has no satisfying acyclic solution.
    #[error("no acyclic extraction exists")]
    Unsatisfiable,

    /// An internal consistency check failed: the inputs of a step do not belong together, or
    /// a result failed its independent check. This indicates a bug.
    #[error("internal error: {0}")]
    Internal(String),

    /// An external solver failed or returned an unusable answer.
    #[error("solver error: {0}")]
    Solver(String),

    /// An instance is too large for an exhaustive solver.
    #[error("instance too large for exhaustive search: {0}")]
    TooLarge(String),

    /// A tree decomposition could not be computed, read or checked.
    #[error(transparent)]
    Decompose(#[from] crate::decompose::DecomposeError),

    /// A tree decomposition is too wide for the dynamic program, which stores subsets of a bag
    /// as 64-bit masks (one bit per colour), so it accepts bags of at most 64 vertices.
    #[error(
        "tree decomposition of width {width} is too wide (the maximum supported width is {max_width})"
    )]
    WidthTooLarge {
        /// The width of the decomposition.
        width: usize,
        /// The largest supported width (63).
        max_width: usize,
    },
}

/// Reasons why an extraction fails [`Extraction::check`](crate::Extraction::check).
///
/// E-classes and e-nodes are reported by their original string ids.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CheckError {
    /// A root e-class has no chosen e-node.
    #[error("root e-class {0:?} is not extracted")]
    MissingRoot(String),

    /// The e-node chosen for an e-class belongs to a different e-class.
    #[error("e-node {node:?} was chosen for e-class {class:?} but belongs to another e-class")]
    WrongClass {
        /// The e-class.
        class: String,
        /// The e-node chosen for it.
        node: String,
    },

    /// A reachable e-class has no chosen e-node.
    #[error("e-class {child:?} is needed by e-class {parent:?} but is not extracted")]
    MissingChild {
        /// The e-class whose chosen e-node needs `child`.
        parent: String,
        /// The missing e-class.
        child: String,
    },

    /// The chosen e-nodes reachable from the roots contain a cycle through this e-class.
    #[error("the extraction has a cycle through e-class {0:?}")]
    Cycle(String),
}

/// Shorthand for results with this crate's [`enum@Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
