//! Tree decompositions of the undirected graph underlying a circuit.
//!
//! The dynamic program runs over a tree decomposition of the circuit's *underlying undirected
//! simple graph*: directions, self-loops and parallel edges are dropped, and the root gate is
//! included like any other vertex. [`UndirectedGraph::from_circuit`] builds that graph, and a
//! [`Decomposer`] turns it into a [`TreeDecomposition`]. Four backends are provided:
//!
//! - [`Goatd`] (the default): the portfolio of the `goatd` crate, which combines greedy
//!   elimination orders, nested dissection and the FlowCutter solver of the PACE 2017
//!   challenge. Deterministic by default (see [`GoatdBudget`]).
//! - [`Arboretum`]: the heuristic solver of the `arboretum-td` crate (reduction rules, safe
//!   separators and greedy elimination orders), deterministic.
//! - [`Elimination`]: a greedy elimination order (min-fill or min-degree), computed in-house.
//!   Much weaker than the two above on wide graphs, but it costs microseconds on small ones;
//!   the solver tries it first (see [the solver](mod@crate::solve)). [`lower_bound`] gives a
//!   treewidth lower bound to compare against.
//! - [`PaceTd`]: reads a decomposition in the PACE `.td` format from a file, so any external
//!   solver can be used. [`pace`] also writes graphs (`.gr`) and decompositions (`.td`) for
//!   that purpose.
//!
//! Every backend's output is completed and checked before it is returned: a decomposition of a
//! disconnected graph may come back as a forest, which is linked into a tree, and a vertex
//! without edges that appears in no bag gets a bag of its own. The result is then validated
//! with [`TreeDecomposition::validate`]. The width only affects the running time of the
//! dynamic program, never its correctness.
//!
//! The rooted, binary form the dynamic program consumes is built by
//! [`NiceTreeDecomposition`](crate::nice::NiceTreeDecomposition).

mod arboretum;
pub mod elimination;
mod goatd;
pub mod pace;

use thiserror::Error;

use crate::circuit::Circuit;
use crate::error::Result;

pub use self::arboretum::Arboretum;
pub use self::elimination::{Elimination, EliminationHeuristic, degeneracy, lower_bound};
pub use self::goatd::{Goatd, GoatdBudget};
pub use self::pace::PaceTd;

/// Errors from building, reading or checking tree decompositions.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DecomposeError {
    /// A graph could not be built (an edge endpoint out of range, or a circuit whose vertex
    /// ids are not dense).
    #[error("invalid graph: {0}")]
    InvalidGraph(String),

    /// A tree decomposition does not satisfy the definition for its graph. The message names
    /// the first violation found.
    #[error("invalid tree decomposition: {0}")]
    InvalidDecomposition(String),

    /// A nice tree decomposition is malformed (wrong bag kinds, not in post-order, ...).
    #[error("invalid nice tree decomposition: {0}")]
    InvalidNice(String),

    /// The vertex a nice tree decomposition should be rooted at is in no bag.
    #[error("root vertex {0} is in no bag of the tree decomposition")]
    RootNotInDecomposition(u32),

    /// A PACE `.gr` or `.td` file is malformed.
    #[error("PACE format error on line {line}: {message}")]
    Pace {
        /// 1-based line number (0 if the problem is not tied to a line, e.g. a missing header).
        line: usize,
        /// What is wrong.
        message: String,
    },

    /// A PACE `.td` file was written for a graph with a different number of vertices.
    #[error("the decomposition is for a graph with {file} vertices, but the graph has {graph}")]
    VertexCountMismatch {
        /// Vertex count in the file's header.
        file: usize,
        /// Vertex count of the graph.
        graph: usize,
    },

    /// A decomposition backend failed.
    #[error("{backend} failed: {message}")]
    Backend {
        /// The backend's name.
        backend: &'static str,
        /// The backend's error message.
        message: String,
    },
}

/// A simple undirected graph on the vertices `0..n`: no self-loops, no parallel edges.
///
/// Adjacency lists are sorted. Built from a circuit by [`from_circuit`](Self::from_circuit), in
/// which case vertex `i` is the circuit vertex [`VertexId(i)`](crate::VertexId).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UndirectedGraph {
    /// `adjacency[offsets[v]..offsets[v + 1]]` are the neighbours of `v`, sorted.
    offsets: Vec<usize>,
    adjacency: Vec<u32>,
}

impl UndirectedGraph {
    /// The graph on `0..num_vertices` with the given edges, in either orientation and any
    /// order. Self-loops are dropped and repeated edges are kept once.
    ///
    /// # Errors
    /// [`DecomposeError::InvalidGraph`] if an endpoint is out of range or `num_vertices` does
    /// not fit in `u32`.
    pub fn new(
        num_vertices: usize,
        edges: impl IntoIterator<Item = (u32, u32)>,
    ) -> Result<Self, DecomposeError> {
        if u32::try_from(num_vertices).is_err() {
            return Err(DecomposeError::InvalidGraph(format!(
                "{num_vertices} vertices do not fit in u32"
            )));
        }
        let mut pairs = Vec::new();
        for (u, v) in edges {
            if u as usize >= num_vertices || v as usize >= num_vertices {
                return Err(DecomposeError::InvalidGraph(format!(
                    "edge ({u}, {v}) has an endpoint outside 0..{num_vertices}"
                )));
            }
            if u != v {
                pairs.push((u, v));
                pairs.push((v, u));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let mut offsets = vec![0usize; num_vertices + 1];
        for &(u, _) in &pairs {
            offsets[u as usize + 1] += 1;
        }
        for v in 0..num_vertices {
            offsets[v + 1] += offsets[v];
        }
        let adjacency = pairs.into_iter().map(|(_, v)| v).collect();
        Ok(Self { offsets, adjacency })
    }

    /// The underlying undirected simple graph of `circuit`, root included. Vertex `i` of the
    /// graph is the circuit vertex `VertexId(i)`.
    ///
    /// # Errors
    /// [`DecomposeError::InvalidGraph`] if the circuit has removed vertices (ids are not dense);
    /// call [`Circuit::compact`] first.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, DecomposeError> {
        if circuit.id_bound() != circuit.num_vertices() {
            return Err(DecomposeError::InvalidGraph(format!(
                "the circuit has {} removed vertices; compact it first so that vertex ids are dense",
                circuit.id_bound() - circuit.num_vertices()
            )));
        }
        Self::new(
            circuit.num_vertices(),
            circuit.undirected_edges().map(|(u, v)| (u.0, v.0)),
        )
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Number of (undirected) edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.adjacency.len() / 2
    }

    /// The neighbours of `v`, sorted.
    #[inline]
    pub fn neighbours(&self, v: u32) -> &[u32] {
        let v = v as usize;
        &self.adjacency[self.offsets[v]..self.offsets[v + 1]]
    }

    /// The degree of `v`.
    #[inline]
    pub fn degree(&self, v: u32) -> usize {
        self.neighbours(v).len()
    }

    /// Whether `u` and `v` are adjacent.
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        self.neighbours(u).binary_search(&v).is_ok()
    }

    /// Each edge once, as `(u, v)` with `u < v`, in increasing order.
    pub fn edges(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.num_vertices() as u32).flat_map(move |u| {
            self.neighbours(u)
                .iter()
                .filter(move |&&v| u < v)
                .map(move |&v| (u, v))
        })
    }

    /// The position of edge `{u, v}` in the adjacency array of `u`, a dense index in
    /// `0..2 * num_edges()`. Used to mark edges in checks.
    pub(crate) fn edge_slot(&self, u: u32, v: u32) -> Option<usize> {
        let start = self.offsets[u as usize];
        self.neighbours(u).binary_search(&v).ok().map(|i| start + i)
    }

    /// The connected component of each vertex, numbered `0..k` in order of smallest vertex.
    pub fn connected_components(&self) -> (usize, Vec<u32>) {
        const UNSEEN: u32 = u32::MAX;
        let n = self.num_vertices();
        let mut component = vec![UNSEEN; n];
        let mut count = 0u32;
        let mut stack = Vec::new();
        for s in 0..n {
            if component[s] != UNSEEN {
                continue;
            }
            component[s] = count;
            stack.push(s as u32);
            while let Some(u) = stack.pop() {
                for &w in self.neighbours(u) {
                    if component[w as usize] == UNSEEN {
                        component[w as usize] = count;
                        stack.push(w);
                    }
                }
            }
            count += 1;
        }
        (count as usize, component)
    }
}

/// A tree decomposition: bags of vertices and the edges of a tree over the bags.
///
/// Bags are indexed `0..num_bags()` and stored sorted without repeats. A value of this type is
/// not necessarily valid; [`validate`](Self::validate) checks it against a graph. Every
/// [`Decomposer`] returns validated decompositions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeDecomposition {
    bags: Vec<Vec<u32>>,
    edges: Vec<(usize, usize)>,
}

impl TreeDecomposition {
    /// A decomposition with the given bags and tree edges (pairs of bag indices, in either
    /// orientation). Bags are sorted and deduplicated; edges are stored as `(a, b)` with
    /// `a < b`, sorted and deduplicated. Nothing else is checked.
    pub fn new(bags: Vec<Vec<u32>>, edges: Vec<(usize, usize)>) -> Self {
        let bags = bags
            .into_iter()
            .map(|mut b| {
                b.sort_unstable();
                b.dedup();
                b
            })
            .collect();
        let mut edges: Vec<(usize, usize)> = edges
            .into_iter()
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        edges.sort_unstable();
        edges.dedup();
        Self { bags, edges }
    }

    /// The trivial decomposition with every vertex of `graph` in one bag.
    pub fn single_bag(graph: &UndirectedGraph) -> Self {
        Self {
            bags: vec![(0..graph.num_vertices() as u32).collect()],
            edges: Vec::new(),
        }
    }

    /// Number of bags.
    #[inline]
    pub fn num_bags(&self) -> usize {
        self.bags.len()
    }

    /// All bags.
    #[inline]
    pub fn bags(&self) -> &[Vec<u32>] {
        &self.bags
    }

    /// Bag `i`, sorted.
    #[inline]
    pub fn bag(&self, i: usize) -> &[u32] {
        &self.bags[i]
    }

    /// The tree edges, as `(a, b)` with `a < b`, sorted.
    #[inline]
    pub fn edges(&self) -> &[(usize, usize)] {
        &self.edges
    }

    /// The size of the largest bag (0 if there are no bags).
    pub fn max_bag_size(&self) -> usize {
        self.bags.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// The width: the size of the largest bag minus one. A decomposition whose bags are all
    /// empty (or that has no bags) has width 0 by this definition.
    pub fn width(&self) -> usize {
        self.max_bag_size().saturating_sub(1)
    }

    /// Makes a decomposition from a backend usable for `graph`: every vertex that is in no bag
    /// gets a singleton bag (this is valid only for vertices without edges, which
    /// [`validate`](Self::validate) then checks), and the components of a forest are linked
    /// into one tree by edges between their smallest bags. Neither step changes the width
    /// (unless there were no non-empty bags at all) or validity, since the parts share no
    /// vertices.
    pub(crate) fn complete(mut self, graph: &UndirectedGraph) -> Self {
        let n = graph.num_vertices();
        let mut covered = vec![false; n];
        for bag in &self.bags {
            for &v in bag {
                if let Some(c) = covered.get_mut(v as usize) {
                    *c = true;
                }
            }
        }
        for (v, &c) in covered.iter().enumerate() {
            if !c {
                self.bags.push(vec![v as u32]);
            }
        }
        // Link the components of the bag forest with union-find.
        let mut parent: Vec<usize> = (0..self.bags.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for &(a, b) in &self.edges {
            if a < parent.len() && b < parent.len() {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
        // Each component's root is its smallest bag index; chain the roots together.
        let mut first = None;
        let mut new_edges = Vec::new();
        for i in 0..self.bags.len() {
            if find(&mut parent, i) == i {
                match first {
                    None => first = Some(i),
                    Some(f) => new_edges.push((f, i)),
                }
            }
        }
        if !new_edges.is_empty() {
            self.edges.extend(new_edges);
            self.edges.sort_unstable();
        }
        self
    }

    /// Checks that this is a tree decomposition of `graph`:
    ///
    /// - every bag vertex is a vertex of `graph`;
    /// - the bag edges form a tree (connected and acyclic, no self-loops); there is at least
    ///   one bag unless the graph has no vertices;
    /// - every vertex is in some bag, and every edge has both endpoints in some bag;
    /// - for every vertex, the bags containing it form a connected subtree.
    ///
    /// # Errors
    /// [`DecomposeError::InvalidDecomposition`] naming the first violation found.
    pub fn validate(&self, graph: &UndirectedGraph) -> Result<(), DecomposeError> {
        let bad = |msg: String| Err(DecomposeError::InvalidDecomposition(msg));
        let n = graph.num_vertices();
        let k = self.bags.len();
        for (i, bag) in self.bags.iter().enumerate() {
            if !bag.windows(2).all(|w| w[0] < w[1]) {
                return bad(format!("bag {i} is not sorted without repeats"));
            }
            if let Some(&v) = bag.iter().find(|&&v| v as usize >= n) {
                return bad(format!(
                    "bag {i} contains {v}, which is not a vertex (n = {n})"
                ));
            }
        }

        // The bag graph is a tree: k - 1 edges and connected.
        if k == 0 {
            return if n == 0 {
                Ok(())
            } else {
                bad("there are no bags".into())
            };
        }
        let mut adj = vec![Vec::new(); k];
        for &(a, b) in &self.edges {
            if a >= k || b >= k {
                return bad(format!(
                    "tree edge ({a}, {b}) refers to a missing bag (k = {k})"
                ));
            }
            if a == b {
                return bad(format!("tree edge ({a}, {a}) is a self-loop"));
            }
            adj[a].push(b);
            adj[b].push(a);
        }
        if self.edges.len() != k - 1 {
            return bad(format!(
                "{k} bags but {} tree edges, so the bags do not form a tree",
                self.edges.len()
            ));
        }
        let mut seen = vec![false; k];
        let mut stack = vec![0usize];
        seen[0] = true;
        let mut reached = 1;
        while let Some(a) = stack.pop() {
            for &b in &adj[a] {
                if !seen[b] {
                    seen[b] = true;
                    reached += 1;
                    stack.push(b);
                }
            }
        }
        if reached != k {
            return bad(format!(
                "the tree edges are not connected ({reached} of {k} bags reachable from bag 0)"
            ));
        }

        // Occurrences of each vertex.
        let mut occurrences = vec![0usize; n];
        for bag in &self.bags {
            for &v in bag {
                occurrences[v as usize] += 1;
            }
        }
        if let Some(v) = occurrences.iter().position(|&c| c == 0) {
            return bad(format!("vertex {v} is in no bag"));
        }

        // Running intersection: in a tree, the bags containing v induce a forest, which is
        // connected iff it has occurrences(v) - 1 edges.
        let mut shared_edges = vec![0usize; n];
        for &(a, b) in &self.edges {
            for_each_common(&self.bags[a], &self.bags[b], |v| {
                shared_edges[v as usize] += 1
            });
        }
        for v in 0..n {
            if shared_edges[v] + 1 != occurrences[v] {
                return bad(format!(
                    "the bags containing vertex {v} are not connected ({} bags, {} tree edges between them)",
                    occurrences[v], shared_edges[v]
                ));
            }
        }

        // Edge coverage: mark every pair in every bag that is an edge. To avoid quadratic work
        // in large bags, walk each bag vertex's adjacency and test membership by binary search
        // when that is cheaper.
        let mut covered = vec![false; graph.adjacency.len()];
        for bag in &self.bags {
            for &u in bag {
                let nbrs = graph.neighbours(u);
                if nbrs.len() <= bag.len() {
                    for (i, &w) in nbrs.iter().enumerate() {
                        if bag.binary_search(&w).is_ok() {
                            covered[graph.offsets[u as usize] + i] = true;
                        }
                    }
                } else {
                    for &w in bag {
                        if let Some(slot) = graph.edge_slot(u, w) {
                            covered[slot] = true;
                        }
                    }
                }
            }
        }
        if let Some((u, v)) = graph
            .edges()
            .find(|&(u, v)| !covered[graph.edge_slot(u, v).unwrap()])
        {
            return bad(format!("edge ({u}, {v}) is in no bag"));
        }
        Ok(())
    }
}

/// Calls `f` on every element common to two sorted slices.
fn for_each_common(a: &[u32], b: &[u32], mut f: impl FnMut(u32)) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                f(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
}

/// A tree decomposition algorithm.
///
/// Implementations return a decomposition that has been checked with
/// [`TreeDecomposition::validate`] against `graph`. They handle every graph, including graphs
/// with no vertices, a single vertex, or several connected components.
pub trait Decomposer {
    /// A short name for the backend, for logs and reports.
    fn name(&self) -> &'static str;

    /// Computes a tree decomposition of `graph`.
    ///
    /// # Errors
    /// If the backend fails, or (for [`PaceTd`]) the input file cannot be read or does not
    /// describe a tree decomposition of `graph`.
    fn decompose(&self, graph: &UndirectedGraph) -> Result<TreeDecomposition>;
}

/// Completes a backend's raw output (see [`TreeDecomposition::complete`]) and validates it,
/// reporting a validation failure as an error of `backend`.
fn finish(
    backend: &'static str,
    raw: TreeDecomposition,
    graph: &UndirectedGraph,
) -> Result<TreeDecomposition> {
    let td = raw.complete(graph);
    td.validate(graph).map_err(|e| DecomposeError::Backend {
        backend,
        message: format!("returned an invalid decomposition: {e}"),
    })?;
    Ok(td)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(n: u32) -> UndirectedGraph {
        UndirectedGraph::new(n as usize, (1..n).map(|i| (i - 1, i))).unwrap()
    }

    #[test]
    fn graph_construction_canonicalizes() {
        let g = UndirectedGraph::new(4, [(1, 0), (0, 1), (2, 2), (3, 1), (1, 3)]).unwrap();
        assert_eq!(g.num_vertices(), 4);
        assert_eq!(g.num_edges(), 2);
        assert_eq!(g.neighbours(1), &[0, 3]);
        assert_eq!(g.neighbours(2), &[] as &[u32]);
        assert_eq!(g.edges().collect::<Vec<_>>(), vec![(0, 1), (1, 3)]);
        assert!(g.has_edge(3, 1));
        assert!(!g.has_edge(0, 3));
        assert!(UndirectedGraph::new(2, [(0, 2)]).is_err());
        let (k, comp) = g.connected_components();
        assert_eq!(k, 2);
        assert_eq!(comp, vec![0, 0, 1, 0]);
    }

    #[test]
    fn validate_accepts_and_rejects() {
        let g = path(4);
        let good = TreeDecomposition::new(
            vec![vec![0, 1], vec![1, 2], vec![2, 3]],
            vec![(0, 1), (1, 2)],
        );
        good.validate(&g).unwrap();
        assert_eq!(good.width(), 1);

        // Edge (2, 3) uncovered.
        let td =
            TreeDecomposition::new(vec![vec![0, 1], vec![1, 2], vec![3]], vec![(0, 1), (1, 2)]);
        assert!(td.validate(&g).is_err());
        // Vertex 1 in disconnected bags.
        let td = TreeDecomposition::new(
            vec![vec![0, 1], vec![2, 3], vec![1, 2]],
            vec![(0, 1), (1, 2)],
        );
        assert!(td.validate(&g).is_err());
        // Not a tree (cycle).
        let td = TreeDecomposition::new(
            vec![vec![0, 1], vec![1, 2], vec![2, 3]],
            vec![(0, 1), (1, 2), (0, 2)],
        );
        assert!(td.validate(&g).is_err());
        // Forest.
        let td = TreeDecomposition::new(vec![vec![0, 1], vec![1, 2], vec![2, 3]], vec![(0, 1)]);
        assert!(td.validate(&g).is_err());
        // Out-of-range vertex.
        let td = TreeDecomposition::new(vec![vec![0, 1, 2, 3, 4]], vec![]);
        assert!(td.validate(&g).is_err());
        // Missing vertex.
        let td = TreeDecomposition::new(vec![vec![0, 1, 2]], vec![]);
        assert!(td.validate(&g).is_err());
    }

    #[test]
    fn complete_links_forests_and_adds_isolated_vertices() {
        // Two components {0, 1} and {2, 3}, plus isolated vertex 4.
        let g = UndirectedGraph::new(5, [(0, 1), (2, 3)]).unwrap();
        let td = TreeDecomposition::new(vec![vec![0, 1], vec![2, 3]], vec![]).complete(&g);
        td.validate(&g).unwrap();
        assert_eq!(td.num_bags(), 3);
        assert_eq!(td.width(), 1);

        let empty = UndirectedGraph::new(0, []).unwrap();
        let td = TreeDecomposition::new(vec![], vec![]).complete(&empty);
        td.validate(&empty).unwrap();
        assert_eq!(td.num_bags(), 0);
    }

    #[test]
    fn graph_of_circuit() {
        use crate::circuit::{Gate, Provenance};
        let mut c = Circuit::new();
        let a = c.add_gate(Gate::Or, Provenance::none());
        let b = c.add_gate(Gate::And, Provenance::none());
        c.add_edge(a, b);
        c.add_edge(b, a);
        c.add_edge(a, a);
        c.add_edge(a, c.root());
        let g = UndirectedGraph::from_circuit(&c).unwrap();
        assert_eq!(g.num_vertices(), 3);
        assert_eq!(g.edges().collect::<Vec<_>>(), vec![(0, 1), (1, 2)]);

        c.remove_vertex(b);
        assert!(UndirectedGraph::from_circuit(&c).is_err());
        c.compact();
        let g = UndirectedGraph::from_circuit(&c).unwrap();
        assert_eq!(g.num_vertices(), 2);
    }
}
