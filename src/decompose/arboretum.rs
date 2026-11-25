//! The `arboretum-td` backend.

use std::panic::{AssertUnwindSafe, catch_unwind};

use arboretum_td::graph::{HashMapGraph, MutableGraph};
use arboretum_td::solver::Solver;

use super::{DecomposeError, Decomposer, TreeDecomposition, UndirectedGraph, finish};
use crate::error::Result;

/// The heuristic solver of `arboretum-td` (`Solver::default_heuristic`): reduction rules, safe
/// separators, and the best of the min-fill, min-degree and min-fill-degree elimination
/// orders on each atom. It has no time budget and is deterministic (its internal hash maps use
/// a fixed hasher, and its one random step uses a fixed seed unless [`seed`](Self::seed) is
/// set).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arboretum {
    /// The seed for arboretum's randomized separator search; `None` uses arboretum's built-in
    /// fixed seed.
    pub seed: Option<u64>,
}

impl Arboretum {
    const NAME: &'static str = "arboretum";
}

impl Decomposer for Arboretum {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn decompose(&self, graph: &UndirectedGraph) -> Result<TreeDecomposition> {
        // arboretum puts any graph of at most two vertices into one bag, even two isolated
        // vertices; give those their own bags instead.
        if graph.num_vertices() <= 2 && graph.num_edges() == 0 {
            let bags = (0..graph.num_vertices() as u32).map(|v| vec![v]).collect();
            return finish(Self::NAME, TreeDecomposition::new(bags, Vec::new()), graph);
        }
        let mut g = HashMapGraph::new();
        for v in 0..graph.num_vertices() {
            g.add_vertex(v);
        }
        for (u, v) in graph.edges() {
            g.add_edge(u as usize, v as usize);
        }
        let solver = Solver::default_heuristic().seed(self.seed);
        // arboretum reports internal inconsistencies by panicking; turn that into an error.
        let td = catch_unwind(AssertUnwindSafe(|| solver.solve(&g))).map_err(|payload| {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "panicked".into());
            DecomposeError::Backend {
                backend: Self::NAME,
                message,
            }
        })?;
        let bags = td
            .bags()
            .iter()
            .map(|b| b.vertex_set.iter().map(|&v| v as u32).collect())
            .collect();
        // Neighbours are bag positions; each edge is listed at both endpoints.
        let edges = td
            .bags()
            .iter()
            .enumerate()
            .flat_map(|(i, b)| b.neighbors.iter().map(move |&c| (i, c)))
            .collect();
        finish(Self::NAME, TreeDecomposition::new(bags, edges), graph)
    }
}
