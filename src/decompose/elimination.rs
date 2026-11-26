//! Greedy elimination orders (min-fill, min-degree) and cheap treewidth lower bounds.
//!
//! Eliminating a vertex `v` turns its current neighbourhood into a clique and deletes `v`. Any
//! elimination order gives a tree decomposition: the bag of `v` is `v` plus its neighbours at
//! the moment it is eliminated, and the bag of `v` hangs below the bag of the neighbour that is
//! eliminated next. Its width is the largest such neighbourhood. The greedy heuristics pick the
//! next vertex by the fewest fill edges (*min-fill*, ties by degree) or the smallest degree
//! (*min-degree*), ties by the smallest id, so they are deterministic.
//!
//! [`Elimination::try_decompose`] can stop early: at a width cap (when the next vertex would
//! have more neighbours than the cap) or a work cap (counted in adjacency entries touched).
//! The solver's fast path uses both, so the heuristic stays cheap even on graphs with 10^5
//! vertices; as a [`Decomposer`] it runs without caps.
//!
//! [`lower_bound`] gives a treewidth lower bound: the larger of the degeneracy and the
//! *contraction degeneracy* bound of the min-d heuristic (repeatedly contract a vertex of
//! minimum degree into its neighbour of minimum degree; every graph seen is a minor, whose
//! minimum degree bounds the treewidth from below). When a decomposition meets the bound it
//! is optimal.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::{Decomposer, TreeDecomposition, UndirectedGraph, finish};
use crate::error::Result;

/// The rule that picks the next vertex to eliminate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EliminationHeuristic {
    /// The vertex whose elimination adds the fewest edges; ties by degree, then id.
    MinFill,
    /// The vertex of minimum degree; ties by id.
    MinDegree,
}

/// A tree decomposition from a greedy elimination order (see the [module docs](self)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Elimination {
    /// How the next vertex is chosen.
    pub heuristic: EliminationHeuristic,
    /// Stop (and give no decomposition) as soon as the width would exceed this.
    pub max_width: usize,
    /// Stop (and give no decomposition) once more than this many adjacency entries have been
    /// touched.
    pub max_work: u64,
}

impl Elimination {
    /// The heuristic without caps.
    pub fn new(heuristic: EliminationHeuristic) -> Self {
        Self {
            heuristic,
            max_width: usize::MAX,
            max_work: u64::MAX,
        }
    }

    /// Min-fill without caps.
    pub fn min_fill() -> Self {
        Self::new(EliminationHeuristic::MinFill)
    }

    /// Min-degree without caps.
    pub fn min_degree() -> Self {
        Self::new(EliminationHeuristic::MinDegree)
    }

    /// The backend's name: `min-fill` or `min-degree`.
    pub fn heuristic_name(&self) -> &'static str {
        match self.heuristic {
            EliminationHeuristic::MinFill => "min-fill",
            EliminationHeuristic::MinDegree => "min-degree",
        }
    }

    /// The decomposition of the heuristic's elimination order, or `None` if it stopped at the
    /// width or work cap. The result is completed and validated like every backend's.
    ///
    /// # Errors
    /// Only if the decomposition fails validation, which indicates a bug.
    pub fn try_decompose(&self, graph: &UndirectedGraph) -> Result<Option<TreeDecomposition>> {
        let Some(order) = self.order(graph) else {
            return Ok(None);
        };
        finish(self.heuristic_name(), order.into_decomposition(), graph).map(Some)
    }

    fn order(&self, graph: &UndirectedGraph) -> Option<EliminationOrder> {
        let n = graph.num_vertices();
        let mut g = WorkGraph::new(graph);
        let mut work = Work::new(self.max_work);
        let mut order = EliminationOrder {
            bags: Vec::with_capacity(n),
            position: vec![u32::MAX; n],
        };
        let min_fill = self.heuristic == EliminationHeuristic::MinFill;
        // A lazy priority queue: entries carry the vertex's version and are skipped when stale.
        let mut version = vec![0u32; n];
        let mut heap = BinaryHeap::with_capacity(n);
        let key = |g: &WorkGraph, v: u32, work: &mut Work| -> (u64, u64) {
            let d = g.adj[v as usize].len() as u64;
            if !min_fill {
                (d, 0)
            } else if d as usize > self.max_width.min(MAX_FILL_DEGREE) {
                // Too wide to eliminate now (or too expensive to count): last.
                (u64::MAX, d)
            } else {
                (g.fill(v, work), d)
            }
        };
        for v in 0..n as u32 {
            let k = key(&g, v, &mut work);
            heap.push(Reverse((k, v, 0u32)));
        }
        let mut affected = Vec::new();
        let mut mark = vec![false; n];
        let mut common = vec![0u32; if min_fill { n } else { 0 }];
        while let Some(Reverse((_, v, ver))) = heap.pop() {
            if order.position[v as usize] != u32::MAX || ver != version[v as usize] {
                continue;
            }
            let nbrs = std::mem::take(&mut g.adj[v as usize]);
            if nbrs.len() > self.max_width || work.exceeded() {
                return None;
            }
            order.position[v as usize] = order.bags.len() as u32;
            let mut bag = nbrs.clone();
            bag.push(v);
            order.bags.push(bag);
            // Make the neighbourhood a clique and remove v.
            affected.clear();
            for &x in &nbrs {
                g.eliminate_into(x, v, &nbrs, &mut work);
                mark[x as usize] = true;
                affected.push(x);
            }
            if min_fill {
                // A vertex outside N(v) sees new edges among its neighbours only if it has two
                // neighbours in N(v); count them.
                for &x in &nbrs {
                    work.add(g.adj[x as usize].len() as u64);
                    for &y in &g.adj[x as usize] {
                        let c = &mut common[y as usize];
                        *c += 1;
                        if *c == 2 && !mark[y as usize] {
                            mark[y as usize] = true;
                            affected.push(y);
                        }
                    }
                }
                for &x in &nbrs {
                    for &y in &g.adj[x as usize] {
                        common[y as usize] = 0;
                    }
                }
            }
            for &x in &affected {
                mark[x as usize] = false;
                version[x as usize] += 1;
                let k = key(&g, x, &mut work);
                heap.push(Reverse((k, x, version[x as usize])));
            }
        }
        Some(order)
    }
}

impl Decomposer for Elimination {
    fn name(&self) -> &'static str {
        self.heuristic_name()
    }

    fn decompose(&self, graph: &UndirectedGraph) -> Result<TreeDecomposition> {
        match self.try_decompose(graph)? {
            Some(td) => Ok(td),
            None => Err(super::DecomposeError::Backend {
                backend: self.heuristic_name(),
                message: "stopped at its width or work cap".into(),
            }
            .into()),
        }
    }
}

/// Fill counts are only computed for vertices of at most this degree (the count is quadratic
/// in the degree); wider vertices are eliminated last, where their degree has usually dropped.
const MAX_FILL_DEGREE: usize = 256;

/// An elimination order and the bag of each eliminated vertex.
struct EliminationOrder {
    /// `bags[i]`: the `i`-th eliminated vertex and its neighbours at that moment.
    bags: Vec<Vec<u32>>,
    /// The position of each vertex in the order.
    position: Vec<u32>,
}

impl EliminationOrder {
    /// The tree decomposition: bag `i` is attached to the bag of its earliest-eliminated
    /// neighbour (the components of the resulting forest are linked by
    /// [`TreeDecomposition::complete`]).
    fn into_decomposition(self) -> TreeDecomposition {
        let mut edges = Vec::with_capacity(self.bags.len());
        for (i, bag) in self.bags.iter().enumerate() {
            let v = *bag.last().expect("the eliminated vertex");
            let parent = bag
                .iter()
                .filter(|&&x| x != v)
                .map(|&x| self.position[x as usize])
                .min();
            if let Some(p) = parent {
                edges.push((i, p as usize));
            }
        }
        TreeDecomposition::new(self.bags, edges)
    }
}

/// A work counter with a cap.
struct Work {
    done: u64,
    cap: u64,
}

impl Work {
    fn new(cap: u64) -> Self {
        Self { done: 0, cap }
    }

    #[inline]
    fn add(&mut self, w: u64) {
        self.done = self.done.saturating_add(w);
    }

    #[inline]
    fn exceeded(&self) -> bool {
        self.done > self.cap
    }
}

/// A mutable graph with sorted adjacency lists.
struct WorkGraph {
    adj: Vec<Vec<u32>>,
}

impl WorkGraph {
    fn new(graph: &UndirectedGraph) -> Self {
        Self {
            adj: (0..graph.num_vertices() as u32)
                .map(|v| graph.neighbours(v).to_vec())
                .collect(),
        }
    }

    #[inline]
    fn adjacent(&self, a: u32, b: u32) -> bool {
        self.adj[a as usize].binary_search(&b).is_ok()
    }

    /// The number of non-adjacent pairs of neighbours of `v`.
    fn fill(&self, v: u32, work: &mut Work) -> u64 {
        let nbrs = &self.adj[v as usize];
        let d = nbrs.len() as u64;
        work.add(d * d / 2);
        let mut missing = 0;
        for (i, &a) in nbrs.iter().enumerate() {
            for &b in &nbrs[i + 1..] {
                if !self.adjacent(a, b) {
                    missing += 1;
                }
            }
        }
        missing
    }

    /// Replaces the neighbourhood of `x` (a neighbour of the eliminated `v`) by
    /// `N(x) ∪ nbrs \ {x, v}`.
    fn eliminate_into(&mut self, x: u32, v: u32, nbrs: &[u32], work: &mut Work) {
        let old = std::mem::take(&mut self.adj[x as usize]);
        work.add((old.len() + nbrs.len()) as u64);
        let mut merged = Vec::with_capacity(old.len() + nbrs.len());
        let (mut i, mut j) = (0, 0);
        while i < old.len() || j < nbrs.len() {
            let next = match (old.get(i), nbrs.get(j)) {
                (Some(&a), Some(&b)) if a == b => {
                    i += 1;
                    j += 1;
                    a
                }
                (Some(&a), Some(&b)) if a < b => {
                    i += 1;
                    a
                }
                (Some(_), Some(&b)) => {
                    j += 1;
                    b
                }
                (Some(&a), None) => {
                    i += 1;
                    a
                }
                (None, Some(&b)) => {
                    j += 1;
                    b
                }
                (None, None) => unreachable!(),
            };
            if next != x && next != v {
                merged.push(next);
            }
        }
        self.adj[x as usize] = merged;
    }
}

/// A lower bound on the treewidth of `graph`: the larger of its degeneracy and the min-d
/// contraction bound (see the [module docs](self)). The contraction bound stops once it has
/// touched `max_work` adjacency entries; what it found until then is still a lower bound.
pub fn lower_bound(graph: &UndirectedGraph, max_work: u64) -> usize {
    degeneracy(graph).max(contraction_bound(graph, max_work))
}

/// The degeneracy: the largest minimum degree of a subgraph, by repeatedly deleting a vertex
/// of minimum degree (bucket queue, linear time).
pub fn degeneracy(graph: &UndirectedGraph) -> usize {
    let n = graph.num_vertices();
    if n == 0 {
        return 0;
    }
    let mut degree: Vec<usize> = (0..n as u32).map(|v| graph.degree(v)).collect();
    let max_degree = degree.iter().copied().max().unwrap_or(0);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); max_degree + 1];
    for v in 0..n {
        buckets[degree[v]].push(v as u32);
    }
    let mut removed = vec![false; n];
    let mut best = 0;
    let mut d = 0;
    for _ in 0..n {
        // The smallest non-empty bucket with a live, up-to-date entry.
        let v = loop {
            while buckets[d].is_empty() {
                d += 1;
            }
            let v = buckets[d].pop().expect("non-empty");
            if !removed[v as usize] && degree[v as usize] == d {
                break v;
            }
        };
        best = best.max(d);
        removed[v as usize] = true;
        for &w in graph.neighbours(v) {
            let w = w as usize;
            if !removed[w] {
                degree[w] -= 1;
                buckets[degree[w]].push(w as u32);
                d = d.min(degree[w]);
            }
        }
    }
    best
}

/// The min-d contraction degeneracy bound: repeatedly take a vertex `v` of minimum degree
/// (ties by id), record its degree, and contract it into its neighbour of minimum degree (ties
/// by id), or delete it if it has none. Each graph is a minor of `graph`, so the largest
/// recorded degree is at most the treewidth.
fn contraction_bound(graph: &UndirectedGraph, max_work: u64) -> usize {
    let n = graph.num_vertices();
    let mut g = WorkGraph::new(graph);
    let mut work = Work::new(max_work);
    let mut alive = vec![true; n];
    let mut heap: BinaryHeap<Reverse<(usize, u32)>> = (0..n as u32)
        .map(|v| Reverse((g.adj[v as usize].len(), v)))
        .collect();
    let mut best = 0;
    while let Some(Reverse((d, v))) = heap.pop() {
        if !alive[v as usize] || g.adj[v as usize].len() != d {
            continue;
        }
        if work.exceeded() {
            break;
        }
        best = best.max(d);
        alive[v as usize] = false;
        let nbrs = std::mem::take(&mut g.adj[v as usize]);
        let Some(&u) = nbrs.iter().min_by_key(|&&x| (g.adj[x as usize].len(), x)) else {
            continue;
        };
        // Contract v into u: u gains v's other neighbours, which see u instead of v.
        g.eliminate_into(u, v, &nbrs, &mut work);
        for &x in &nbrs {
            if x != u {
                let list = &mut g.adj[x as usize];
                work.add(list.len() as u64);
                let pos = list.binary_search(&v).expect("symmetric adjacency");
                list.remove(pos);
                if let Err(p) = list.binary_search(&u) {
                    list.insert(p, u);
                }
            }
            heap.push(Reverse((g.adj[x as usize].len(), x)));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(n: usize, edges: &[(u32, u32)]) -> UndirectedGraph {
        UndirectedGraph::new(n, edges.iter().copied()).unwrap()
    }

    fn complete(n: u32) -> UndirectedGraph {
        let edges: Vec<_> = (0..n)
            .flat_map(|u| (u + 1..n).map(move |v| (u, v)))
            .collect();
        graph(n as usize, &edges)
    }

    fn grid(r: u32, c: u32) -> UndirectedGraph {
        let mut edges = Vec::new();
        for i in 0..r {
            for j in 0..c {
                if i + 1 < r {
                    edges.push((i * c + j, (i + 1) * c + j));
                }
                if j + 1 < c {
                    edges.push((i * c + j, i * c + j + 1));
                }
            }
        }
        graph((r * c) as usize, &edges)
    }

    #[test]
    fn exact_on_simple_graphs() {
        let cycle: Vec<_> = (0..7).map(|v| (v, (v + 1) % 7)).collect();
        let cases = [
            (graph(1, &[]), 0),
            (graph(3, &[]), 0),
            (graph(4, &[(0, 1), (1, 2), (2, 3)]), 1),
            (graph(7, &cycle), 2),
            (complete(5), 4),
        ];
        for h in [
            EliminationHeuristic::MinFill,
            EliminationHeuristic::MinDegree,
        ] {
            for (g, w) in &cases {
                let td = Elimination::new(h).decompose(g).unwrap();
                td.validate(g).unwrap();
                assert_eq!(td.width(), *w, "{h:?}");
                assert_eq!(lower_bound(g, u64::MAX), *w);
            }
        }
    }

    #[test]
    fn lower_bounds_on_grids() {
        // A k x k grid has treewidth k; degeneracy is 2, the contraction bound is higher.
        let g = grid(6, 6);
        assert_eq!(degeneracy(&g), 2);
        let lb = lower_bound(&g, u64::MAX);
        assert!((3..=6).contains(&lb), "{lb}");
        let td = Elimination::min_fill().decompose(&g).unwrap();
        td.validate(&g).unwrap();
        assert!(td.width() >= lb);
    }

    #[test]
    fn caps_stop_early() {
        let g = complete(10);
        let capped = Elimination {
            max_width: 5,
            ..Elimination::min_fill()
        };
        assert!(capped.try_decompose(&g).unwrap().is_none());
        assert!(capped.decompose(&g).is_err());
        let capped = Elimination {
            max_work: 10,
            ..Elimination::min_degree()
        };
        assert!(capped.try_decompose(&grid(10, 10)).unwrap().is_none());
        // A work cap of 0 still allows graphs without edges.
        let capped = Elimination {
            max_work: 0,
            ..Elimination::min_fill()
        };
        assert!(capped.try_decompose(&graph(3, &[])).unwrap().is_some());
    }
}
