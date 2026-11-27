//! Greedy DAG extraction.

use std::collections::VecDeque;
use std::time::Instant;

use crate::egraph::{EGraph, Extraction, NodeIdx};
use crate::extract::extraction_from_nodes;
use crate::memory::live_bytes;

/// The empty list.
const NIL: u32 = u32::MAX;
/// The tag of a reference to a block (otherwise it refers to a link).
const BLOCK: u32 = 1 << 31;

/// The current derivation set of an e-class: its total cost and its list.
#[derive(Clone, Copy)]
struct CostSet {
    total: f64,
    head: u32,
}

#[derive(Clone, Copy)]
struct Link {
    node: NodeIdx,
    next: u32,
}

/// Why greedy extraction stopped before finishing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// The deadline passed.
    Deadline,
    /// The heap would have exceeded the memory limit.
    Memory,
}

// Derivation sets as lists of distinct e-nodes that share their tails: a list is NIL, a block
// (a run of e-nodes, the result of a union) or a link (an e-node prepended to a list). A link
// only points to an earlier link, which lets `collect` compact in place.
struct Lists {
    links: Vec<Link>,
    /// The e-nodes of all blocks, block after block.
    block_nodes: Vec<NodeIdx>,
    /// Where each block starts in `block_nodes`, and the end of the last block.
    block_starts: Vec<usize>,
    /// The size in bytes that triggers the next collection.
    threshold: usize,
}

/// A bit per item, with the number of set bits before every word.
struct Marks {
    bits: Vec<u64>,
    rank: Vec<u32>,
}

impl Marks {
    fn new(len: usize) -> Self {
        Self {
            bits: vec![0; len.div_ceil(64)],
            rank: Vec::new(),
        }
    }

    fn set(&mut self, i: usize) {
        self.bits[i / 64] |= 1 << (i % 64);
    }

    fn get(&self, i: usize) -> bool {
        self.bits[i / 64] & (1 << (i % 64)) != 0
    }

    /// Fills in the ranks; returns the number of set bits.
    fn count(&mut self) -> usize {
        let mut total = 0;
        self.rank = self
            .bits
            .iter()
            .map(|w| {
                let before = total;
                total += w.count_ones();
                before
            })
            .collect();
        total as usize
    }

    /// The number of set bits before `i`.
    fn rank(&self, i: usize) -> u32 {
        self.rank[i / 64] + (self.bits[i / 64] & ((1 << (i % 64)) - 1)).count_ones()
    }
}

impl Lists {
    const MIN_THRESHOLD: usize = 1 << 20;

    fn new() -> Self {
        Self {
            links: Vec::new(),
            block_nodes: Vec::new(),
            block_starts: vec![0],
            threshold: Self::MIN_THRESHOLD,
        }
    }

    /// The bytes held.
    fn bytes(&self) -> usize {
        self.links.capacity() * size_of::<Link>()
            + self.block_nodes.capacity() * size_of::<NodeIdx>()
            + self.block_starts.capacity() * size_of::<usize>()
    }

    /// The bytes in use.
    fn used_bytes(&self) -> usize {
        self.links.len() * size_of::<Link>()
            + self.block_nodes.len() * size_of::<NodeIdx>()
            + self.block_starts.len() * size_of::<usize>()
    }

    /// Makes room for `links` more links and `nodes` more block e-nodes (in one block), unless
    /// that would take the heap above `memory_limit`.
    fn reserve(
        &mut self,
        links: usize,
        nodes: usize,
        memory_limit: Option<usize>,
    ) -> Result<(), Limit> {
        fn grown<T>(v: &Vec<T>, extra: usize) -> usize {
            if v.len() + extra <= v.capacity() {
                0
            } else {
                // Growing by half, not by doubling, keeps the last step small.
                (v.len() + extra).max(v.len() + v.len() / 2) - v.len()
            }
        }
        let (l, n, b) = (
            grown(&self.links, links),
            grown(&self.block_nodes, nodes),
            grown(&self.block_starts, usize::from(nodes > 0)),
        );
        if l + n + b == 0 {
            return Ok(());
        }
        if let Some(limit) = memory_limit {
            let pending = l * size_of::<Link>() + n * size_of::<NodeIdx>() + b * size_of::<usize>();
            let current = live_bytes().unwrap_or_else(|| self.bytes());
            if current.saturating_add(pending) > limit {
                return Err(Limit::Memory);
            }
        }
        self.links.reserve_exact(l);
        self.block_nodes.reserve_exact(n);
        self.block_starts.reserve_exact(b);
        Ok(())
    }

    /// Prepends `node` to the list `next`, returning the new list.
    fn push(&mut self, node: NodeIdx, next: u32) -> u32 {
        let head = u32::try_from(self.links.len())
            .ok()
            .filter(|&h| h < BLOCK)
            .expect("fewer than 2^31 live links");
        self.links.push(Link { node, next });
        head
    }

    /// Adds a block holding `nodes`, returning it as a list.
    fn push_block(&mut self, nodes: &[NodeIdx]) -> u32 {
        let block = u32::try_from(self.block_starts.len() - 1)
            .ok()
            .filter(|&b| b < BLOCK - 1)
            .expect("fewer than 2^31 - 1 live blocks");
        self.block_nodes.extend_from_slice(nodes);
        self.block_starts.push(self.block_nodes.len());
        BLOCK | block
    }

    /// Calls `f` on every e-node of the list `head`; returns their number.
    fn for_each(&self, mut head: u32, mut f: impl FnMut(NodeIdx)) -> usize {
        let mut count = 0;
        while head != NIL {
            if head & BLOCK != 0 {
                let b = (head & !BLOCK) as usize;
                let nodes = &self.block_nodes[self.block_starts[b]..self.block_starts[b + 1]];
                nodes.iter().copied().for_each(f);
                return count + nodes.len();
            }
            let link = self.links[head as usize];
            f(link.node);
            count += 1;
            head = link.next;
        }
        count
    }

    /// Drops the links and blocks unreachable from `best`, renumbering the rest. Returns the
    /// work done.
    fn collect(&mut self, best: &mut [Option<CostSet>]) -> u64 {
        let num_links = self.links.len();
        let num_blocks = self.block_starts.len() - 1;
        let mut links = Marks::new(num_links);
        let mut blocks = Marks::new(num_blocks);
        let mut mark = |head: u32, links: &mut Marks| {
            if head == NIL {
                // The empty list.
            } else if head & BLOCK != 0 {
                blocks.set((head & !BLOCK) as usize);
            } else {
                links.set(head as usize);
            }
        };
        for set in best.iter().flatten() {
            mark(set.head, &mut links);
        }
        // Links point backwards, so one backward sweep marks everything reachable.
        for i in (0..num_links).rev() {
            if links.get(i) {
                mark(self.links[i].next, &mut links);
            }
        }
        links.count();
        blocks.count();
        let renumber = |head: u32| {
            if head == NIL {
                NIL
            } else if head & BLOCK != 0 {
                BLOCK | blocks.rank((head & !BLOCK) as usize)
            } else {
                links.rank(head as usize)
            }
        };

        let mut kept = 0;
        for i in 0..num_links {
            if links.get(i) {
                let link = self.links[i];
                self.links[kept] = Link {
                    node: link.node,
                    next: renumber(link.next),
                };
                kept += 1;
            }
        }
        self.links.truncate(kept);
        let (mut kept, mut end) = (0, 0);
        for b in 0..num_blocks {
            if blocks.get(b) {
                let (start, stop) = (self.block_starts[b], self.block_starts[b + 1]);
                self.block_nodes.copy_within(start..stop, end);
                self.block_starts[kept] = end;
                end += stop - start;
                kept += 1;
            }
        }
        self.block_starts[kept] = end;
        self.block_starts.truncate(kept + 1);
        let moved = self.block_nodes.len();
        self.block_nodes.truncate(end);
        for set in best.iter_mut().flatten() {
            set.head = renumber(set.head);
        }
        self.threshold = Self::MIN_THRESHOLD.max(2 * self.used_bytes());
        (num_links + num_blocks + moved) as u64
    }
}

/// Work units (e-nodes visited, copied or sorted) between two checks of the limits.
const CHECK_INTERVAL: u64 = 1 << 14;

/// Greedy DAG extraction.
pub fn greedy_dag(egraph: &EGraph) -> Option<Extraction> {
    greedy_dag_until(egraph, None, None).expect("no limits")
}

/// Greedy DAG extraction that stops at `deadline` or before the heap exceeds `memory_limit`.
pub fn greedy_dag_until(
    egraph: &EGraph,
    deadline: Option<Instant>,
    memory_limit: Option<usize>,
) -> Result<Option<Extraction>, Limit> {
    // When every sum of e-node costs is exact, the total of `{n} ∪ S` (with `n` not in `S`)
    // is `cost(n) + total(S)` in any summation order, so a single-child e-node can prepend
    // itself to its child's list instead of copying it. Otherwise totals are summed over the
    // sorted e-nodes, as for multi-child e-nodes, so that the rounding (and hence the result)
    // does not depend on the representation.
    let exact = sums_are_exact(egraph);
    let mut best: Vec<Option<CostSet>> = vec![None; egraph.num_classes()];
    let mut lists = Lists::new();
    let mut queue: VecDeque<NodeIdx> = VecDeque::new();
    let mut queued = vec![false; egraph.num_nodes()];
    for n in egraph.node_indices() {
        if egraph.node(n).child_classes().is_empty() {
            queue.push_back(n);
            queued[n.index()] = true;
        }
    }
    // Scratch space for set unions.
    let mut mark = vec![false; egraph.num_nodes()];
    let mut nodes: Vec<NodeIdx> = Vec::new();
    let mut work: u64 = 0;
    let mut next_check = CHECK_INTERVAL;

    'queue: while let Some(n) = queue.pop_front() {
        if work >= next_check {
            next_check = work + CHECK_INTERVAL;
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(Limit::Deadline);
            }
            if memory_limit.is_some_and(|l| live_bytes().unwrap_or_else(|| lists.bytes()) > l) {
                return Err(Limit::Memory);
            }
        }
        work += 1;
        queued[n.index()] = false;
        let node = egraph.node(n);
        let class = node.class();
        let children = node.child_classes();
        // An e-node with its own e-class as a child can never be the first to derive it.
        if children.contains(&class) {
            continue;
        }
        // The union costs at least as much as its most expensive part.
        let mut lower: f64 = 0.0;
        for c in children {
            match &best[c.index()] {
                Some(s) => lower = lower.max(s.total),
                None => continue 'queue,
            }
        }
        let current = best[class.index()].map_or(f64::INFINITY, |s| s.total);
        if lower >= current {
            continue;
        }

        // `n` is in none of its children's sets: a child's set containing `n` would contain
        // the earlier set of that child that `n` was first combined with, so it would not be
        // cheaper than that set, but every new set of an e-class is strictly cheaper.
        let set = if let [child] = children
            && exact
        {
            let rest = best[child.index()].expect("checked above");
            let total = node.cost() + rest.total;
            if total >= current {
                continue;
            }
            lists.reserve(1, 0, memory_limit)?;
            CostSet {
                total,
                head: lists.push(n, rest.head),
            }
        } else {
            nodes.clear();
            nodes.push(n);
            mark[n.index()] = true;
            for c in children {
                let head = best[c.index()].expect("checked above").head;
                work += lists.for_each(head, |m| {
                    if !mark[m.index()] {
                        mark[m.index()] = true;
                        nodes.push(m);
                    }
                }) as u64;
            }
            for &m in &nodes {
                mark[m.index()] = false;
            }
            // Unmarking, sorting (about 16 units per e-node) and summing.
            work += 18 * nodes.len() as u64;
            nodes.sort_unstable();
            let total: f64 = nodes.iter().map(|&m| egraph.node(m).cost()).sum();
            if total >= current {
                continue;
            }
            lists.reserve(0, nodes.len(), memory_limit)?;
            work += nodes.len() as u64;
            CostSet {
                total,
                head: lists.push_block(&nodes),
            }
        };
        best[class.index()] = Some(set);
        if lists.used_bytes() >= lists.threshold {
            work += lists.collect(&mut best);
        }
        let parents = egraph.class(class).parents();
        work += parents.len() as u64;
        for &p in parents {
            if !queued[p.index()] {
                queued[p.index()] = true;
                queue.push_back(p);
            }
        }
    }

    let mut selected = Vec::new();
    for &r in egraph.roots() {
        let Some(set) = best[r.index()] else {
            return Ok(None);
        };
        lists.for_each(set.head, |m| selected.push(m));
    }
    selected.sort_unstable();
    selected.dedup();
    let extraction = extraction_from_nodes(egraph, &selected)
        .expect("the union of the roots' derivation sets derives every root");
    Ok(Some(extraction))
}

/// Whether all costs are integers whose sum is below 2^53, so that every sum of distinct
/// e-node costs is exact in `f64`.
fn sums_are_exact(egraph: &EGraph) -> bool {
    let mut sum = 0.0;
    for n in egraph.node_indices() {
        let cost = egraph.node(n).cost();
        if cost.fract() != 0.0 {
            return false;
        }
        sum += cost;
    }
    // A float sum of non-negative integers below 2^53 had only exact partial sums.
    sum < 9_007_199_254_740_992.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_subterms() {
        // R = f(A, B); A = a | p(C); B = b | q(C); C = c. Costs make sharing C worthwhile:
        // a + b = 6 versus p + q + c = 1 + 1 + 3 = 5.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["a", "b"], "eclass": "R", "cost": 0},
                "a": {"op": "a", "eclass": "A", "cost": 3},
                "p": {"op": "p", "children": ["c"], "eclass": "A", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 3},
                "q": {"op": "q", "children": ["c"], "eclass": "B", "cost": 1},
                "c": {"op": "c", "eclass": "C", "cost": 3}
            }, "root_eclasses": ["R"]}"#,
        )
        .unwrap();
        let ex = greedy_dag(&eg).unwrap();
        ex.check(&eg).unwrap();
        // Greedy picks the locally cheapest sets (a, b), since p(C) alone costs 4 > 3.
        assert_eq!(ex.dag_cost(&eg), 6.0);
    }

    #[test]
    fn unsatisfiable() {
        let eg = EGraph::from_json_str(
            r#"{"nodes": {"g": {"op": "g", "children": ["g"], "eclass": "A"}},
                "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        assert!(greedy_dag(&eg).is_none());
    }
}
