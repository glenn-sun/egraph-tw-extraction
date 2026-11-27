//! Greedy DAG extraction.

use std::collections::VecDeque;
use std::time::Instant;

use crate::egraph::{EGraph, Extraction, NodeIdx};
use crate::extract::extraction_from_nodes;

/// The end of a list.
const NIL: u32 = u32::MAX;

/// The current derivation set of an e-class: its total cost and the head of its list.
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

/// Derivation sets as linked lists of distinct e-nodes in one arena, sharing their tails.
///
/// A link only points to an earlier link, which lets [`Lists::collect`] compact in place.
struct Lists {
    links: Vec<Link>,
    /// The arena size that triggers the next collection.
    threshold: usize,
}

impl Lists {
    const MIN_THRESHOLD: usize = 1 << 16;

    fn new() -> Self {
        Self {
            links: Vec::new(),
            threshold: Self::MIN_THRESHOLD,
        }
    }

    /// Prepends `node` to the list at `next`, returning the new head.
    fn push(&mut self, node: NodeIdx, next: u32) -> u32 {
        let head = u32::try_from(self.links.len())
            .ok()
            .filter(|&h| h != NIL)
            .expect("fewer than 2^32 - 1 live list links");
        self.links.push(Link { node, next });
        head
    }

    /// Calls `f` on every e-node of the list at `head`.
    fn for_each(&self, mut head: u32, mut f: impl FnMut(NodeIdx)) {
        while head != NIL {
            let link = self.links[head as usize];
            f(link.node);
            head = link.next;
        }
    }

    /// Drops the links unreachable from `best`, renumbering the rest. Returns the work done.
    fn collect(&mut self, best: &mut [Option<CostSet>]) -> u64 {
        let len = self.links.len();
        // NIL marks an unreachable link, then the new index of a reachable one. Links point
        // backwards, so one backward sweep marks everything reachable from the heads.
        let mut index = vec![NIL; len];
        for set in best.iter().flatten() {
            index[set.head as usize] = 0;
        }
        for i in (0..len).rev() {
            let next = self.links[i].next;
            if index[i] != NIL && next != NIL {
                index[next as usize] = 0;
            }
        }
        let mut kept = 0;
        for i in 0..len {
            if index[i] != NIL {
                let mut link = self.links[i];
                if link.next != NIL {
                    // `next < i`, so it has its new index already.
                    link.next = index[link.next as usize];
                }
                self.links[kept] = link;
                index[i] = kept as u32;
                kept += 1;
            }
        }
        self.links.truncate(kept);
        for set in best.iter_mut().flatten() {
            set.head = index[set.head as usize];
        }
        self.threshold = Self::MIN_THRESHOLD.max(2 * kept);
        len as u64
    }
}

/// The deadline passed before greedy extraction finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeadlineReached;

/// Work units (e-nodes visited) between two deadline checks.
const CHECK_INTERVAL: u64 = 1 << 16;

/// Greedy DAG extraction.
pub fn greedy_dag(egraph: &EGraph) -> Option<Extraction> {
    greedy_dag_until(egraph, None).expect("no deadline")
}

/// Greedy DAG extraction that gives up once `deadline` has passed.
pub fn greedy_dag_until(
    egraph: &EGraph,
    deadline: Option<Instant>,
) -> Result<Option<Extraction>, DeadlineReached> {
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
                return Err(DeadlineReached);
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
                lists.for_each(head, |m| {
                    if !mark[m.index()] {
                        mark[m.index()] = true;
                        nodes.push(m);
                    }
                });
            }
            for &m in &nodes {
                mark[m.index()] = false;
            }
            work += nodes.len() as u64;
            nodes.sort_unstable();
            let total: f64 = nodes.iter().map(|&m| egraph.node(m).cost()).sum();
            if total >= current {
                continue;
            }
            let mut head = NIL;
            for &m in &nodes {
                head = lists.push(m, head);
            }
            CostSet { total, head }
        };
        best[class.index()] = Some(set);
        if lists.links.len() >= lists.threshold {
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
