//! Nice tree decompositions, stored as a flat array in post-order, and the bit-position
//! colouring of their vertices.
//!
//! A *nice* tree decomposition is rooted, its root and its leaves have empty bags, and every
//! other bag is one of:
//!
//! - an **insert** bag of `v`: its one child's bag plus `v` (which the child lacks);
//! - a **forget** bag of `v`: its one child's bag minus `v` (which the child has);
//! - a **join** bag: two children whose bags both equal its own.
//!
//! [`NiceTreeDecomposition::new`] builds one from any [`TreeDecomposition`], rooted at a bag
//! containing a given vertex (the circuit's root gate), with these conventions:
//!
//! - The input decomposition is rooted at its first bag containing the root vertex. Above it,
//!   forget bags remove that bag's vertices one at a time, so the last bag is empty.
//! - *Forget early, insert late.* For an input bag `P` with children `Q_1, ..., Q_m` (in bag
//!   order), let `P' = P ∩ (Q_1 ∪ ... ∪ Q_m)`. Above each child, first the vertices of
//!   `Q_i \ P` are forgotten and then those of `P' \ Q_i` are inserted, reaching `P'`. The `m`
//!   copies of `P'` are combined by `m - 1` join bags (left-deep: the first join combines the
//!   first two children, each further join adds the next child as its right child). Then the
//!   vertices of `P \ P'`, which are in no child, are inserted. An input leaf `P` becomes an
//!   empty leaf bag followed by inserts of `P`.
//! - Runs of inserts or forgets are in increasing vertex order, so the construction is
//!   deterministic.
//!
//! Forgetting before inserting keeps every bag within the size of an input bag, and every input
//! bag reappears, so the width is exactly that of the input decomposition. Every vertex is
//! forgotten at exactly one bag (the parent of the topmost bag containing it).
//!
//! **Layout.** Bags are stored in post-order in one array; the root is the last bag. The child
//! of an insert or forget bag at index `i` is `i - 1`. A join at index `i` has its right child at
//! `i - 1` and stores the index of its left child. Bag contents are stored contiguously, sorted.
//! No recursion is used anywhere, so arbitrarily deep decompositions are fine.
//!
//! **Colouring.** [`NiceTreeDecomposition::colouring`] gives each vertex a colour such that
//! vertices sharing a bag get different colours, using at most as many colours as the largest
//! bag has vertices. The dynamic program uses colours as bit positions in `u64` masks, which
//! [`NiceTreeDecomposition::bit_colouring`] checks are available.

use crate::decompose::{DecomposeError, TreeDecomposition, UndirectedGraph};
use crate::error::{Error, Result};

/// The largest bag the bit-position colouring supports: colours are bit positions in a `u64`.
pub const MAX_BAG_SIZE: usize = 64;

/// The largest width the bit-position colouring supports (`MAX_BAG_SIZE - 1`).
pub const MAX_WIDTH: usize = MAX_BAG_SIZE - 1;

/// The kind of a bag of a [`NiceTreeDecomposition`], with the vertex it inserts or forgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BagKind {
    /// A leaf: no children, empty bag.
    Leaf,
    /// Inserts the vertex: the bag is the child's bag (at index `i - 1`) plus the vertex.
    Insert(u32),
    /// Forgets the vertex: the bag is the child's bag (at index `i - 1`) minus the vertex.
    Forget(u32),
    /// Joins two children with the same bag as this one: the left child at index `left` and the
    /// right child at index `i - 1`.
    Join {
        /// Index of the left child.
        left: u32,
    },
}

/// The children of a bag of a [`NiceTreeDecomposition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Children {
    /// A leaf bag.
    None,
    /// An insert or forget bag, with its child's index.
    One(usize),
    /// A join bag, with its children's indices (`right` is the join's index minus one).
    Two {
        /// Index of the left child.
        left: usize,
        /// Index of the right child.
        right: usize,
    },
}

/// A nice tree decomposition stored in post-order. See the [module docs](self).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NiceTreeDecomposition {
    kinds: Vec<BagKind>,
    /// `bag_vertices[bag_offsets[i]..bag_offsets[i + 1]]` is bag `i`, sorted.
    bag_offsets: Vec<usize>,
    bag_vertices: Vec<u32>,
    /// For each vertex, the index of the bag that forgets it.
    forget_bag: Vec<u32>,
    root_vertex: u32,
    max_bag_size: usize,
    num_joins: usize,
}

/// Work-stack frame of the construction: an input bag being expanded.
struct Frame {
    /// The input bag.
    bag: usize,
    /// How many of its children have been expanded.
    next_child: usize,
    /// `P'`: the part of the bag that also occurs in some child.
    prime: Vec<u32>,
    /// The index of the top of the nice bags built so far for this bag's children (the last
    /// join, or the first child's chain), if any child has been expanded.
    top: Option<usize>,
}

impl NiceTreeDecomposition {
    /// Builds the nice tree decomposition of `td`, a tree decomposition of `graph`, rooted at a
    /// bag containing `root_vertex`. See the [module docs](self) for the conventions.
    ///
    /// # Errors
    /// [`DecomposeError::InvalidDecomposition`] if `td` is not a tree decomposition of `graph`,
    /// or [`DecomposeError::RootNotInDecomposition`] if `root_vertex` is not a vertex of
    /// `graph`.
    pub fn new(
        graph: &UndirectedGraph,
        td: &TreeDecomposition,
        root_vertex: u32,
    ) -> Result<Self, DecomposeError> {
        td.validate(graph)?;
        let n = graph.num_vertices();
        let root_bag = (0..td.num_bags())
            .find(|&i| td.bag(i).binary_search(&root_vertex).is_ok())
            .ok_or(DecomposeError::RootNotInDecomposition(root_vertex))?;

        // Root the input tree at `root_bag`; children in increasing bag order.
        let k = td.num_bags();
        let mut adjacency = vec![Vec::new(); k];
        for &(a, b) in td.edges() {
            adjacency[a].push(b);
            adjacency[b].push(a);
        }
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut visited = vec![false; k];
        let mut stack = vec![root_bag];
        visited[root_bag] = true;
        while let Some(a) = stack.pop() {
            for &b in &adjacency[a] {
                if !visited[b] {
                    visited[b] = true;
                    children[a].push(b);
                    stack.push(b);
                }
            }
        }
        drop(adjacency);
        for c in &mut children {
            c.sort_unstable();
        }

        let mut builder = Builder {
            nice: Self {
                kinds: Vec::new(),
                bag_offsets: vec![0],
                bag_vertices: Vec::new(),
                forget_bag: vec![u32::MAX; n],
                root_vertex,
                max_bag_size: 0,
                num_joins: 0,
            },
            current: Vec::new(),
        };
        // Marks vertices of the current bag's children, to compute `P'`.
        let mut in_child = vec![false; n];
        let prime_of = |bag: usize, in_child: &mut Vec<bool>| -> Vec<u32> {
            for &c in &children[bag] {
                for &v in td.bag(c) {
                    in_child[v as usize] = true;
                }
            }
            let prime = td
                .bag(bag)
                .iter()
                .copied()
                .filter(|&v| in_child[v as usize])
                .collect();
            for &c in &children[bag] {
                for &v in td.bag(c) {
                    in_child[v as usize] = false;
                }
            }
            prime
        };

        let mut frames = vec![Frame {
            bag: root_bag,
            next_child: 0,
            prime: prime_of(root_bag, &mut in_child),
            top: None,
        }];
        while let Some(frame) = frames.last_mut() {
            if let Some(&child) = children[frame.bag].get(frame.next_child) {
                frame.next_child += 1;
                let prime = prime_of(child, &mut in_child);
                frames.push(Frame {
                    bag: child,
                    next_child: 0,
                    prime,
                    top: None,
                });
                continue;
            }
            // All children expanded: the nice bags so far end in `P'` (or nothing for a leaf).
            let frame = frames.pop().expect("non-empty");
            let bag = td.bag(frame.bag);
            if frame.top.is_none() {
                builder.push(BagKind::Leaf);
            }
            debug_assert_eq!(builder.current, frame.prime);
            builder.insert_all(&difference(bag, &frame.prime));
            debug_assert_eq!(builder.current, bag);

            match frames.last_mut() {
                Some(parent) => {
                    // Chain up to the parent's `P'`: forget, then insert.
                    let parent_bag = td.bag(parent.bag);
                    builder.forget_all(&difference(bag, parent_bag));
                    builder.insert_all(&difference(&parent.prime, bag));
                    let chain_top = builder.nice.kinds.len() - 1;
                    parent.top = Some(match parent.top {
                        None => chain_top,
                        Some(left) => {
                            builder.push(BagKind::Join {
                                left: u32::try_from(left).expect("too many bags"),
                            });
                            builder.nice.kinds.len() - 1
                        }
                    });
                }
                None => builder.forget_all(bag),
            }
        }
        let nice = builder.nice;
        debug_assert!(nice.forget_bag.iter().all(|&f| f != u32::MAX));
        Ok(nice)
    }

    /// Number of bags (nodes of the nice decomposition).
    #[inline]
    pub fn num_bags(&self) -> usize {
        self.kinds.len()
    }

    /// Number of join bags.
    #[inline]
    pub fn num_joins(&self) -> usize {
        self.num_joins
    }

    /// Number of vertices of the decomposed graph.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.forget_bag.len()
    }

    /// The vertex the decomposition is rooted at: the input bag at the top of the decomposition,
    /// below the final chain of forget bags, contains it.
    #[inline]
    pub fn root_vertex(&self) -> u32 {
        self.root_vertex
    }

    /// The index of the root bag, which is empty: `num_bags() - 1`.
    #[inline]
    pub fn root(&self) -> usize {
        self.kinds.len() - 1
    }

    /// The kind of bag `i`.
    #[inline]
    pub fn kind(&self, i: usize) -> BagKind {
        self.kinds[i]
    }

    /// The kinds of all bags, in post-order.
    #[inline]
    pub fn kinds(&self) -> &[BagKind] {
        &self.kinds
    }

    /// The children of bag `i`.
    #[inline]
    pub fn children(&self, i: usize) -> Children {
        match self.kinds[i] {
            BagKind::Leaf => Children::None,
            BagKind::Insert(_) | BagKind::Forget(_) => Children::One(i - 1),
            BagKind::Join { left } => Children::Two {
                left: left as usize,
                right: i - 1,
            },
        }
    }

    /// The vertices of bag `i`, sorted.
    #[inline]
    pub fn bag(&self, i: usize) -> &[u32] {
        &self.bag_vertices[self.bag_offsets[i]..self.bag_offsets[i + 1]]
    }

    /// The index of the bag that forgets `v` (unique).
    #[inline]
    pub fn forget_bag(&self, v: u32) -> usize {
        self.forget_bag[v as usize] as usize
    }

    /// The size of the largest bag.
    #[inline]
    pub fn max_bag_size(&self) -> usize {
        self.max_bag_size
    }

    /// The width: the size of the largest bag minus one (0 if all bags are empty).
    #[inline]
    pub fn width(&self) -> usize {
        self.max_bag_size.saturating_sub(1)
    }

    /// The decomposition as a plain [`TreeDecomposition`] (one bag per nice bag, an edge from
    /// each bag to each child), for cross-checking.
    pub fn to_tree_decomposition(&self) -> TreeDecomposition {
        let bags = (0..self.num_bags()).map(|i| self.bag(i).to_vec()).collect();
        let mut edges = Vec::with_capacity(self.num_bags());
        for i in 0..self.num_bags() {
            match self.children(i) {
                Children::None => {}
                Children::One(c) => edges.push((c, i)),
                Children::Two { left, right } => {
                    edges.push((left, i));
                    edges.push((right, i));
                }
            }
        }
        TreeDecomposition::new(bags, edges)
    }

    /// Checks that this is a nice tree decomposition of `graph` in the layout described in the
    /// [module docs](self): the bags are in post-order with the root last; the root and the
    /// leaves are empty; insert, forget and join bags relate to their children as they should;
    /// and it is a tree decomposition of `graph` (every vertex is forgotten exactly once, which
    /// gives connectedness, and every edge is in some bag).
    ///
    /// # Errors
    /// [`DecomposeError::InvalidNice`] naming the first violation found.
    pub fn validate(&self, graph: &UndirectedGraph) -> Result<(), DecomposeError> {
        let bad = |msg: String| Err(DecomposeError::InvalidNice(msg));
        let n = graph.num_vertices();
        let len = self.kinds.len();
        if len == 0 {
            return bad("there are no bags".into());
        }
        if self.forget_bag.len() != n {
            return bad(format!(
                "built for {} vertices but the graph has {n}",
                self.forget_bag.len()
            ));
        }
        if self.bag_offsets.len() != len + 1 {
            return bad("bag storage does not match the number of bags".into());
        }
        if !self.bag(len - 1).is_empty() {
            return bad("the root bag is not empty".into());
        }
        if (self.root_vertex as usize) >= n {
            return bad(format!("root vertex {} is not a vertex", self.root_vertex));
        }

        // start[i]: the first index of the subtree of i, which must be [start[i], i].
        let mut start = vec![0usize; len];
        let mut forgets = vec![0usize; n];
        let mut max_bag = 0;
        let mut joins = 0;
        for i in 0..len {
            let bag = self.bag(i);
            max_bag = max_bag.max(bag.len());
            if !bag.windows(2).all(|w| w[0] < w[1]) {
                return bad(format!("bag {i} is not sorted without repeats"));
            }
            if let Some(&v) = bag.iter().find(|&&v| v as usize >= n) {
                return bad(format!("bag {i} contains {v}, which is not a vertex"));
            }
            match self.kinds[i] {
                BagKind::Leaf => {
                    if !bag.is_empty() {
                        return bad(format!("leaf bag {i} is not empty"));
                    }
                    start[i] = i;
                }
                BagKind::Insert(v) | BagKind::Forget(v) => {
                    if i == 0 {
                        return bad("bag 0 is not a leaf".into());
                    }
                    let child = self.bag(i - 1);
                    let (big, small, what) = match self.kinds[i] {
                        BagKind::Insert(_) => (bag, child, "insert"),
                        _ => (child, bag, "forget"),
                    };
                    if big.len() != small.len() + 1
                        || big.binary_search(&v).is_err()
                        || !big.iter().filter(|&&w| w != v).eq(small.iter())
                    {
                        return bad(format!(
                            "{what} bag {i} of vertex {v} does not match its child's bag"
                        ));
                    }
                    if what == "forget" {
                        forgets[v as usize] += 1;
                        if self.forget_bag[v as usize] as usize != i {
                            return bad(format!(
                                "vertex {v} is forgotten at bag {i}, not where recorded"
                            ));
                        }
                    }
                    start[i] = start[i - 1];
                }
                BagKind::Join { left } => {
                    let left = left as usize;
                    joins += 1;
                    if i < 2 || start[i - 1] == 0 || left != start[i - 1] - 1 {
                        return bad(format!(
                            "join bag {i}: left child {left} does not end where the right child's subtree starts"
                        ));
                    }
                    if self.bag(left) != bag || self.bag(i - 1) != bag {
                        return bad(format!("join bag {i} differs from a child's bag"));
                    }
                    start[i] = start[left];
                }
            }
        }
        if start[len - 1] != 0 {
            return bad(format!(
                "the root's subtree starts at bag {}, so the bags are not one tree in post-order",
                start[len - 1]
            ));
        }
        if max_bag != self.max_bag_size || joins != self.num_joins {
            return bad("cached width or join count is wrong".into());
        }
        if let Some(v) = forgets.iter().position(|&c| c != 1) {
            return bad(format!(
                "vertex {v} is forgotten {} times, not once",
                forgets[v]
            ));
        }

        // Edge coverage: an edge inside some bag is inside the child bag of the insert of one of
        // its endpoints (follow the bag down until one endpoint disappears; leaves are empty).
        let mut covered = vec![false; 2 * graph.num_edges()];
        for i in 0..len {
            if let BagKind::Insert(u) = self.kinds[i] {
                for &w in self.bag(i - 1) {
                    if let Some(slot) = graph.edge_slot(u, w) {
                        covered[slot] = true;
                    }
                    if let Some(slot) = graph.edge_slot(w, u) {
                        covered[slot] = true;
                    }
                }
            }
        }
        if let Some((u, v)) = graph
            .edges()
            .find(|&(u, v)| !covered[graph.edge_slot(u, v).expect("an edge")])
        {
            return bad(format!("edge ({u}, {v}) is in no bag"));
        }
        Ok(())
    }

    /// Colours the vertices so that vertices sharing a bag get different colours. Colours are
    /// assigned top-down: at the bag that forgets `v`, `v` gets the smallest colour not used by
    /// that bag's vertices (all of which are forgotten higher up, so already coloured). At most
    /// [`max_bag_size`](Self::max_bag_size) colours are used.
    pub fn colouring(&self) -> Colouring {
        const NONE: u32 = u32::MAX;
        let mut colours = vec![NONE; self.num_vertices()];
        let mut used = vec![false; self.max_bag_size.max(1)];
        let mut num_colours = 0;
        for i in (0..self.num_bags()).rev() {
            let BagKind::Forget(v) = self.kinds[i] else {
                continue;
            };
            let bag = self.bag(i);
            for &w in bag {
                let c = colours[w as usize];
                debug_assert_ne!(c, NONE, "vertex {w} of bag {i} is not coloured yet");
                used[c as usize] = true;
            }
            let c = used
                .iter()
                .position(|&u| !u)
                .expect("a bag minus one vertex leaves a colour free");
            colours[v as usize] = c as u32;
            num_colours = num_colours.max(c + 1);
            for &w in bag {
                used[colours[w as usize] as usize] = false;
            }
        }
        Colouring {
            colours,
            num_colours,
        }
    }

    /// The [`colouring`](Self::colouring), after checking that its colours fit in the bit
    /// positions of a `u64`.
    ///
    /// # Errors
    /// [`Error::WidthTooLarge`] if the width exceeds [`MAX_WIDTH`] (63).
    pub fn bit_colouring(&self) -> Result<Colouring> {
        if self.max_bag_size > MAX_BAG_SIZE {
            return Err(Error::WidthTooLarge {
                width: self.width(),
                max_width: MAX_WIDTH,
            });
        }
        Ok(self.colouring())
    }
}

/// A colouring of the vertices of a [`NiceTreeDecomposition`] in which vertices sharing a bag
/// have different colours.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Colouring {
    colours: Vec<u32>,
    num_colours: usize,
}

impl Colouring {
    /// The colour of `v`.
    #[inline]
    pub fn colour(&self, v: u32) -> u32 {
        self.colours[v as usize]
    }

    /// The colours of all vertices, indexed by vertex.
    #[inline]
    pub fn colours(&self) -> &[u32] {
        &self.colours
    }

    /// The number of colours used: every colour is below this. At most the size of the largest
    /// bag.
    #[inline]
    pub fn max_colours(&self) -> usize {
        self.num_colours
    }

    /// The bit of `v`: `1 << colour(v)`. Only meaningful for a colouring from
    /// [`NiceTreeDecomposition::bit_colouring`].
    #[inline]
    pub fn bit(&self, v: u32) -> u64 {
        let c = self.colours[v as usize];
        debug_assert!(c < 64, "colour {c} does not fit in a u64 mask");
        1u64 << c
    }

    /// The mask of a set of vertices: the bitwise OR of their [`bit`](Self::bit)s.
    #[inline]
    pub fn mask(&self, vertices: &[u32]) -> u64 {
        vertices.iter().fold(0, |m, &v| m | self.bit(v))
    }

    /// Checks that vertices sharing a bag of `nice` have different colours and that every
    /// colour is below [`max_colours`](Self::max_colours), which is at most the largest bag
    /// size.
    ///
    /// # Errors
    /// [`DecomposeError::InvalidNice`] naming a violation.
    pub fn validate(&self, nice: &NiceTreeDecomposition) -> Result<(), DecomposeError> {
        let bad = |msg: String| Err(DecomposeError::InvalidNice(msg));
        if self.colours.len() != nice.num_vertices() {
            return bad("the colouring is for a different number of vertices".into());
        }
        if self.num_colours > nice.max_bag_size() {
            return bad(format!(
                "{} colours for bags of at most {} vertices",
                self.num_colours,
                nice.max_bag_size()
            ));
        }
        if let Some(v) = self
            .colours
            .iter()
            .position(|&c| c as usize >= self.num_colours)
        {
            return bad(format!(
                "vertex {v} has colour {} out of range",
                self.colours[v]
            ));
        }
        let mut used = vec![false; self.num_colours];
        for i in 0..nice.num_bags() {
            let bag = nice.bag(i);
            for &v in bag {
                let c = self.colour(v) as usize;
                if used[c] {
                    return bad(format!("two vertices of bag {i} have colour {c}"));
                }
                used[c] = true;
            }
            for &v in bag {
                used[self.colour(v) as usize] = false;
            }
        }
        Ok(())
    }
}

/// Accumulates bags during construction, tracking the current bag.
struct Builder {
    nice: NiceTreeDecomposition,
    /// The bag of the last pushed node (sorted).
    current: Vec<u32>,
}

impl Builder {
    fn push(&mut self, kind: BagKind) {
        match kind {
            BagKind::Leaf => self.current.clear(),
            BagKind::Insert(v) => {
                let pos = self.current.binary_search(&v).expect_err("inserted twice");
                self.current.insert(pos, v);
            }
            BagKind::Forget(v) => {
                let pos = self
                    .current
                    .binary_search(&v)
                    .expect("forgotten but absent");
                self.current.remove(pos);
                self.nice.forget_bag[v as usize] =
                    u32::try_from(self.nice.kinds.len()).expect("too many bags");
            }
            BagKind::Join { .. } => self.nice.num_joins += 1,
        }
        self.nice.kinds.push(kind);
        self.nice.bag_vertices.extend_from_slice(&self.current);
        self.nice.bag_offsets.push(self.nice.bag_vertices.len());
        self.nice.max_bag_size = self.nice.max_bag_size.max(self.current.len());
    }

    fn insert_all(&mut self, vertices: &[u32]) {
        for &v in vertices {
            self.push(BagKind::Insert(v));
        }
    }

    fn forget_all(&mut self, vertices: &[u32]) {
        for &v in vertices {
            self.push(BagKind::Forget(v));
        }
    }
}

/// `a \ b` for sorted slices, sorted.
fn difference(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut j = 0;
    for &x in a {
        while j < b.len() && b[j] < x {
            j += 1;
        }
        if j >= b.len() || b[j] != x {
            out.push(x);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(
        n: usize,
        edges: &[(u32, u32)],
        bags: Vec<Vec<u32>>,
        tree: Vec<(usize, usize)>,
        root: u32,
    ) -> (UndirectedGraph, NiceTreeDecomposition) {
        let g = UndirectedGraph::new(n, edges.iter().copied()).unwrap();
        let td = TreeDecomposition::new(bags, tree);
        let nice = NiceTreeDecomposition::new(&g, &td, root).unwrap();
        nice.validate(&g).unwrap();
        nice.to_tree_decomposition().validate(&g).unwrap();
        assert_eq!(nice.width(), td.width());
        let col = nice.bit_colouring().unwrap();
        col.validate(&nice).unwrap();
        (g, nice)
    }

    #[test]
    fn single_vertex() {
        let (_, nice) = build(1, &[], vec![vec![0]], vec![], 0);
        assert_eq!(
            nice.kinds(),
            &[BagKind::Leaf, BagKind::Insert(0), BagKind::Forget(0)]
        );
        assert_eq!(nice.root(), 2);
        assert_eq!(nice.forget_bag(0), 2);
        assert_eq!(nice.colouring().colours(), &[0]);
    }

    #[test]
    fn path_rooted_in_the_middle() {
        // Path 0 - 1 - 2, bags {0,1} - {1,2}, rooted at vertex 2's bag.
        let (_, nice) = build(
            3,
            &[(0, 1), (1, 2)],
            vec![vec![0, 1], vec![1, 2]],
            vec![(0, 1)],
            2,
        );
        use BagKind::*;
        assert_eq!(
            nice.kinds(),
            &[
                Leaf,
                Insert(0),
                Insert(1),
                Forget(0),
                Insert(2),
                Forget(1),
                Forget(2)
            ]
        );
        assert_eq!(nice.bag(3), &[1]);
        assert_eq!(nice.bag(4), &[1, 2]);
        assert_eq!(nice.num_joins(), 0);
    }

    #[test]
    fn star_of_bags_uses_joins() {
        // Star with centre 0 and leaves 1, 2, 3; bags {0,i}, each attached to bag {0}.
        let (_, nice) = build(
            4,
            &[(0, 1), (0, 2), (0, 3)],
            vec![vec![0], vec![0, 1], vec![0, 2], vec![0, 3]],
            vec![(0, 1), (0, 2), (0, 3)],
            0,
        );
        use BagKind::*;
        assert_eq!(nice.num_joins(), 2);
        assert_eq!(
            nice.kinds(),
            &[
                Leaf,
                Insert(0),
                Insert(1),
                Forget(1), // child {0,1} -> {0}
                Leaf,
                Insert(0),
                Insert(2),
                Forget(2), // child {0,2} -> {0}
                Join { left: 3 },
                Leaf,
                Insert(0),
                Insert(3),
                Forget(3),
                Join { left: 8 },
                Forget(0),
            ]
        );
        assert_eq!(nice.children(8), Children::Two { left: 3, right: 7 });
        assert_eq!(nice.children(13), Children::Two { left: 8, right: 12 });
    }

    #[test]
    fn late_insert_above_joins() {
        // Vertex 3 is in the root bag only; it is inserted above the join.
        let (_, nice) = build(
            4,
            &[(0, 1), (0, 2), (0, 3)],
            vec![vec![0, 3], vec![0, 1], vec![0, 2]],
            vec![(0, 1), (0, 2)],
            3,
        );
        let join = nice
            .kinds()
            .iter()
            .position(|k| matches!(k, BagKind::Join { .. }))
            .unwrap();
        assert_eq!(nice.bag(join), &[0]);
        assert_eq!(nice.kind(join + 1), BagKind::Insert(3));
    }

    #[test]
    fn width_limit() {
        let n = 65;
        let edges: Vec<(u32, u32)> = (0..n as u32)
            .flat_map(|u| (u + 1..n as u32).map(move |v| (u, v)))
            .collect();
        let g = UndirectedGraph::new(n, edges).unwrap();
        let td = TreeDecomposition::single_bag(&g);
        let nice = NiceTreeDecomposition::new(&g, &td, 0).unwrap();
        nice.validate(&g).unwrap();
        assert_eq!(nice.width(), 64);
        assert!(matches!(
            nice.bit_colouring(),
            Err(Error::WidthTooLarge {
                width: 64,
                max_width: 63
            })
        ));
        let col = nice.colouring();
        col.validate(&nice).unwrap();
        assert_eq!(col.max_colours(), 65);
    }

    #[test]
    fn rejects_bad_input() {
        let g = UndirectedGraph::new(2, [(0, 1)]).unwrap();
        let td = TreeDecomposition::new(vec![vec![0], vec![1]], vec![(0, 1)]);
        assert!(NiceTreeDecomposition::new(&g, &td, 0).is_err());
        let td = TreeDecomposition::new(vec![vec![0, 1]], vec![]);
        assert!(matches!(
            NiceTreeDecomposition::new(&g, &td, 5),
            Err(DecomposeError::RootNotInDecomposition(5))
        ));
    }

    #[test]
    fn validate_catches_corruption() {
        let (g, nice) = build(
            3,
            &[(0, 1), (1, 2)],
            vec![vec![0, 1], vec![1, 2]],
            vec![(0, 1)],
            2,
        );
        let mut broken = nice.clone();
        broken.kinds[3] = BagKind::Forget(1);
        assert!(broken.validate(&g).is_err());
        // A graph with an extra edge (0, 2) is not covered.
        let g2 = UndirectedGraph::new(3, [(0, 1), (1, 2), (0, 2)]).unwrap();
        assert!(nice.validate(&g2).is_err());
    }
}
