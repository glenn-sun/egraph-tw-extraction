//! E-graphs and extractions.
//!
//! An [`EGraph`] is loaded from the [egraph-serialize] JSON format used by extraction-gym: a
//! top-level object with a `nodes` map from node id to `{op, children, eclass, cost}` (children
//! are *node* ids, and a child stands for that node's e-class) and a `root_eclasses` list. Other
//! top-level fields such as `class_data` are ignored. Node and e-class ids are mapped to dense
//! indices ([`NodeIdx`], [`ClassIdx`]) in order of first appearance in the input, so everything
//! downstream is deterministic. The original string ids are kept for output.
//!
//! An [`Extraction`] chooses one e-node for each e-class in its domain.
//!
//! [egraph-serialize]: https://github.com/egraphs-good/egraph-serialize

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::path::Path;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::error::{CheckError, Error, Result};

/// Dense index of an e-node in an [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeIdx(pub u32);

/// Dense index of an e-class in an [`EGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClassIdx(pub u32);

impl NodeIdx {
    /// The index as a `usize`, for indexing vectors.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl ClassIdx {
    /// The index as a `usize`, for indexing vectors.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for NodeIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

impl fmt::Display for ClassIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "c{}", self.0)
    }
}

/// An e-node.
#[derive(Clone, Debug)]
pub struct Node {
    op: String,
    class: ClassIdx,
    cost: f64,
    child_nodes: Vec<NodeIdx>,
    children: Vec<ClassIdx>,
    child_classes: Vec<ClassIdx>,
}

impl Node {
    /// The operator label.
    pub fn op(&self) -> &str {
        &self.op
    }

    /// The e-class this e-node belongs to.
    pub fn class(&self) -> ClassIdx {
        self.class
    }

    /// The cost (finite and non-negative).
    pub fn cost(&self) -> f64 {
        self.cost
    }

    /// The child e-classes in argument order, with repetitions (as in `f(x, x)`).
    pub fn children(&self) -> &[ClassIdx] {
        &self.children
    }

    /// The distinct child e-classes, sorted by index.
    pub fn child_classes(&self) -> &[ClassIdx] {
        &self.child_classes
    }

    /// The child e-nodes exactly as listed in the input. Only their e-classes matter for
    /// extraction; they are kept so the e-graph can be written back out unchanged.
    pub fn child_nodes(&self) -> &[NodeIdx] {
        &self.child_nodes
    }
}

/// An e-class.
#[derive(Clone, Debug, Default)]
pub struct Class {
    nodes: Vec<NodeIdx>,
    parents: Vec<NodeIdx>,
}

impl Class {
    /// The e-nodes of this e-class, in input order. Never empty.
    pub fn nodes(&self) -> &[NodeIdx] {
        &self.nodes
    }

    /// The distinct e-nodes that have this e-class as a child, sorted by index.
    pub fn parents(&self) -> &[NodeIdx] {
        &self.parents
    }
}

/// An e-graph with dense indices.
#[derive(Clone, Debug)]
pub struct EGraph {
    nodes: Vec<Node>,
    classes: Vec<Class>,
    roots: Vec<ClassIdx>,
    node_ids: Vec<String>,
    class_ids: Vec<String>,
    node_lookup: HashMap<String, NodeIdx>,
    class_lookup: HashMap<String, ClassIdx>,
}

/// The JSON shape of an e-graph (egraph-serialize format).
#[derive(Serialize, Deserialize)]
struct RawEGraph {
    nodes: IndexMap<String, RawNode>,
    #[serde(default)]
    root_eclasses: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct RawNode {
    op: String,
    #[serde(default)]
    children: Vec<String>,
    eclass: String,
    #[serde(default = "default_cost")]
    cost: f64,
}

fn default_cost() -> f64 {
    1.0
}

impl EGraph {
    /// Parses an e-graph from egraph-serialize JSON.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawEGraph = serde_json::from_str(json)?;
        Self::from_raw(raw)
    }

    /// Reads an e-graph in egraph-serialize JSON from a reader.
    pub fn from_reader(reader: impl Read) -> Result<Self> {
        let raw: RawEGraph = serde_json::from_reader(std::io::BufReader::new(reader))?;
        Self::from_raw(raw)
    }

    /// Reads an e-graph in egraph-serialize JSON from a file.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        Self::from_reader(file)
    }

    /// Serializes the e-graph to egraph-serialize JSON (pretty-printed).
    pub fn to_json_string(&self) -> String {
        let raw = RawEGraph {
            nodes: self
                .nodes
                .iter()
                .enumerate()
                .map(|(i, node)| {
                    let raw = RawNode {
                        op: node.op.clone(),
                        children: node
                            .child_nodes
                            .iter()
                            .map(|&c| self.node_ids[c.index()].clone())
                            .collect(),
                        eclass: self.class_ids[node.class.index()].clone(),
                        cost: node.cost,
                    };
                    (self.node_ids[i].clone(), raw)
                })
                .collect(),
            root_eclasses: self
                .roots
                .iter()
                .map(|&r| self.class_ids[r.index()].clone())
                .collect(),
        };
        serde_json::to_string_pretty(&raw).expect("serializing an e-graph cannot fail")
    }

    fn from_raw(raw: RawEGraph) -> Result<Self> {
        let mut builder = EGraphBuilder::new();
        for (id, node) in raw.nodes {
            builder.nodes.insert(id, node);
        }
        builder.roots = raw.root_eclasses;
        builder.build()
    }

    /// Number of e-nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of e-classes.
    pub fn num_classes(&self) -> usize {
        self.classes.len()
    }

    /// All e-node indices, in order.
    pub fn node_indices(&self) -> impl ExactSizeIterator<Item = NodeIdx> + use<> {
        (0..self.nodes.len() as u32).map(NodeIdx)
    }

    /// All e-class indices, in order.
    pub fn class_indices(&self) -> impl ExactSizeIterator<Item = ClassIdx> + use<> {
        (0..self.classes.len() as u32).map(ClassIdx)
    }

    /// The e-node with the given index.
    #[inline]
    pub fn node(&self, n: NodeIdx) -> &Node {
        &self.nodes[n.index()]
    }

    /// The e-class with the given index.
    #[inline]
    pub fn class(&self, c: ClassIdx) -> &Class {
        &self.classes[c.index()]
    }

    /// The distinct root e-classes, in input order. Never empty.
    pub fn roots(&self) -> &[ClassIdx] {
        &self.roots
    }

    /// The original id of an e-node.
    pub fn node_id(&self, n: NodeIdx) -> &str {
        &self.node_ids[n.index()]
    }

    /// The original id of an e-class.
    pub fn class_id(&self, c: ClassIdx) -> &str {
        &self.class_ids[c.index()]
    }

    /// Looks up an e-node by its original id.
    pub fn find_node(&self, id: &str) -> Option<NodeIdx> {
        self.node_lookup.get(id).copied()
    }

    /// Looks up an e-class by its original id.
    pub fn find_class(&self, id: &str) -> Option<ClassIdx> {
        self.class_lookup.get(id).copied()
    }
}

/// Builds an [`EGraph`] in memory, with the same validation as the JSON loader.
///
/// ```
/// use egraph_tw_extraction::EGraphBuilder;
///
/// let mut b = EGraphBuilder::new();
/// b.add_node("x", "x", "X", 1.0, Vec::<String>::new());
/// b.add_node("f", "f", "F", 2.0, ["x", "x"]);
/// b.add_root("F");
/// let egraph = b.build().unwrap();
/// assert_eq!(egraph.num_classes(), 2);
/// ```
#[derive(Clone, Default)]
pub struct EGraphBuilder {
    nodes: IndexMap<String, RawNode>,
    roots: Vec<String>,
    duplicate: Option<String>,
}

impl EGraphBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an e-node with the given id, operator, e-class id, cost and child *node* ids.
    ///
    /// A repeated node id makes [`build`](Self::build) fail with [`Error::DuplicateNode`].
    pub fn add_node<S: Into<String>>(
        &mut self,
        id: impl Into<String>,
        op: impl Into<String>,
        class: impl Into<String>,
        cost: f64,
        children: impl IntoIterator<Item = S>,
    ) -> &mut Self {
        let id = id.into();
        let node = RawNode {
            op: op.into(),
            children: children.into_iter().map(Into::into).collect(),
            eclass: class.into(),
            cost,
        };
        if self.nodes.contains_key(&id) {
            self.duplicate.get_or_insert(id);
        } else {
            self.nodes.insert(id, node);
        }
        self
    }

    /// Marks an e-class (by id) as a root. Repeated roots are ignored.
    pub fn add_root(&mut self, class: impl Into<String>) -> &mut Self {
        self.roots.push(class.into());
        self
    }

    /// Validates the input and builds the e-graph.
    ///
    /// Fails if a node id is repeated, a child or root id is unknown, a cost is negative, NaN
    /// or infinite, or there are no roots.
    pub fn build(self) -> Result<EGraph> {
        if let Some(id) = self.duplicate {
            return Err(Error::DuplicateNode(id));
        }
        if self.nodes.len() >= u32::MAX as usize {
            return Err(Error::TooLarge(format!("{} e-nodes", self.nodes.len())));
        }

        let mut node_lookup = HashMap::with_capacity(self.nodes.len());
        let mut class_lookup = HashMap::new();
        let mut class_ids = Vec::new();
        let mut node_class = Vec::with_capacity(self.nodes.len());
        for (i, (id, raw)) in self.nodes.iter().enumerate() {
            if !(raw.cost.is_finite() && raw.cost >= 0.0) {
                return Err(Error::InvalidCost {
                    node: id.clone(),
                    cost: raw.cost,
                });
            }
            node_lookup.insert(id.clone(), NodeIdx(i as u32));
            let class = *class_lookup.entry(raw.eclass.clone()).or_insert_with(|| {
                class_ids.push(raw.eclass.clone());
                ClassIdx(class_ids.len() as u32 - 1)
            });
            node_class.push(class);
        }

        let mut classes = vec![Class::default(); class_ids.len()];
        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut node_ids = Vec::with_capacity(self.nodes.len());
        for (i, (id, raw)) in self.nodes.into_iter().enumerate() {
            let mut child_nodes = Vec::with_capacity(raw.children.len());
            for child in &raw.children {
                match node_lookup.get(child) {
                    Some(&c) => child_nodes.push(c),
                    None => {
                        return Err(Error::UnknownChild {
                            node: id,
                            child: child.clone(),
                        });
                    }
                }
            }
            let children: Vec<ClassIdx> =
                child_nodes.iter().map(|c| node_class[c.index()]).collect();
            let mut child_classes = children.clone();
            child_classes.sort_unstable();
            child_classes.dedup();

            let idx = NodeIdx(i as u32);
            let class = node_class[i];
            classes[class.index()].nodes.push(idx);
            for &c in &child_classes {
                classes[c.index()].parents.push(idx);
            }
            nodes.push(Node {
                op: raw.op,
                class,
                cost: raw.cost,
                child_nodes,
                children,
                child_classes,
            });
            node_ids.push(id);
        }

        let mut roots = Vec::new();
        for root in &self.roots {
            let Some(&c) = class_lookup.get(root) else {
                return Err(Error::UnknownRootClass(root.clone()));
            };
            if !roots.contains(&c) {
                roots.push(c);
            }
        }
        if roots.is_empty() {
            return Err(Error::NoRoots);
        }

        Ok(EGraph {
            nodes,
            classes,
            roots,
            node_ids,
            class_ids,
            node_lookup,
            class_lookup,
        })
    }
}

/// An extraction: a choice of one e-node for each e-class in its domain.
///
/// An extraction is *valid* for an e-graph (see [`check`](Self::check)) if every root e-class is
/// in the domain, every chosen e-node belongs to the e-class it was chosen for, the child
/// e-classes of every chosen e-node reachable from the roots are in the domain, and the chosen
/// e-nodes reachable from the roots form no cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extraction {
    choices: Vec<Option<NodeIdx>>,
}

/// DFS colors for cycle detection.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Unvisited,
    InProgress,
    Done,
}

impl Extraction {
    /// An empty extraction for an e-graph.
    pub fn new(egraph: &EGraph) -> Self {
        Self {
            choices: vec![None; egraph.num_classes()],
        }
    }

    /// Chooses `node` for `class`, replacing any previous choice.
    pub fn choose(&mut self, class: ClassIdx, node: NodeIdx) {
        self.choices[class.index()] = Some(node);
    }

    /// Removes `class` from the domain.
    pub fn unchoose(&mut self, class: ClassIdx) {
        self.choices[class.index()] = None;
    }

    /// The e-node chosen for `class`, if any.
    #[inline]
    pub fn get(&self, class: ClassIdx) -> Option<NodeIdx> {
        self.choices[class.index()]
    }

    /// The `(class, node)` pairs of the domain, in e-class order.
    pub fn iter(&self) -> impl Iterator<Item = (ClassIdx, NodeIdx)> + '_ {
        self.choices
            .iter()
            .enumerate()
            .filter_map(|(c, n)| n.map(|n| (ClassIdx(c as u32), n)))
    }

    /// The size of the domain.
    pub fn len(&self) -> usize {
        self.choices.iter().filter(|n| n.is_some()).count()
    }

    /// Whether the domain is empty.
    pub fn is_empty(&self) -> bool {
        self.choices.iter().all(Option::is_none)
    }

    /// The e-classes in the domain reachable from the roots through chosen e-nodes, in DFS
    /// preorder. E-classes outside the domain are skipped.
    pub fn reachable_classes(&self, egraph: &EGraph) -> Vec<ClassIdx> {
        let mut seen = vec![false; self.choices.len()];
        let mut order = Vec::new();
        let mut stack: Vec<ClassIdx> = egraph.roots().iter().rev().copied().collect();
        while let Some(c) = stack.pop() {
            if std::mem::replace(&mut seen[c.index()], true) {
                continue;
            }
            let Some(n) = self.get(c) else { continue };
            order.push(c);
            stack.extend(egraph.node(n).child_classes().iter().rev());
        }
        order
    }

    /// The restriction of this extraction to [`reachable_classes`](Self::reachable_classes).
    pub fn restrict_to_reachable(&self, egraph: &EGraph) -> Self {
        let mut out = Self {
            choices: vec![None; self.choices.len()],
        };
        for c in self.reachable_classes(egraph) {
            out.choices[c.index()] = self.choices[c.index()];
        }
        out
    }

    /// DAG cost: the sum of the costs of the distinct chosen e-nodes reachable from the roots.
    ///
    /// Meaningful for extractions that pass [`check`](Self::check); e-classes outside the domain
    /// contribute nothing. Terminates even on cyclic extractions.
    pub fn dag_cost(&self, egraph: &EGraph) -> f64 {
        self.reachable_classes(egraph)
            .into_iter()
            .map(|c| egraph.node(self.get(c).unwrap()).cost())
            .sum()
    }

    /// Tree cost, as in extraction-gym: the cost of the extracted terms with shared subterms
    /// counted once per occurrence, summed over the (distinct) roots.
    ///
    /// This can be exponentially larger than the DAG cost, so it is an `f64` and may be huge.
    /// Meaningful for extractions that pass [`check`](Self::check); e-classes outside the domain
    /// contribute nothing, and a cyclic extraction has infinite tree cost.
    pub fn tree_cost(&self, egraph: &EGraph) -> f64 {
        let mut memo: Vec<Option<f64>> = vec![None; self.choices.len()];
        let mut mark = vec![Mark::Unvisited; self.choices.len()];
        let mut total = 0.0;
        for &root in egraph.roots() {
            // Iterative post-order DFS; a stack entry is (class, index of next child).
            let mut stack = vec![(root, 0usize)];
            while let Some(&mut (c, ref mut next)) = stack.last_mut() {
                if *next == 0 {
                    if memo[c.index()].is_some() {
                        stack.pop();
                        continue;
                    }
                    mark[c.index()] = Mark::InProgress;
                }
                let Some(n) = self.get(c) else {
                    memo[c.index()] = Some(0.0);
                    mark[c.index()] = Mark::Done;
                    stack.pop();
                    continue;
                };
                let children = egraph.node(n).child_classes();
                if let Some(&child) = children.get(*next) {
                    *next += 1;
                    match mark[child.index()] {
                        Mark::InProgress => return f64::INFINITY,
                        Mark::Unvisited => stack.push((child, 0)),
                        Mark::Done => {}
                    }
                } else {
                    let node = egraph.node(n);
                    let cost = node.cost()
                        + node
                            .children()
                            .iter()
                            .map(|ch| memo[ch.index()].unwrap())
                            .sum::<f64>();
                    memo[c.index()] = Some(cost);
                    mark[c.index()] = Mark::Done;
                    stack.pop();
                }
            }
            total += memo[root.index()].unwrap();
        }
        total
    }

    /// Checks that the extraction is valid for `egraph` (see the type-level docs).
    ///
    /// This is extraction-gym's `ExtractionResult::check` plus a check that the chosen e-nodes
    /// reachable from the roots are acyclic. Unreachable choices only need to be in the right
    /// e-class.
    pub fn check(&self, egraph: &EGraph) -> Result<(), CheckError> {
        assert_eq!(
            self.choices.len(),
            egraph.num_classes(),
            "extraction is for a different e-graph"
        );
        for (c, n) in self.iter() {
            if egraph.node(n).class() != c {
                return Err(CheckError::WrongClass {
                    class: egraph.class_id(c).to_owned(),
                    node: egraph.node_id(n).to_owned(),
                });
            }
        }
        for &r in egraph.roots() {
            if self.get(r).is_none() {
                return Err(CheckError::MissingRoot(egraph.class_id(r).to_owned()));
            }
        }
        let mut mark = vec![Mark::Unvisited; self.choices.len()];
        for &root in egraph.roots() {
            if mark[root.index()] == Mark::Done {
                continue;
            }
            mark[root.index()] = Mark::InProgress;
            let mut stack = vec![(root, 0usize)];
            while let Some(&mut (c, ref mut next)) = stack.last_mut() {
                let n = self.get(c).expect("classes on the stack are in the domain");
                let children = egraph.node(n).child_classes();
                if let Some(&child) = children.get(*next) {
                    *next += 1;
                    match mark[child.index()] {
                        Mark::InProgress => {
                            return Err(CheckError::Cycle(egraph.class_id(child).to_owned()));
                        }
                        Mark::Done => {}
                        Mark::Unvisited => {
                            if self.get(child).is_none() {
                                return Err(CheckError::MissingChild {
                                    parent: egraph.class_id(c).to_owned(),
                                    child: egraph.class_id(child).to_owned(),
                                });
                            }
                            mark[child.index()] = Mark::InProgress;
                            stack.push((child, 0));
                        }
                    }
                } else {
                    mark[c.index()] = Mark::Done;
                    stack.pop();
                }
            }
        }
        Ok(())
    }

    /// Like [`check`](Self::check), but allows cycles: checks that every chosen e-node is in its
    /// e-class, every root is extracted, and every e-class reachable from the roots has its
    /// children extracted. This is the validity condition of cyclic-allowed extraction.
    pub fn check_allow_cycles(&self, egraph: &EGraph) -> Result<(), CheckError> {
        assert_eq!(
            self.choices.len(),
            egraph.num_classes(),
            "extraction is for a different e-graph"
        );
        for (c, n) in self.iter() {
            if egraph.node(n).class() != c {
                return Err(CheckError::WrongClass {
                    class: egraph.class_id(c).to_owned(),
                    node: egraph.node_id(n).to_owned(),
                });
            }
        }
        for &r in egraph.roots() {
            if self.get(r).is_none() {
                return Err(CheckError::MissingRoot(egraph.class_id(r).to_owned()));
            }
        }
        for c in self.reachable_classes(egraph) {
            let n = self.get(c).expect("reachable classes are in the domain");
            if let Some(&child) = egraph
                .node(n)
                .child_classes()
                .iter()
                .find(|d| self.get(**d).is_none())
            {
                return Err(CheckError::MissingChild {
                    parent: egraph.class_id(c).to_owned(),
                    child: egraph.class_id(child).to_owned(),
                });
            }
        }
        Ok(())
    }

    /// The extraction as a map from original e-class id to original e-node id, in e-class order.
    pub fn to_id_map(&self, egraph: &EGraph) -> IndexMap<String, String> {
        self.iter()
            .map(|(c, n)| (egraph.class_id(c).to_owned(), egraph.node_id(n).to_owned()))
            .collect()
    }

    /// The extraction as a JSON object from original e-class id to original e-node id.
    pub fn to_json_string(&self, egraph: &EGraph) -> String {
        serde_json::to_string_pretty(&self.to_id_map(egraph))
            .expect("serializing an extraction cannot fail")
    }

    /// Builds an extraction from `(class id, node id)` pairs of original ids.
    ///
    /// Fails on unknown ids. Whether each e-node belongs to its e-class is left to
    /// [`check`](Self::check).
    pub fn from_ids<'a>(
        egraph: &EGraph,
        pairs: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<Self> {
        let mut out = Self::new(egraph);
        for (class, node) in pairs {
            let c = egraph.find_class(class).ok_or_else(|| Error::UnknownId {
                kind: "e-class",
                id: class.to_owned(),
            })?;
            let n = egraph.find_node(node).ok_or_else(|| Error::UnknownId {
                kind: "e-node",
                id: node.to_owned(),
            })?;
            out.choose(c, n);
        }
        Ok(out)
    }

    /// Parses an extraction from a JSON object mapping e-class ids to e-node ids, as written by
    /// [`to_json_string`](Self::to_json_string).
    pub fn from_json_str(egraph: &EGraph, json: &str) -> Result<Self> {
        let map: IndexMap<String, String> = serde_json::from_str(json)?;
        Self::from_ids(egraph, map.iter().map(|(c, n)| (c.as_str(), n.as_str())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `F = f(X, X)`, `X = x | g(X)`; roots `[F, F]`.
    fn small() -> EGraph {
        EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["x", "g"], "eclass": "F", "cost": 2},
                "x": {"op": "x", "eclass": "X", "cost": 1.5},
                "g": {"op": "g", "children": ["x"], "eclass": "X", "cost": 0}
            }, "root_eclasses": ["F", "F"]}"#,
        )
        .unwrap()
    }

    #[test]
    fn loads_in_input_order() {
        let eg = small();
        assert_eq!(eg.num_nodes(), 3);
        assert_eq!(eg.num_classes(), 2);
        assert_eq!(eg.roots(), &[ClassIdx(0)]);
        assert_eq!(eg.class_id(ClassIdx(1)), "X");
        assert_eq!(eg.node_id(NodeIdx(2)), "g");
        let f = eg.node(NodeIdx(0));
        assert_eq!(f.children(), &[ClassIdx(1), ClassIdx(1)]);
        assert_eq!(f.child_classes(), &[ClassIdx(1)]);
        assert_eq!(eg.class(ClassIdx(1)).nodes(), &[NodeIdx(1), NodeIdx(2)]);
        assert_eq!(eg.class(ClassIdx(1)).parents(), &[NodeIdx(0), NodeIdx(2)]);
        assert_eq!(eg.find_node("x"), Some(NodeIdx(1)));
        assert_eq!(eg.find_class("nope"), None);
    }

    #[test]
    fn json_round_trip() {
        let eg = small();
        let again = EGraph::from_json_str(&eg.to_json_string()).unwrap();
        assert_eq!(again.to_json_string(), eg.to_json_string());
        assert_eq!(
            again.node(NodeIdx(0)).child_nodes(),
            &[NodeIdx(1), NodeIdx(2)]
        );
    }

    #[test]
    fn costs() {
        let eg = small();
        let mut ex = Extraction::new(&eg);
        ex.choose(ClassIdx(0), NodeIdx(0));
        ex.choose(ClassIdx(1), NodeIdx(1));
        ex.check(&eg).unwrap();
        assert_eq!(ex.dag_cost(&eg), 3.5);
        assert_eq!(ex.tree_cost(&eg), 2.0 + 1.5 + 1.5);
    }

    #[test]
    fn check_errors() {
        let eg = small();
        let mut ex = Extraction::new(&eg);
        assert!(matches!(ex.check(&eg), Err(CheckError::MissingRoot(r)) if r == "F"));
        ex.choose(ClassIdx(0), NodeIdx(0));
        assert!(matches!(
            ex.check(&eg),
            Err(CheckError::MissingChild { .. })
        ));
        ex.choose(ClassIdx(1), NodeIdx(2));
        assert!(matches!(ex.check(&eg), Err(CheckError::Cycle(c)) if c == "X"));
        assert_eq!(ex.tree_cost(&eg), f64::INFINITY);
        assert_eq!(ex.dag_cost(&eg), 2.0);
        ex.choose(ClassIdx(1), NodeIdx(0));
        assert!(matches!(ex.check(&eg), Err(CheckError::WrongClass { .. })));
    }

    #[test]
    fn extraction_json_round_trip() {
        let eg = small();
        let mut ex = Extraction::new(&eg);
        ex.choose(ClassIdx(0), NodeIdx(0));
        ex.choose(ClassIdx(1), NodeIdx(1));
        let json = ex.to_json_string(&eg);
        assert_eq!(Extraction::from_json_str(&eg, &json).unwrap(), ex);
        assert!(matches!(
            Extraction::from_json_str(&eg, r#"{"F": "zzz"}"#),
            Err(Error::UnknownId { kind: "e-node", .. })
        ));
    }

    #[test]
    fn restrict_to_reachable() {
        let eg = small();
        let mut ex = Extraction::new(&eg);
        ex.choose(ClassIdx(1), NodeIdx(1));
        assert_eq!(ex.len(), 1);
        assert!(ex.restrict_to_reachable(&eg).is_empty());
    }
}
