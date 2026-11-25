//! Cyclic monotone circuits.
//!
//! A [`Circuit`] is a directed graph whose vertices are variables (inputs with a non-negative
//! cost), AND gates and OR gates, with one designated root AND gate. Edges point in the
//! direction of data flow: an edge `u -> v` makes `u` an input of `v`. The graph may contain
//! cycles, including self-loops, but no parallel edges.
//!
//! An *evaluation* assigns a boolean to every vertex; it is represented as a `&[bool]` indexed by
//! [`VertexId::index`], of length [`Circuit::id_bound`] (entries of removed vertices are
//! ignored). It is *valid* if every gate's value is its gate function applied to its inputs (an
//! AND of no inputs is true, an OR of no inputs is false), *satisfying* if the root is true, and
//! *acyclic* if the subgraph induced by the true vertices has no directed cycle (a self-loop
//! counts as a cycle). Its cost is the sum of the costs of the true variables.
//!
//! The circuit supports the mutations a simplifier needs (adding and removing vertices and
//! edges, merging vertices, fixing a vertex to false), and removed vertices are kept as
//! tombstones until [`Circuit::compact`] renumbers the live ones. Every vertex carries a
//! [`Provenance`] describing which vertices of the original circuit (as built by
//! [`crate::convert`]) it stands for.
//!
//! Adjacency lists are sorted vectors, so all iteration orders are deterministic.

use std::fmt;

use crate::egraph::{ClassIdx, NodeIdx};
use crate::error::{Error, Result};

/// Index of a vertex of a [`Circuit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VertexId(pub u32);

impl VertexId {
    /// The index as a `usize`, for indexing vectors.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for VertexId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// The kind of a circuit vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Gate {
    /// An input with a cost. Variables never have inputs.
    Variable,
    /// An AND gate.
    And,
    /// An OR gate.
    Or,
}

/// The original vertices a circuit vertex stands for.
///
/// The conversion from an e-graph creates, for each e-node `n`, a variable `x_n` and an AND gate
/// `∧_n`, and for each e-class `C` an OR gate `∨_C`. Simplification merges vertices whose values
/// agree in every relevant evaluation, and the merged vertex records the union of the
/// provenances. In particular, a variable's [`selects`](Self::selects) is the set of e-nodes it
/// selects when true, and its cost is the sum of their costs.
///
/// All lists are sorted and free of duplicates.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Provenance {
    selects: Vec<NodeIdx>,
    and_nodes: Vec<NodeIdx>,
    or_classes: Vec<ClassIdx>,
}

impl Provenance {
    /// Provenance of a vertex that stands for no original vertex (such as the root, or a gate
    /// introduced by a rewrite).
    pub fn none() -> Self {
        Self::default()
    }

    /// Provenance of the variable `x_n`.
    pub fn variable(n: NodeIdx) -> Self {
        Self {
            selects: vec![n],
            ..Self::default()
        }
    }

    /// Provenance of the AND gate `∧_n`.
    pub fn and_gate(n: NodeIdx) -> Self {
        Self {
            and_nodes: vec![n],
            ..Self::default()
        }
    }

    /// Provenance of the OR gate `∨_C`.
    pub fn or_gate(c: ClassIdx) -> Self {
        Self {
            or_classes: vec![c],
            ..Self::default()
        }
    }

    /// The e-nodes `n` whose variables `x_n` this vertex stands for: the e-nodes selected when
    /// the vertex is true. Non-empty only for variables.
    pub fn selects(&self) -> &[NodeIdx] {
        &self.selects
    }

    /// The e-nodes `n` whose AND gates `∧_n` this vertex stands for.
    pub fn and_nodes(&self) -> &[NodeIdx] {
        &self.and_nodes
    }

    /// The e-classes `C` whose OR gates `∨_C` this vertex stands for.
    pub fn or_classes(&self) -> &[ClassIdx] {
        &self.or_classes
    }

    /// Whether this vertex stands for no original vertex.
    pub fn is_empty(&self) -> bool {
        self.selects.is_empty() && self.and_nodes.is_empty() && self.or_classes.is_empty()
    }

    /// Adds everything in `other` to `self`.
    pub fn merge(&mut self, other: &Provenance) {
        merge_sorted(&mut self.selects, &other.selects);
        merge_sorted(&mut self.and_nodes, &other.and_nodes);
        merge_sorted(&mut self.or_classes, &other.or_classes);
    }
}

fn merge_sorted<T: Ord + Copy>(a: &mut Vec<T>, b: &[T]) {
    if b.is_empty() {
        return;
    }
    a.extend_from_slice(b);
    a.sort_unstable();
    a.dedup();
}

/// Inserts `x` into the sorted vector `v`; returns whether it was absent.
fn insert_sorted(v: &mut Vec<VertexId>, x: VertexId) -> bool {
    match v.binary_search(&x) {
        Ok(_) => false,
        Err(i) => {
            v.insert(i, x);
            true
        }
    }
}

/// Removes `x` from the sorted vector `v`; returns whether it was present.
fn remove_sorted(v: &mut Vec<VertexId>, x: VertexId) -> bool {
    match v.binary_search(&x) {
        Ok(i) => {
            v.remove(i);
            true
        }
        Err(_) => false,
    }
}

#[derive(Clone, Debug)]
struct VertexData {
    gate: Gate,
    alive: bool,
    cost: f64,
    inputs: Vec<VertexId>,
    outputs: Vec<VertexId>,
    provenance: Provenance,
}

/// Size statistics of a circuit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CircuitStats {
    /// Number of live vertices (including the root).
    pub vertices: usize,
    /// Number of edges (including self-loops).
    pub edges: usize,
    /// Number of variables.
    pub variables: usize,
    /// Number of AND gates (including the root).
    pub and_gates: usize,
    /// Number of OR gates.
    pub or_gates: usize,
    /// Number of self-loops.
    pub self_loops: usize,
}

impl fmt::Display for CircuitStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "|V| = {}, |E| = {} ({} variables, {} AND, {} OR, {} self-loops)",
            self.vertices,
            self.edges,
            self.variables,
            self.and_gates,
            self.or_gates,
            self.self_loops
        )
    }
}

/// A cyclic monotone circuit with a root AND gate. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct Circuit {
    vertices: Vec<VertexData>,
    root: VertexId,
    num_alive: usize,
    num_edges: usize,
}

impl Default for Circuit {
    fn default() -> Self {
        Self::new()
    }
}

impl Circuit {
    /// A circuit containing only the root AND gate (with no inputs).
    pub fn new() -> Self {
        let mut c = Self {
            vertices: Vec::new(),
            root: VertexId(0),
            num_alive: 0,
            num_edges: 0,
        };
        c.root = c.push(Gate::And, 0.0, Provenance::none());
        c
    }

    fn push(&mut self, gate: Gate, cost: f64, provenance: Provenance) -> VertexId {
        let id = VertexId(u32::try_from(self.vertices.len()).expect("too many circuit vertices"));
        self.vertices.push(VertexData {
            gate,
            alive: true,
            cost,
            inputs: Vec::new(),
            outputs: Vec::new(),
            provenance,
        });
        self.num_alive += 1;
        id
    }

    /// Adds a variable with the given cost (finite and non-negative).
    pub fn add_variable(&mut self, cost: f64, provenance: Provenance) -> VertexId {
        assert!(
            cost.is_finite() && cost >= 0.0,
            "variable cost must be finite and non-negative, got {cost}"
        );
        self.push(Gate::Variable, cost, provenance)
    }

    /// Adds an AND or OR gate with no edges.
    ///
    /// # Panics
    /// If `gate` is [`Gate::Variable`]; use [`add_variable`](Self::add_variable).
    pub fn add_gate(&mut self, gate: Gate, provenance: Provenance) -> VertexId {
        assert_ne!(gate, Gate::Variable, "use add_variable for variables");
        self.push(gate, 0.0, provenance)
    }

    /// The root AND gate.
    #[inline]
    pub fn root(&self) -> VertexId {
        self.root
    }

    /// One more than the largest vertex id ever allocated (live or removed). Use this to size
    /// vectors indexed by [`VertexId::index`], such as evaluations.
    #[inline]
    pub fn id_bound(&self) -> usize {
        self.vertices.len()
    }

    /// Whether `v` has not been removed.
    #[inline]
    pub fn is_alive(&self, v: VertexId) -> bool {
        self.vertices.get(v.index()).is_some_and(|d| d.alive)
    }

    /// The live vertices in increasing id order.
    pub fn vertices(&self) -> impl Iterator<Item = VertexId> + '_ {
        self.vertices
            .iter()
            .enumerate()
            .filter(|(_, d)| d.alive)
            .map(|(i, _)| VertexId(i as u32))
    }

    /// The live variables in increasing id order.
    pub fn variables(&self) -> impl Iterator<Item = VertexId> + '_ {
        self.vertices()
            .filter(|&v| self.vertices[v.index()].gate == Gate::Variable)
    }

    /// Number of live vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.num_alive
    }

    /// Number of edges (including self-loops).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    #[inline]
    fn data(&self, v: VertexId) -> &VertexData {
        let d = &self.vertices[v.index()];
        debug_assert!(d.alive, "{v} has been removed");
        d
    }

    /// The gate type of `v`.
    #[inline]
    pub fn gate(&self, v: VertexId) -> Gate {
        self.data(v).gate
    }

    /// The cost of `v`: its cost if it is a variable, otherwise 0.
    #[inline]
    pub fn cost(&self, v: VertexId) -> f64 {
        self.data(v).cost
    }

    /// The inputs of `v` (sources of edges into `v`), sorted. Contains `v` if it has a self-loop.
    #[inline]
    pub fn inputs(&self, v: VertexId) -> &[VertexId] {
        &self.data(v).inputs
    }

    /// The outputs of `v` (targets of edges out of `v`), sorted. Contains `v` if it has a
    /// self-loop.
    #[inline]
    pub fn outputs(&self, v: VertexId) -> &[VertexId] {
        &self.data(v).outputs
    }

    /// The provenance of `v`.
    #[inline]
    pub fn provenance(&self, v: VertexId) -> &Provenance {
        &self.data(v).provenance
    }

    /// Whether the edge `u -> v` exists.
    pub fn has_edge(&self, u: VertexId, v: VertexId) -> bool {
        self.data(u).outputs.binary_search(&v).is_ok()
    }

    /// Whether `v` has a self-loop.
    pub fn has_self_loop(&self, v: VertexId) -> bool {
        self.has_edge(v, v)
    }

    /// Adds the edge `u -> v` (`u == v` gives a self-loop). Returns whether it was new.
    ///
    /// # Panics
    /// In debug builds, if either vertex has been removed.
    pub fn add_edge(&mut self, u: VertexId, v: VertexId) -> bool {
        debug_assert!(self.is_alive(u) && self.is_alive(v));
        if insert_sorted(&mut self.vertices[u.index()].outputs, v) {
            insert_sorted(&mut self.vertices[v.index()].inputs, u);
            self.num_edges += 1;
            true
        } else {
            false
        }
    }

    /// Removes the edge `u -> v`. Returns whether it existed.
    pub fn remove_edge(&mut self, u: VertexId, v: VertexId) -> bool {
        if remove_sorted(&mut self.vertices[u.index()].outputs, v) {
            remove_sorted(&mut self.vertices[v.index()].inputs, u);
            self.num_edges -= 1;
            true
        } else {
            false
        }
    }

    /// Removes `v` and all its edges. Its id is not reused.
    ///
    /// # Panics
    /// If `v` is the root or has already been removed.
    pub fn remove_vertex(&mut self, v: VertexId) {
        assert_ne!(v, self.root, "the root cannot be removed");
        assert!(self.is_alive(v), "{v} has already been removed");
        let d = &mut self.vertices[v.index()];
        let inputs = std::mem::take(&mut d.inputs);
        let outputs = std::mem::take(&mut d.outputs);
        d.alive = false;
        for &w in &inputs {
            if w != v {
                remove_sorted(&mut self.vertices[w.index()].outputs, v);
            }
        }
        for &w in &outputs {
            if w != v {
                remove_sorted(&mut self.vertices[w.index()].inputs, v);
            }
        }
        let self_loop = inputs.binary_search(&v).is_ok();
        self.num_edges -= inputs.len() + outputs.len() - usize::from(self_loop);
        self.num_alive -= 1;
    }

    /// Merges `gone` into `keep`: every edge incident to `gone` is redirected to `keep`, and
    /// `gone` is removed. An edge between the two (in either direction), or a self-loop on
    /// `gone`, becomes a self-loop on `keep`; parallel edges collapse. `keep` keeps its gate
    /// type, gains `gone`'s provenance, and, if both are variables, gains `gone`'s cost.
    ///
    /// Use [`contract_edge`](Self::contract_edge) to merge along an edge without creating a
    /// self-loop from that edge.
    ///
    /// # Panics
    /// If `keep == gone`, either has been removed, `gone` is the root, or `gone` is a variable
    /// but `keep` is not.
    pub fn merge_vertex(&mut self, keep: VertexId, gone: VertexId) {
        assert_ne!(keep, gone, "cannot merge a vertex into itself");
        assert!(self.is_alive(keep) && self.is_alive(gone));
        assert_ne!(gone, self.root, "the root cannot be merged away");
        let gone_gate = self.vertices[gone.index()].gate;
        let keep_gate = self.vertices[keep.index()].gate;
        assert!(
            gone_gate != Gate::Variable || keep_gate == Gate::Variable,
            "a variable can only be merged into another variable"
        );

        let d = &mut self.vertices[gone.index()];
        let inputs = std::mem::take(&mut d.inputs);
        let outputs = std::mem::take(&mut d.outputs);
        let provenance = std::mem::take(&mut d.provenance);
        let cost = d.cost;
        d.alive = false;
        let self_loop = inputs.binary_search(&gone).is_ok();
        self.num_edges -= inputs.len() + outputs.len() - usize::from(self_loop);
        self.num_alive -= 1;

        let redirect = |w: VertexId| if w == gone { keep } else { w };
        for &w in &inputs {
            if w != gone {
                remove_sorted(&mut self.vertices[w.index()].outputs, gone);
            }
        }
        for &w in &outputs {
            if w != gone {
                remove_sorted(&mut self.vertices[w.index()].inputs, gone);
            }
        }
        for &w in &inputs {
            self.add_edge(redirect(w), keep);
        }
        for &w in &outputs {
            self.add_edge(keep, redirect(w));
        }

        let k = &mut self.vertices[keep.index()];
        k.provenance.merge(&provenance);
        if gone_gate == Gate::Variable {
            k.cost += cost;
        }
    }

    /// Contracts the edge `from -> to`: removes that edge, then merges the endpoint that is not
    /// `keep` into `keep` (see [`merge_vertex`](Self::merge_vertex)). A reverse edge
    /// `to -> from`, if present, becomes a self-loop on `keep`.
    ///
    /// # Panics
    /// If the edge does not exist, `keep` is not one of its endpoints, or the merge panics.
    pub fn contract_edge(&mut self, from: VertexId, to: VertexId, keep: VertexId) {
        assert_ne!(from, to, "cannot contract a self-loop");
        assert!(keep == from || keep == to, "keep must be an endpoint");
        assert!(
            self.remove_edge(from, to),
            "edge {from} -> {to} does not exist"
        );
        let gone = if keep == from { to } else { from };
        self.merge_vertex(keep, gone);
    }

    /// Fixes `v` to the constant false and propagates: AND gates with a false input become
    /// false, as do OR gates all of whose inputs are false; every vertex found false is removed
    /// (so other OR gates simply lose those inputs). Returns the removed vertices, sorted.
    ///
    /// The caller is responsible for `v` being false in every evaluation of interest (for
    /// example, in every valid acyclic evaluation).
    ///
    /// # Errors
    /// [`Error::Unsatisfiable`] if the root would become false. The circuit is then unchanged.
    pub fn fix_false(&mut self, v: VertexId) -> Result<Vec<VertexId>> {
        assert!(self.is_alive(v), "{v} has been removed");
        let mut is_false = vec![false; self.id_bound()];
        let mut found = vec![v];
        is_false[v.index()] = true;
        let mut i = 0;
        while i < found.len() {
            let x = found[i];
            i += 1;
            if x == self.root {
                return Err(Error::Unsatisfiable);
            }
            for &w in &self.vertices[x.index()].outputs {
                if is_false[w.index()] {
                    continue;
                }
                let d = &self.vertices[w.index()];
                let becomes_false = match d.gate {
                    Gate::And => true,
                    Gate::Or => d.inputs.iter().all(|u| is_false[u.index()]),
                    Gate::Variable => unreachable!("variables have no inputs"),
                };
                if becomes_false {
                    is_false[w.index()] = true;
                    found.push(w);
                }
            }
        }
        found.sort_unstable();
        for &x in &found {
            self.remove_vertex(x);
        }
        Ok(found)
    }

    /// Removes the tombstones of removed vertices and renumbers the live vertices densely,
    /// preserving their relative order (so the root, which is never removed, keeps the
    /// smallest id among the live vertices). Returns the map from old ids to new ids (`None`
    /// for removed vertices). Provenance moves with each vertex.
    pub fn compact(&mut self) -> Vec<Option<VertexId>> {
        let mut map = vec![None; self.id_bound()];
        let mut next = 0u32;
        for (i, d) in self.vertices.iter().enumerate() {
            if d.alive {
                map[i] = Some(VertexId(next));
                next += 1;
            }
        }
        let old = std::mem::take(&mut self.vertices);
        let renumber = |list: Vec<VertexId>| -> Vec<VertexId> {
            // Renumbering is monotone, so sorted lists stay sorted.
            list.into_iter().map(|w| map[w.index()].unwrap()).collect()
        };
        self.vertices = old
            .into_iter()
            .filter(|d| d.alive)
            .map(|d| VertexData {
                inputs: renumber(d.inputs),
                outputs: renumber(d.outputs),
                ..d
            })
            .collect();
        self.root = map[self.root.index()].unwrap();
        map
    }

    /// Size statistics.
    pub fn stats(&self) -> CircuitStats {
        let mut s = CircuitStats {
            vertices: self.num_alive,
            edges: self.num_edges,
            ..CircuitStats::default()
        };
        for v in self.vertices() {
            match self.gate(v) {
                Gate::Variable => s.variables += 1,
                Gate::And => s.and_gates += 1,
                Gate::Or => s.or_gates += 1,
            }
            if self.has_self_loop(v) {
                s.self_loops += 1;
            }
        }
        s
    }

    /// The edges of the underlying undirected simple graph: each pair `(a, b)` with `a < b` that
    /// is joined by an edge in at least one direction, exactly once. Self-loops are skipped.
    pub fn undirected_edges(&self) -> impl Iterator<Item = (VertexId, VertexId)> + '_ {
        self.vertices().flat_map(move |u| {
            self.outputs(u).iter().filter_map(move |&w| {
                if w == u || (w < u && self.has_edge(w, u)) {
                    None
                } else {
                    Some((u.min(w), u.max(w)))
                }
            })
        })
    }

    /// Checks internal invariants: sorted, symmetric adjacency between live vertices; variables
    /// have no inputs and a finite non-negative cost, gates have cost 0; the root is a live AND
    /// gate with no outputs; and the cached counts are right. Cheap enough for debug assertions.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let mut edges = 0;
        let mut alive = 0;
        for (i, d) in self.vertices.iter().enumerate() {
            let v = VertexId(i as u32);
            if !d.alive {
                if !d.inputs.is_empty() || !d.outputs.is_empty() {
                    return Err(format!("removed vertex {v} still has edges"));
                }
                continue;
            }
            alive += 1;
            edges += d.outputs.len();
            for list in [&d.inputs, &d.outputs] {
                if !list.windows(2).all(|w| w[0] < w[1]) {
                    return Err(format!("adjacency of {v} is not sorted and distinct"));
                }
            }
            for &w in &d.outputs {
                if !self.is_alive(w) {
                    return Err(format!("edge {v} -> {w} into a removed vertex"));
                }
                if self.vertices[w.index()].inputs.binary_search(&v).is_err() {
                    return Err(format!("edge {v} -> {w} missing from inputs of {w}"));
                }
            }
            for &w in &d.inputs {
                if !self.is_alive(w) {
                    return Err(format!("edge {w} -> {v} from a removed vertex"));
                }
                if self.vertices[w.index()].outputs.binary_search(&v).is_err() {
                    return Err(format!("edge {w} -> {v} missing from outputs of {w}"));
                }
            }
            match d.gate {
                Gate::Variable => {
                    if !d.inputs.is_empty() {
                        return Err(format!("variable {v} has inputs"));
                    }
                    if !(d.cost.is_finite() && d.cost >= 0.0) {
                        return Err(format!("variable {v} has invalid cost {}", d.cost));
                    }
                }
                Gate::And | Gate::Or => {
                    if d.cost != 0.0 {
                        return Err(format!("gate {v} has nonzero cost"));
                    }
                }
            }
        }
        if !self.is_alive(self.root) || self.vertices[self.root.index()].gate != Gate::And {
            return Err("the root is not a live AND gate".to_owned());
        }
        if !self.vertices[self.root.index()].outputs.is_empty() {
            return Err("the root has outputs".to_owned());
        }
        if edges != self.num_edges {
            return Err(format!("edge count {} != actual {edges}", self.num_edges));
        }
        if alive != self.num_alive {
            return Err(format!("vertex count {} != actual {alive}", self.num_alive));
        }
        Ok(())
    }

    /// The least valid evaluation in which the variables have the values in `variables`
    /// (indexed by vertex id; entries of non-variables are ignored).
    ///
    /// Gates are evaluated monotonically from all-false to the least fixpoint. If any valid
    /// acyclic evaluation agrees with `variables` on the variables, it is this one: every valid
    /// evaluation is a fixpoint above the least one, and an acyclic evaluation is determined by
    /// its variables (by induction along a topological order of its true vertices).
    pub fn least_fixpoint(&self, variables: &[bool]) -> Vec<bool> {
        let n = self.id_bound();
        assert_eq!(variables.len(), n, "evaluation has the wrong length");
        let mut value = vec![false; n];
        // For AND gates: the number of inputs not yet known to be true.
        let mut missing = vec![0usize; n];
        let mut queue = Vec::new();
        for v in self.vertices() {
            let d = &self.vertices[v.index()];
            let starts_true = match d.gate {
                Gate::Variable => variables[v.index()],
                Gate::And => {
                    missing[v.index()] = d.inputs.len();
                    d.inputs.is_empty()
                }
                Gate::Or => false,
            };
            if starts_true {
                value[v.index()] = true;
                queue.push(v);
            }
        }
        while let Some(u) = queue.pop() {
            for &w in self.outputs(u) {
                if value[w.index()] {
                    continue;
                }
                let becomes_true = match self.gate(w) {
                    Gate::And => {
                        missing[w.index()] -= 1;
                        missing[w.index()] == 0
                    }
                    Gate::Or => true,
                    Gate::Variable => unreachable!("variables have no inputs"),
                };
                if becomes_true {
                    value[w.index()] = true;
                    queue.push(w);
                }
            }
        }
        value
    }

    /// Whether `eval` is a valid evaluation (see the [module docs](self)).
    pub fn is_valid_evaluation(&self, eval: &[bool]) -> bool {
        assert_eq!(
            eval.len(),
            self.id_bound(),
            "evaluation has the wrong length"
        );
        self.vertices().all(|v| {
            let mut inputs = self.inputs(v).iter().map(|u| eval[u.index()]);
            match self.gate(v) {
                Gate::Variable => true,
                Gate::And => eval[v.index()] == inputs.all(|b| b),
                Gate::Or => eval[v.index()] == inputs.any(|b| b),
            }
        })
    }

    /// Whether the subgraph induced by the true vertices of `eval` is acyclic (self-loops count
    /// as cycles).
    pub fn is_acyclic_evaluation(&self, eval: &[bool]) -> bool {
        assert_eq!(
            eval.len(),
            self.id_bound(),
            "evaluation has the wrong length"
        );
        // Kahn's algorithm on the true vertices.
        let mut indegree = vec![0usize; self.id_bound()];
        let mut stack = Vec::new();
        let mut num_true = 0;
        for v in self.vertices().filter(|v| eval[v.index()]) {
            num_true += 1;
            let d = self.inputs(v).iter().filter(|u| eval[u.index()]).count();
            indegree[v.index()] = d;
            if d == 0 {
                stack.push(v);
            }
        }
        let mut removed = 0;
        while let Some(u) = stack.pop() {
            removed += 1;
            for &w in self.outputs(u) {
                if eval[w.index()] && w != u {
                    indegree[w.index()] -= 1;
                    if indegree[w.index()] == 0 {
                        stack.push(w);
                    }
                }
            }
        }
        removed == num_true
    }

    /// The cost of `eval`: the sum of the costs of its true variables.
    pub fn evaluation_cost(&self, eval: &[bool]) -> f64 {
        self.variables()
            .filter(|v| eval[v.index()])
            .map(|v| self.cost(v))
            .sum()
    }

    /// The e-nodes selected by `eval`: the union of [`Provenance::selects`] over its true
    /// variables, sorted.
    pub fn selected_nodes(&self, eval: &[bool]) -> Vec<NodeIdx> {
        let mut nodes: Vec<NodeIdx> = self
            .variables()
            .filter(|v| eval[v.index()])
            .flat_map(|v| self.provenance(v).selects().iter().copied())
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// root <- a (OR) <- b (AND) <- x (var); plus b -> a's sibling c (OR) and c -> b.
    fn sample() -> (Circuit, [VertexId; 4]) {
        let mut c = Circuit::new();
        let a = c.add_gate(Gate::Or, Provenance::or_gate(ClassIdx(0)));
        let b = c.add_gate(Gate::And, Provenance::and_gate(NodeIdx(0)));
        let x = c.add_variable(2.0, Provenance::variable(NodeIdx(0)));
        let o = c.add_gate(Gate::Or, Provenance::or_gate(ClassIdx(1)));
        c.add_edge(a, c.root());
        c.add_edge(b, a);
        c.add_edge(x, b);
        c.add_edge(b, o);
        c.add_edge(o, b);
        (c, [a, b, x, o])
    }

    #[test]
    fn edges_and_stats() {
        let (mut c, [a, b, x, o]) = sample();
        c.validate().unwrap();
        assert_eq!(c.num_edges(), 5);
        assert!(!c.add_edge(b, a));
        assert_eq!(c.inputs(b), &[x, o]);
        let s = c.stats();
        assert_eq!(
            (s.vertices, s.variables, s.and_gates, s.or_gates),
            (5, 1, 2, 2)
        );
        let und: Vec<_> = c.undirected_edges().collect();
        assert_eq!(und, vec![(c.root(), a), (a, b), (b, o), (b, x)]);
        assert!(c.remove_edge(o, b));
        assert!(!c.remove_edge(o, b));
        c.validate().unwrap();
    }

    #[test]
    fn contraction_keeps_self_loops() {
        let (mut c, [_, b, _, o]) = sample();
        // b -> o and o -> b: contracting b -> o leaves a self-loop on b.
        c.contract_edge(b, o, b);
        c.validate().unwrap();
        assert!(c.has_self_loop(b));
        assert!(!c.is_alive(o));
        assert_eq!(c.provenance(b).or_classes(), &[ClassIdx(1)]);
        assert_eq!(c.stats().self_loops, 1);
        assert_eq!(c.num_edges(), 4);
    }

    #[test]
    fn merging_variables_adds_costs() {
        let (mut c, [_, b, x, _]) = sample();
        let y = c.add_variable(3.5, Provenance::variable(NodeIdx(7)));
        c.add_edge(y, b);
        c.merge_vertex(x, y);
        c.validate().unwrap();
        assert_eq!(c.cost(x), 5.5);
        assert_eq!(c.provenance(x).selects(), &[NodeIdx(0), NodeIdx(7)]);
        assert_eq!(c.outputs(x), &[b]);
    }

    #[test]
    fn fix_false_propagates() {
        let (mut c, [a, b, x, o]) = sample();
        // x false => b false => a (only input b) false => root false.
        assert!(matches!(c.fix_false(x), Err(Error::Unsatisfiable)));
        c.validate().unwrap();
        assert_eq!(c.num_vertices(), 5);
        // Give `a` another input; now only x, b and o go.
        let y = c.add_variable(1.0, Provenance::none());
        c.add_edge(y, a);
        assert_eq!(c.fix_false(x).unwrap(), vec![b, x, o]);
        c.validate().unwrap();
        assert_eq!(c.inputs(a), &[y]);
    }

    #[test]
    fn compact_renumbers() {
        let (mut c, [a, b, x, o]) = sample();
        c.remove_vertex(a);
        let map = c.compact();
        c.validate().unwrap();
        assert_eq!(map[a.index()], None);
        assert_eq!(map[b.index()], Some(VertexId(1)));
        assert_eq!(map[o.index()], Some(VertexId(3)));
        assert_eq!(c.id_bound(), 4);
        assert_eq!(c.provenance(VertexId(2)).selects(), &[NodeIdx(0)]);
        assert_eq!(
            c.inputs(VertexId(1)),
            &[map[x.index()].unwrap(), VertexId(3)]
        );
    }

    #[test]
    fn evaluations() {
        let (c, [_, _, x, _]) = sample();
        let mut vars = vec![false; c.id_bound()];
        vars[x.index()] = true;
        // b needs o, which needs b: the least fixpoint keeps both false.
        let eval = c.least_fixpoint(&vars);
        assert!(eval.iter().enumerate().all(|(i, &t)| t == (i == x.index())));
        assert!(c.is_valid_evaluation(&eval));
        assert!(c.is_acyclic_evaluation(&eval));
        let all = vec![true; c.id_bound()];
        assert!(c.is_valid_evaluation(&all));
        assert!(!c.is_acyclic_evaluation(&all));
        assert_eq!(c.evaluation_cost(&all), 2.0);
        assert_eq!(c.selected_nodes(&all), vec![NodeIdx(0)]);
    }
}
