//! Strongly connected components of a circuit.
//!
//! A vertex is *cyclic* if it lies on a directed cycle: its strongly connected component (SCC)
//! has more than one vertex, or it has a self-loop. Any path between two vertices of one SCC
//! stays inside that SCC, so acyclicity only has to be tracked between cyclic vertices of the
//! same SCC, along edges inside it.

use crate::circuit::{Circuit, VertexId};

/// Index of a strongly connected component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SccId(pub u32);

impl SccId {
    /// The index as a `usize`, for indexing vectors.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Summary statistics of the SCCs of a circuit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct SccStats {
    /// Number of SCCs.
    pub components: usize,
    /// Number of cyclic SCCs (more than one vertex, or a self-loop).
    pub nontrivial: usize,
    /// Number of vertices in the largest SCC.
    pub largest: usize,
    /// Number of cyclic vertices.
    pub cyclic_vertices: usize,
}

const NONE: u32 = u32::MAX;

/// The strongly connected components of a circuit's live vertices.
///
/// Components are numbered in the order Tarjan's algorithm completes them, which is a reverse
/// topological order of the condensation: for every edge `u -> v` between different
/// components, `component(u) > component(v)`.
#[derive(Clone, Debug)]
pub struct Sccs {
    component: Vec<u32>,
    cyclic: Vec<bool>,
    offsets: Vec<usize>,
    members: Vec<VertexId>,
}

impl Sccs {
    /// Computes the SCCs of `circuit` with an iterative version of Tarjan's algorithm.
    pub fn new(circuit: &Circuit) -> Self {
        let n = circuit.id_bound();
        let mut index = vec![NONE; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut component = vec![NONE; n];
        let mut stack: Vec<VertexId> = Vec::new();
        let mut members: Vec<VertexId> = Vec::new();
        let mut offsets = vec![0usize];
        let mut cyclic = Vec::new();
        let mut next_index = 0u32;
        // DFS call stack: (vertex, position in its output list).
        let mut call: Vec<(VertexId, usize)> = Vec::new();

        for start in circuit.vertices() {
            if index[start.index()] != NONE {
                continue;
            }
            call.push((start, 0));
            while let Some(&mut (v, ref mut pos)) = call.last_mut() {
                if *pos == 0 && index[v.index()] == NONE {
                    index[v.index()] = next_index;
                    lowlink[v.index()] = next_index;
                    next_index += 1;
                    stack.push(v);
                    on_stack[v.index()] = true;
                }
                let outputs = circuit.outputs(v);
                if let Some(&w) = outputs.get(*pos) {
                    *pos += 1;
                    if index[w.index()] == NONE {
                        call.push((w, 0));
                    } else if on_stack[w.index()] {
                        lowlink[v.index()] = lowlink[v.index()].min(index[w.index()]);
                    }
                    continue;
                }
                // All outputs done.
                call.pop();
                if let Some(&(parent, _)) = call.last() {
                    lowlink[parent.index()] = lowlink[parent.index()].min(lowlink[v.index()]);
                }
                if lowlink[v.index()] == index[v.index()] {
                    let id = cyclic.len() as u32;
                    let first = members.len();
                    loop {
                        let w = stack.pop().expect("Tarjan stack underflow");
                        on_stack[w.index()] = false;
                        component[w.index()] = id;
                        members.push(w);
                        if w == v {
                            break;
                        }
                    }
                    members[first..].sort_unstable();
                    let size = members.len() - first;
                    cyclic.push(size > 1 || circuit.has_self_loop(v));
                    offsets.push(members.len());
                }
            }
        }
        Self {
            component,
            cyclic,
            offsets,
            members,
        }
    }

    /// The number of SCCs.
    pub fn num_components(&self) -> usize {
        self.cyclic.len()
    }

    /// The SCC of the live vertex `v`.
    #[inline]
    pub fn component(&self, v: VertexId) -> SccId {
        let c = self.component[v.index()];
        debug_assert_ne!(c, NONE, "{v} is not a live vertex");
        SccId(c)
    }

    /// The vertices of SCC `c`, sorted.
    pub fn members(&self, c: SccId) -> &[VertexId] {
        &self.members[self.offsets[c.index()]..self.offsets[c.index() + 1]]
    }

    /// The number of vertices in SCC `c`.
    pub fn size(&self, c: SccId) -> usize {
        self.offsets[c.index() + 1] - self.offsets[c.index()]
    }

    /// Whether SCC `c` contains a directed cycle (more than one vertex, or a self-loop).
    pub fn is_component_cyclic(&self, c: SccId) -> bool {
        self.cyclic[c.index()]
    }

    /// Whether `v` lies on a directed cycle.
    #[inline]
    pub fn is_cyclic(&self, v: VertexId) -> bool {
        self.cyclic[self.component(v).index()]
    }

    /// Whether `u` and `v` are in the same SCC.
    #[inline]
    pub fn same_component(&self, u: VertexId, v: VertexId) -> bool {
        self.component(u) == self.component(v)
    }

    /// Summary statistics.
    pub fn stats(&self) -> SccStats {
        let mut s = SccStats {
            components: self.num_components(),
            ..SccStats::default()
        };
        for c in 0..self.num_components() {
            let c = SccId(c as u32);
            s.largest = s.largest.max(self.size(c));
            if self.is_component_cyclic(c) {
                s.nontrivial += 1;
                s.cyclic_vertices += self.size(c);
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::{Gate, Provenance};

    #[test]
    fn components_and_cycles() {
        let mut c = Circuit::new();
        let v: Vec<VertexId> = (0..5)
            .map(|_| c.add_gate(Gate::Or, Provenance::none()))
            .collect();
        // v0 -> v1 -> v2 -> v0 (cycle), v2 -> v3, v4 self-loop, v3 -> root.
        c.add_edge(v[0], v[1]);
        c.add_edge(v[1], v[2]);
        c.add_edge(v[2], v[0]);
        c.add_edge(v[2], v[3]);
        c.add_edge(v[4], v[4]);
        c.add_edge(v[3], c.root());
        let s = Sccs::new(&c);
        assert_eq!(s.num_components(), 4);
        assert!(s.same_component(v[0], v[2]));
        assert!(s.is_cyclic(v[1]));
        assert!(!s.is_cyclic(v[3]));
        assert!(!s.is_cyclic(c.root()));
        assert!(s.is_cyclic(v[4]));
        assert_eq!(s.members(s.component(v[1])), &v[0..3]);
        // Reverse topological numbering.
        for u in c.vertices() {
            for &w in c.outputs(u) {
                assert!(s.component(u) >= s.component(w));
            }
        }
        let st = s.stats();
        assert_eq!(
            (st.components, st.nontrivial, st.largest, st.cyclic_vertices),
            (4, 2, 3, 4)
        );
    }
}
