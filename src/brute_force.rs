//! Exact exhaustive solvers for tiny instances.
//!
//! These are reference oracles for testing, written for obvious correctness rather than speed.
//! They refuse instances that are too large with [`Error::TooLarge`].
//!
//! - [`solve_egraph`] searches over extractions of an e-graph directly.
//! - [`solve_circuit`] enumerates assignments of a circuit's variables: the minimum cost of a
//!   valid, satisfying, acyclic evaluation (*validOPT*).
//! - [`solve_circuit_justification`]: the minimum cost of an acyclic justification
//!   (*justOPT*).
//!
//! On the circuit of an e-graph (see [`crate::convert`]) all three give the same optimum. On an
//! arbitrary circuit (for example a simplified one) justOPT can be smaller than validOPT, and
//! simplification preserves both only in combination (see `docs/simplification.md`).
//!
//! For cyclic-allowed extraction (no acyclicity requirement, as in the setting of Goharshady,
//! Lam and Parreaux, OOPSLA 2024) there are two more:
//!
//! - [`solve_egraph_allow_cycles`] searches over possibly cyclic extractions;
//! - [`solve_circuit_allow_cycles`] enumerates variable assignments and keeps the root in the
//!   greatest fixpoint of "supported" vertices ([`greatest_supported`]).

use crate::circuit::{Circuit, Gate};
use crate::egraph::{ClassIdx, EGraph, Extraction};
use crate::error::{Error, Result};

/// The largest number of search steps [`solve_egraph`] takes before giving up.
pub const MAX_EGRAPH_STEPS: u64 = 1 << 24;

/// The largest number of variables [`solve_circuit`] accepts.
pub const MAX_CIRCUIT_VARIABLES: usize = 20;

/// An optimal extraction found by [`solve_egraph`].
#[derive(Clone, Debug)]
pub struct EGraphSolution {
    /// The optimal DAG cost.
    pub cost: f64,
    /// An optimal extraction. Its domain is exactly the e-classes reachable from the roots.
    pub extraction: Extraction,
}

/// An optimal evaluation found by [`solve_circuit`].
#[derive(Clone, Debug)]
pub struct CircuitSolution {
    /// The optimal cost.
    pub cost: f64,
    /// An optimal valid, satisfying, acyclic evaluation, indexed by vertex id.
    pub evaluation: Vec<bool>,
}

/// Finds a minimum-DAG-cost acyclic extraction by exhaustive search, or `None` if there is no
/// acyclic extraction.
///
/// The search enumerates every extraction whose domain is closed under children and reachable
/// from the roots: starting from the roots, it repeatedly takes a needed e-class without a
/// choice and branches over its e-nodes. Every acyclic extraction restricts to one of these
/// with no larger DAG cost, so the minimum over the acyclic ones is optimal. Branches whose
/// partial cost already reaches the best cost found are cut (costs are non-negative).
///
/// # Errors
/// [`Error::TooLarge`] after [`MAX_EGRAPH_STEPS`] search steps.
pub fn solve_egraph(egraph: &EGraph) -> Result<Option<EGraphSolution>> {
    search_egraph(egraph, false)
}

/// Finds a minimum-DAG-cost extraction that may be cyclic. Every e-class has an e-node, so one
/// always exists and the result is always `Some`; the `Option` mirrors [`solve_egraph`].
///
/// The search is that of [`solve_egraph`] without the acyclicity check: every extraction whose
/// domain is closed under children and reachable from the roots is a candidate. The result
/// passes [`Extraction::check_allow_cycles`], and its cost is the optimum of the cyclic-allowed
/// extraction problem.
///
/// # Errors
/// [`Error::TooLarge`] after [`MAX_EGRAPH_STEPS`] search steps.
pub fn solve_egraph_allow_cycles(egraph: &EGraph) -> Result<Option<EGraphSolution>> {
    search_egraph(egraph, true)
}

fn search_egraph(egraph: &EGraph, allow_cycles: bool) -> Result<Option<EGraphSolution>> {
    let mut search = EGraphSearch {
        egraph,
        choice: Extraction::new(egraph),
        best: None,
        steps: 0,
        allow_cycles,
    };
    search.run(egraph.roots().to_vec(), 0.0)?;
    Ok(search.best)
}

struct EGraphSearch<'a> {
    egraph: &'a EGraph,
    choice: Extraction,
    best: Option<EGraphSolution>,
    steps: u64,
    allow_cycles: bool,
}

impl EGraphSearch<'_> {
    /// `pending`: e-classes that are needed; those without a choice still have to be decided.
    fn run(&mut self, mut pending: Vec<ClassIdx>, cost: f64) -> Result<()> {
        self.steps += 1;
        if self.steps > MAX_EGRAPH_STEPS {
            return Err(Error::TooLarge(format!(
                "e-graph search exceeded {MAX_EGRAPH_STEPS} steps"
            )));
        }
        if self.best.as_ref().is_some_and(|b| cost >= b.cost) {
            return Ok(());
        }
        while pending
            .last()
            .is_some_and(|&c| self.choice.get(c).is_some())
        {
            pending.pop();
        }
        let Some(&class) = pending.last() else {
            // The domain is closed; keep it if acyclic (or if cycles are allowed).
            if self.allow_cycles || self.choice.check(self.egraph).is_ok() {
                self.best = Some(EGraphSolution {
                    cost,
                    extraction: self.choice.clone(),
                });
            }
            return Ok(());
        };
        for &n in self.egraph.class(class).nodes() {
            self.choice.choose(class, n);
            let mut next = pending.clone();
            next.extend(
                self.egraph
                    .node(n)
                    .child_classes()
                    .iter()
                    .filter(|c| self.choice.get(**c).is_none()),
            );
            self.run(next, cost + self.egraph.node(n).cost())?;
            self.choice.unchoose(class);
        }
        Ok(())
    }
}

/// Finds a minimum-cost valid, satisfying, acyclic evaluation of `circuit` by enumerating all
/// assignments of its variables, or `None` if there is none.
///
/// For each assignment the only candidate is the least fixpoint
/// ([`Circuit::least_fixpoint`]): any valid acyclic evaluation with those variable values equals
/// it. The assignment is accepted if the root is true and the evaluation is acyclic.
///
/// # Errors
/// [`Error::TooLarge`] if the circuit has more than [`MAX_CIRCUIT_VARIABLES`] variables.
pub fn solve_circuit(circuit: &Circuit) -> Result<Option<CircuitSolution>> {
    let vars: Vec<_> = circuit.variables().collect();
    if vars.len() > MAX_CIRCUIT_VARIABLES {
        return Err(Error::TooLarge(format!(
            "{} variables (at most {MAX_CIRCUIT_VARIABLES})",
            vars.len()
        )));
    }
    let mut best: Option<CircuitSolution> = None;
    let mut assignment = vec![false; circuit.id_bound()];
    for mask in 0u64..(1u64 << vars.len()) {
        let cost: f64 = vars
            .iter()
            .enumerate()
            .filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, &v)| circuit.cost(v))
            .sum();
        if best.as_ref().is_some_and(|b| cost >= b.cost) {
            continue;
        }
        for (i, &v) in vars.iter().enumerate() {
            assignment[v.index()] = mask >> i & 1 == 1;
        }
        let eval = circuit.least_fixpoint(&assignment);
        if eval[circuit.root().index()] && circuit.is_acyclic_evaluation(&eval) {
            best = Some(CircuitSolution {
                cost,
                evaluation: eval,
            });
        }
    }
    Ok(best)
}

/// An optimal solution found by [`solve_circuit_justification`] or
/// [`solve_circuit_allow_cycles`].
#[derive(Clone, Debug)]
pub struct FixpointSolution {
    /// The optimal cost.
    pub cost: f64,
    /// The optimal assignment of the variables, indexed by vertex id (entries of other vertices
    /// are false).
    pub variables: Vec<bool>,
    /// The true vertices: the least fixpoint ([`solve_circuit_justification`]) or the greatest
    /// supported set ([`solve_circuit_allow_cycles`]) of that assignment. The root is true.
    pub vertices: Vec<bool>,
}

/// Finds the minimum cost of an acyclic *justification* of `circuit` (*justOPT*), or `None` if
/// there is none.
///
/// A justification is a set `J` of true vertices containing the root, in which every AND gate
/// has all its inputs in `J` and every OR gate has a chosen *witness* input in `J`, such that
/// the graph of these input edges (all inputs of true AND gates, the witness of each true OR
/// gate) is acyclic. Unlike a valid evaluation, a false gate may have true inputs, and only the
/// witness edges, not all edges between true vertices, must be acyclic.
///
/// For a fixed set `S` of true variables, an acyclic justification with variables in `S`
/// exists iff the root is in the least fixpoint ([`Circuit::least_fixpoint`]) of `S`: a
/// least-fixpoint derivation is well-founded (each vertex becomes true after the inputs that
/// justify it), so it is an acyclic justification; conversely, the vertices of an acyclic
/// justification can be added to the fixpoint in a topological order of its witness graph. So
/// justOPT is the minimum cost of an `S` whose least fixpoint contains the root. This differs
/// from [`solve_circuit`] only in not requiring the least fixpoint to be acyclic.
///
/// # Errors
/// [`Error::TooLarge`] if the circuit has more than [`MAX_CIRCUIT_VARIABLES`] variables.
pub fn solve_circuit_justification(circuit: &Circuit) -> Result<Option<FixpointSolution>> {
    min_over_assignments(circuit, |assignment| {
        let eval = circuit.least_fixpoint(assignment);
        eval[circuit.root().index()].then_some(eval)
    })
}

/// Finds the minimum cost of a *cyclic justification* of `circuit`: a set `T` of true vertices
/// containing the root in which every AND gate has all its inputs in `T` and every OR gate has
/// at least one input in `T`, with no acyclicity requirement. Returns `None` if there is none.
///
/// For a fixed set `S` of true variables, such a `T` exists iff the root is in the greatest
/// fixpoint of "supported" vertices ([`greatest_supported`]): the union of all such `T` (with
/// variables in `S`) is again one, and it is the greatest fixpoint. On the circuit of an
/// e-graph this is the optimum of cyclic-allowed extraction ([`solve_egraph_allow_cycles`]).
///
/// # Errors
/// [`Error::TooLarge`] if the circuit has more than [`MAX_CIRCUIT_VARIABLES`] variables.
pub fn solve_circuit_allow_cycles(circuit: &Circuit) -> Result<Option<FixpointSolution>> {
    min_over_assignments(circuit, |assignment| {
        let support = greatest_supported(circuit, assignment);
        support[circuit.root().index()].then_some(support)
    })
}

/// The greatest set of *supported* vertices given the variable values in `variables` (indexed
/// by vertex id; entries of non-variables are ignored): start with every gate and every true
/// variable, and repeatedly drop AND gates with a dropped input and OR gates all of whose inputs
/// are dropped. An OR gate with a self-loop supports itself.
///
/// Every set `T` closed in the sense of [`solve_circuit_allow_cycles`] whose variables are true
/// in `variables` is contained in the result, and the result is itself such a set (apart from
/// containing the root).
pub fn greatest_supported(circuit: &Circuit, variables: &[bool]) -> Vec<bool> {
    let n = circuit.id_bound();
    assert_eq!(variables.len(), n, "assignment has the wrong length");
    let mut value = vec![false; n];
    // For OR gates: the number of inputs still supported.
    let mut support = vec![0usize; n];
    let mut dropped = Vec::new();
    for v in circuit.vertices() {
        value[v.index()] = match circuit.gate(v) {
            Gate::Variable => variables[v.index()],
            Gate::And => true,
            Gate::Or => {
                support[v.index()] = circuit.inputs(v).len();
                true
            }
        };
    }
    for v in circuit.vertices() {
        let starts_dropped = match circuit.gate(v) {
            Gate::Variable => !value[v.index()],
            Gate::And => false,
            Gate::Or => support[v.index()] == 0,
        };
        if starts_dropped {
            value[v.index()] = false;
            dropped.push(v);
        }
    }
    while let Some(u) = dropped.pop() {
        for &w in circuit.outputs(u) {
            if !value[w.index()] {
                continue;
            }
            let drop = match circuit.gate(w) {
                Gate::And => true,
                Gate::Or => {
                    support[w.index()] -= 1;
                    support[w.index()] == 0
                }
                Gate::Variable => unreachable!("variables have no inputs"),
            };
            if drop {
                value[w.index()] = false;
                dropped.push(w);
            }
        }
    }
    value
}

/// The cheapest variable assignment for which `accept` returns a set of true vertices.
fn min_over_assignments(
    circuit: &Circuit,
    mut accept: impl FnMut(&[bool]) -> Option<Vec<bool>>,
) -> Result<Option<FixpointSolution>> {
    let vars: Vec<_> = circuit.variables().collect();
    if vars.len() > MAX_CIRCUIT_VARIABLES {
        return Err(Error::TooLarge(format!(
            "{} variables (at most {MAX_CIRCUIT_VARIABLES})",
            vars.len()
        )));
    }
    let mut best: Option<FixpointSolution> = None;
    let mut assignment = vec![false; circuit.id_bound()];
    for mask in 0u64..(1u64 << vars.len()) {
        let cost: f64 = vars
            .iter()
            .enumerate()
            .filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, &v)| circuit.cost(v))
            .sum();
        if best.as_ref().is_some_and(|b| cost >= b.cost) {
            continue;
        }
        for (i, &v) in vars.iter().enumerate() {
            assignment[v.index()] = mask >> i & 1 == 1;
        }
        if let Some(vertices) = accept(&assignment) {
            best = Some(FixpointSolution {
                cost,
                variables: assignment.clone(),
                vertices,
            });
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::Conversion;

    #[test]
    fn cyclic_cheap_option_is_rejected() {
        // A = a (cost 10) | f(B) (cost 1); B = g(A) (cost 1) | b (cost 5).
        // f(B) with B = g(A) is a cycle; the optimum is f(b) = 6.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "a": {"op": "a", "eclass": "A", "cost": 10},
                "f": {"op": "f", "children": ["g"], "eclass": "A", "cost": 1},
                "g": {"op": "g", "children": ["a"], "eclass": "B", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 5}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let sol = solve_egraph(&eg).unwrap().unwrap();
        assert_eq!(sol.cost, 6.0);
        sol.extraction.check(&eg).unwrap();
        assert_eq!(sol.extraction.dag_cost(&eg), 6.0);

        let conv = Conversion::new(&eg);
        let csol = solve_circuit(&conv.circuit).unwrap().unwrap();
        assert_eq!(csol.cost, 6.0);
        assert!(conv.circuit.is_valid_evaluation(&csol.evaluation));
    }

    #[test]
    fn unsatisfiable() {
        let eg = EGraph::from_json_str(
            r#"{"nodes": {"g": {"op": "g", "children": ["g"], "eclass": "A"}},
                "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        assert!(solve_egraph(&eg).unwrap().is_none());
        assert!(
            solve_circuit(&Conversion::new(&eg).circuit)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn justification_and_cyclic_optima() {
        // A = a (cost 10) | f(B) (cost 1); B = g(A) (cost 1) | b (cost 5).
        // Acyclic optimum f(b) = 6; cyclic optimum f(g(...)) = 2.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "a": {"op": "a", "eclass": "A", "cost": 10},
                "f": {"op": "f", "children": ["g"], "eclass": "A", "cost": 1},
                "g": {"op": "g", "children": ["a"], "eclass": "B", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 5}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let c = Conversion::new(&eg).circuit;
        assert_eq!(solve_circuit_justification(&c).unwrap().unwrap().cost, 6.0);
        let cyc = solve_egraph_allow_cycles(&eg).unwrap().unwrap();
        assert_eq!(cyc.cost, 2.0);
        cyc.extraction.check_allow_cycles(&eg).unwrap();
        assert!(cyc.extraction.check(&eg).is_err());
        let csol = solve_circuit_allow_cycles(&c).unwrap().unwrap();
        assert_eq!(csol.cost, 2.0);
        assert!(csol.vertices[c.root().index()]);
    }

    #[test]
    fn justification_can_be_cheaper_than_valid() {
        // root = AND(o, p), o = OR(x, a), a = AND(o, y), p = OR(y). The root needs y, and then
        // a valid evaluation with o true also has a true, closing the cycle o -> a -> o: there
        // is no valid acyclic evaluation. A justification may leave a false (witness of o is
        // x), at cost 2; a cyclic justification can use a as the witness of o, at cost 1.
        let mut c = Circuit::new();
        let x = c.add_variable(1.0, crate::Provenance::none());
        let y = c.add_variable(1.0, crate::Provenance::none());
        let o = c.add_gate(Gate::Or, crate::Provenance::none());
        let a = c.add_gate(Gate::And, crate::Provenance::none());
        let p = c.add_gate(Gate::Or, crate::Provenance::none());
        c.add_edge(x, o);
        c.add_edge(a, o);
        c.add_edge(o, a);
        c.add_edge(y, a);
        c.add_edge(y, p);
        c.add_edge(o, c.root());
        c.add_edge(p, c.root());
        assert!(solve_circuit(&c).unwrap().is_none());
        assert_eq!(solve_circuit_justification(&c).unwrap().unwrap().cost, 2.0);
        assert_eq!(solve_circuit_allow_cycles(&c).unwrap().unwrap().cost, 1.0);
    }
}
