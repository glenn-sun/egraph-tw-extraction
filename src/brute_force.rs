//! Exact exhaustive solvers for tiny instances.
//!
//! These are reference oracles for testing, written for obvious correctness rather than speed.
//! They refuse instances that are too large with [`Error::TooLarge`].
//!
//! - [`solve_egraph`] searches over extractions of an e-graph directly.
//! - [`solve_circuit`] enumerates assignments of a circuit's variables.
//!
//! On the circuit of an e-graph (see [`crate::convert`]) both give the same optimum.

use crate::circuit::Circuit;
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
    let mut search = EGraphSearch {
        egraph,
        choice: Extraction::new(egraph),
        best: None,
        steps: 0,
    };
    search.run(egraph.roots().to_vec(), 0.0)?;
    Ok(search.best)
}

struct EGraphSearch<'a> {
    egraph: &'a EGraph,
    choice: Extraction,
    best: Option<EGraphSolution>,
    steps: u64,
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
            // The domain is closed; keep it if acyclic.
            if self.choice.check(self.egraph).is_ok() {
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
}
