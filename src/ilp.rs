//! Exact solving of the minimum-cost evaluation problem with the HiGHS MIP solver.
//!
//! Available with the `ilp` cargo feature, which builds HiGHS from source (it needs cmake and a
//! C++ compiler). The model is the one [`crate::export`] writes as an LP file: one binary
//! variable per vertex, the closure rows of the relaxed semantics, and big-M level constraints
//! for acyclicity on the cyclic SCCs (or none with [`IlpOptions::allow_cycles`]). It is built
//! with `good_lp` and solved by driving HiGHS directly, so that the model status, gap and dual
//! bound can be read.
//!
//! HiGHS is run with a relative MIP gap of 0 and its default absolute gap (1e-6), so
//! [`IlpStatus::Optimal`] means optimal up to that absolute tolerance (exactly optimal when
//! costs are integers). The returned solution is rounded to 0/1 and checked against the
//! definition ([`crate::export::is_relaxed_evaluation`]); its objective is recomputed from the
//! circuit's costs. Solver output is silenced unless [`IlpOptions::verbose`] is set.

use std::time::{Duration, Instant};

use good_lp::{Expression, ProblemVariables, SolverModel, Variable, highs, variable};
use highs::{HighsModelStatus, HighsSolutionStatus};

use crate::circuit::{Circuit, VertexId};
use crate::convert::Conversion;
use crate::egraph::{EGraph, Extraction};
use crate::error::{Error, Result};
use crate::export::{LinVar, Model, is_relaxed_evaluation};
use crate::extract::{extraction_from_nodes, extraction_from_nodes_allow_cycles};

/// Options for [`solve_circuit`] and [`solve_egraph`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IlpOptions {
    /// Wall-clock limit for HiGHS (`None`: no limit).
    pub time_limit: Option<Duration>,
    /// Omit acyclicity (the cyclic-allowed setting; see [`crate::export`]).
    pub allow_cycles: bool,
    /// Let HiGHS log to the console.
    pub verbose: bool,
}

/// The outcome of a solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IlpStatus {
    /// An optimal solution was found (up to HiGHS's absolute gap tolerance).
    Optimal,
    /// A limit was reached with a feasible solution that is not proven optimal.
    Feasible,
    /// The problem has no solution (for an e-graph: no acyclic extraction exists).
    Infeasible,
    /// A limit was reached before any feasible solution was found.
    Timeout,
}

/// The result of [`solve_circuit`].
#[derive(Clone, Debug)]
pub struct IlpSolution {
    /// How the solve ended.
    pub status: IlpStatus,
    /// The cost of the solution found (the total cost of its true variables), if any.
    pub objective: Option<f64>,
    /// HiGHS's lower bound on the optimum, if it has a finite one.
    pub dual_bound: Option<f64>,
    /// The true vertices of the solution found, sorted (empty if there is none).
    pub true_vertices: Vec<VertexId>,
    /// Wall-clock time spent building and solving the model.
    pub time: Duration,
}

impl IlpSolution {
    /// Whether a solution was found ([`IlpStatus::Optimal`] or [`IlpStatus::Feasible`]).
    pub fn has_solution(&self) -> bool {
        matches!(self.status, IlpStatus::Optimal | IlpStatus::Feasible)
    }

    /// The solution as an evaluation of `circuit` (indexed by vertex id), if there is one.
    pub fn evaluation(&self, circuit: &Circuit) -> Option<Vec<bool>> {
        self.has_solution().then(|| {
            let mut eval = vec![false; circuit.id_bound()];
            for v in &self.true_vertices {
                eval[v.index()] = true;
            }
            eval
        })
    }
}

/// Solves the minimum-cost evaluation problem of `circuit` (relaxed semantics, see
/// [`crate::export`]) with HiGHS.
///
/// # Errors
/// [`Error::Solver`] if HiGHS fails, ends with an unexpected status, or returns a solution that
/// does not satisfy the model after rounding.
pub fn solve_circuit(circuit: &Circuit, options: &IlpOptions) -> Result<IlpSolution> {
    let start = Instant::now();
    let model = Model::new(circuit, options.allow_cycles);
    let linear = model.linear();

    // good_lp numbers columns in the order variables are added: first one binary per vertex
    // (model order), then the levels.
    let mut vars = ProblemVariables::new();
    let binary: Vec<Variable> = model
        .vertices
        .iter()
        .map(|_| vars.add(variable().binary()))
        .collect();
    let mut level: Vec<Option<Variable>> = vec![None; circuit.id_bound()];
    for &(v, hi) in &linear.levels {
        level[v.index()] = Some(vars.add(variable().min(0.0).max(hi)));
    }
    let col = |var: LinVar| match var {
        LinVar::Binary(v) => binary[model.position(v)],
        LinVar::Level(v) => level[v.index()].expect("levels are allocated for all members"),
    };

    let mut objective = Expression::with_capacity(model.costs.len());
    for &(v, cost) in &model.costs {
        objective.add_mul(cost, binary[model.position(v)]);
    }
    let mut problem = vars.minimise(objective).using(highs);
    for row in &linear.rows {
        let mut lhs = Expression::with_capacity(row.terms.len());
        for &(var, coef) in &row.terms {
            lhs.add_mul(coef, col(var));
        }
        problem.add_constraint(if row.equality {
            lhs.eq(row.rhs)
        } else {
            lhs.leq(row.rhs)
        });
    }

    let mut highs_model = problem
        .try_into_inner()
        .map_err(|e| Error::Solver(format!("building the HiGHS model: {e}")))?;
    let mut set = |name: &str, value: f64| {
        highs_model
            .try_set_option(name, value)
            .map_err(|e| Error::Solver(format!("setting HiGHS option {name}: {e:?}")))
    };
    set("mip_rel_gap", 0.0)?;
    if let Some(limit) = options.time_limit {
        set("time_limit", limit.as_secs_f64())?;
    }
    if options.verbose {
        for name in ["output_flag", "log_to_console"] {
            highs_model
                .try_set_option(name, true)
                .map_err(|e| Error::Solver(format!("setting HiGHS option {name}: {e:?}")))?;
        }
    }
    let solved = highs_model
        .try_solve()
        .map_err(|e| Error::Solver(format!("HiGHS failed: {e:?}")))?;

    let has_point = solved.primal_solution_status() == HighsSolutionStatus::Feasible;
    let status = match solved.status() {
        HighsModelStatus::Optimal => IlpStatus::Optimal,
        HighsModelStatus::Infeasible | HighsModelStatus::UnboundedOrInfeasible => {
            IlpStatus::Infeasible
        }
        HighsModelStatus::ReachedTimeLimit
        | HighsModelStatus::ReachedIterationLimit
        | HighsModelStatus::ReachedSolutionLimit
        | HighsModelStatus::ReachedInterrupt
        | HighsModelStatus::ReachedMemoryLimit => {
            if has_point {
                IlpStatus::Feasible
            } else {
                IlpStatus::Timeout
            }
        }
        other => return Err(Error::Solver(format!("HiGHS ended with status {other:?}"))),
    };
    let dual_bound = solved
        .double_info_value(c"mip_dual_bound")
        .ok()
        .filter(|b| b.is_finite());

    let mut solution = IlpSolution {
        status,
        objective: None,
        dual_bound,
        true_vertices: Vec::new(),
        time: Duration::ZERO,
    };
    if solution.has_solution() {
        if !has_point {
            return Err(Error::Solver(format!(
                "HiGHS reported {:?} without a feasible point",
                solved.status()
            )));
        }
        let values = solved.get_solution();
        let columns = values.columns();
        solution.true_vertices = model
            .vertices
            .iter()
            .enumerate()
            .filter(|&(i, _)| columns[i] > 0.5)
            .map(|(_, &v)| v)
            .collect();
        let eval = solution.evaluation(circuit).expect("has a solution");
        if !is_relaxed_evaluation(circuit, &eval, options.allow_cycles) {
            return Err(Error::Solver(
                "HiGHS returned a point that violates the model after rounding".to_owned(),
            ));
        }
        solution.objective = Some(circuit.evaluation_cost(&eval));
    }
    solution.time = start.elapsed();
    Ok(solution)
}

/// The result of [`solve_egraph`].
#[derive(Clone, Debug)]
pub struct IlpExtraction {
    /// The solution of the e-graph's circuit.
    pub solution: IlpSolution,
    /// The extraction built from the solution, if one was found. Its DAG cost is at most the
    /// solution's objective (equal when the solution is optimal).
    pub extraction: Option<Extraction>,
}

/// Converts `egraph` into its circuit ([`Conversion`]), solves it with [`solve_circuit`], and
/// turns the selected e-nodes ([`Circuit::selected_nodes`]) into an extraction.
///
/// Without [`IlpOptions::allow_cycles`] the extraction comes from
/// [`extraction_from_nodes`] and passes [`Extraction::check`]. With it, the extraction may be
/// cyclic: every reachable e-class gets a selected e-node whose child e-classes are all
/// *supported* (the greatest set of e-classes in which every member has a selected e-node with
/// all children in the set).
///
/// # Errors
/// As [`solve_circuit`], and [`Error::Solver`] if no extraction can be built from a solution
/// (which would indicate a bug).
pub fn solve_egraph(egraph: &EGraph, options: &IlpOptions) -> Result<IlpExtraction> {
    let conv = Conversion::new(egraph);
    let solution = solve_circuit(&conv.circuit, options)?;
    let extraction = match solution.evaluation(&conv.circuit) {
        None => None,
        Some(eval) => {
            let nodes = conv.circuit.selected_nodes(&eval);
            let ex = if options.allow_cycles {
                extraction_from_nodes_allow_cycles(egraph, &nodes)
            } else {
                extraction_from_nodes(egraph, &nodes)
            };
            Some(ex.ok_or_else(|| {
                Error::Solver("the solution does not derive the root e-classes".to_owned())
            })?)
        }
    };
    Ok(IlpExtraction {
        solution,
        extraction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn egraph(json: &str) -> EGraph {
        EGraph::from_json_str(json).unwrap()
    }

    #[test]
    fn cyclic_cheap_option_is_rejected_unless_allowed() {
        // A = a (cost 10) | f(B) (cost 1); B = g(A) (cost 1) | b (cost 5).
        let eg = egraph(
            r#"{"nodes": {
                "a": {"op": "a", "eclass": "A", "cost": 10},
                "f": {"op": "f", "children": ["g"], "eclass": "A", "cost": 1},
                "g": {"op": "g", "children": ["a"], "eclass": "B", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 5}
            }, "root_eclasses": ["A"]}"#,
        );
        let r = solve_egraph(&eg, &IlpOptions::default()).unwrap();
        assert_eq!(r.solution.status, IlpStatus::Optimal);
        assert_eq!(r.solution.objective, Some(6.0));
        let ex = r.extraction.unwrap();
        ex.check(&eg).unwrap();
        assert_eq!(ex.dag_cost(&eg), 6.0);

        let cyclic = IlpOptions {
            allow_cycles: true,
            ..IlpOptions::default()
        };
        let r = solve_egraph(&eg, &cyclic).unwrap();
        assert_eq!(r.solution.status, IlpStatus::Optimal);
        assert_eq!(r.solution.objective, Some(2.0));
        let ex = r.extraction.unwrap();
        assert!(ex.check(&eg).is_err());
        assert_eq!(ex.dag_cost(&eg), 2.0);
    }

    #[test]
    fn infeasible() {
        let eg = egraph(
            r#"{"nodes": {"g": {"op": "g", "children": ["g"], "eclass": "A"}},
                "root_eclasses": ["A"]}"#,
        );
        let r = solve_egraph(&eg, &IlpOptions::default()).unwrap();
        assert_eq!(r.solution.status, IlpStatus::Infeasible);
        assert!(r.extraction.is_none() && r.solution.objective.is_none());
        let cyclic = IlpOptions {
            allow_cycles: true,
            ..IlpOptions::default()
        };
        let r = solve_egraph(&eg, &cyclic).unwrap();
        assert_eq!(r.solution.status, IlpStatus::Optimal);
        assert_eq!(r.solution.objective, Some(1.0));
    }
}
