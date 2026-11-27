//! The end-to-end extraction pipeline.
//!
//! [`solve`] runs every stage on an e-graph:
//!
//! 1. **greedy**: a greedy DAG extraction ([`crate::greedy`]), whose cost bounds the optimum and
//!    is used for pruning;
//! 2. **convert**: e-graph to circuit ([`Conversion`]);
//! 3. **simplify**: the simplification rules ([`crate::simplify`]); if they prove that no
//!    solution exists the status is [`Status::Infeasible`];
//! 4. **decompose**: a tree decomposition of the simplified circuit's underlying undirected
//!    graph ([`DecomposerChoice`]; by default a quick elimination order, then goatd under the
//!    adaptive [`GoatdPolicy`] if needed);
//! 5. **nice**: the nice tree decomposition rooted at the root gate, and its bit colouring
//!    (widths above 63 give [`Status::WidthTooLarge`]);
//! 6. **sccs**: strongly connected components of the simplified circuit;
//! 7. **dp**: the dynamic program ([`crate::dp`]);
//! 8. **extract**: the e-nodes selected by the true variables of the DP's solution (through
//!    provenance), turned into an extraction by the ranked walk
//!    ([`extraction_from_nodes`]) or, with cycles allowed, the greatest-fixpoint walk
//!    ([`extraction_from_nodes_allow_cycles`]);
//! 9. **check**: the extraction is checked ([`Extraction::check`], or
//!    [`Extraction::check_allow_cycles`]) and its DAG cost must equal the DP's optimum.
//!
//! Every failed consistency check is reported as [`Error::Internal`]; an extraction is only
//! returned with status [`Status::Optimal`] once it has passed them all.
//!
//! # Decomposition budget
//!
//! goatd's work budget is deterministic but has a fixed cost: a one-second budget takes about a
//! second (on tiny graphs sometimes several), which would dominate easy instances. Most
//! benchmark instances reach their best width with a budget of about a millisecond; a few wide
//! ones improve a lot with more. And whether a better decomposition pays off depends on how
//! long the DP takes, which the width alone predicts poorly.
//!
//! [`GoatdPolicy`] therefore interleaves the two. goatd first runs with a small budget (1 ms
//! of work by default). The DP then gets a work allowance worth about as much time as the next,
//! ten times larger, decomposition budget. If it finishes, that decomposition was not needed.
//! If not (or if the width is above 63), goatd runs with the larger budget, the narrower
//! decomposition is kept, and the DP starts over with a ten times larger allowance, up to the
//! maximum budget (1 s by default), after which the DP runs without a work limit. Since each
//! step costs ten times the previous one, the total is within a small factor of the best
//! single choice of budget. Budgets are measured by goatd's work meter and allowances by the
//! DP's candidate count, so the policy is deterministic. The other backends run once.
//!
//! **Fast path.** goatd's smallest budget still has a fixed cost of several milliseconds, even
//! on a graph of a few vertices, which would dominate the easy instances (half of the fuzz and
//! egg circuits have width at most 3 after simplification, and everything else takes well
//! under a millisecond on them). So before goatd, the policy runs a greedy min-fill elimination
//! order ([`Elimination`]; min-degree if min-fill stops at its caps) and computes a treewidth
//! lower bound ([`lower_bound`](decompose::lower_bound): degeneracy and contraction
//! degeneracy). Both stop after a work linear in the size of the graph, and the heuristic also
//! at width 63, so on large graphs they cost a small fraction of a goatd run. Then:
//!
//! - if the quick decomposition's width equals the lower bound, it is optimal and no goatd
//!   run can improve it: the DP runs on it without a work limit, and goatd never runs;
//! - otherwise the quick decomposition is the first step of the schedule: the DP gets the
//!   allowance worth the first goatd budget (10,000 candidates by default, about a
//!   millisecond), and if it needs more, goatd takes over as above. goatd's decomposition
//!   replaces the quick one unless it is wider: at equal width, goatd's are usually cheaper
//!   for the DP (on several flexc circuits, a third fewer candidates).
//!
//! So the fast path accepts a decomposition either because its width is provably optimal or
//! because the DP on it is cheap, measured rather than predicted from the width; when it does
//! not, it costs at most the allowance plus the capped heuristics.
//!
//! The lower bound also ends goatd's escalation as soon as a decomposition meets it. Like the
//! rest of the policy, the fast path is deterministic.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::convert::Conversion;
use crate::decompose::{
    self, Arboretum, Decomposer, Elimination, EliminationHeuristic, Goatd, GoatdBudget, PaceTd,
    TreeDecomposition, UndirectedGraph,
};
use crate::dp::{
    self, DpOptions, DpOutcome, DpStats, Limit, Reachability, costs_match, pruning_bound,
};
use crate::egraph::{EGraph, Extraction};
use crate::error::{Error, Result};
use crate::extract::{extraction_from_nodes, extraction_from_nodes_allow_cycles};
use crate::greedy::greedy_dag;
use crate::nice::{MAX_WIDTH, NiceTreeDecomposition};
use crate::scc::{SccStats, Sccs};
use crate::simplify::{SimplifyOptions, SimplifyStats, simplify};

/// The outcome of [`solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum Status {
    /// An optimal extraction was found.
    #[serde(rename = "optimal")]
    Optimal,
    /// No acyclic extraction exists (with cycles allowed: no extraction at all).
    #[serde(rename = "infeasible")]
    Infeasible,
    /// The timeout passed before the DP finished.
    #[serde(rename = "timeout")]
    Timeout,
    /// The tree decomposition is too wide for the DP (width above 63).
    #[serde(rename = "width-too-large")]
    WidthTooLarge,
    /// The DP stopped at the memory limit (it checks before allocating, so the limit is not
    /// exceeded), or ran out of back-pointer ids.
    #[serde(rename = "oom")]
    OutOfMemory,
}

impl Status {
    /// The status as written in output files: `optimal`, `infeasible`, `timeout`,
    /// `width-too-large` or `oom`.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Optimal => "optimal",
            Status::Infeasible => "infeasible",
            Status::Timeout => "timeout",
            Status::WidthTooLarge => "width-too-large",
            Status::OutOfMemory => "oom",
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The adaptive goatd budget policy (see the [module docs](self#decomposition-budget)).
///
/// goatd first runs with a work budget of `initial`. After a run with budget `b < max`, the DP
/// may generate at most `dp_candidates_per_ms` candidates per millisecond of the *next*
/// budget `min(10 b, max)`. If it needs more, or the width is above 63, or it hits the memory
/// limit, goatd runs again with the next budget, the narrower of the two decompositions is kept
/// (the earlier one on a tie), and the DP starts over. After the run with budget `max`, the DP
/// runs without a work limit. Everything is measured in deterministic units (goatd's work
/// meter and the DP's candidate count), so the outcome does not depend on machine speed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoatdPolicy {
    /// The seed of goatd's randomized orders.
    pub seed: u64,
    /// The work budget of the first run.
    pub initial: Duration,
    /// The largest work budget.
    pub max: Duration,
    /// The DP's allowance per millisecond of the next decomposition budget, in candidates.
    /// The default, 10,000, is about what the DP generates per millisecond on the benchmark
    /// e-graphs, so a DP attempt costs roughly as much time as the decomposition it might
    /// make unnecessary.
    pub dp_candidates_per_ms: u64,
    /// Try a quick elimination-order decomposition and a treewidth lower bound before goatd
    /// (see the [module docs](self#decomposition-budget)).
    pub fast_path: bool,
}

impl Default for GoatdPolicy {
    /// Seed 0, budgets from 1 ms to 1 s, 10,000 candidates per millisecond, with the fast
    /// path.
    fn default() -> Self {
        Self {
            seed: 0,
            initial: Duration::from_millis(1),
            max: Duration::from_secs(1),
            dp_candidates_per_ms: 10_000,
            fast_path: true,
        }
    }
}

impl GoatdPolicy {
    /// A single goatd run with the given work budget (no fast path), followed by the DP
    /// without a work limit.
    pub fn fixed(budget: Duration) -> Self {
        Self {
            initial: budget,
            max: budget,
            fast_path: false,
            ..Self::default()
        }
    }
}

/// Which tree decomposition algorithm [`solve`] uses.
#[derive(Clone)]
pub enum DecomposerChoice {
    /// goatd under an escalating work budget, after the fast path (the default).
    Goatd(GoatdPolicy),
    /// The heuristic mode of arboretum-td.
    Arboretum,
    /// A greedy elimination order, without caps.
    Elimination(EliminationHeuristic),
    /// A decomposition read from a PACE `.td` file. It must decompose the graph of the
    /// *simplified* circuit (as written by [`crate::decompose::pace::write_gr`] for
    /// [`UndirectedGraph::from_circuit`] of it).
    Pace(PathBuf),
    /// Any other [`Decomposer`], run once.
    Custom(Arc<dyn Decomposer + Send + Sync>),
}

impl Default for DecomposerChoice {
    fn default() -> Self {
        DecomposerChoice::Goatd(GoatdPolicy::default())
    }
}

impl fmt::Debug for DecomposerChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecomposerChoice::Goatd(p) => f.debug_tuple("Goatd").field(p).finish(),
            DecomposerChoice::Arboretum => f.write_str("Arboretum"),
            DecomposerChoice::Elimination(h) => f.debug_tuple("Elimination").field(h).finish(),
            DecomposerChoice::Pace(p) => f.debug_tuple("Pace").field(p).finish(),
            DecomposerChoice::Custom(d) => write!(f, "Custom({})", d.name()),
        }
    }
}

/// Options of [`solve`].
#[derive(Clone, Debug)]
pub struct SolveOptions {
    /// The simplification rules (use [`SimplifyOptions::none`] to skip simplification). Its
    /// `allow_cycles` flag is overridden by [`allow_cycles`](Self::allow_cycles).
    pub simplify: SimplifyOptions,
    /// The tree decomposition algorithm.
    pub decomposer: DecomposerChoice,
    /// Allow cyclic extractions (the setting of Goharshady, Lam and Parreaux, OOPSLA 2024).
    pub allow_cycles: bool,
    /// Which reachability the DP's summary tracks ([`Reachability::Scc`] by default;
    /// [`Reachability::All`] only for comparison, it gives the same optimum more slowly;
    /// [`Reachability::Order`] tracks linear orders instead, with the same optimum).
    pub reachability: Reachability,
    /// Prune the DP with the greedy extraction's cost.
    pub prune: bool,
    /// Overall wall-clock limit. Simplification and the DP stop when it passes; a running
    /// tree decomposition backend cannot be interrupted, but the DP then stops before its
    /// first bag.
    pub timeout: Option<Duration>,
    /// Memory limit of the DP in bytes (see [`DpOptions::memory_limit`]); `None` for no
    /// limit. The default is [`dp::DEFAULT_MEMORY_LIMIT`] (4 GiB).
    pub memory_limit: Option<usize>,
}

impl Default for SolveOptions {
    /// All simplification rules, goatd with the default [`GoatdPolicy`], acyclic extraction,
    /// SCC reachability, pruning on, no timeout, a memory limit of 4 GiB.
    fn default() -> Self {
        Self {
            simplify: SimplifyOptions::all(),
            decomposer: DecomposerChoice::default(),
            allow_cycles: false,
            reachability: Reachability::Scc,
            prune: true,
            timeout: None,
            memory_limit: Some(dp::DEFAULT_MEMORY_LIMIT),
        }
    }
}

/// Size of the input e-graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EGraphStats {
    /// Number of e-classes.
    pub classes: usize,
    /// Number of e-nodes.
    pub nodes: usize,
    /// Number of root e-classes.
    pub roots: usize,
}

impl EGraphStats {
    /// The size of `egraph`.
    pub fn of(egraph: &EGraph) -> Self {
        Self {
            classes: egraph.num_classes(),
            nodes: egraph.num_nodes(),
            roots: egraph.roots().len(),
        }
    }
}

/// One run of a decomposition backend.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecomposerRun {
    /// The backend: `goatd`, `arboretum`, `min-fill`, `min-degree`, `pace-td` or a custom
    /// backend's name.
    pub backend: &'static str,
    /// The goatd work budget in seconds, if the backend is goatd.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<f64>,
    /// The width found.
    pub width: usize,
    /// Wall-clock time in seconds.
    pub seconds: f64,
}

/// One attempt of the DP.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DpAttempt {
    /// The width of the decomposition it ran on.
    pub width: usize,
    /// Its candidate allowance, if limited.
    pub max_candidates: Option<u64>,
    /// The candidates it generated.
    pub candidates: u64,
    /// How it ended: `optimal`, `no-solution`, `work-limit`, `deadline`, `memory` or
    /// `arena-full`.
    pub result: &'static str,
    /// Wall-clock time in seconds.
    pub seconds: f64,
}

/// Statistics of the decomposition stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DecompositionStats {
    /// The backend's name.
    pub decomposer: String,
    /// The runs, in order. With goatd's policy, the first one may be the fast path's
    /// elimination order (none if it stopped at its caps).
    pub runs: Vec<DecomposerRun>,
    /// The treewidth lower bound of the fast path, if it ran.
    pub lower_bound: Option<usize>,
    /// Number of vertices of the decomposed graph.
    pub graph_vertices: usize,
    /// Number of edges of the decomposed graph.
    pub graph_edges: usize,
    /// The width of the decomposition the last DP attempt ran on.
    pub width: usize,
    /// Number of bags of that decomposition.
    pub bags: usize,
    /// Number of bags of its nice tree decomposition.
    pub nice_bags: usize,
    /// Number of join bags of its nice tree decomposition.
    pub joins: usize,
}

/// Wall-clock time per stage, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct StageTimes {
    /// Greedy extraction (the pruning bound).
    pub greedy: f64,
    /// E-graph to circuit.
    pub convert: f64,
    /// Simplification.
    pub simplify: f64,
    /// Tree decomposition (all runs).
    pub decompose: f64,
    /// Nice tree decomposition and colouring.
    pub nice: f64,
    /// Strongly connected components.
    pub sccs: f64,
    /// The dynamic program, including reconstruction.
    pub dp: f64,
    /// Turning the selected e-nodes into an extraction.
    pub extract: f64,
    /// Checking the extraction.
    pub check: f64,
    /// All of the above.
    pub total: f64,
}

/// Statistics of a [`solve`] run, serializable as JSON. Everything except the times is
/// deterministic.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SolveStats {
    /// The outcome.
    pub status: Status,
    /// Whether cycles were allowed.
    pub allow_cycles: bool,
    /// The reachability tracked by the DP.
    pub reachability: Reachability,
    /// Whether pruning with the greedy cost was enabled.
    pub prune: bool,
    /// The input size.
    pub egraph: EGraphStats,
    /// The DAG cost of the greedy extraction, if one exists.
    pub greedy_cost: Option<f64>,
    /// The pruning bound given to the DP, if pruning was on and greedy found an extraction.
    pub pruning_bound: Option<f64>,
    /// Simplification: sizes before and after, per-rule statistics. Absent if the e-graph
    /// was not simplified because of an earlier stop.
    pub simplify: Option<SimplifyStats>,
    /// SCCs of the simplified circuit.
    pub sccs: Option<SccStats>,
    /// The decomposition.
    pub decomposition: Option<DecompositionStats>,
    /// The DP attempts, in order (more than one only with goatd's adaptive policy).
    pub dp_attempts: Vec<DpAttempt>,
    /// The last DP attempt, if the DP ran.
    pub dp: Option<DpStats>,
    /// Why the DP stopped early, if it did.
    pub dp_limit: Option<Limit>,
    /// Time per stage.
    pub times: StageTimes,
}

/// The result of [`solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// The outcome.
    pub status: Status,
    /// The optimal extraction: `Some` exactly when the status is [`Status::Optimal`]. It has
    /// passed [`Extraction::check`] (or [`Extraction::check_allow_cycles`]).
    pub extraction: Option<Extraction>,
    /// The DAG cost of [`extraction`](Self::extraction), equal to the DP's optimum.
    pub dag_cost: Option<f64>,
    /// The tree cost of [`extraction`](Self::extraction) (infinite if it is cyclic).
    pub tree_cost: Option<f64>,
    /// The greedy DAG extraction computed as the upper bound, if an acyclic extraction exists.
    /// It is not optimal in general; callers that want a fallback for non-optimal statuses
    /// can use it, labelled as such.
    pub greedy: Option<Extraction>,
    /// Statistics.
    pub stats: SolveStats,
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

/// Computes an optimal acyclic extraction of `egraph` (or an optimal possibly cyclic one with
/// [`SolveOptions::allow_cycles`]). See the [module docs](self) for the stages.
///
/// Non-optimal outcomes (no solution, timeout, width too large, memory limit) are reported
/// through [`Solution::status`], not as errors.
///
/// # Errors
/// - A failure of the decomposition backend (for example an unreadable or mismatched PACE
///   file).
/// - [`Error::Internal`] if a consistency check fails, which indicates a bug.
pub fn solve(egraph: &EGraph, options: &SolveOptions) -> Result<Solution> {
    let start = Instant::now();
    let deadline = options.timeout.map(|t| start + t);
    let mut times = StageTimes::default();
    let mut stats = SolveStats {
        status: Status::Optimal,
        allow_cycles: options.allow_cycles,
        reachability: options.reachability,
        prune: options.prune,
        egraph: EGraphStats::of(egraph),
        greedy_cost: None,
        pruning_bound: None,
        simplify: None,
        sccs: None,
        decomposition: None,
        dp_attempts: Vec::new(),
        dp: None,
        dp_limit: None,
        times,
    };
    let finish = |status: Status,
                  mut stats: SolveStats,
                  mut times: StageTimes,
                  greedy: Option<Extraction>,
                  extraction: Option<Extraction>| {
        times.total = secs(start);
        stats.status = status;
        stats.times = times;
        let dag_cost = extraction.as_ref().map(|e| e.dag_cost(egraph));
        let tree_cost = extraction.as_ref().map(|e| e.tree_cost(egraph));
        Solution {
            status,
            extraction,
            dag_cost,
            tree_cost,
            greedy,
            stats,
        }
    };

    // 1. Greedy upper bound.
    let t = Instant::now();
    let greedy = greedy_dag(egraph);
    let greedy_cost = greedy.as_ref().map(|g| g.dag_cost(egraph));
    times.greedy = secs(t);
    stats.greedy_cost = greedy_cost;
    let bound = greedy_cost.filter(|_| options.prune).map(pruning_bound);
    stats.pruning_bound = bound;

    // 2. Convert.
    let t = Instant::now();
    let mut circuit = Conversion::new(egraph).circuit;
    times.convert = secs(t);

    // 3. Simplify.
    let t = Instant::now();
    let simplified = simplify_for(&mut circuit, options, deadline);
    times.simplify = secs(t);
    match simplified {
        Ok(s) => stats.simplify = Some(s),
        Err(Error::Unsatisfiable) => {
            return consistent_infeasible(options, &greedy)
                .map(|()| finish(Status::Infeasible, stats, times, greedy, None));
        }
        Err(e) => return Err(e),
    }

    // 4. SCCs.
    let t = Instant::now();
    let sccs = Sccs::new(&circuit);
    stats.sccs = Some(sccs.stats());
    times.sccs = secs(t);

    // 5-7. Decompose, build the nice decomposition and its colouring, run the DP. With goatd,
    // a DP attempt that needs more work than the next decomposition budget is worth triggers
    // that decomposition and a new attempt (see the module docs).
    let graph = UndirectedGraph::from_circuit(&circuit)?;
    let mut schedule = Schedule::new(&options.decomposer)?;
    let mut dstats = DecompositionStats {
        decomposer: schedule.name().to_owned(),
        graph_vertices: graph.num_vertices(),
        graph_edges: graph.num_edges(),
        ..DecompositionStats::default()
    };
    let t = Instant::now();
    let lower_bound = schedule
        .at_fast_path()
        .then(|| decompose::lower_bound(&graph, fast_path_work(&graph)));
    times.decompose += secs(t);
    dstats.lower_bound = lower_bound;
    let mut best: Option<TreeDecomposition> = None;
    // Whether `best` is the fast path's decomposition.
    let mut best_is_quick = false;
    let final_attempt = loop {
        let t = Instant::now();
        let quick = schedule.at_fast_path();
        let found = schedule.decompose(&graph)?;
        times.decompose += secs(t);
        if let Some((td, backend)) = found {
            dstats.runs.push(DecomposerRun {
                backend,
                budget: schedule.budget().map(|b| b.as_secs_f64()),
                width: td.width(),
                seconds: secs(t),
            });
            // The narrower decomposition wins. On a tie, a goatd decomposition replaces the
            // fast path's (goatd's are usually cheaper for the DP at equal width), but not an
            // earlier goatd one.
            let better = best.as_ref().is_none_or(|b| {
                td.width() < b.width() || (best_is_quick && td.width() == b.width())
            });
            if better {
                best = Some(td);
                best_is_quick = quick;
            }
        }
        let Some(td) = best.as_ref() else {
            // The fast path stopped at its caps; goatd comes next.
            if schedule.advance() {
                continue;
            }
            return Err(Error::Internal("no decomposition was computed".into()));
        };
        // A decomposition that meets the lower bound cannot be improved: no work limit, and
        // no further decompositions.
        let optimal_width = lower_bound.is_some_and(|lb| td.width() <= lb);
        let max_candidates = if optimal_width {
            None
        } else {
            schedule.dp_allowance()
        };

        dstats.width = td.width();
        dstats.bags = td.num_bags();
        dstats.nice_bags = 0;
        dstats.joins = 0;
        // Check the width before building the nice decomposition, whose bag storage grows
        // with the number of bags times the width.
        let attempt = if td.width() > MAX_WIDTH {
            Attempt::WidthTooLarge
        } else {
            let t = Instant::now();
            let nice = NiceTreeDecomposition::new(&graph, td, circuit.root().0)?;
            dstats.nice_bags = nice.num_bags();
            dstats.joins = nice.num_joins();
            let colouring = nice.bit_colouring()?;
            times.nice += secs(t);
            let t = Instant::now();
            let dp_options = DpOptions {
                allow_cycles: options.allow_cycles,
                reachability: options.reachability,
                bound,
                deadline,
                max_candidates,
                memory_limit: options.memory_limit,
            };
            let result = dp::solve(&circuit, &sccs, &nice, &colouring, &dp_options)?;
            times.dp += secs(t);
            stats.dp_attempts.push(DpAttempt {
                width: td.width(),
                max_candidates,
                candidates: result.stats.candidates,
                result: match &result.outcome {
                    DpOutcome::Optimal { .. } => "optimal",
                    DpOutcome::NoSolution => "no-solution",
                    DpOutcome::Incomplete(Limit::Deadline) => "deadline",
                    DpOutcome::Incomplete(Limit::Memory) => "memory",
                    DpOutcome::Incomplete(Limit::ArenaFull) => "arena-full",
                    DpOutcome::Incomplete(Limit::Work) => "work-limit",
                },
                seconds: secs(t),
            });
            Attempt::Dp(result)
        };
        let retry = match &attempt {
            Attempt::WidthTooLarge => true,
            Attempt::Dp(r) => matches!(
                r.outcome,
                DpOutcome::Incomplete(Limit::Work | Limit::Memory | Limit::ArenaFull)
            ),
        };
        if !retry || optimal_width || !schedule.advance() {
            break attempt;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            // No time for another decomposition: the run ends as a timeout.
            break match attempt {
                Attempt::Dp(mut r) => {
                    r.outcome = DpOutcome::Incomplete(Limit::Deadline);
                    Attempt::Dp(r)
                }
                Attempt::WidthTooLarge => Attempt::WidthTooLarge,
            };
        }
    };
    stats.decomposition = Some(dstats);
    drop((best, sccs, graph));
    let result = match final_attempt {
        Attempt::WidthTooLarge => {
            return Ok(finish(Status::WidthTooLarge, stats, times, greedy, None));
        }
        Attempt::Dp(result) => result,
    };
    stats.dp = Some(result.stats);
    let (dp_cost, true_vertices) = match result.outcome {
        DpOutcome::Optimal {
            cost,
            true_vertices,
        } => (cost, true_vertices),
        DpOutcome::NoSolution => {
            if bound.is_some() {
                return Err(Error::Internal(
                    "the DP found no solution within the greedy bound".into(),
                ));
            }
            return consistent_infeasible(options, &greedy)
                .map(|()| finish(Status::Infeasible, stats, times, greedy, None));
        }
        DpOutcome::Incomplete(limit) => {
            stats.dp_limit = Some(limit);
            let status = match limit {
                Limit::Deadline => Status::Timeout,
                Limit::Memory | Limit::ArenaFull => Status::OutOfMemory,
                Limit::Work => {
                    return Err(Error::Internal(
                        "the last DP attempt had a work limit".into(),
                    ));
                }
            };
            return Ok(finish(status, stats, times, greedy, None));
        }
    };

    // 8. Extraction from the selected e-nodes.
    let t = Instant::now();
    let mut truth = vec![false; circuit.id_bound()];
    for v in &true_vertices {
        truth[v.index()] = true;
    }
    let selected = circuit.selected_nodes(&truth);
    let extraction = if options.allow_cycles {
        extraction_from_nodes_allow_cycles(egraph, &selected)
    } else {
        extraction_from_nodes(egraph, &selected)
    }
    .ok_or_else(|| {
        Error::Internal("the roots are not derivable from the DP's selected e-nodes".into())
    })?;
    times.extract = secs(t);

    // 9. Check.
    let t = Instant::now();
    let checked = if options.allow_cycles {
        extraction.check_allow_cycles(egraph)
    } else {
        extraction.check(egraph)
    };
    checked.map_err(|e| Error::Internal(format!("the extraction fails its check: {e}")))?;
    let dag_cost = extraction.dag_cost(egraph);
    if !costs_match(dag_cost, dp_cost) {
        return Err(Error::Internal(format!(
            "the extraction costs {dag_cost}, but the DP's optimum is {dp_cost}"
        )));
    }
    match greedy_cost {
        Some(g) if dag_cost > pruning_bound(g) => {
            return Err(Error::Internal(format!(
                "the optimum {dag_cost} is worse than the greedy cost {g}"
            )));
        }
        None if !options.allow_cycles => {
            return Err(Error::Internal(
                "greedy found no acyclic extraction, but the DP did".into(),
            ));
        }
        _ => {}
    }
    times.check = secs(t);
    Ok(finish(
        Status::Optimal,
        stats,
        times,
        greedy,
        Some(extraction),
    ))
}

/// Runs the simplification rules of `options` on `circuit`, stopping at `deadline`.
fn simplify_for(
    circuit: &mut crate::Circuit,
    options: &SolveOptions,
    deadline: Option<Instant>,
) -> Result<SimplifyStats> {
    let mut simplify_options = options.simplify.clone();
    simplify_options.allow_cycles = options.allow_cycles;
    if let Some(d) = deadline {
        let remaining = d.saturating_duration_since(Instant::now());
        simplify_options.time_limit = Some(
            simplify_options
                .time_limit
                .map_or(remaining, |l| l.min(remaining)),
        );
    }
    simplify(circuit, &simplify_options)
}

/// The result of [`decompose_only`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecomposeReport {
    /// Whether simplification proved that no solution exists (then nothing was decomposed).
    pub infeasible: bool,
    /// The input size.
    pub egraph: EGraphStats,
    /// Simplification: sizes before and after, per-rule statistics (absent if infeasible).
    /// Without simplification, `before` and `after` are both the converted circuit.
    pub simplify: Option<SimplifyStats>,
    /// SCCs of the (simplified) circuit.
    pub sccs: Option<SccStats>,
    /// The decomposition. With goatd's adaptive policy, every budget of the schedule is run
    /// (see [`decompose_only`]); `width` and the bag counts are those of the narrowest.
    pub decomposition: Option<DecompositionStats>,
    /// Time per stage (only `convert`, `simplify`, `sccs`, `decompose`, `nice` and `total`).
    pub times: StageTimes,
}

/// Runs the stages of [`solve`] up to the tree decomposition, without the DP: conversion,
/// simplification (as configured by `options`), SCCs and the decomposition of the circuit's
/// graph, and reports their statistics. Meant for measuring the effect of simplification on
/// circuit size and width.
///
/// With goatd under its adaptive [`GoatdPolicy`] there is no DP to decide whether a larger
/// budget is worth it, so every budget of the schedule runs (by default 1 ms, 10 ms, 100 ms
/// and 1 s of work) and the narrowest decomposition is reported, which is the one the DP
/// would see after the last escalation. The fast path is skipped, so that the report shows
/// goatd's widths. Other backends run once. The nice tree decomposition
/// is built (if the width is at most 63) to report its bag and join counts.
/// [`SolveOptions::timeout`] only limits simplification; a running decomposition backend
/// cannot be interrupted.
///
/// # Errors
/// A failure of the decomposition backend, or of building the nice decomposition.
pub fn decompose_only(egraph: &EGraph, options: &SolveOptions) -> Result<DecomposeReport> {
    let start = Instant::now();
    let deadline = options.timeout.map(|t| start + t);
    let mut times = StageTimes::default();
    let mut report = DecomposeReport {
        infeasible: false,
        egraph: EGraphStats::of(egraph),
        simplify: None,
        sccs: None,
        decomposition: None,
        times,
    };

    let t = Instant::now();
    let mut circuit = Conversion::new(egraph).circuit;
    times.convert = secs(t);
    let t = Instant::now();
    let simplified = simplify_for(&mut circuit, options, deadline);
    times.simplify = secs(t);
    match simplified {
        Ok(s) => report.simplify = Some(s),
        Err(Error::Unsatisfiable) => {
            report.infeasible = true;
            times.total = secs(start);
            report.times = times;
            return Ok(report);
        }
        Err(e) => return Err(e),
    }
    let t = Instant::now();
    report.sccs = Some(Sccs::new(&circuit).stats());
    times.sccs = secs(t);

    let graph = UndirectedGraph::from_circuit(&circuit)?;
    // goatd's budgets only: this reports goatd's widths, not the fast path's.
    let decomposer = match &options.decomposer {
        DecomposerChoice::Goatd(policy) => DecomposerChoice::Goatd(GoatdPolicy {
            fast_path: false,
            ..*policy
        }),
        other => other.clone(),
    };
    let mut schedule = Schedule::new(&decomposer)?;
    let mut dstats = DecompositionStats {
        decomposer: schedule.name().to_owned(),
        graph_vertices: graph.num_vertices(),
        graph_edges: graph.num_edges(),
        ..DecompositionStats::default()
    };
    let mut best: Option<TreeDecomposition> = None;
    loop {
        let t = Instant::now();
        if let Some((td, backend)) = schedule.decompose(&graph)? {
            dstats.runs.push(DecomposerRun {
                backend,
                budget: schedule.budget().map(|b| b.as_secs_f64()),
                width: td.width(),
                seconds: secs(t),
            });
            if best.as_ref().is_none_or(|b| td.width() < b.width()) {
                best = Some(td);
            }
        }
        times.decompose += secs(t);
        if !schedule.advance() {
            break;
        }
    }
    let td = best.expect("a decomposition");
    dstats.width = td.width();
    dstats.bags = td.num_bags();
    if td.width() <= MAX_WIDTH {
        let t = Instant::now();
        let nice = NiceTreeDecomposition::new(&graph, &td, circuit.root().0)?;
        dstats.nice_bags = nice.num_bags();
        dstats.joins = nice.num_joins();
        times.nice = secs(t);
    }
    report.decomposition = Some(dstats);
    times.total = secs(start);
    report.times = times;
    Ok(report)
}

/// In acyclic mode, greedy finds an extraction exactly when one exists, so an infeasible
/// verdict with a greedy extraction is a bug. (With cycles allowed, greedy, which is acyclic,
/// may fail while a cyclic extraction exists, but not the other way round.)
fn consistent_infeasible(options: &SolveOptions, greedy: &Option<Extraction>) -> Result<()> {
    if greedy.is_some() {
        let mode = if options.allow_cycles { "" } else { "acyclic " };
        return Err(Error::Internal(format!(
            "reported infeasible, but greedy found an {mode}extraction"
        )));
    }
    Ok(())
}

/// The decomposition schedule of a [`DecomposerChoice`]: one run, or goatd's escalating
/// budgets, optionally after the fast path.
enum Schedule {
    Once(Arc<dyn Decomposer + Send + Sync>),
    Goatd {
        policy: GoatdPolicy,
        step: GoatdStep,
    },
}

/// A step of goatd's schedule.
#[derive(Clone, Copy)]
enum GoatdStep {
    /// The quick elimination order.
    FastPath,
    /// goatd with this work budget.
    Budget(Duration),
}

/// The work cap of the fast path's elimination order and lower bound: linear in the size of
/// the graph, so that it stays a small fraction of a goatd run (whose cost is at least linear
/// as well), plus a constant that lets small graphs always finish.
fn fast_path_work(graph: &UndirectedGraph) -> u64 {
    let size = (graph.num_vertices() + graph.num_edges()) as u64;
    100_000 + 20 * size
}

/// The fast path's decomposition: min-fill, or min-degree if min-fill stops at its caps, or
/// `None` if both do. The width cap is the DP's limit.
fn quick_decomposition(
    graph: &UndirectedGraph,
) -> Result<Option<(TreeDecomposition, &'static str)>> {
    for heuristic in [
        EliminationHeuristic::MinFill,
        EliminationHeuristic::MinDegree,
    ] {
        let elimination = Elimination {
            heuristic,
            max_width: MAX_WIDTH,
            max_work: fast_path_work(graph),
        };
        if let Some(td) = elimination.try_decompose(graph)? {
            return Ok(Some((td, elimination.heuristic_name())));
        }
    }
    Ok(None)
}

impl Schedule {
    fn new(choice: &DecomposerChoice) -> Result<Self> {
        Ok(match choice {
            DecomposerChoice::Goatd(policy) => {
                if policy.initial.is_zero() || policy.max < policy.initial {
                    return Err(Error::Internal(format!(
                        "invalid goatd budget policy {policy:?}: need 0 < initial <= max"
                    )));
                }
                let step = if policy.fast_path {
                    GoatdStep::FastPath
                } else {
                    GoatdStep::Budget(policy.initial)
                };
                Schedule::Goatd {
                    policy: *policy,
                    step,
                }
            }
            DecomposerChoice::Arboretum => Schedule::Once(Arc::new(Arboretum::default())),
            DecomposerChoice::Elimination(h) => Schedule::Once(Arc::new(Elimination::new(*h))),
            DecomposerChoice::Pace(path) => Schedule::Once(Arc::new(PaceTd::new(path.clone()))),
            DecomposerChoice::Custom(d) => Schedule::Once(d.clone()),
        })
    }

    fn name(&self) -> &'static str {
        match self {
            Schedule::Once(d) => d.name(),
            Schedule::Goatd { .. } => "goatd",
        }
    }

    /// Whether the current step is the fast path (so, before the first step, whether the
    /// schedule starts with it and uses a lower bound).
    fn at_fast_path(&self) -> bool {
        matches!(
            self,
            Schedule::Goatd {
                step: GoatdStep::FastPath,
                ..
            }
        )
    }

    /// Runs the decomposer of the current step, and returns its decomposition and the name of
    /// the backend; `None` if the fast path stopped at its caps.
    fn decompose(
        &self,
        graph: &UndirectedGraph,
    ) -> Result<Option<(TreeDecomposition, &'static str)>> {
        match self {
            Schedule::Once(d) => Ok(Some((d.decompose(graph)?, d.name()))),
            Schedule::Goatd { step, .. } => match step {
                GoatdStep::FastPath => quick_decomposition(graph),
                &GoatdStep::Budget(budget) => {
                    let goatd = Goatd {
                        seed: self.seed(),
                        budget: GoatdBudget::Work(budget),
                    };
                    Ok(Some((goatd.decompose(graph)?, goatd.name())))
                }
            },
        }
    }

    fn seed(&self) -> u64 {
        match self {
            Schedule::Goatd { policy, .. } => policy.seed,
            Schedule::Once(_) => 0,
        }
    }

    /// The goatd budget of the current step.
    fn budget(&self) -> Option<Duration> {
        match self {
            Schedule::Goatd {
                step: GoatdStep::Budget(b),
                ..
            } => Some(*b),
            _ => None,
        }
    }

    fn next_step(&self) -> Option<GoatdStep> {
        match self {
            Schedule::Once(_) => None,
            Schedule::Goatd { policy, step } => match *step {
                GoatdStep::FastPath => Some(GoatdStep::Budget(policy.initial)),
                GoatdStep::Budget(b) if b < policy.max => {
                    Some(GoatdStep::Budget(b.saturating_mul(10).min(policy.max)))
                }
                GoatdStep::Budget(_) => None,
            },
        }
    }

    /// The DP's candidate allowance at the current step: worth the next step's budget
    /// (`None` at the last step).
    fn dp_allowance(&self) -> Option<u64> {
        let Schedule::Goatd { policy, .. } = self else {
            return None;
        };
        let Some(GoatdStep::Budget(next)) = self.next_step() else {
            return None;
        };
        let ms = u64::try_from(next.as_micros() / 1000)
            .unwrap_or(u64::MAX)
            .max(1);
        Some(ms.saturating_mul(policy.dp_candidates_per_ms))
    }

    /// Moves to the next step; `false` if there is none.
    fn advance(&mut self) -> bool {
        match self.next_step() {
            Some(next) => {
                if let Schedule::Goatd { step, .. } = self {
                    *step = next;
                }
                true
            }
            None => false,
        }
    }
}

/// The result of one DP attempt.
enum Attempt {
    WidthTooLarge,
    Dp(dp::DpResult),
}
