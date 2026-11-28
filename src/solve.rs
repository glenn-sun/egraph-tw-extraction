//! The end-to-end extraction pipeline.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::circuit::Circuit;
use crate::circuit_to_egraph::{Converted, ConvertedStats, circuit_to_egraph};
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
use crate::greedy::{self, greedy_dag_until};
use crate::memory::live_bytes;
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
    /// The DP stopped at the memory limit or ran out of back-pointer ids.
    #[serde(rename = "oom")]
    OutOfMemory,
}

impl Status {
    /// The status as written in output files.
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

/// How the greedy extraction of a [`solve`] run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum GreedyStatus {
    /// Greedy did not run: no DP attempt needed its bound and no fallback was needed.
    #[serde(rename = "not-run")]
    NotRun,
    /// Greedy found an acyclic extraction.
    #[serde(rename = "found")]
    Found,
    /// Greedy finished and found no acyclic extraction.
    #[serde(rename = "no-extraction")]
    NoExtraction,
    /// Greedy stopped at its deadline.
    #[serde(rename = "deadline")]
    Deadline,
    /// Greedy stopped at the memory limit.
    #[serde(rename = "memory")]
    Memory,
}

/// Which e-graph greedy extraction runs on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
pub enum GreedyInput {
    /// The input e-graph, before simplification.
    #[serde(rename = "original")]
    Original,
    /// The e-graph of the simplified circuit, mapped back to the input for the fallback.
    #[default]
    #[serde(rename = "converted")]
    Converted,
}

impl GreedyInput {
    /// `original` or `converted`.
    pub fn as_str(self) -> &'static str {
        match self {
            GreedyInput::Original => "original",
            GreedyInput::Converted => "converted",
        }
    }
}

/// The default of [`SolveOptions::prune_min_width`].
pub const DEFAULT_PRUNE_MIN_WIDTH: usize = 10;

/// Before the DP, greedy may use 1 / `GREEDY_SHARE` of the time limit.
// Greedy usually takes milliseconds, and its bound only speeds up the DP, which needs the time.
const GREEDY_SHARE: u32 = 10;

/// The adaptive goatd budget policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoatdPolicy {
    /// The seed of goatd's randomized orders.
    pub seed: u64,
    /// The work budget of the first run.
    pub initial: Duration,
    /// The largest work budget.
    pub max: Duration,
    /// The DP's allowance per millisecond of the next decomposition budget, in candidates.
    pub dp_candidates_per_ms: u64,
    /// Try a quick elimination-order decomposition and a treewidth lower bound first.
    pub fast_path: bool,
}

impl Default for GoatdPolicy {
    /// Seed 0, budgets from 1 ms to 1 s, 10,000 candidates per millisecond, with the fast path.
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
    /// A single goatd run with the given work budget.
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
    /// A decomposition read from a PACE `.td` file.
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
    /// The simplification rules (use [`SimplifyOptions::none`] to skip simplification).
    pub simplify: SimplifyOptions,
    /// The tree decomposition algorithm.
    pub decomposer: DecomposerChoice,
    /// Allow cyclic extractions (the setting of Goharshady, Lam and Parreaux, OOPSLA 2024).
    pub allow_cycles: bool,
    /// How the DP ensures acyclicity.
    pub reachability: Reachability,
    /// Prune the DP with the greedy extraction's cost (otherwise greedy runs only as a fallback).
    pub prune: bool,
    /// The e-graph greedy runs on.
    pub greedy_on: GreedyInput,
    /// Run DP attempts on decompositions of at most this width unpruned; `None` prunes all.
    pub prune_min_width: Option<usize>,
    /// Overall wall-clock limit.
    pub timeout: Option<Duration>,
    /// Memory limit of the DP and of greedy extraction in bytes; `None` for no limit.
    pub memory_limit: Option<usize>,
}

impl Default for SolveOptions {
    /// All rules, adaptive goatd, acyclic, SCC reachability, pruning above width 10, 4 GiB.
    fn default() -> Self {
        Self {
            simplify: SimplifyOptions::all(),
            decomposer: DecomposerChoice::default(),
            allow_cycles: false,
            reachability: Reachability::Scc,
            prune: true,
            greedy_on: GreedyInput::Converted,
            prune_min_width: Some(DEFAULT_PRUNE_MIN_WIDTH),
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
    /// The backend name.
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
    /// How it ended: `optimal`, `no-solution`, `work-limit`, `deadline`, `memory` or `arena-full`.
    pub result: &'static str,
    /// Whether it ran with a pruning bound.
    pub pruned: bool,
    /// Wall-clock time in seconds.
    pub seconds: f64,
}

/// Statistics of the decomposition stage.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DecompositionStats {
    /// The backend's name.
    pub decomposer: String,
    /// The runs, in order.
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
    /// Greedy extraction for the pruning bound.
    pub greedy: f64,
    /// Greedy extraction run afterwards for the fallback.
    pub fallback: f64,
    /// Simplified circuit to e-graph, for greedy on the converted e-graph.
    pub greedy_convert: f64,
    /// Mapping the greedy fallback back to the input e-graph and checking it.
    pub greedy_map_back: f64,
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

/// Statistics of a [`solve`] run, serializable as JSON.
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
    /// How greedy extraction ended.
    pub greedy: GreedyStatus,
    /// The e-graph greedy ran on.
    pub greedy_input: GreedyInput,
    /// The DAG cost on the input e-graph of [`Solution::greedy`], if set.
    pub greedy_cost: Option<f64>,
    /// The DAG cost of greedy's extraction of the converted e-graph, if greedy found one there.
    pub greedy_converted_cost: Option<f64>,
    /// The size of the converted e-graph, if it was built.
    pub greedy_converted: Option<ConvertedStats>,
    /// The pruning bound of the last DP attempt (or, with no minimum width, greedy's bound).
    pub pruning_bound: Option<f64>,
    /// The width up to which DP attempts ran unpruned.
    pub prune_min_width: Option<usize>,
    /// Simplification: sizes before and after, per-rule statistics.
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
    /// The optimal extraction: `Some` exactly when the status is [`Status::Optimal`].
    pub extraction: Option<Extraction>,
    /// The DAG cost of [`extraction`](Self::extraction), equal to the DP's optimum.
    pub dag_cost: Option<f64>,
    /// The tree cost of [`extraction`](Self::extraction) (infinite if it is cyclic).
    pub tree_cost: Option<f64>,
    /// The greedy extraction of the input e-graph (from the converted one only as the fallback).
    pub greedy: Option<Extraction>,
    /// Statistics.
    pub stats: SolveStats,
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

/// A greedy run: how it ended and its extraction.
struct Greedy {
    status: GreedyStatus,
    extraction: Option<Extraction>,
}

impl Greedy {
    const NOT_RUN: Greedy = Greedy {
        status: GreedyStatus::NotRun,
        extraction: None,
    };

    /// Runs greedy extraction within `deadline` and `memory_limit`, adding its time to `time`.
    fn run(
        egraph: &EGraph,
        deadline: Option<Instant>,
        memory_limit: Option<usize>,
        time: &mut f64,
    ) -> Self {
        let t = Instant::now();
        let (status, extraction) = match greedy_dag_until(egraph, deadline, memory_limit) {
            Ok(Some(e)) => (GreedyStatus::Found, Some(e)),
            Ok(None) => (GreedyStatus::NoExtraction, None),
            Err(greedy::Limit::Deadline) => (GreedyStatus::Deadline, None),
            Err(greedy::Limit::Memory) => (GreedyStatus::Memory, None),
        };
        *time += secs(t);
        Self { status, extraction }
    }

    /// Whether greedy finished and found no acyclic extraction.
    fn found_none(&self) -> bool {
        self.status == GreedyStatus::NoExtraction
    }
}

/// Greedy extraction in [`solve`]: its input, its last run and the converted e-graph, if built.
struct GreedyStage<'a> {
    /// The input e-graph of [`solve`].
    egraph: &'a EGraph,
    input: GreedyInput,
    allow_cycles: bool,
    memory_limit: Option<usize>,
    /// The last run.
    run: Greedy,
    /// The DAG cost of the last run's extraction on the e-graph it ran on.
    cost: Option<f64>,
    /// The converted e-graph, once built.
    converted: Option<Converted>,
}

impl<'a> GreedyStage<'a> {
    fn new(egraph: &'a EGraph, options: &SolveOptions) -> Self {
        Self {
            egraph,
            input: options.greedy_on,
            allow_cycles: options.allow_cycles,
            memory_limit: options.memory_limit,
            run: Greedy::NOT_RUN,
            cost: None,
            converted: None,
        }
    }

    fn has_run(&self) -> bool {
        self.run.status != GreedyStatus::NotRun
    }

    /// The pruning bound from greedy's cost, if it found an extraction.
    fn bound(&self) -> Option<f64> {
        self.cost.map(pruning_bound)
    }

    /// Runs greedy within `deadline` and the memory limit, adding its time to `time`. On the
    /// converted e-graph, `circuit` (the simplified circuit) is converted first, once, adding
    /// that time to `convert_time`; without a circuit, greedy does not run.
    fn run(
        &mut self,
        circuit: Option<&Circuit>,
        deadline: Option<Instant>,
        time: &mut f64,
        convert_time: &mut f64,
    ) -> Result<()> {
        let input = match self.input {
            GreedyInput::Original => self.egraph,
            GreedyInput::Converted => {
                let Some(circuit) = circuit else {
                    return Ok(());
                };
                if self.converted.is_none() {
                    // The conversion cannot be interrupted; it is linear in the circuit, but
                    // it is not started above the memory limit (greedy would stop there).
                    if self
                        .memory_limit
                        .is_some_and(|l| live_bytes().is_some_and(|b| b > l))
                    {
                        self.set(Greedy {
                            status: GreedyStatus::Memory,
                            extraction: None,
                        });
                        return Ok(());
                    }
                    let t = Instant::now();
                    let converted = circuit_to_egraph(circuit);
                    *convert_time += secs(t);
                    match converted {
                        Ok(c) => self.converted = Some(c),
                        // Fixing input-less OR gates to false reached the root, so there is
                        // no extraction at all (the simplifier never produces such gates).
                        Err(Error::Unsatisfiable) => {
                            self.set(Greedy {
                                status: GreedyStatus::NoExtraction,
                                extraction: None,
                            });
                            return Ok(());
                        }
                        Err(e) => return Err(e),
                    }
                }
                &self.converted.as_ref().expect("converted above").egraph
            }
        };
        let run = Greedy::run(input, deadline, self.memory_limit, time);
        self.cost = run.extraction.as_ref().map(|e| e.dag_cost(input));
        self.run = run;
        Ok(())
    }

    fn set(&mut self, run: Greedy) {
        self.cost = None;
        self.run = run;
    }

    /// Maps greedy's extraction `ex` of the converted e-graph back to the input e-graph and
    /// checks that it is valid and costs no more than `ex`.
    fn map_back(&self, ex: &Extraction) -> Result<Extraction> {
        let converted = self
            .converted
            .as_ref()
            .expect("greedy ran on the converted e-graph");
        let mapped = converted
            .map_back(self.egraph, ex, self.allow_cycles)
            .ok_or_else(|| {
                Error::Internal(
                    "the roots are not derivable from the e-nodes of greedy's extraction of \
                     the converted e-graph"
                        .into(),
                )
            })?;
        let checked = if self.allow_cycles {
            mapped.check_allow_cycles(self.egraph)
        } else {
            mapped.check(self.egraph)
        };
        checked.map_err(|e| {
            Error::Internal(format!(
                "the mapped-back greedy extraction fails its check: {e}"
            ))
        })?;
        let cost = mapped.dag_cost(self.egraph);
        let converted_cost = self.cost.expect("an extraction has a cost");
        if cost > pruning_bound(converted_cost) {
            return Err(Error::Internal(format!(
                "the mapped-back greedy extraction costs {cost}, more than its {converted_cost} \
                 on the converted e-graph"
            )));
        }
        Ok(mapped)
    }
}

/// Computes an optimal acyclic extraction of `egraph`.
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
        greedy: GreedyStatus::NotRun,
        greedy_input: options.greedy_on,
        greedy_cost: None,
        greedy_converted_cost: None,
        greedy_converted: None,
        pruning_bound: None,
        prune_min_width: options.prune_min_width,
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
                  mut greedy: GreedyStage<'_>,
                  circuit: Option<&Circuit>,
                  extraction: Option<Extraction>|
     -> Result<Solution> {
        // Without an optimum, the greedy extraction is the fallback: run greedy if it has not
        // run or stopped at its deadline, until the overall deadline. (An infeasible e-graph
        // has nothing to fall back on, and a run that hit the memory limit would hit it again.)
        let fallback = matches!(
            status,
            Status::Timeout | Status::WidthTooLarge | Status::OutOfMemory
        );
        if fallback
            && matches!(
                greedy.run.status,
                GreedyStatus::NotRun | GreedyStatus::Deadline
            )
        {
            greedy.run(
                circuit,
                deadline,
                &mut times.fallback,
                &mut times.greedy_convert,
            )?;
        }
        stats.greedy = greedy.run.status;
        stats.greedy_converted = greedy.converted.as_ref().map(|c| c.stats);
        let greedy_extraction = match greedy.input {
            GreedyInput::Original => {
                stats.greedy_cost = greedy.cost;
                greedy.run.extraction.take()
            }
            GreedyInput::Converted => {
                stats.greedy_converted_cost = greedy.cost;
                match &greedy.run.extraction {
                    Some(ex) if fallback => {
                        let t = Instant::now();
                        let mapped = greedy.map_back(ex)?;
                        times.greedy_map_back = secs(t);
                        stats.greedy_cost = Some(mapped.dag_cost(egraph));
                        Some(mapped)
                    }
                    _ => None,
                }
            }
        };
        times.total = secs(start);
        stats.status = status;
        stats.times = times;
        let dag_cost = extraction.as_ref().map(|e| e.dag_cost(egraph));
        let tree_cost = extraction.as_ref().map(|e| e.tree_cost(egraph));
        Ok(Solution {
            status,
            extraction,
            dag_cost,
            tree_cost,
            greedy: greedy_extraction,
            stats,
        })
    };

    // 1. Greedy upper bound, within its share of the time limit. If every DP attempt is
    // pruned, it runs here on the input e-graph, or after simplification on the converted
    // one; with a minimum width, before the first DP attempt above it.
    let mut greedy = GreedyStage::new(egraph, options);
    let greedy_first = options.prune && options.prune_min_width.is_none();
    // The deadline of a greedy run for the bound that starts now.
    let share = || {
        options.timeout.map(|t| {
            let d = Instant::now() + t / GREEDY_SHARE;
            deadline.map_or(d, |e| d.min(e))
        })
    };
    if greedy_first && options.greedy_on == GreedyInput::Original {
        let greedy_deadline = options.timeout.map(|t| start + t / GREEDY_SHARE);
        greedy.run(
            None,
            greedy_deadline,
            &mut times.greedy,
            &mut times.greedy_convert,
        )?;
        stats.pruning_bound = greedy.bound();
    }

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
                .and_then(|()| finish(Status::Infeasible, stats, times, greedy, None, None));
        }
        Err(e) => return Err(e),
    }

    // Greedy on the converted e-graph of the simplified circuit.
    if greedy_first && options.greedy_on == GreedyInput::Converted {
        greedy.run(
            Some(&circuit),
            share(),
            &mut times.greedy,
            &mut times.greedy_convert,
        )?;
        stats.pruning_bound = greedy.bound();
    }

    // 4. SCCs.
    let t = Instant::now();
    let sccs = Sccs::new(&circuit);
    stats.sccs = Some(sccs.stats());
    times.sccs = secs(t);

    // 5-7. Decompose, build the nice decomposition and its colouring, run the DP. With goatd,
    // a DP attempt that needs more work than the next decomposition budget is worth triggers
    // that decomposition and a new attempt.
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
    // The pruning bound of the last DP attempt.
    let mut bound = None;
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
            // Pruning: always (with greedy's bound, if it found an extraction), or with a
            // minimum width only above it, running greedy before the first such attempt.
            bound = if !options.prune || options.prune_min_width.is_some_and(|w| td.width() <= w) {
                None
            } else {
                if !greedy.has_run() {
                    greedy.run(
                        Some(&circuit),
                        share(),
                        &mut times.greedy,
                        &mut times.greedy_convert,
                    )?;
                }
                greedy.bound()
            };
            if options.prune_min_width.is_some() {
                stats.pruning_bound = bound;
            }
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
                pruned: bound.is_some(),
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
            return finish(
                Status::WidthTooLarge,
                stats,
                times,
                greedy,
                Some(&circuit),
                None,
            );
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
            return consistent_infeasible(options, &greedy).and_then(|()| {
                finish(
                    Status::Infeasible,
                    stats,
                    times,
                    greedy,
                    Some(&circuit),
                    None,
                )
            });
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
            return finish(status, stats, times, greedy, Some(&circuit), None);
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
    // Greedy's cost (on the e-graph it ran on, which has the same optimum) bounds the optimum.
    if let Some(g) = greedy.cost
        && dag_cost > pruning_bound(g)
    {
        return Err(Error::Internal(format!(
            "the optimum {dag_cost} is worse than the greedy cost {g}"
        )));
    }
    if greedy.run.found_none() && !options.allow_cycles {
        return Err(Error::Internal(
            "greedy found no acyclic extraction, but the DP did".into(),
        ));
    }
    times.check = secs(t);
    finish(
        Status::Optimal,
        stats,
        times,
        greedy,
        Some(&circuit),
        Some(extraction),
    )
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
    pub simplify: Option<SimplifyStats>,
    /// SCCs of the (simplified) circuit.
    pub sccs: Option<SccStats>,
    /// The decomposition.
    pub decomposition: Option<DecompositionStats>,
    /// Time per stage (only `convert`, `simplify`, `sccs`, `decompose`, `nice` and `total`).
    pub times: StageTimes,
}

/// Runs the stages of [`solve`] up to the tree decomposition.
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
fn consistent_infeasible(options: &SolveOptions, greedy: &GreedyStage<'_>) -> Result<()> {
    if greedy.run.extraction.is_some() {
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
