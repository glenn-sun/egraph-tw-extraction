//! Command-line interface: optimal extraction of an e-graph in the egraph-serialize JSON format,
//! with output in extraction-gym's result format. Run with `--help` for usage.

#![warn(missing_docs)]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use egraph_tw_extraction::decompose::{EliminationHeuristic, pace};
use egraph_tw_extraction::memory::{self, CountingAllocator};
use egraph_tw_extraction::simplify::simplify;
use egraph_tw_extraction::{
    Conversion, DecomposeReport, DecomposerChoice, EGraph, Extraction, GoatdPolicy, Reachability,
    SimplifyOptions, Solution, SolveOptions, SolveStats, Status, UndirectedGraph, decompose_only,
    solve,
};
use indexmap::IndexMap;
use serde::Serialize;

/// Counting live heap bytes lets the DP enforce `--memory-limit` against actual usage.
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The default of `--memory-limit`, in MiB.
const DEFAULT_MEMORY_LIMIT_MB: f64 = 4096.0;

const HELP: &str = "\
egraph-tw-extraction: optimal acyclic e-graph extraction via treewidth

USAGE:
    egraph-tw-extraction <INPUT.json> [OPTIONS]

INPUT is an e-graph in the egraph-serialize JSON format (as used by extraction-gym).

OPTIONS:
    --out <FILE>            Write the result in extraction-gym's format (name, extractor,
                            tree, dag, micros) plus `status`, `fallback` and `choices`
                            (the chosen e-node of each e-class)
    --stats <FILE>          Write statistics as JSON: circuit sizes before and after
                            simplification, per-rule removals, SCCs, decomposition width,
                            bags and joins, DP states, time per stage, status
    --decomposer <D>        goatd (default), arboretum, min-fill, min-degree, or
                            pace:<FILE.td> (a PACE tree decomposition of the simplified
                            circuit's graph; see --write-gr)
    --goatd-budget <S>      Run goatd once with a work budget of S seconds instead of the
                            adaptive policy (a quick min-fill decomposition first, then
                            goatd from 1 ms, escalating up to 1 s for wide graphs)
    --no-fast-path          With goatd's adaptive policy, skip the quick min-fill
                            decomposition and lower bound and start with goatd
    --no-simplify           Skip the simplification rules
    --rules <LIST>          Apply only these simplification rules: comma-separated names or
                            numbers 1-7 (remove-unreachable, contract-indegree-one,
                            contract-same-gate, same-gate-no-shortcut, factoring,
                            remove-lone-or-loops, collect-variables), `all` or `none`
    --allow-cycles          Allow cyclic extractions (no acyclicity requirement)
    --no-prune              Do not prune the DP with the greedy upper bound
    --reach <R>             How the DP ensures acyclicity, all with the same optimum: scc
                            (default; reachability only between vertices of the same
                            nontrivial SCC), all (reachability between all true bag
                            vertices, as in the 2024 preprint; slower) or order (a linear
                            order of the true bag vertices of each nontrivial SCC instead
                            of their reachability)
    --timeout <S>           Stop after S seconds (wall clock)
    --memory-limit <MB>     Stop before the process's heap would exceed MB mebibytes
                            (default 4096; 0 for no limit). Checked by the DP, which uses
                            nearly all of the memory
    --write-gr <FILE>       Write the simplified circuit's graph in PACE .gr format (for an
                            external tree decomposition solver), then solve as usual
    --decompose-only        Stop after the tree decomposition: no DP and no --out file.
                            --stats then gets the circuit sizes, SCCs and decomposition;
                            with goatd's adaptive policy every budget (1 ms to 1 s) runs,
                            without the fast path, and the narrowest decomposition is
                            reported
    -q, --quiet             Do not print the summary line
    -h, --help              Print this help
    -V, --version           Print the version

EXIT STATUS:
    0   optimal extraction found (with --decompose-only: decomposed)
    1   error (unreadable input, bad decomposition file, internal error)
    2   invalid command line
    10  infeasible: no acyclic extraction exists (with --allow-cycles: no extraction)
    11  timeout
    12  the tree decomposition is too wide (width above 63)
    13  memory limit exceeded

On a status other than optimal, --out still gets a file: its `status` field says why, and if
a greedy extraction exists it is written with `fallback: true` (it is not optimal); otherwise
`tree` and `dag` are null.
";

/// Parsed command line.
struct Args {
    input: PathBuf,
    out: Option<PathBuf>,
    stats: Option<PathBuf>,
    write_gr: Option<PathBuf>,
    decompose_only: bool,
    quiet: bool,
    options: SolveOptions,
}

fn parse_path(s: &OsStr) -> Result<PathBuf, &'static str> {
    Ok(s.into())
}

fn parse_seconds(s: &str) -> Result<Duration> {
    let secs: f64 = s
        .parse()
        .with_context(|| format!("invalid number of seconds {s:?}"))?;
    Duration::try_from_secs_f64(secs).map_err(|_| anyhow!("invalid number of seconds {s:?}"))
}

fn parse_args() -> Result<Option<Args>> {
    let mut args = pico_args::Arguments::from_env();
    if args.contains(["-h", "--help"]) {
        print!("{HELP}");
        return Ok(None);
    }
    if args.contains(["-V", "--version"]) {
        println!("egraph-tw-extraction {}", env!("CARGO_PKG_VERSION"));
        return Ok(None);
    }
    let out = args.opt_value_from_os_str("--out", parse_path)?;
    let stats = args.opt_value_from_os_str("--stats", parse_path)?;
    let write_gr = args.opt_value_from_os_str("--write-gr", parse_path)?;
    let decomposer: Option<String> = args.opt_value_from_str("--decomposer")?;
    let goatd_budget: Option<String> = args.opt_value_from_str("--goatd-budget")?;
    let no_fast_path = args.contains("--no-fast-path");
    let no_simplify = args.contains("--no-simplify");
    let rules: Option<String> = args.opt_value_from_str("--rules")?;
    let allow_cycles = args.contains("--allow-cycles");
    let no_prune = args.contains("--no-prune");
    let reach: Option<String> = args.opt_value_from_str("--reach")?;
    let decompose_only = args.contains("--decompose-only");
    let timeout: Option<String> = args.opt_value_from_str("--timeout")?;
    let memory_limit: Option<f64> = args.opt_value_from_str("--memory-limit")?;
    let quiet = args.contains(["-q", "--quiet"]);
    let input: PathBuf = args
        .free_from_os_str(parse_path)
        .map_err(|_| anyhow!("missing input file (see --help)"))?;
    let rest = args.finish();
    if !rest.is_empty() {
        bail!("unexpected arguments {rest:?} (see --help)");
    }

    let simplify = match (no_simplify, rules) {
        (true, Some(_)) => bail!("--no-simplify and --rules cannot be combined"),
        (true, None) => SimplifyOptions::none(),
        (false, Some(list)) => SimplifyOptions::from_rule_list(&list)?,
        (false, None) => SimplifyOptions::all(),
    };
    let mut policy = GoatdPolicy::default();
    if let Some(b) = &goatd_budget {
        let budget = parse_seconds(b)?;
        if budget.is_zero() {
            bail!("--goatd-budget must be positive");
        }
        policy = GoatdPolicy::fixed(budget);
    }
    if no_fast_path {
        policy.fast_path = false;
    }
    let decomposer = match decomposer.as_deref() {
        None | Some("goatd") => DecomposerChoice::Goatd(policy),
        Some(other) if goatd_budget.is_some() || no_fast_path => {
            bail!("--goatd-budget and --no-fast-path only apply to goatd, not {other:?}")
        }
        Some("arboretum") => DecomposerChoice::Arboretum,
        Some("min-fill") => DecomposerChoice::Elimination(EliminationHeuristic::MinFill),
        Some("min-degree") => DecomposerChoice::Elimination(EliminationHeuristic::MinDegree),
        Some(d) => match d.strip_prefix("pace:") {
            Some(path) if !path.is_empty() => DecomposerChoice::Pace(path.into()),
            _ => bail!(
                "unknown decomposer {d:?} (expected goatd, arboretum, min-fill, min-degree or \
                 pace:<file.td>)"
            ),
        },
    };
    let reachability = match reach.as_deref() {
        None | Some("scc") => Reachability::Scc,
        Some("all") => Reachability::All,
        Some("order") => Reachability::Order,
        Some(r) => bail!("unknown --reach {r:?} (expected scc, all or order)"),
    };
    if decompose_only && out.is_some() {
        bail!("--decompose-only writes no extraction; use --stats instead of --out");
    }
    let mb = memory_limit.unwrap_or(DEFAULT_MEMORY_LIMIT_MB);
    let memory_limit = if mb == 0.0 {
        None
    } else if mb > 0.0 && mb.is_finite() {
        Some((mb * 1024.0 * 1024.0) as usize)
    } else {
        bail!("invalid --memory-limit {mb}");
    };
    Ok(Some(Args {
        input,
        out,
        stats,
        write_gr,
        decompose_only,
        quiet,
        options: SolveOptions {
            simplify,
            decomposer,
            allow_cycles,
            reachability,
            prune: !no_prune,
            timeout: timeout.as_deref().map(parse_seconds).transpose()?,
            memory_limit,
        },
    }))
}

/// The `--out` file: extraction-gym's fields first, then ours.
#[derive(Serialize)]
struct GymResult<'a> {
    name: String,
    extractor: &'static str,
    tree: Option<f64>,
    dag: Option<f64>,
    micros: u128,
    status: Status,
    /// Whether the extraction is the greedy fallback rather than an optimal one.
    fallback: bool,
    choices: Option<IndexMap<&'a str, &'a str>>,
}

/// The `--stats` file.
#[derive(Serialize)]
struct StatsFile<'a> {
    name: String,
    version: &'static str,
    /// The peak live heap of the whole process, in bytes.
    peak_heap_bytes: Option<usize>,
    #[serde(flatten)]
    stats: &'a SolveStats,
}

/// The `--stats` file of `--decompose-only`.
#[derive(Serialize)]
struct DecomposeStatsFile<'a> {
    name: String,
    version: &'static str,
    mode: &'static str,
    peak_heap_bytes: Option<usize>,
    #[serde(flatten)]
    report: &'a DecomposeReport,
}

fn run_decompose_only(args: &Args, egraph: &EGraph, name: &str) -> Result<Status> {
    let report = decompose_only(egraph, &args.options)?;
    if let Some(path) = &args.stats {
        let file = DecomposeStatsFile {
            name: name.to_owned(),
            version: env!("CARGO_PKG_VERSION"),
            mode: "decompose-only",
            peak_heap_bytes: memory::peak_bytes(),
            report: &report,
        };
        write_json(path, &file)?;
    }
    if !args.quiet {
        match (&report.decomposition, &report.simplify) {
            (Some(d), Some(s)) => println!(
                "{name}: |V| {} -> {}, |E| {} -> {}, width {} ({}), {:.3} s",
                s.before.vertices,
                s.after.vertices,
                s.before.edges,
                s.after.edges,
                d.width,
                d.decomposer,
                report.times.total
            ),
            _ => println!("{name}: infeasible (found by simplification)"),
        }
    }
    Ok(if report.infeasible {
        Status::Infeasible
    } else {
        Status::Optimal
    })
}

fn exit_code(status: Status) -> u8 {
    match status {
        Status::Optimal => 0,
        Status::Infeasible => 10,
        Status::Timeout => 11,
        Status::WidthTooLarge => 12,
        Status::OutOfMemory => 13,
    }
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    std::fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))
}

/// Writes the graph of the simplified circuit, as [`solve()`] will decompose it.
fn write_graph(egraph: &EGraph, options: &SolveOptions, path: &Path) -> Result<()> {
    let mut circuit = Conversion::new(egraph).circuit;
    let mut simplify_options = options.simplify.clone();
    simplify_options.allow_cycles = options.allow_cycles;
    simplify(&mut circuit, &simplify_options)
        .context("simplification proves that there is no solution; no graph to write")?;
    let graph = UndirectedGraph::from_circuit(&circuit)?;
    let file = std::fs::File::create(path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    pace::write_gr(&graph, std::io::BufWriter::new(file))?;
    Ok(())
}

fn run(args: Args) -> Result<Status> {
    let name = args.input.display().to_string();
    let egraph =
        EGraph::from_path(&args.input).with_context(|| format!("failed to load {name}"))?;
    if let Some(path) = &args.write_gr {
        write_graph(&egraph, &args.options, path)?;
    }
    if args.decompose_only {
        return run_decompose_only(&args, &egraph, &name);
    }
    let start = Instant::now();
    let solution: Solution = solve(&egraph, &args.options)?;
    let micros = start.elapsed().as_micros();
    let status = solution.status;

    let (extraction, fallback): (Option<&Extraction>, bool) = match &solution.extraction {
        Some(e) => (Some(e), false),
        None => (solution.greedy.as_ref(), solution.greedy.is_some()),
    };
    let finite = |x: f64| Some(x).filter(|x| x.is_finite());
    let tree = extraction.and_then(|e| finite(e.tree_cost(&egraph)));
    let dag = extraction.map(|e| e.dag_cost(&egraph));
    if let Some(path) = &args.out {
        let choices = extraction.map(|e| {
            e.restrict_to_reachable(&egraph)
                .iter()
                .map(|(c, n)| (egraph.class_id(c), egraph.node_id(n)))
                .collect()
        });
        let result = GymResult {
            name: name.clone(),
            extractor: if args.options.allow_cycles {
                "egraph-tw-extraction-allow-cycles"
            } else {
                "egraph-tw-extraction"
            },
            tree,
            dag,
            micros,
            status,
            fallback,
            choices,
        };
        write_json(path, &result)?;
    }
    if let Some(path) = &args.stats {
        let file = StatsFile {
            name: name.clone(),
            version: env!("CARGO_PKG_VERSION"),
            peak_heap_bytes: memory::peak_bytes(),
            stats: &solution.stats,
        };
        write_json(path, &file)?;
    }
    if !args.quiet {
        let width = solution
            .stats
            .decomposition
            .as_ref()
            .map_or("-".to_owned(), |d| d.width.to_string());
        let cost = match (dag, fallback) {
            (Some(c), false) => format!("dag cost {c}"),
            (Some(c), true) => format!("greedy fallback dag cost {c}"),
            (None, _) => "no extraction".to_owned(),
        };
        println!(
            "{name}: {status}, {cost}, width {width}, {:.3} s",
            micros as f64 / 1e6
        );
    }
    Ok(status)
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::from(2);
        }
    };
    match run(args) {
        Ok(status) => ExitCode::from(exit_code(status)),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
