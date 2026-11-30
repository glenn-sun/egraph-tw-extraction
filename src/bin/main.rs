//! Optimal e-graph extraction via dynamic programming over tree decompositions

#![warn(missing_docs)]

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use egraph_tw_extraction::decompose::{EliminationHeuristic, pace};
use egraph_tw_extraction::export::{self, ExportOptions};
use egraph_tw_extraction::memory::{self, CountingAllocator};
use egraph_tw_extraction::simplify::simplify;
use egraph_tw_extraction::{
    Circuit, Conversion, DecomposerChoice, EGraph, Error, Extraction, GoatdPolicy, SimplifyOptions,
    Solution, SolveOptions, SolveStats, Status, UndirectedGraph, solve,
};
use indexmap::IndexMap;
use serde::Serialize;

/// Counting live heap bytes lets the DP enforce `--memory-limit` against actual usage.
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The default of `--memory-limit`, in MiB.
const DEFAULT_MEMORY_LIMIT_MB: f64 = 4096.0;

const HELP: &str = "\
egraph-tw-extraction: Optimal e-graph extraction via dynamic programming over tree decompositions

USAGE:
    egraph-tw-extraction <INPUT.json> [OPTIONS]

INPUT is an e-graph in the egraph-serialize JSON format.

OPTIONS:
    --out <FILE>            Write the result as JSON (in extraction-gym's format)
    --stats <FILE>          Write run statistics as JSON
    --decomposer <D>        goatd (default), arboretum, min-fill, min-degree or pace:<FILE.td>
    --goatd-budget <S>      Run goatd once with a work budget of S seconds
    --no-fast-path          Skip the min-fill decomposition tried before goatd
    --no-simplify           Skip simplification
    --rules <LIST>          Comma-separated simplification rules (names or 1-7), all or none
    --allow-cycles          Allow extractions to contain cyclic terms
    --no-prune              Do not prune the DP with the greedy upper bound
    --prune-min-width <W>   Prune only DP attempts of width above W (default 10), or none
                            to prune all
    --timeout <S>           Stop after S seconds
    --memory-limit <MB>     Heap limit in MiB (default 4096; 0 for none)
    --write-gr <FILE>       Write the simplified circuit's graph in PACE .gr format
    --write-egraph <FILE>   Write the simplified problem as an e-graph
    --write-lp <FILE>       Write the simplified problem as an integer linear program
    --write-wcnf <FILE>     Write the simplified problem as weighted MaxSAT
    --read-egraph <FILE>    Map an extraction of the --write-egraph problem back to INPUT
    --read-lp <FILE>        Map a solution of the --write-lp problem back to INPUT
    --read-wcnf <FILE>      Map a solution of the --write-wcnf problem back to INPUT
    -q, --quiet             Do not print the summary line
    -h, --help              Print this help

EXIT STATUS:
    0   optimal (with --write-* or --read-*: success)
    1   error
    2   invalid command line
    10  infeasible
    11  timeout
    12  tree decomposition too wide
    13  memory limit exceeded
";

/// The formats of `--write-*`.
#[derive(Clone, Copy)]
enum Format {
    EGraph,
    Gr,
    Lp,
    Wcnf,
}

/// Parsed command line.
struct Args {
    input: PathBuf,
    out: Option<PathBuf>,
    stats: Option<PathBuf>,
    /// The `--write-*` files.
    write: Vec<(Format, PathBuf)>,
    /// The `--read-*` file.
    read: Option<(Format, PathBuf)>,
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
    let out = args.opt_value_from_os_str("--out", parse_path)?;
    let stats = args.opt_value_from_os_str("--stats", parse_path)?;
    let mut write = Vec::new();
    for (option, format) in [
        ("--write-gr", Format::Gr),
        ("--write-egraph", Format::EGraph),
        ("--write-lp", Format::Lp),
        ("--write-wcnf", Format::Wcnf),
    ] {
        let path = args.opt_value_from_os_str(option, parse_path)?;
        write.extend(path.map(|p| (format, p)));
    }
    let mut read = Vec::new();
    for (option, format) in [
        ("--read-egraph", Format::EGraph),
        ("--read-lp", Format::Lp),
        ("--read-wcnf", Format::Wcnf),
    ] {
        let path = args.opt_value_from_os_str(option, parse_path)?;
        read.extend(path.map(|p| (format, p)));
    }
    let decomposer: Option<String> = args.opt_value_from_str("--decomposer")?;
    let goatd_budget: Option<String> = args.opt_value_from_str("--goatd-budget")?;
    let no_fast_path = args.contains("--no-fast-path");
    let no_simplify = args.contains("--no-simplify");
    let rules: Option<String> = args.opt_value_from_str("--rules")?;
    let allow_cycles = args.contains("--allow-cycles");
    let no_prune = args.contains("--no-prune");
    let prune_min_width: Option<String> = args.opt_value_from_str("--prune-min-width")?;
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

    if !write.is_empty() && !read.is_empty() {
        bail!("--write-* and --read-* cannot be combined");
    }
    if !write.is_empty() && (out.is_some() || stats.is_some()) {
        bail!("--write-* cannot be combined with --out or --stats");
    }
    if read.len() > 1 {
        bail!("only one --read-* can be given");
    }
    if !read.is_empty() {
        let solver_options = [
            ("--stats", stats.is_some()),
            ("--decomposer", decomposer.is_some()),
            ("--goatd-budget", goatd_budget.is_some()),
            ("--no-fast-path", no_fast_path),
            ("--no-prune", no_prune),
            ("--prune-min-width", prune_min_width.is_some()),
            ("--timeout", timeout.is_some()),
            ("--memory-limit", memory_limit.is_some()),
        ];
        if let Some((option, _)) = solver_options.iter().find(|(_, given)| *given) {
            bail!("--read-* cannot be combined with {option}");
        }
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
    let prune_min_width =
        match prune_min_width.as_deref() {
            None => SolveOptions::default().prune_min_width,
            Some(_) if no_prune => bail!("--prune-min-width and --no-prune cannot be combined"),
            Some("none") => None,
            Some(w) => Some(w.parse().map_err(|_| {
                anyhow!("invalid --prune-min-width {w:?} (expected a width or none)")
            })?),
        };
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
        write,
        read: read.pop(),
        quiet,
        options: SolveOptions {
            simplify,
            decomposer,
            allow_cycles,
            prune: !no_prune,
            prune_min_width,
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
    status: &'static str,
    /// Whether the extraction is the greedy fallback rather than an optimal one.
    fallback: bool,
    choices: Option<IndexMap<&'a str, &'a str>>,
}

impl<'a> GymResult<'a> {
    fn new(
        name: String,
        extractor: &'static str,
        egraph: &'a EGraph,
        extraction: Option<&Extraction>,
        micros: u128,
        status: &'static str,
        fallback: bool,
    ) -> Self {
        let tree = extraction.map(|e| e.tree_cost(egraph));
        let choices = extraction.map(|e| {
            e.restrict_to_reachable(egraph)
                .iter()
                .map(|(c, n)| (egraph.class_id(c), egraph.node_id(n)))
                .collect()
        });
        GymResult {
            name,
            extractor,
            tree: tree.filter(|x| x.is_finite()),
            dag: extraction.map(|e| e.dag_cost(egraph)),
            micros,
            status,
            fallback,
            choices,
        }
    }
}

/// The `--stats` file.
#[derive(Serialize)]
struct StatsFile<'a> {
    name: String,
    /// The peak live heap of the whole process, in bytes.
    peak_heap_bytes: Option<usize>,
    #[serde(flatten)]
    stats: &'a SolveStats,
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

/// The simplified circuit of `egraph`, as [`solve()`] will decompose it.
fn simplified_circuit(egraph: &EGraph, options: &SolveOptions) -> Result<Circuit, Error> {
    let mut circuit = Conversion::new(egraph).circuit;
    let mut simplify_options = options.simplify.clone();
    simplify_options.allow_cycles = options.allow_cycles;
    simplify(&mut circuit, &simplify_options)?;
    Ok(circuit)
}

fn export_options(options: &SolveOptions) -> ExportOptions {
    ExportOptions {
        allow_cycles: options.allow_cycles,
        ..ExportOptions::default()
    }
}

/// Writes the simplified problem to the `--write-*` files.
fn run_write(args: &Args, egraph: &EGraph, name: &str) -> Result<u8> {
    let circuit = match simplified_circuit(egraph, &args.options) {
        Ok(circuit) => circuit,
        Err(Error::Unsatisfiable) => {
            if !args.quiet {
                println!("{name}: {}, no extraction", Status::Infeasible);
            }
            return Ok(exit_code(Status::Infeasible));
        }
        Err(e) => return Err(e.into()),
    };
    let options = export_options(&args.options);
    for (format, path) in &args.write {
        let file = std::fs::File::create(path)
            .with_context(|| format!("failed to create {}", path.display()))?;
        let written: Result<(), Error> = match format {
            Format::EGraph => export::write_egraph(&circuit, egraph, file).map(drop),
            Format::Gr => UndirectedGraph::from_circuit(&circuit)
                .map_err(Error::from)
                .and_then(|graph| Ok(pace::write_gr(&graph, file)?)),
            Format::Lp => export::write_lp(&circuit, egraph, &options, file)
                .map(drop)
                .map_err(Error::from),
            Format::Wcnf => export::write_wcnf(&circuit, egraph, &options, file)
                .map(drop)
                .map_err(Error::from),
        };
        written.with_context(|| format!("failed to write {}", path.display()))?;
    }
    Ok(0)
}

/// Maps the solution in the `--read-*` file back to an extraction of `egraph`.
fn run_read(args: &Args, egraph: &EGraph, name: &str) -> Result<u8> {
    let (format, path) = args.read.as_ref().expect("a --read-* option");
    let start = Instant::now();
    let circuit = simplified_circuit(egraph, &args.options)?;
    let options = export_options(&args.options);
    let file =
        std::fs::File::open(path).with_context(|| format!("failed to read {}", path.display()))?;
    let extraction = match format {
        Format::EGraph => export::read_egraph(egraph, &circuit, &options, file),
        Format::Lp => export::read_lp(egraph, &circuit, &options, file),
        Format::Wcnf => export::read_wcnf(egraph, &circuit, &options, file),
        Format::Gr => unreachable!("there is no --read-gr"),
    }
    .with_context(|| format!("failed to map back {}", path.display()))?;
    let micros = start.elapsed().as_micros();
    if let Some(out) = &args.out {
        let result = GymResult::new(
            name.to_owned(),
            "egraph-tw-extraction-map-back",
            egraph,
            Some(&extraction),
            micros,
            "mapped-back",
            false,
        );
        write_json(out, &result)?;
    }
    if !args.quiet {
        println!(
            "{name}: mapped back, dag cost {}",
            extraction.dag_cost(egraph)
        );
    }
    Ok(0)
}

fn run(args: Args) -> Result<u8> {
    let name = args.input.display().to_string();
    let egraph =
        EGraph::from_path(&args.input).with_context(|| format!("failed to load {name}"))?;
    if !args.write.is_empty() {
        return run_write(&args, &egraph, &name);
    }
    if args.read.is_some() {
        return run_read(&args, &egraph, &name);
    }
    let start = Instant::now();
    let solution: Solution = solve(&egraph, &args.options)?;
    let micros = start.elapsed().as_micros();
    let status = solution.status;

    let (extraction, fallback): (Option<&Extraction>, bool) = match &solution.extraction {
        Some(e) => (Some(e), false),
        None => (solution.greedy.as_ref(), solution.greedy.is_some()),
    };
    let dag = extraction.map(|e| e.dag_cost(&egraph));
    if let Some(path) = &args.out {
        let extractor = if args.options.allow_cycles {
            "egraph-tw-extraction-allow-cycles"
        } else {
            "egraph-tw-extraction"
        };
        let result = GymResult::new(
            name.clone(),
            extractor,
            &egraph,
            extraction,
            micros,
            status.as_str(),
            fallback,
        );
        write_json(path, &result)?;
    }
    if let Some(path) = &args.stats {
        let file = StatsFile {
            name: name.clone(),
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
    Ok(exit_code(status))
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
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
