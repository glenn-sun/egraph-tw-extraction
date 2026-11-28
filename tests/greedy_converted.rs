//! Greedy on the converted e-graph (`--greedy-on`, [`GreedyInput`]) and pruning only above a
//! width (`--prune-min-width`, [`SolveOptions::prune_min_width`]).
//!
//! - On random e-graphs (cycles, self-loops, several roots, zero costs), in both modes, with
//!   greedy on either input and several minimum widths (none, 0, 1, 3, 10, 1000), with all rules
//!   and none: the optimum is brute force's; greedy's cost on the converted e-graph is at
//!   least the optimum; DP attempts are pruned exactly above the minimum width, and greedy
//!   does not run before the DP when no attempt needs it; a minimum width above every width
//!   gives exactly the unpruned DP.
//! - Forced fallbacks (a zero timeout, a decomposition wider than 63): the fallback is a valid
//!   extraction of the input e-graph, at least the optimum, and its recorded cost is its DAG
//!   cost; with the converted input it is the mapped-back extraction.
//! - The fixtures, the defaults and their statistics, and the command line.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use egraph_tw_extraction::brute_force::{solve_egraph, solve_egraph_allow_cycles};
use egraph_tw_extraction::decompose::{
    Decomposer, EliminationHeuristic, TreeDecomposition, UndirectedGraph,
};
use egraph_tw_extraction::dp::{DpStats, pruning_bound};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::{
    DecomposerChoice, EGraph, GreedyInput, GreedyStatus, SimplifyOptions, Solution, SolveOptions,
    Status, solve,
};
use serde_json::Value;

const INPUTS: [GreedyInput; 2] = [GreedyInput::Original, GreedyInput::Converted];
const MIN_WIDTHS: [Option<usize>; 6] = [None, Some(0), Some(1), Some(3), Some(10), Some(1000)];

/// The options before greedy on the converted e-graph and the minimum width were the defaults.
fn old_defaults() -> SolveOptions {
    SolveOptions {
        greedy_on: GreedyInput::Original,
        prune_min_width: None,
        ..SolveOptions::default()
    }
}

fn run(eg: &EGraph, options: &SolveOptions, ctx: &str) -> Solution {
    match solve(eg, options) {
        Ok(s) => s,
        Err(e) => panic!("{e}\n{ctx}"),
    }
}

fn check(eg: &EGraph, ex: &egraph_tw_extraction::Extraction, allow_cycles: bool, ctx: &str) {
    let r = if allow_cycles {
        ex.check_allow_cycles(eg)
    } else {
        ex.check(eg)
    };
    if let Err(e) = r {
        panic!("invalid extraction: {e}\n{ctx}");
    }
}

/// The optimal solution: status, validity and cost (costs are small integers, so sums are
/// exact).
fn check_optimum(eg: &EGraph, sol: &Solution, opt: Option<f64>, allow_cycles: bool, ctx: &str) {
    match opt {
        None => {
            assert_eq!(sol.status, Status::Infeasible, "{ctx}");
            assert!(sol.extraction.is_none() && sol.greedy.is_none(), "{ctx}");
        }
        Some(opt) => {
            assert_eq!(sol.status, Status::Optimal, "{ctx}");
            let ex = sol.extraction.as_ref().expect("an optimal extraction");
            check(eg, ex, allow_cycles, ctx);
            assert_eq!(sol.dag_cost, Some(opt), "{ctx}");
            assert_eq!(ex.dag_cost(eg), opt, "{ctx}");
        }
    }
}

/// Greedy's statistics and the per-attempt pruning decisions.
fn check_greedy(sol: &Solution, options: &SolveOptions, opt: Option<f64>, ctx: &str) {
    let s = &sol.stats;
    assert_eq!(s.greedy_input, options.greedy_on, "{ctx}");
    assert_eq!(s.prune_min_width, options.prune_min_width, "{ctx}");
    let found = s.greedy == GreedyStatus::Found;
    match options.greedy_on {
        GreedyInput::Original => {
            assert!(
                s.greedy_converted_cost.is_none() && s.greedy_converted.is_none(),
                "{ctx}"
            );
            assert_eq!(s.times.greedy_convert, 0.0, "{ctx}");
            assert_eq!(found, s.greedy_cost.is_some(), "{ctx}");
        }
        GreedyInput::Converted => {
            assert_eq!(found, s.greedy_converted_cost.is_some(), "{ctx}");
            assert_eq!(
                s.greedy != GreedyStatus::NotRun,
                s.greedy_converted.is_some(),
                "{ctx}"
            );
            // Only the fallback is mapped back.
            if sol.status == Status::Optimal {
                assert!(sol.greedy.is_none() && s.greedy_cost.is_none(), "{ctx}");
                assert_eq!(s.times.greedy_map_back, 0.0, "{ctx}");
            }
        }
    }
    // Greedy's cost on the e-graph it ran on bounds the optimum.
    let u = s.greedy_converted_cost.or(s.greedy_cost);
    if let Some(u) = u {
        let opt = opt.expect("greedy found an extraction, so one exists");
        assert!(u >= opt, "greedy cost {u} below the optimum {opt}\n{ctx}");
    }
    // Pruning per attempt.
    for a in &s.dp_attempts {
        let wide = options.prune_min_width.is_none_or(|w| a.width > w);
        let wanted = options.prune && wide && u.is_some();
        assert_eq!(a.pruned, wanted, "width {} {ctx}", a.width);
    }
    if let Some(last) = s.dp_attempts.last() {
        let expected = if last.pruned {
            u.map(pruning_bound)
        } else {
            None
        };
        assert_eq!(s.pruning_bound, expected, "{ctx}");
    }
    // When greedy runs before the DP.
    let wide = |w: usize| s.dp_attempts.iter().any(|a| a.width > w);
    let needed = options.prune
        && match options.prune_min_width {
            None => true,
            Some(w) => wide(w),
        };
    match sol.status {
        Status::Optimal if !needed => assert_eq!(s.greedy, GreedyStatus::NotRun, "{ctx}"),
        Status::Optimal => assert_ne!(s.greedy, GreedyStatus::NotRun, "{ctx}"),
        _ => {}
    }
}

/// A run without an optimum: the fallback, if any, is valid, at least the optimum, and its
/// recorded cost is its DAG cost.
fn check_fallback(
    eg: &EGraph,
    sol: &Solution,
    opt: Option<f64>,
    allow_cycles: bool,
    ctx: &str,
) -> bool {
    assert!(sol.extraction.is_none(), "{ctx}");
    let Some(g) = sol.greedy.as_ref() else {
        assert!(sol.stats.greedy_cost.is_none(), "{ctx}");
        return false;
    };
    check(eg, g, allow_cycles, ctx);
    let cost = g.dag_cost(eg);
    assert_eq!(sol.stats.greedy_cost, Some(cost), "{ctx}");
    let opt = opt.expect("a fallback exists, so an extraction exists");
    assert!(
        cost >= opt,
        "fallback {cost} below the optimum {opt}\n{ctx}"
    );
    if let Some(u) = sol.stats.greedy_converted_cost {
        // Mapping back never costs more (up to the pruning tolerance).
        assert!(cost <= pruning_bound(u), "{ctx}");
        assert!(sol.stats.times.greedy_map_back > 0.0, "{ctx}");
    }
    true
}

/// A decomposer that puts every vertex into one bag.
struct SingleBag;

impl Decomposer for SingleBag {
    fn name(&self) -> &'static str {
        "single-bag"
    }

    fn decompose(
        &self,
        graph: &UndirectedGraph,
    ) -> egraph_tw_extraction::Result<TreeDecomposition> {
        Ok(TreeDecomposition::single_bag(graph))
    }
}

/// `eg` with one more root e-class of 64 leaves costing 1 to 64, so that its raw circuit has
/// more than 64 vertices (and the optimum grows by 1).
fn padded(eg: &EGraph) -> EGraph {
    let mut v: Value = serde_json::from_str(&eg.to_json_string()).unwrap();
    let nodes = v["nodes"].as_object_mut().unwrap();
    for i in 1..=64 {
        nodes.insert(
            format!("pad{i}"),
            serde_json::json!({"op": "pad", "children": [], "eclass": "pad", "cost": i}),
        );
    }
    v["root_eclasses"]
        .as_array_mut()
        .unwrap()
        .push(Value::from("pad"));
    EGraph::from_json_str(&v.to_string()).unwrap()
}

#[derive(Default)]
struct Counts {
    egraphs: usize,
    runs: usize,
    converted_found: usize,
    converted_above_optimum: usize,
    converted_below_original: usize,
    converted_above_original: usize,
    unpruned_attempts: usize,
    pruned_attempts: usize,
    greedy_skipped: usize,
    timeout_fallbacks: usize,
    width_fallbacks: usize,
}

fn sweep(seeds: std::ops::Range<u64>, max_classes: usize) -> Counts {
    let mut n = Counts::default();
    for seed in seeds {
        let config = GeneratorConfig::random(seed, max_classes);
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}\n{}", eg.to_json_string());
        let opt = solve_egraph(&eg).unwrap().map(|s| s.cost);
        let cyclic_opt = solve_egraph_allow_cycles(&eg).unwrap().map(|s| s.cost);
        n.egraphs += 1;
        // The cheap min-fill decomposition everywhere, the default policy (fast path, then
        // goatd) on every fourth e-graph.
        let decomposer = if seed % 4 == 0 {
            DecomposerChoice::default()
        } else {
            DecomposerChoice::Elimination(EliminationHeuristic::MinFill)
        };
        for allow_cycles in [false, true] {
            let expected = if allow_cycles { cyclic_opt } else { opt };
            for (sname, simplify) in [
                ("all", SimplifyOptions::all()),
                ("none", SimplifyOptions::none()),
            ] {
                let mut original_cost = None;
                for greedy_on in INPUTS {
                    for prune_min_width in MIN_WIDTHS {
                        let options = SolveOptions {
                            simplify: simplify.clone(),
                            decomposer: decomposer.clone(),
                            allow_cycles,
                            greedy_on,
                            prune_min_width,
                            ..SolveOptions::default()
                        };
                        let c = format!(
                            "rules {sname}, greedy on {greedy_on:?}, min width \
                             {prune_min_width:?}, cycles {allow_cycles}, {ctx}"
                        );
                        let sol = run(&eg, &options, &c);
                        n.runs += 1;
                        check_optimum(&eg, &sol, expected, allow_cycles, &c);
                        check_greedy(&sol, &options, expected, &c);
                        let s = &sol.stats;
                        for a in &s.dp_attempts {
                            if prune_min_width.is_some() {
                                if a.pruned {
                                    n.pruned_attempts += 1;
                                } else {
                                    n.unpruned_attempts += 1;
                                }
                            }
                        }
                        if prune_min_width.is_some() && s.greedy == GreedyStatus::NotRun {
                            n.greedy_skipped += 1;
                        }
                        if prune_min_width.is_none() {
                            match greedy_on {
                                GreedyInput::Original => original_cost = s.greedy_cost,
                                GreedyInput::Converted => {
                                    if let Some(u) = s.greedy_converted_cost {
                                        n.converted_found += 1;
                                        let opt = expected.unwrap();
                                        n.converted_above_optimum += usize::from(u > opt);
                                        n.converted_below_original +=
                                            usize::from(original_cost.is_some_and(|o| u < o));
                                        n.converted_above_original +=
                                            usize::from(original_cost.is_some_and(|o| u > o));
                                    }
                                }
                            }
                        }
                        // A minimum width above every width is the unpruned DP exactly.
                        if prune_min_width == Some(1000) {
                            let unpruned = run(
                                &eg,
                                &SolveOptions {
                                    prune: false,
                                    ..options.clone()
                                },
                                &c,
                            );
                            assert_eq!(dp_without_time(&sol), dp_without_time(&unpruned), "{c}");
                            let cand = |s: &Solution| -> Vec<(usize, u64)> {
                                s.stats
                                    .dp_attempts
                                    .iter()
                                    .map(|a| (a.width, a.candidates))
                                    .collect()
                            };
                            assert_eq!(cand(&sol), cand(&unpruned), "{c}");
                        }
                    }
                }
            }

            // Forced fallbacks: a zero timeout (the DP stops before its first bag).
            for greedy_on in INPUTS {
                for prune_min_width in [None, Some(1000)] {
                    let options = SolveOptions {
                        decomposer: decomposer.clone(),
                        allow_cycles,
                        greedy_on,
                        prune_min_width,
                        timeout: Some(Duration::ZERO),
                        ..SolveOptions::default()
                    };
                    let c = format!(
                        "zero timeout, greedy on {greedy_on:?}, min width {prune_min_width:?}, \
                         cycles {allow_cycles}, {ctx}"
                    );
                    let sol = run(&eg, &options, &c);
                    match sol.status {
                        Status::Timeout => {
                            let has = check_fallback(&eg, &sol, expected, allow_cycles, &c);
                            // Greedy finds an acyclic extraction whenever one exists, and these
                            // e-graphs are far too small for it to notice its deadline.
                            if !allow_cycles {
                                assert_eq!(has, expected.is_some(), "{c}");
                            }
                            n.timeout_fallbacks += usize::from(has);
                        }
                        Status::Infeasible => assert_eq!(expected, None, "{c}"),
                        s => panic!("status {s} with a zero timeout\n{c}"),
                    }
                }
            }

            // Forced fallbacks: a decomposition wider than 63, on the e-graph with 64 more
            // leaves (without simplification, so that the circuit stays that large).
            if seed % 3 == 0 {
                let big = padded(&eg);
                let expected = expected.map(|o| o + 1.0);
                for greedy_on in INPUTS {
                    for prune_min_width in [None, Some(1000)] {
                        let options = SolveOptions {
                            simplify: SimplifyOptions::none(),
                            decomposer: DecomposerChoice::Custom(Arc::new(SingleBag)),
                            allow_cycles,
                            greedy_on,
                            prune_min_width,
                            ..SolveOptions::default()
                        };
                        let c = format!(
                            "width cap, greedy on {greedy_on:?}, min width {prune_min_width:?}, \
                             cycles {allow_cycles}, {ctx}"
                        );
                        let sol = run(&big, &options, &c);
                        assert_eq!(sol.status, Status::WidthTooLarge, "{c}");
                        let has = check_fallback(&big, &sol, expected, allow_cycles, &c);
                        if !allow_cycles {
                            assert_eq!(has, expected.is_some(), "{c}");
                        }
                        n.width_fallbacks += usize::from(has);
                    }
                }
            }
        }
    }
    n
}

/// The DP's statistics without its wall-clock time, so that runs can be compared.
fn dp_without_time(sol: &Solution) -> Option<DpStats> {
    sol.stats.dp.clone().map(|d| DpStats {
        time: Duration::ZERO,
        ..d
    })
}

fn report(name: &str, n: &Counts) {
    println!(
        "{name}: {} e-graphs, {} runs checked against brute force; greedy on the converted \
         e-graph found {} extractions ({} above the optimum; {} cheaper and {} dearer than \
         greedy on the original); {} pruned and {} unpruned DP attempts with a minimum width, greedy skipped \
         {} times; fallbacks checked: {} at a zero timeout, {} at width above 63",
        n.egraphs,
        n.runs,
        n.converted_found,
        n.converted_above_optimum,
        n.converted_below_original,
        n.converted_above_original,
        n.pruned_attempts,
        n.unpruned_attempts,
        n.greedy_skipped,
        n.timeout_fallbacks,
        n.width_fallbacks
    );
    assert!(n.converted_found > 0 && n.converted_above_optimum > 0);
    assert!(n.pruned_attempts > 0 && n.unpruned_attempts > 0 && n.greedy_skipped > 0);
    assert!(n.timeout_fallbacks > 0 && n.width_fallbacks > 0);
}

#[test]
fn random_egraphs_tiny() {
    report("tiny", &sweep(0..3000, 3));
}

#[test]
fn random_egraphs_small() {
    report("small", &sweep(10_000..12_000, 5));
}

#[test]
fn random_egraphs_medium() {
    report("medium", &sweep(20_000..21_000, 7));
}

#[test]
#[ignore = "slow; run with --ignored"]
fn random_egraphs_large_sweep() {
    report("large", &sweep(200_000..210_000, 7));
}

fn fixture_paths() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    paths.sort();
    paths
}

#[test]
fn fixtures_agree_with_the_old_defaults() {
    for path in fixture_paths() {
        let eg = EGraph::from_path(&path).unwrap();
        let ctx = path.display().to_string();
        for allow_cycles in [false, true] {
            let reference = solve(
                &eg,
                &SolveOptions {
                    allow_cycles,
                    ..old_defaults()
                },
            )
            .unwrap();
            assert_eq!(reference.status, Status::Optimal, "{ctx}");
            let opt = reference.dag_cost.unwrap();
            for greedy_on in INPUTS {
                for prune_min_width in [None, Some(0), Some(2), Some(10), Some(1000)] {
                    let options = SolveOptions {
                        allow_cycles,
                        greedy_on,
                        prune_min_width,
                        ..SolveOptions::default()
                    };
                    let c = format!("{ctx}, {greedy_on:?}, {prune_min_width:?}, {allow_cycles}");
                    let sol = run(&eg, &options, &c);
                    assert_eq!(sol.status, Status::Optimal, "{c}");
                    let ex = sol.extraction.as_ref().unwrap();
                    check(&eg, ex, allow_cycles, &c);
                    // Fractional costs: equal up to rounding.
                    let d = sol.dag_cost.unwrap();
                    assert!((d - opt).abs() <= 1e-9 * opt.max(1.0), "{d} vs {opt}: {c}");
                    let u = sol.stats.greedy_converted_cost.or(sol.stats.greedy_cost);
                    if let Some(u) = u {
                        assert!(d <= pruning_bound(u), "{c}");
                    }
                    // A zero timeout: the fallback.
                    let sol = run(
                        &eg,
                        &SolveOptions {
                            timeout: Some(Duration::ZERO),
                            ..options.clone()
                        },
                        &c,
                    );
                    assert_eq!(sol.status, Status::Timeout, "{c}");
                    check_fallback(&eg, &sol, Some(opt - 1e-9 * opt.max(1.0)), allow_cycles, &c);
                    if !allow_cycles {
                        assert!(sol.greedy.is_some(), "{c}");
                    }
                }
            }
        }
    }
}

#[test]
fn defaults_and_statistics() {
    let options = SolveOptions::default();
    assert_eq!(options.greedy_on, GreedyInput::Converted);
    assert_eq!(options.prune_min_width, Some(10));
    let eg = EGraph::from_path(&fixture_paths()[0]).unwrap();
    // The new fields are always written.
    let keys = |v: &Value| {
        for key in [
            "greedy_input",
            "greedy_cost",
            "greedy_converted_cost",
            "greedy_converted",
            "prune_min_width",
        ] {
            assert!(v.get(key).is_some(), "{key} not in {v}");
        }
        for key in ["greedy_convert", "greedy_map_back"] {
            assert!(v["times"][key].is_number(), "{key} not in {v}");
        }
        for a in v["dp_attempts"].as_array().unwrap() {
            assert!(a["pruned"].is_boolean(), "{a}");
        }
    };
    // By default, the fixture's narrow decomposition runs unpruned and greedy does not run.
    let sol = solve(&eg, &options).unwrap();
    assert_eq!(sol.status, Status::Optimal);
    let v = serde_json::to_value(&sol.stats).unwrap();
    keys(&v);
    assert_eq!(v["greedy_input"], "converted");
    assert_eq!(v["prune_min_width"], 10);
    assert_eq!(v["greedy"], "not-run");
    assert!(
        v["greedy_converted"].is_null() && v["pruning_bound"].is_null(),
        "{v}"
    );
    assert_eq!(v["dp_attempts"][0]["pruned"], false);
    // A zero timeout: the converted e-graph's greedy extraction, mapped back.
    let sol = solve(
        &eg,
        &SolveOptions {
            timeout: Some(Duration::ZERO),
            ..SolveOptions::default()
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::Timeout);
    let v = serde_json::to_value(&sol.stats).unwrap();
    keys(&v);
    assert!(v["greedy_converted"]["classes"].is_number(), "{v}");
    assert!(
        v["greedy_converted_cost"].is_number() && v["greedy_cost"].is_number(),
        "{v}"
    );
    assert!(sol.greedy.is_some());
    // Greedy on the converted e-graph, every attempt pruned.
    let sol = solve(
        &eg,
        &SolveOptions {
            prune_min_width: None,
            ..SolveOptions::default()
        },
    )
    .unwrap();
    let v = serde_json::to_value(&sol.stats).unwrap();
    keys(&v);
    assert!(v["prune_min_width"].is_null());
    assert!(
        v["greedy_converted_cost"].is_number() && v["greedy_cost"].is_null(),
        "{v}"
    );
    assert!(v["times"]["greedy_convert"].as_f64().unwrap() > 0.0, "{v}");
    assert_eq!(v["dp_attempts"][0]["pruned"], true);
    // The old defaults: greedy on the input e-graph first, every attempt pruned.
    let sol = solve(&eg, &old_defaults()).unwrap();
    let v = serde_json::to_value(&sol.stats).unwrap();
    keys(&v);
    assert_eq!(v["greedy_input"], "original");
    assert_eq!(v["greedy"], "found");
    assert!(v["greedy_converted"].is_null() && v["greedy_converted_cost"].is_null());
    assert!(
        v["greedy_cost"].is_number() && v["pruning_bound"].is_number(),
        "{v}"
    );
    assert_eq!(v["times"]["greedy_convert"], 0.0);
    assert_eq!(v["dp_attempts"][0]["pruned"], true);
    assert!(sol.greedy.is_some());
}

#[test]
fn infeasible_simplification_runs_no_greedy() {
    // A = f(A): no acyclic extraction; simplification proves it.
    let eg = EGraph::from_json_str(
        r#"{"nodes": {"f": {"op": "f", "children": ["f"], "eclass": "A", "cost": 1}},
            "root_eclasses": ["A"]}"#,
    )
    .unwrap();
    for prune_min_width in [None, Some(0), Some(1000)] {
        let options = SolveOptions {
            greedy_on: GreedyInput::Converted,
            prune_min_width,
            ..SolveOptions::default()
        };
        let sol = solve(&eg, &options).unwrap();
        assert_eq!(sol.status, Status::Infeasible);
        assert_eq!(sol.stats.greedy, GreedyStatus::NotRun);
        assert!(sol.greedy.is_none() && sol.stats.greedy_converted.is_none());
        // With cycles allowed, the cyclic extraction is optimal.
        let sol = solve(
            &eg,
            &SolveOptions {
                allow_cycles: true,
                ..options
            },
        )
        .unwrap();
        assert_eq!(sol.status, Status::Optimal);
        assert_eq!(sol.dag_cost, Some(1.0));
    }
}

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_egraph-tw-extraction"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("greedy-converted-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn command_line_options() {
    let input = fixture_paths()
        .into_iter()
        .find(|p| p.ends_with("fuzz_12.json"))
        .unwrap();
    let input = input.to_str().unwrap();
    let stats = scratch("fuzz_12.stats.json");
    let out = scratch("fuzz_12.out.json");
    let stats_arg = stats.to_str().unwrap();
    // The defaults, and the same given explicitly.
    for args in [
        vec![],
        vec!["--greedy-on", "converted", "--prune-min-width", "10"],
    ] {
        let o = binary()
            .arg(input)
            .args(&args)
            .args(["--stats", stats_arg, "-q"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let s = read_json(&stats);
        assert_eq!(s["greedy_input"], "converted", "{args:?}");
        assert_eq!(s["prune_min_width"], 10, "{args:?}");
        assert_eq!(s["greedy"], "not-run", "{args:?}");
        assert_eq!(s["dp_attempts"][0]["pruned"], false, "{args:?}");
    }
    // The old behaviour.
    let o = binary()
        .args([
            input,
            "--greedy-on",
            "original",
            "--prune-min-width",
            "none",
        ])
        .args(["--stats", stats_arg, "-q"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let s = read_json(&stats);
    assert_eq!(s["greedy_input"], "original");
    assert!(s["prune_min_width"].is_null());
    assert_eq!(s["greedy"], "found");
    assert_eq!(s["dp_attempts"][0]["pruned"], true);
    // Without pruning, the default minimum width has no effect.
    let o = binary()
        .args([input, "--no-prune", "--stats", stats_arg, "-q"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let s = read_json(&stats);
    assert_eq!(s["prune"], false);
    assert_eq!(s["greedy"], "not-run");
    assert_eq!(s["dp_attempts"][0]["pruned"], false);
    // A forced fallback through the command line: mapped back, marked as the fallback.
    let o = binary()
        .args([input, "--timeout", "0"])
        .args(["--out", out.to_str().unwrap(), "-q"])
        .args(["--stats", stats_arg])
        .output()
        .unwrap();
    assert_eq!(
        o.status.code(),
        Some(11),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let r = read_json(&out);
    assert_eq!(r["fallback"], true);
    let s = read_json(&stats);
    assert_eq!(r["dag"], s["greedy_cost"]);
    assert!(s["times"]["greedy_map_back"].as_f64().unwrap() > 0.0);
    // Invalid values and combinations.
    for args in [
        vec!["--greedy-on", "both"],
        vec!["--prune-min-width", "3", "--no-prune"],
        vec!["--prune-min-width", "none", "--no-prune"],
        vec!["--prune-min-width", "-1"],
        vec!["--prune-min-width", "ten"],
    ] {
        let o = binary().arg(input).args(&args).output().unwrap();
        assert_eq!(o.status.code(), Some(2), "{args:?}");
    }
}
