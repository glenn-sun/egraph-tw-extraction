//! Tests of mapping solutions of the exported problems back, on random e-graphs and through the
//! command line.
//!
//! For all rules, no rules and each rule alone, in both modes: the exported e-graph has the
//! optimum of the original (brute force on both), and solutions of the three exports, rendered
//! as other solvers write them, map back to checked extractions that cost no more than the
//! solution, and the optimum for an optimal solution.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use egraph_tw_extraction::brute_force::{
    greatest_supported, solve_circuit_allow_cycles, solve_circuit_justification, solve_egraph,
    solve_egraph_allow_cycles,
};
use egraph_tw_extraction::export::{
    ExportOptions, circuit_to_egraph, is_relaxed_evaluation, map_back, read_egraph, read_lp,
    read_wcnf, write_egraph, write_lp, write_wcnf,
};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::simplify::simplify;
use egraph_tw_extraction::{
    Circuit, Conversion, EGraph, Error, Extraction, Gate, Rule, SimplifyOptions, VertexId,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// The table of selected e-nodes at the top of an exported file.
fn selected_ids(
    file: &[u8],
    comment: &str,
    name: impl Fn(VertexId) -> String,
    circuit: &Circuit,
) -> HashMap<VertexId, Vec<String>> {
    let text = std::str::from_utf8(file).unwrap();
    let mut rows = text.lines().map_while(|l| l.strip_prefix(comment));
    rows.next().expect("a heading");
    let table: HashMap<VertexId, Vec<String>> = circuit
        .variables()
        .map(|v| {
            let ids = circuit.provenance(v).selects().iter().map(|_| {
                let (var, id) = rows.next().unwrap().split_once(": ").unwrap();
                assert_eq!(var, name(v));
                serde_json::from_str(id).unwrap()
            });
            (v, ids.collect())
        })
        .collect();
    assert_eq!(rows.next(), None);
    table
}

/// The WCNF variable of a vertex.
fn wcnf_variable(circuit: &Circuit, v: VertexId) -> String {
    let position = circuit.vertices().position(|u| u == v).unwrap();
    (position + 1).to_string()
}

/// All rules, no rules, and each rule alone, with the option that selects them.
fn configurations(allow_cycles: bool) -> Vec<(String, SimplifyOptions)> {
    let mut out = vec![
        ("all".to_owned(), SimplifyOptions::all()),
        ("none".to_owned(), SimplifyOptions::none()),
    ];
    for r in Rule::ALL {
        out.push((r.number().to_string(), SimplifyOptions::only(r)));
    }
    for (_, o) in &mut out {
        o.allow_cycles = allow_cycles;
    }
    out
}

fn options(allow_cycles: bool) -> ExportOptions {
    ExportOptions {
        allow_cycles,
        ..ExportOptions::default()
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// A solution of the exports with the given variables: the least fixpoint (with cycles allowed,
/// the greatest), and one true input per OR gate from the root on. `None` if the root is false.
fn witness(circuit: &Circuit, variables: &[bool], allow_cycles: bool) -> Option<Vec<bool>> {
    let n = circuit.id_bound();
    // The round in which a vertex becomes true (0 for all of them with cycles allowed).
    let mut rank: Vec<Option<usize>> = vec![None; n];
    if allow_cycles {
        for (i, t) in greatest_supported(circuit, variables).iter().enumerate() {
            rank[i] = t.then_some(0);
        }
    } else {
        for round in 0..=n {
            let previous = rank.clone();
            let derived = |u: &VertexId| previous[u.index()].is_some();
            for v in circuit.vertices().filter(|v| !derived(v)) {
                let now = match circuit.gate(v) {
                    Gate::Variable => variables[v.index()],
                    Gate::And => circuit.inputs(v).iter().all(derived),
                    Gate::Or => circuit.inputs(v).iter().any(derived),
                };
                if now {
                    rank[v.index()] = Some(round);
                }
            }
        }
    }
    rank[circuit.root().index()]?;
    let mut eval = vec![false; n];
    let mut stack = vec![circuit.root()];
    while let Some(v) = stack.pop() {
        if std::mem::replace(&mut eval[v.index()], true) {
            continue;
        }
        let inputs = circuit.inputs(v).iter().copied();
        if circuit.gate(v) == Gate::Or {
            stack.extend(
                inputs
                    .filter(|u| rank[u.index()].is_some())
                    .min_by_key(|u| rank[u.index()]),
            );
        } else {
            stack.extend(inputs);
        }
    }
    Some(eval)
}

/// `eval` as HiGHS, CBC, Gurobi and SCIP write a solution of the exported LP.
fn lp_files(circuit: &Circuit, eval: &[bool], cost: f64) -> Vec<String> {
    let mut highs = format!(
        "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective {cost}\n# Columns {}\n",
        circuit.num_vertices()
    );
    let mut cbc = format!("Optimal - objective value {cost:.8}\n");
    let mut gurobi = format!("# Solution for model obj\n# Objective value = {cost}\n");
    let mut scip =
        format!("solution status: optimal solution found\nobjective value:         {cost}\n");
    let mut dual = String::new();
    for (i, v) in circuit.vertices().enumerate() {
        let (x, c) = (v.0, circuit.cost(v));
        if eval[v.index()] {
            highs.push_str(&format!("x{x} 0.99999999\n"));
            cbc.push_str(&format!("{i:7} x{x:<20} {:>15} {c:>23}\n", 1));
            gurobi.push_str(&format!("x{x} 1\n"));
            scip.push_str(&format!("x{x}              1 \t(obj:{c})\n"));
        } else {
            highs.push_str(&format!(
                "x{x} {}\n",
                if i % 2 == 0 { "-0" } else { "1e-07" }
            ));
            gurobi.push_str(&format!("x{x} 0\n"));
        }
        dual.push_str(&format!("x{x} {}\n", u8::from(!eval[v.index()])));
    }
    highs.push_str("# Rows 1\nroot 1\n\n# Dual solution values\nFeasible\n# Columns 1\n");
    highs.push_str(&dual);
    highs.push_str("# Rows 1\nroot 1\n\n# Basis\nHiGHS v1\nNone\n");
    vec![highs, cbc, gurobi, scip]
}

/// `eval` as MaxSAT solvers write it: a string of 0s and 1s, and literals on one and more lines.
fn wcnf_files(circuit: &Circuit, eval: &[bool], num_variables: usize) -> Vec<String> {
    let mut values: Vec<bool> = circuit.vertices().map(|v| eval[v.index()]).collect();
    values.resize(num_variables, false);
    let bits: String = values.iter().map(|&b| if b { '1' } else { '0' }).collect();
    let literals: Vec<String> = values
        .iter()
        .enumerate()
        .map(|(i, &b)| format!("{}{}", if b { "" } else { "-" }, i + 1))
        .collect();
    let mut lines = String::from("c solved\no 3\ns OPTIMUM FOUND\n");
    for chunk in literals.chunks(3) {
        lines.push_str(&format!("v {}\n", chunk.join(" ")));
    }
    vec![
        format!("o 3\ns OPTIMUM FOUND\nv {bits}\n"),
        format!("s OPTIMUM FOUND\nv {} 0\n", literals.join(" ")),
        format!("{lines}v 0\n"),
        lines,
    ]
}

/// Checks `ex` on `eg` and that it costs at most `bound`; returns its cost.
fn check(eg: &EGraph, ex: &Extraction, allow_cycles: bool, bound: f64, ctx: &str) -> f64 {
    if allow_cycles {
        ex.check_allow_cycles(eg).expect(ctx);
    } else {
        ex.check(eg).expect(ctx);
    }
    let cost = ex.dag_cost(eg);
    assert!(cost <= bound + 1e-9, "{cost} > {bound}\n{ctx}");
    cost
}

#[derive(Default, Debug)]
struct Counts {
    solved: usize,
    mapped: usize,
    rejected: usize,
}

/// Reads `eval` in every LP and WCNF format; all agree with `map_back`.
fn check_evaluation(
    eg: &EGraph,
    circuit: &Circuit,
    eval: &[bool],
    options: &ExportOptions,
    num_variables: usize,
    ctx: &str,
) -> Option<f64> {
    let cost = circuit.evaluation_cost(eval);
    let mapped = match map_back(eg, circuit, eval, options.allow_cycles) {
        Ok(ex) => Some(ex),
        Err(Error::InvalidSolution(_)) => None,
        Err(e) => panic!("{e}\n{ctx}"),
    };
    let mut results = Vec::new();
    for text in lp_files(circuit, eval, cost) {
        let r = read_lp(eg, circuit, options, text.as_bytes());
        results.push((text, r));
    }
    for text in wcnf_files(circuit, eval, num_variables) {
        let r = read_wcnf(eg, circuit, options, text.as_bytes());
        results.push((text, r));
    }
    for (text, r) in results {
        match (r, &mapped) {
            (Ok(a), Some(b)) => assert_eq!(&a, b, "{text}\n{ctx}"),
            (Err(Error::InvalidSolution(_)), None) => {}
            (r, _) => panic!("{r:?}, expected {mapped:?}\n{text}\n{ctx}"),
        }
    }
    mapped.map(|ex| check(eg, &ex, options.allow_cycles, cost, ctx))
}

fn check_case(
    eg: &EGraph,
    simplify_options: &SimplifyOptions,
    rng: &mut ChaCha8Rng,
    counts: &mut Counts,
    ctx: &str,
) {
    let allow_cycles = simplify_options.allow_cycles;
    let options = &options(allow_cycles);
    let optimum = |eg: &EGraph| {
        if allow_cycles {
            solve_egraph_allow_cycles(eg).expect(ctx)
        } else {
            solve_egraph(eg).expect(ctx)
        }
    };
    let opt = optimum(eg).map(|s| s.cost);
    let mut circuit = Conversion::new(eg).circuit;
    match simplify(&mut circuit, simplify_options) {
        Ok(_) => {}
        Err(Error::Unsatisfiable) => return assert_eq!(opt, None, "{ctx}"),
        Err(e) => panic!("{e}\n{ctx}"),
    }

    // The e-graph, as written: loadable, with the selected e-nodes, and the same optimum.
    let mut json = Vec::new();
    let stats = write_egraph(&circuit, eg, &mut json).unwrap();
    let json = String::from_utf8(json).unwrap();
    let ctx = &format!("{ctx}\n{json}");
    let exported = EGraph::from_json_str(&json).expect(ctx);
    assert_eq!(stats.nodes, exported.num_nodes());
    let converted = circuit_to_egraph(&circuit).unwrap();
    let raw: Value = serde_json::from_str(&json).unwrap();
    for n in exported.node_indices() {
        let selects: Vec<&str> = converted.selects[n.index()]
            .iter()
            .map(|&m| eg.node_id(m))
            .collect();
        assert_eq!(
            raw["nodes"][exported.node_id(n)]["selects"],
            json!(selects),
            "{ctx}"
        );
    }
    let best = optimum(&exported);
    assert_eq!(
        best.is_some() && close(best.as_ref().unwrap().cost, opt.unwrap_or(f64::NAN)),
        opt.is_some(),
        "{best:?} {opt:?} {ctx}"
    );

    // Its solutions: the optimum, with choices outside the domain too, and random ones.
    let read = |ex: &Extraction, wrap: bool| {
        let map = ex.to_json_string(&exported);
        let text = if wrap {
            format!("{{\"name\": \"x\", \"dag\": null, \"choices\": {map}}}")
        } else {
            map
        };
        read_egraph(eg, &circuit, options, text.as_bytes())
    };
    if let Some(best) = &best {
        counts.solved += 1;
        for wrap in [false, true] {
            let back = read(&best.extraction, wrap).expect(ctx);
            let cost = check(eg, &back, allow_cycles, best.cost, ctx);
            assert!(close(cost, opt.unwrap()), "{ctx}");
        }
    }
    for _ in 0..3 {
        let mut ex = Extraction::new(&exported);
        for c in exported.class_indices() {
            let nodes = exported.class(c).nodes();
            ex.choose(c, nodes[rng.random_range(0..nodes.len())]);
        }
        match read(&ex, rng.random_bool(0.5)) {
            Ok(back) => {
                check(eg, &back, allow_cycles, ex.dag_cost(&exported), ctx);
                counts.mapped += 1;
            }
            Err(Error::InvalidExtraction(_)) => {
                assert!(!allow_cycles && ex.check(&exported).is_err(), "{ctx}");
                counts.rejected += 1;
            }
            Err(e) => panic!("{e}\n{ctx}"),
        }
    }

    // LP and WCNF: the optimal variables, as a relaxed solution and as a full evaluation.
    let (mut wcnf_file, mut lp_file) = (Vec::new(), Vec::new());
    let wcnf = write_wcnf(&circuit, eg, options, &mut wcnf_file).unwrap();
    write_lp(&circuit, eg, options, &mut lp_file).unwrap();
    let tables = [
        selected_ids(&lp_file, "\\ ", |v| format!("x{}", v.0), &circuit),
        selected_ids(&wcnf_file, "c ", |v| wcnf_variable(&circuit, v), &circuit),
    ];
    for v in circuit.variables() {
        let ids: Vec<&str> = circuit
            .provenance(v)
            .selects()
            .iter()
            .map(|&n| eg.node_id(n))
            .collect();
        assert!(tables.iter().all(|t| t[&v] == ids), "{ctx}");
    }
    let n = wcnf.variables;
    let best = if allow_cycles {
        solve_circuit_allow_cycles(&circuit).expect(ctx)
    } else {
        solve_circuit_justification(&circuit).expect(ctx)
    };
    assert_eq!(best.is_some(), opt.is_some(), "{ctx}");
    if let Some(best) = best {
        assert!(close(best.cost, opt.unwrap()), "{ctx}");
        let relaxed = witness(&circuit, &best.variables, allow_cycles).expect(ctx);
        assert!(is_relaxed_evaluation(&circuit, &relaxed, allow_cycles));
        for eval in [&relaxed, &best.vertices] {
            let cost = check_evaluation(eg, &circuit, eval, options, n, ctx).expect(ctx);
            assert!(close(cost, opt.unwrap()), "{ctx}");
        }
    }
    // Random variables: an extraction exactly if they derive (support) the root.
    for p in [0.4, 0.8, 1.0] {
        let variables: Vec<bool> = (0..circuit.id_bound())
            .map(|i| {
                let v = VertexId(i as u32);
                circuit.gate(v) == Gate::Variable && rng.random_bool(p)
            })
            .collect();
        let solution = witness(&circuit, &variables, allow_cycles);
        let eval = solution.as_ref().unwrap_or(&variables);
        let cost = check_evaluation(eg, &circuit, eval, options, n, ctx);
        assert_eq!(cost.is_some(), solution.is_some(), "{eval:?}\n{ctx}");
        *(if cost.is_some() {
            &mut counts.mapped
        } else {
            &mut counts.rejected
        }) += 1;
    }
}

fn sweep(seeds: std::ops::Range<u64>, max_classes: usize, scale: f64) -> Counts {
    let mut counts = Counts::default();
    for seed in seeds {
        let config = GeneratorConfig::random(seed, max_classes);
        let mut eg = random_egraph(&config, seed);
        if scale != 1.0 {
            let mut json: Value = serde_json::from_str(&eg.to_json_string()).unwrap();
            for node in json["nodes"].as_object_mut().unwrap().values_mut() {
                node["cost"] = json!(node["cost"].as_f64().unwrap() * scale);
            }
            eg = EGraph::from_json_str(&json.to_string()).unwrap();
        }
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for allow_cycles in [false, true] {
            for (name, options) in configurations(allow_cycles) {
                let ctx = format!(
                    "seed {seed}, rules {name}, allow_cycles {allow_cycles}\n{}",
                    eg.to_json_string()
                );
                check_case(&eg, &options, &mut rng, &mut counts, &ctx);
            }
        }
    }
    eprintln!("{counts:?}");
    counts
}

#[test]
fn solutions_map_back() {
    let c = sweep(0..250, 4, 1.0);
    assert!(c.solved > 1000 && c.mapped > 1000 && c.rejected > 100);
}

#[test]
fn solutions_map_back_with_non_integer_costs() {
    sweep(1000..1050, 4, 1.0 / 3.0);
    // Below the resolution of the WCNF weights.
    sweep(1050..1060, 4, 1e-9);
}

#[test]
#[ignore = "slow; run with --ignored"]
fn solutions_map_back_large_sweep() {
    sweep(10_000..14_000, 5, 0.7);
}

/// Damaged solution files give errors or valid extractions, never panics.
#[test]
fn damaged_solutions_do_not_panic() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let (mut ok, mut failed) = (0, 0);
    for seed in 0..40 {
        let eg = random_egraph(&GeneratorConfig::random(seed, 5), seed);
        let mut circuit = Conversion::new(&eg).circuit;
        if simplify(&mut circuit, &SimplifyOptions::all()).is_err() {
            continue;
        }
        let options = options(false);
        let n = write_wcnf(&circuit, &eg, &options, &mut Vec::new())
            .unwrap()
            .variables;
        let Some(best) = solve_circuit_justification(&circuit).unwrap() else {
            continue;
        };
        let eval = witness(&circuit, &best.variables, false).unwrap();
        let exported = circuit_to_egraph(&circuit).unwrap().egraph;
        let ex = solve_egraph(&exported).unwrap().unwrap().extraction;
        let mut files: Vec<(u8, String)> = vec![(0, ex.to_json_string(&exported))];
        files.extend(lp_files(&circuit, &eval, 1.0).into_iter().map(|t| (1, t)));
        files.extend(wcnf_files(&circuit, &eval, n).into_iter().map(|t| (2, t)));
        for (kind, text) in files {
            for _ in 0..30 {
                let mut bytes = text.clone().into_bytes();
                for _ in 0..rng.random_range(1..=3) {
                    if bytes.is_empty() {
                        break;
                    }
                    let i = rng.random_range(0..bytes.len());
                    match rng.random_range(0..4) {
                        0 => bytes[i] = b" \n0129-xv{}\":\xff"[rng.random_range(0..14)],
                        1 => drop(bytes.remove(i)),
                        2 => bytes.truncate(i + 1),
                        _ => bytes.insert(i, b" \n0129-xv"[rng.random_range(0..9)]),
                    }
                }
                let r = match kind {
                    0 => read_egraph(&eg, &circuit, &options, &bytes[..]),
                    1 => read_lp(&eg, &circuit, &options, &bytes[..]),
                    _ => read_wcnf(&eg, &circuit, &options, &bytes[..]),
                };
                match r {
                    Ok(ex) => {
                        ex.check(&eg).unwrap();
                        ok += 1;
                    }
                    Err(Error::Internal(e)) => panic!("{e}"),
                    Err(_) => failed += 1,
                }
            }
        }
    }
    assert!(ok > 100 && failed > 100, "{ok} {failed}");
}

#[test]
fn egraph_solution_errors() {
    // A = a | f(B); B = g(A) | b.
    let eg = EGraph::from_json_str(CYCLE).unwrap();
    let circuit = Conversion::new(&eg).circuit;
    let error = |text: &str, allow_cycles: bool| {
        read_egraph(&eg, &circuit, &options(allow_cycles), text.as_bytes())
            .unwrap_err()
            .to_string()
    };
    let exported = circuit_to_egraph(&circuit).unwrap().egraph;
    let class = |n: &str| exported.class_id(exported.node(exported.find_node(n).unwrap()).class());
    // Vertices: root 0, OR gates 1 and 2, then a variable and an AND gate per e-node.
    let (a, f, g, b) = ("a4", "a6", "a8", "a10");
    let (ca, cb) = (class(a), class(b));
    assert_eq!((class(f), class(g)), (ca, cb));
    let cyclic = format!(r#"{{"choices": {{"{ca}": "{f}", "{cb}": "{g}"}}}}"#);
    for (text, message) in [
        ("", "JSON"),
        ("[]", "not an object"),
        (r#"{"choices": null}"#, "not an object"),
        (&format!(r#"{{"{ca}": 3}}"#), "not an id"),
        (r#"{"choices": {"zzz": "a4"}}"#, r#"unknown e-class "zzz""#),
        (&format!(r#"{{"{ca}": "zzz"}}"#), r#"unknown e-node "zzz""#),
        ("{}", "is not extracted"),
        (&format!(r#"{{"{ca}": "{b}"}}"#), "belongs to another"),
        (&format!(r#"{{"{ca}": "{f}"}}"#), "is not extracted"),
        (&cyclic, "cycle"),
    ] {
        let e = error(text, false);
        assert!(e.contains(message), "{text}: {e}");
    }
    let ex = read_egraph(&eg, &circuit, &options(true), cyclic.as_bytes()).unwrap();
    assert_eq!(ex.dag_cost(&eg), 2.0);
}

/// A = a (cost 10) | f(B) (cost 1); B = g(A) (cost 1) | b (cost 5).
const CYCLE: &str = r#"{"nodes": {
    "a": {"op": "a", "eclass": "A", "cost": 10},
    "f": {"op": "f", "children": ["g"], "eclass": "A", "cost": 1},
    "g": {"op": "g", "children": ["a"], "eclass": "B", "cost": 1},
    "b": {"op": "b", "eclass": "B", "cost": 5}
}, "root_eclasses": ["A"]}"#;

// ---------------------------------------------------------------------------------------------
// The command line.

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("map-back-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn run(input: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_egraph-tw-extraction"))
        .arg(input)
        .args(args)
        .output()
        .expect("the binary runs")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn command_line_round_trip() {
    let config = GeneratorConfig {
        num_classes: 7,
        ..GeneratorConfig::default()
    };
    let eg = random_egraph(&config, 5);
    let input = scratch("input.json");
    std::fs::write(&input, eg.to_json_string()).unwrap();
    let path = |p: &Path| p.to_str().unwrap().to_owned();
    for allow_cycles in [false, true] {
        for (name, simplify_options) in configurations(allow_cycles) {
            let mut circuit = Conversion::new(&eg).circuit;
            simplify(&mut circuit, &simplify_options).unwrap();
            let mut flags = vec!["--rules", &name];
            if allow_cycles {
                flags.push("--allow-cycles");
            }
            let opt = if allow_cycles {
                solve_egraph_allow_cycles(&eg)
            } else {
                solve_egraph(&eg)
            }
            .unwrap()
            .unwrap()
            .cost;

            // All formats at once, the same as the library's, without any output.
            let files = ["gr", "egraph", "lp", "wcnf"].map(|f| {
                let file = scratch(&format!("out.{f}"));
                let _ = std::fs::remove_file(&file);
                (format!("--write-{f}"), file)
            });
            let mut args = flags.clone();
            let paths = files.each_ref().map(|(_, p)| path(p));
            for ((option, _), p) in files.iter().zip(&paths) {
                args.extend([option.as_str(), p.as_str()]);
            }
            let o = run(&input, &args);
            assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
            assert!(o.stdout.is_empty() && o.stderr.is_empty());
            let options = options(allow_cycles);
            let mut expected = [Vec::new(), Vec::new(), Vec::new()];
            write_egraph(&circuit, &eg, &mut expected[0]).unwrap();
            write_lp(&circuit, &eg, &options, &mut expected[1]).unwrap();
            let wcnf = write_wcnf(&circuit, &eg, &options, &mut expected[2]).unwrap();
            for (file, expected) in files[1..].iter().zip(&expected) {
                assert_eq!(&std::fs::read(&file.1).unwrap(), expected, "{file:?}");
            }
            assert!(std::fs::metadata(&files[0].1).unwrap().len() > 0);

            // The exported e-graph solved by this tool, and brute-force LP and WCNF solutions.
            let best = if allow_cycles {
                solve_circuit_allow_cycles(&circuit)
            } else {
                solve_circuit_justification(&circuit)
            }
            .unwrap()
            .unwrap();
            let eval = witness(&circuit, &best.variables, allow_cycles).unwrap();
            let solution = scratch("solution");
            let mut solve_args = vec!["--out", solution.to_str().unwrap(), "-q"];
            if allow_cycles {
                solve_args.push("--allow-cycles");
            }
            let o = run(&files[1].1, &solve_args);
            assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
            let mut solutions =
                vec![("--read-egraph", std::fs::read_to_string(&solution).unwrap())];
            let lp = lp_files(&circuit, &eval, best.cost);
            solutions.extend(lp.into_iter().map(|t| ("--read-lp", t)));
            let wcnf = wcnf_files(&circuit, &eval, wcnf.variables);
            solutions.extend(wcnf.into_iter().map(|t| ("--read-wcnf", t)));
            for (option, text) in solutions {
                std::fs::write(&solution, &text).unwrap();
                let out = scratch("mapped.json");
                let _ = std::fs::remove_file(&out);
                let mut args = flags.clone();
                args.extend([option, solution.to_str().unwrap()]);
                args.extend(["--out", out.to_str().unwrap()]);
                let o = run(&input, &args);
                assert_eq!(o.status.code(), Some(0), "{option}: {}\n{text}", stderr(&o));
                assert_eq!(
                    String::from_utf8(o.stdout).unwrap(),
                    format!("{}: mapped back, dag cost {opt}\n", input.display())
                );
                let r = read_json(&out);
                let keys: Vec<&str> = r.as_object().unwrap().keys().map(|k| k.as_str()).collect();
                assert_eq!(
                    keys,
                    [
                        "name",
                        "extractor",
                        "tree",
                        "dag",
                        "micros",
                        "status",
                        "fallback",
                        "choices"
                    ]
                );
                assert_eq!(r["name"], input.to_str().unwrap());
                assert_eq!(r["extractor"], "egraph-tw-extraction-map-back");
                assert_eq!(r["status"], "mapped-back");
                assert_eq!(r["fallback"], false);
                assert_eq!(r["dag"], opt);
                let ex = Extraction::from_json_str(&eg, &r["choices"].to_string()).unwrap();
                check(&eg, &ex, allow_cycles, opt, &text);

                args.push("-q");
                let o = run(&input, &args);
                assert!(o.status.success() && o.stdout.is_empty());
            }
        }
    }
}

#[test]
fn command_line_errors() {
    let input = scratch("cycle.json");
    std::fs::write(&input, CYCLE).unwrap();
    let file = scratch("unwritten");
    let file = file.to_str().unwrap();
    let _ = std::fs::remove_file(file);
    // Usage errors.
    let mut usage: Vec<Vec<&str>> = vec![
        vec!["--read-lp", file, "--read-wcnf", file],
        vec!["--read-egraph", file, "--read-lp", file],
        vec!["--read-lp", file, "--write-gr", file],
        vec!["--read-egraph", file, "--write-egraph", file],
        vec!["--write-lp"],
        vec!["--read-lp"],
    ];
    for write in ["--write-gr", "--write-egraph", "--write-lp", "--write-wcnf"] {
        usage.push(vec![write, file, "--out", file]);
        usage.push(vec![write, file, "--stats", file]);
    }
    for read in ["--read-egraph", "--read-lp", "--read-wcnf"] {
        usage.push(vec![read, file, "--stats", file]);
        usage.push(vec![read, file, "--timeout", "1"]);
        usage.push(vec![read, file, "--no-prune"]);
        usage.push(vec![read, file, "--decomposer", "min-fill"]);
    }
    for args in &usage {
        let o = run(&input, args);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {}", stderr(&o));
        assert!(!Path::new(file).exists());
    }

    // Missing and bad solutions.
    let solution = scratch("bad-solution");
    let path = solution.to_str().unwrap();
    for (option, text, message) in [
        ("--read-egraph", "{", "JSON"),
        ("--read-egraph", "{}", "not extracted"),
        ("--read-lp", "x0 0\n", "no acyclic extraction"),
        (
            "--read-lp",
            "Infeasible - objective value 0\n",
            "no feasible solution",
        ),
        ("--read-lp", "x9999 1\n", "unknown variable"),
        ("--read-wcnf", "s UNSATISFIABLE\n", "UNSATISFIABLE"),
        ("--read-wcnf", "v -1 0\n", "no acyclic extraction"),
        ("--read-wcnf", "v 9999\n", "unknown variable"),
    ] {
        std::fs::write(&solution, text).unwrap();
        let o = run(&input, &[option, path, "--out", file]);
        assert_eq!(o.status.code(), Some(1), "{option} {text}");
        assert!(
            stderr(&o).contains(message),
            "{option} {text}: {}",
            stderr(&o)
        );
        assert!(o.stdout.is_empty() && !Path::new(file).exists());
        let o = run(&input, &[option, file]);
        assert_eq!(o.status.code(), Some(1));
    }

    // The selected e-nodes f and g only give a cyclic extraction.
    let eg = EGraph::from_json_str(CYCLE).unwrap();
    let mut circuit = Conversion::new(&eg).circuit;
    simplify(&mut circuit, &SimplifyOptions::none()).unwrap();
    let selected = ["f", "g"].map(|id| eg.find_node(id).unwrap());
    let x = circuit
        .variables()
        .filter(|&v| selected.contains(&circuit.provenance(v).selects()[0]));
    let text: String = x.map(|v| format!("x{} 1\n", v.0)).collect();
    std::fs::write(&solution, text).unwrap();
    let o = run(&input, &["--no-simplify", "--read-lp", path]);
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("no acyclic extraction"));
    let o = run(
        &input,
        &["--no-simplify", "--read-lp", path, "--allow-cycles"],
    );
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));

    // Simplification proves that there is no extraction: nothing is written.
    let input = scratch("infeasible.json");
    let json = r#"{"nodes": {"f": {"op": "f", "children": ["f"], "eclass": "A", "cost": 1}},
        "root_eclasses": ["A"]}"#;
    std::fs::write(&input, json).unwrap();
    for write in ["--write-gr", "--write-egraph", "--write-lp", "--write-wcnf"] {
        let o = run(&input, &[write, file]);
        assert_eq!(o.status.code(), Some(10), "{write}");
        assert!(!Path::new(file).exists());
    }
    let o = run(&input, &["--allow-cycles", "--write-lp", file]);
    assert_eq!(o.status.code(), Some(0));
    std::fs::remove_file(file).unwrap();
    let o = run(&input, &["--read-lp", path]);
    assert_eq!(o.status.code(), Some(1));
}
