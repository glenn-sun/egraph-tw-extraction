//! Integration tests of the command-line interface on the fixtures.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use egraph_tw_extraction::decompose::{Decomposer, Goatd, TreeDecomposition, pace};
use egraph_tw_extraction::{EGraph, Extraction, SolveOptions, solve};
use serde_json::Value;

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_egraph-tw-extraction"))
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.json"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("cli-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn run(args: &[&str]) -> Output {
    binary().args(args).output().expect("the binary runs")
}

fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} != {b}");
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

const FIXTURES: &[&str] = &[
    "egg_integ_one",
    "egg_integ_sin",
    "egg_lambda_if_simple",
    "egg_lambda_under",
    "egg_math_diff_same",
    "egg_math_simplify_const",
    "fuzz_7",
    "fuzz_10",
    "fuzz_11",
    "fuzz_12",
];

#[test]
fn solves_fixtures_in_extraction_gym_format() {
    for &name in FIXTURES {
        let input = fixture(name);
        let out = scratch(&format!("{name}.out.json"));
        let stats = scratch(&format!("{name}.stats.json"));
        let o = run(&[
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--stats",
            stats.to_str().unwrap(),
        ]);
        assert!(
            o.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        let summary = String::from_utf8(o.stdout).unwrap();
        assert!(summary.contains("optimal"), "{summary}");

        // The gym's fields, with the types plot.py expects.
        let r = read_json(&out);
        assert_eq!(r["name"], input.to_str().unwrap());
        assert_eq!(r["extractor"], "egraph-tw-extraction");
        assert!(r["tree"].is_number() && r["dag"].is_number() && r["micros"].is_u64());
        assert_eq!(r["status"], "optimal");
        assert_eq!(r["fallback"], false);

        // The choices form a valid extraction with the reported costs, which are optimal.
        let eg = EGraph::from_path(&input).unwrap();
        let choices = r["choices"].as_object().unwrap();
        let ex = Extraction::from_ids(
            &eg,
            choices
                .iter()
                .map(|(c, n)| (c.as_str(), n.as_str().unwrap())),
        )
        .unwrap();
        ex.check(&eg).unwrap();
        // (serde_json's default float parsing may be off by an ulp.)
        assert_close(r["dag"].as_f64().unwrap(), ex.dag_cost(&eg));
        assert_close(r["tree"].as_f64().unwrap(), ex.tree_cost(&eg));
        let lib = solve(&eg, &SolveOptions::default()).unwrap();
        assert_eq!(lib.extraction.as_ref(), Some(&ex), "{name}");

        let s = read_json(&stats);
        assert_eq!(s["status"], "optimal");
        assert_eq!(s["version"], env!("CARGO_PKG_VERSION"));
        for key in ["simplify", "sccs", "decomposition", "dp", "times"] {
            assert!(s[key].is_object(), "{name}: stats lack {key}");
        }
        assert!(s["simplify"]["rules"].as_array().unwrap().len() == 7);
        assert!(s["decomposition"]["width"].is_u64());
        assert!(s["decomposition"]["joins"].is_u64());
        assert!(s["dp"]["max_states"].is_u64() && s["dp"]["total_states"].is_u64());
        check_bag_states(&s, name);
        // The binary counts its heap, so the memory limit is checked against it.
        assert!(s["dp"]["peak_heap_bytes"].is_u64());
        assert!(s["times"]["dp"].is_f64() && s["times"]["total"].is_f64());
    }
}

/// `dp.bag_states` has one entry per bag, summing to `total_states` with maximum `max_states`.
fn check_bag_states(s: &Value, ctx: &str) {
    let dp = &s["dp"];
    let per_bag: Vec<u64> = dp["bag_states"]
        .as_array()
        .unwrap_or_else(|| panic!("{ctx}: stats lack dp.bag_states"))
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(per_bag.len() as u64, dp["bags"].as_u64().unwrap(), "{ctx}");
    assert_eq!(
        per_bag.iter().sum::<u64>(),
        dp["total_states"].as_u64().unwrap(),
        "{ctx}"
    );
    assert_eq!(
        per_bag.iter().max().copied(),
        dp["max_states"].as_u64(),
        "{ctx}"
    );
}

#[test]
fn reach_order_is_accepted_and_bag_states_are_reported() {
    for &name in FIXTURES {
        let input = fixture(name);
        let mut costs = Vec::new();
        for reach in ["scc", "order"] {
            let out = scratch(&format!("{name}.{reach}.out.json"));
            let stats = scratch(&format!("{name}.{reach}.stats.json"));
            let o = run(&[
                input.to_str().unwrap(),
                "--reach",
                reach,
                "--out",
                out.to_str().unwrap(),
                "--stats",
                stats.to_str().unwrap(),
                "-q",
            ]);
            assert!(
                o.status.success(),
                "{name} {reach}: {}",
                String::from_utf8_lossy(&o.stderr)
            );
            let s = read_json(&stats);
            assert_eq!(s["status"], "optimal", "{name} {reach}");
            assert_eq!(s["reachability"], reach, "{name}");
            check_bag_states(&s, &format!("{name} {reach}"));
            costs.push(read_json(&out)["dag"].as_f64().unwrap());
        }
        assert!(
            (costs[0] - costs[1]).abs() <= 1e-9 * costs[0].abs().max(1.0),
            "{name}: {costs:?}"
        );
    }
}

#[test]
fn options_are_accepted() {
    let input = fixture("fuzz_10");
    let input = input.to_str().unwrap();
    let mut costs = Vec::new();
    for extra in [
        vec!["--no-simplify"],
        vec!["--rules", "1,2,contract-same-gate"],
        vec!["--decomposer", "arboretum"],
        vec!["--decomposer", "goatd", "--goatd-budget", "0.002"],
        vec!["--no-fast-path"],
        vec!["--decomposer", "min-fill"],
        vec!["--decomposer", "min-degree"],
        vec!["--no-prune", "--timeout", "100", "--memory-limit", "1000"],
        vec!["--memory-limit", "0"],
        vec!["--reach", "all"],
        vec!["--reach", "all", "--decomposer", "arboretum", "--no-prune"],
        vec!["--reach", "order"],
        vec![
            "--reach",
            "order",
            "--decomposer",
            "arboretum",
            "--no-prune",
        ],
        vec!["--allow-cycles"],
        vec!["--allow-cycles", "--reach", "order"],
        vec!["--greedy-on", "original"],
        vec!["--prune-min-width", "none"],
        vec!["--prune-min-width", "0", "--greedy-on", "original"],
    ] {
        let out = scratch("options.out.json");
        let mut args = vec![input, "--out", out.to_str().unwrap(), "-q"];
        args.extend(&extra);
        let o = run(&args);
        assert!(
            o.status.success(),
            "{extra:?}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(o.stdout.is_empty(), "--quiet prints nothing");
        let r = read_json(&out);
        assert_eq!(r["status"], "optimal", "{extra:?}");
        costs.push((
            extra.clone(),
            r["dag"].as_f64().unwrap(),
            r["extractor"].clone(),
        ));
    }
    let first = costs[0].1;
    for (extra, cost, extractor) in &costs {
        if extra.contains(&"--allow-cycles") {
            assert!(*cost <= first + 1e-9);
            assert_eq!(extractor, "egraph-tw-extraction-allow-cycles");
        } else {
            assert!(
                (cost - first).abs() <= 1e-9 * first,
                "{extra:?}: {cost} vs {first}"
            );
        }
    }
}

#[test]
fn pace_decompositions_round_trip_through_write_gr() {
    let input = fixture("fuzz_12");
    let gr = scratch("fuzz_12.gr");
    let o = run(&[
        input.to_str().unwrap(),
        "--write-gr",
        gr.to_str().unwrap(),
        "-q",
    ]);
    assert!(o.status.success());
    let graph = pace::read_gr(std::fs::File::open(&gr).unwrap()).unwrap();

    // A good decomposition from goatd, as an external solver would write it.
    let td = Goatd::default().decompose(&graph).unwrap();
    let good = scratch("fuzz_12.td");
    pace::write_td(
        &td,
        graph.num_vertices(),
        std::fs::File::create(&good).unwrap(),
    )
    .unwrap();
    let out = scratch("fuzz_12.pace.out.json");
    let decomposer = format!("pace:{}", good.display());
    let o = run(&[
        input.to_str().unwrap(),
        "--decomposer",
        &decomposer,
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(read_json(&out)["status"], "optimal");

    // One bag with all vertices of the unsimplified circuit is too wide for the DP: exit code
    // 12, greedy fallback.
    let raw_gr = scratch("fuzz_12.raw.gr");
    let o = run(&[
        input.to_str().unwrap(),
        "--no-simplify",
        "--write-gr",
        raw_gr.to_str().unwrap(),
        "-q",
    ]);
    assert!(o.status.success());
    let raw = pace::read_gr(std::fs::File::open(&raw_gr).unwrap()).unwrap();
    assert!(raw.num_vertices() > 64);
    let wide = scratch("wide.td");
    let td = TreeDecomposition::single_bag(&raw);
    pace::write_td(
        &td,
        raw.num_vertices(),
        std::fs::File::create(&wide).unwrap(),
    )
    .unwrap();
    let decomposer = format!("pace:{}", wide.display());
    let o = run(&[
        input.to_str().unwrap(),
        "--no-simplify",
        "--decomposer",
        &decomposer,
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(o.status.code(), Some(12));
    let r = read_json(&out);
    assert_eq!(r["status"], "width-too-large");
    assert_eq!(r["fallback"], true);
    assert!(r["dag"].is_number());

    // A decomposition of a different graph is an error.
    let o = run(&[
        fixture("fuzz_7").to_str().unwrap(),
        "--decomposer",
        &format!("pace:{}", good.display()),
    ]);
    assert_eq!(o.status.code(), Some(1));
}

#[test]
fn exit_codes() {
    let fuzz = fixture("fuzz_10");
    let fuzz = fuzz.to_str().unwrap();
    assert!(run(&["--help"]).status.success());
    let v = run(&["--version"]);
    assert!(v.status.success());
    assert!(
        String::from_utf8(v.stdout)
            .unwrap()
            .contains(env!("CARGO_PKG_VERSION"))
    );
    // Usage errors.
    assert_eq!(run(&[]).status.code(), Some(2));
    assert_eq!(run(&[fuzz, "--bogus"]).status.code(), Some(2));
    assert_eq!(run(&[fuzz, "--decomposer", "magic"]).status.code(), Some(2));
    assert_eq!(
        run(&[fuzz, "--decomposer", "arboretum", "--no-fast-path"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(run(&[fuzz, "--rules", "9"]).status.code(), Some(2));
    assert_eq!(run(&[fuzz, "--reach", "some"]).status.code(), Some(2));
    assert_eq!(
        run(&[fuzz, "--decompose-only", "--out", "x.json"])
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        run(&[fuzz, "--no-simplify", "--rules", "1"]).status.code(),
        Some(2)
    );
    // A missing input file.
    assert_eq!(run(&["/nonexistent/egraph.json"]).status.code(), Some(1));

    // Timeout and memory limit: distinct codes, greedy fallback marked as such.
    let out = scratch("limits.out.json");
    let o = run(&[fuzz, "--timeout", "0", "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(11));
    let r = read_json(&out);
    assert_eq!(
        (r["status"].as_str(), r["fallback"].as_bool()),
        (Some("timeout"), Some(true))
    );
    let o = run(&[
        fuzz,
        "--memory-limit",
        "0.0001",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert_eq!(o.status.code(), Some(13));
    assert_eq!(read_json(&out)["status"], "oom");

    // Infeasible: no acyclic extraction, and nothing to fall back on.
    let input = scratch("cyclic.json");
    std::fs::write(
        &input,
        r#"{"nodes": {"f": {"op": "f", "children": ["f"], "eclass": "A", "cost": 1}},
            "root_eclasses": ["A"]}"#,
    )
    .unwrap();
    let o = run(&[input.to_str().unwrap(), "--out", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(10));
    let r = read_json(&out);
    assert_eq!(r["status"], "infeasible");
    assert!(r["dag"].is_null() && r["choices"].is_null());
    // With cycles allowed it is solvable; the tree cost is infinite, written as null.
    let o = run(&[
        input.to_str().unwrap(),
        "--allow-cycles",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(o.status.success());
    let r = read_json(&out);
    assert_eq!(r["dag"], 1.0);
    assert!(r["tree"].is_null());
}

/// Writes extraction-gym's `constructed` chain with non-integer costs, on which greedy is slow:
/// e-class `i` holds a leaf of cost `100 i + 0.5` and, for `i > 0`, an e-node of cost 10 over
/// e-class `i - 1`, in a shuffled order.
fn write_chain(path: &Path, len: usize) {
    use rand::SeedableRng;
    use rand::seq::SliceRandom;
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut rand_chacha::ChaCha8Rng::seed_from_u64(1));
    let mut nodes = serde_json::Map::new();
    for i in order {
        let leaf = serde_json::json!({
            "op": format!("consti{i}"), "children": [], "eclass": format!("class{i}"),
            "cost": 100.0 * i as f64 + 0.5,
        });
        nodes.insert(format!("node1_{i}"), leaf);
        if i > 0 {
            let link = serde_json::json!({
                "op": format!("nonconsti{i}"), "children": [format!("node1_{}", i - 1)],
                "eclass": format!("class{i}"), "cost": 10.0,
            });
            nodes.insert(format!("node2_{i}"), link);
        }
    }
    let json = serde_json::json!({"nodes": nodes, "root_eclasses": [format!("class{}", len - 1)]});
    std::fs::write(path, json.to_string()).unwrap();
}

#[test]
fn timeout_bounds_greedy() {
    let input = scratch("chain.json");
    write_chain(&input, 4000);
    let out = scratch("chain.out.json");
    let stats = scratch("chain.stats.json");
    // Greedy on the input e-graph, before every (pruned) DP attempt.
    let start = std::time::Instant::now();
    let o = run(&[
        input.to_str().unwrap(),
        "--greedy-on",
        "original",
        "--prune-min-width",
        "none",
        "--timeout",
        "1",
        "--out",
        out.to_str().unwrap(),
        "--stats",
        stats.to_str().unwrap(),
    ]);
    let elapsed = start.elapsed();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(elapsed.as_secs_f64() < 10.0, "{elapsed:?}");
    // Greedy gave up; the DP, unpruned, found the optimum.
    let r = read_json(&out);
    assert_eq!(
        (r["status"].as_str(), r["fallback"].as_bool()),
        (Some("optimal"), Some(false))
    );
    assert_close(r["dag"].as_f64().unwrap(), 0.5 + 10.0 * 3999.0);
    let s = read_json(&stats);
    assert_eq!(s["greedy"], "deadline");
    assert!(s["greedy_cost"].is_null() && s["pruning_bound"].is_null());
    assert!(s["times"]["greedy"].as_f64().unwrap() < 0.5);
    // Without pruning, and by default (width 1 runs unpruned), greedy does not run at all.
    for extra in [vec!["--no-prune"], vec![]] {
        let mut args = vec![
            input.to_str().unwrap(),
            "--timeout",
            "1",
            "--stats",
            stats.to_str().unwrap(),
            "-q",
        ];
        args.extend(&extra);
        let o = run(&args);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let s = read_json(&stats);
        assert_eq!(
            (s["status"].as_str(), s["greedy"].as_str()),
            (Some("optimal"), Some("not-run")),
            "{extra:?}"
        );
    }
}

#[test]
fn decompose_only_reports_sizes_and_widths() {
    let input = fixture("fuzz_10");
    let input = input.to_str().unwrap();
    let mut widths = Vec::new();
    for extra in [
        vec!["--no-simplify", "--decomposer", "arboretum"],
        vec!["--decomposer", "arboretum"],
        vec!["--goatd-budget", "0.002"],
        vec![],
    ] {
        let stats = scratch("decompose-only.stats.json");
        let mut args = vec![
            input,
            "--decompose-only",
            "--stats",
            stats.to_str().unwrap(),
        ];
        args.extend(&extra);
        let o = run(&args);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let s = read_json(&stats);
        assert_eq!(s["mode"], "decompose-only");
        assert_eq!(s["infeasible"], false);
        let (before, after) = (&s["simplify"]["before"], &s["simplify"]["after"]);
        let d = &s["decomposition"];
        assert_eq!(d["graph_vertices"], after["vertices"]);
        if extra.contains(&"--no-simplify") {
            assert_eq!(before, after);
        } else {
            assert!(after["vertices"].as_u64() < before["vertices"].as_u64());
        }
        let runs = d["runs"].as_array().unwrap();
        // The adaptive goatd policy runs every budget, from 1 ms to 1 s.
        assert_eq!(
            runs.len(),
            if extra.is_empty() { 4 } else { 1 },
            "{extra:?}"
        );
        let width = d["width"].as_u64().unwrap();
        assert_eq!(
            width,
            runs.iter()
                .map(|r| r["width"].as_u64().unwrap())
                .min()
                .unwrap()
        );
        assert!(d["nice_bags"].as_u64().unwrap() > 0);
        widths.push(width);
    }
    // The same width as the full pipeline reports with the same decomposer.
    let stats = scratch("decompose-only.full.stats.json");
    let o = run(&[
        input,
        "--decomposer",
        "arboretum",
        "--stats",
        stats.to_str().unwrap(),
        "-q",
    ]);
    assert!(o.status.success());
    assert_eq!(
        read_json(&stats)["decomposition"]["width"].as_u64(),
        Some(widths[1])
    );
}
