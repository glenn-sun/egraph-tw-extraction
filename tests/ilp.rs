//! Tests of the HiGHS ILP solver against the brute-force solvers on tiny random e-graphs, and of
//! the exported LP file as read by HiGHS's own LP reader.

#![cfg(feature = "ilp")]

mod common;

use std::ffi::{CString, c_char, c_void};
use std::path::Path;
use std::time::Duration;

use egraph_tw_extraction::brute_force::solve_egraph;
use egraph_tw_extraction::export::{ExportOptions, write_lp};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::ilp::{self, IlpOptions, IlpStatus};
use egraph_tw_extraction::{Circuit, Conversion, EGraph};

const CASES: u64 = 2000;

// The HiGHS C API's reader, linked into every binary through the `highs` crate. (`HighsInt` is
// 32 bits in the default build.)
unsafe extern "C" {
    fn Highs_readModel(highs: *mut c_void, filename: *const c_char) -> i32;
}

/// Reads an LP file with HiGHS and solves it: `None` if infeasible, else the optimum.
fn solve_lp_file(path: &Path) -> Option<f64> {
    let mut model = highs::Model::new(highs::RowProblem::default());
    let name = CString::new(path.to_str().unwrap()).unwrap();
    // SAFETY: `model` owns a live HiGHS instance and `name` is a NUL-terminated path.
    let status = unsafe { Highs_readModel(model.as_mut_ptr(), name.as_ptr()) };
    assert_eq!(status, 0, "HiGHS could not read {}", path.display());
    model.set_option("mip_rel_gap", 0.0);
    let solved = model.solve();
    match solved.status() {
        highs::HighsModelStatus::Optimal => Some(solved.objective_value()),
        highs::HighsModelStatus::Infeasible => None,
        other => panic!("unexpected status {other:?}"),
    }
}

fn lp_file_optimum(circuit: &Circuit, allow_cycles: bool, path: &Path) -> Option<f64> {
    let options = ExportOptions {
        allow_cycles,
        ..ExportOptions::default()
    };
    write_lp(
        circuit,
        &options,
        std::fs::File::create(path).expect("temporary LP file"),
    )
    .unwrap();
    solve_lp_file(path)
}

/// All cross-checks run in one test so only one HiGHS instance is active at a time.
#[test]
fn ilp_matches_brute_force() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let lp_path = dir.join("ilp_matches_brute_force.lp");
    let cyclic = IlpOptions {
        allow_cycles: true,
        ..IlpOptions::default()
    };
    let (mut solvable, mut differ) = (0, 0);
    for seed in 0..CASES {
        let config = GeneratorConfig::random(seed, if seed % 2 == 0 { 4 } else { 6 });
        let eg = random_egraph(&config, seed);
        let ctx = format!("seed {seed}\n{}", eg.to_json_string());

        // Acyclic.
        let expected = solve_egraph(&eg).unwrap().map(|s| s.cost);
        let r = ilp::solve_egraph(&eg, &IlpOptions::default()).unwrap();
        match expected {
            None => {
                assert_eq!(r.solution.status, IlpStatus::Infeasible, "{ctx}");
                assert!(r.extraction.is_none());
            }
            Some(cost) => {
                solvable += 1;
                assert_eq!(r.solution.status, IlpStatus::Optimal, "{ctx}");
                assert_eq!(r.solution.objective, Some(cost), "{ctx}");
                let ex = r.extraction.as_ref().expect(&ctx);
                ex.check(&eg).unwrap();
                assert_eq!(ex.dag_cost(&eg), cost, "{ctx}");
            }
        }
        let circuit = &Conversion::new(&eg).circuit;
        let from_file = lp_file_optimum(circuit, false, &lp_path);
        assert_eq!(from_file.is_some(), expected.is_some(), "{ctx}");
        if let (Some(a), Some(b)) = (from_file, expected) {
            assert!((a - b).abs() < 1e-6, "LP file optimum {a} != {b}\n{ctx}");
        }

        // Cyclic-allowed (enumeration needs few e-nodes).
        if eg.num_nodes() > common::MAX_CYCLIC_NODES {
            continue;
        }
        let expected_cyclic = common::cyclic_optimum(&eg);
        let r = ilp::solve_egraph(&eg, &cyclic).unwrap();
        match expected_cyclic {
            None => assert_eq!(r.solution.status, IlpStatus::Infeasible, "{ctx}"),
            Some(cost) => {
                assert_eq!(r.solution.status, IlpStatus::Optimal, "{ctx}");
                assert_eq!(r.solution.objective, Some(cost), "{ctx}");
                let ex = r.extraction.as_ref().expect(&ctx);
                common::check_allowing_cycles(&eg, ex).unwrap();
                assert_eq!(ex.dag_cost(&eg), cost, "{ctx}");
            }
        }
        if expected_cyclic != expected {
            differ += 1;
        }
        let from_file = lp_file_optimum(circuit, true, &lp_path);
        assert_eq!(from_file.is_some(), expected_cyclic.is_some(), "{ctx}");
        if let (Some(a), Some(b)) = (from_file, expected_cyclic) {
            assert!(
                (a - b).abs() < 1e-6,
                "cyclic LP file optimum {a} != {b}\n{ctx}"
            );
        }
    }
    eprintln!("{solvable} solvable, {differ} where allowing cycles changes the optimum");
    assert!(solvable > CASES / 2);
    assert!(differ > 0);
}

/// The status paths for limits: with no time at all, HiGHS stops before proving optimality
/// (or, on easy instances, still solves them in presolve). Any solution must be usable.
#[test]
fn zero_time_limit() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let eg = EGraph::from_path(manifest.join("tests/fixtures/egg_math_diff_same.json")).unwrap();
    let options = IlpOptions {
        time_limit: Some(Duration::ZERO),
        ..IlpOptions::default()
    };
    let r = ilp::solve_egraph(&eg, &options).unwrap();
    assert_ne!(r.solution.status, IlpStatus::Infeasible);
    if let Some(ex) = &r.extraction {
        ex.check(&eg).unwrap();
        assert!(ex.dag_cost(&eg) <= r.solution.objective.unwrap());
    } else {
        assert_eq!(r.solution.status, IlpStatus::Timeout);
    }
}
