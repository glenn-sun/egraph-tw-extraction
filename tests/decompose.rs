//! Randomized checks of the tree decomposition backends, the nice tree decomposition and the
//! bit-position colouring, on structured graphs, random sparse graphs and the graphs of random
//! circuits; and of the treewidth lower bound against the exact treewidth of small graphs.

use std::path::PathBuf;
use std::time::Duration;

use egraph_tw_extraction::decompose::pace::{read_gr, read_td, write_gr, write_td};
use egraph_tw_extraction::decompose::{
    Arboretum, Elimination, Goatd, GoatdBudget, PaceTd, degeneracy, lower_bound,
};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::nice::MAX_WIDTH;
use egraph_tw_extraction::{
    Conversion, Decomposer, NiceTreeDecomposition, TreeDecomposition, UndirectedGraph,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A test graph: a name, the graph, the vertex to root the nice decomposition at, and the exact
/// treewidth when it is known and every backend is expected to find it.
struct Case {
    name: String,
    graph: UndirectedGraph,
    root: u32,
    known_width: Option<usize>,
}

fn graph(n: usize, edges: Vec<(u32, u32)>) -> UndirectedGraph {
    UndirectedGraph::new(n, edges).unwrap()
}

fn random_tree(rng: &mut ChaCha8Rng, n: usize) -> Vec<(u32, u32)> {
    (1..n as u32).map(|v| (rng.random_range(0..v), v)).collect()
}

fn grid(rows: u32, cols: u32) -> Vec<(u32, u32)> {
    let id = |r: u32, c: u32| r * cols + c;
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            if r + 1 < rows {
                edges.push((id(r, c), id(r + 1, c)));
            }
            if c + 1 < cols {
                edges.push((id(r, c), id(r, c + 1)));
            }
        }
    }
    edges
}

fn random_sparse(rng: &mut ChaCha8Rng, n: usize, m: usize) -> Vec<(u32, u32)> {
    (0..m)
        .map(|_| (rng.random_range(0..n as u32), rng.random_range(0..n as u32)))
        .collect()
}

/// Shifts `edges` by `offset` (to build disjoint unions).
fn shifted(edges: Vec<(u32, u32)>, offset: u32) -> Vec<(u32, u32)> {
    edges
        .into_iter()
        .map(|(u, v)| (u + offset, v + offset))
        .collect()
}

fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let mut push = |name: String, graph: UndirectedGraph, root: u32, known_width| {
        cases.push(Case {
            name,
            graph,
            root,
            known_width,
        })
    };
    // Tiny graphs.
    push("one vertex".into(), graph(1, vec![]), 0, Some(0));
    push("two isolated".into(), graph(2, vec![]), 1, Some(0));
    push("one edge".into(), graph(2, vec![(0, 1)]), 0, Some(1));
    push(
        "triangle".into(),
        graph(3, vec![(0, 1), (1, 2), (0, 2)]),
        2,
        Some(2),
    );
    let k5 = (0..5u32)
        .flat_map(|u| (u + 1..5).map(move |v| (u, v)))
        .collect();
    push("K5".into(), graph(5, k5), 3, Some(4));

    let mut rng = ChaCha8Rng::seed_from_u64(7);
    for i in 0..8 {
        let n = rng.random_range(2..60);
        push(
            format!("tree {i}"),
            graph(n, random_tree(&mut rng, n)),
            rng.random_range(0..n as u32),
            Some(1),
        );
        let n = rng.random_range(3..60);
        let cycle = (0..n as u32).map(|v| (v, (v + 1) % n as u32)).collect();
        push(
            format!("cycle {i}"),
            graph(n, cycle),
            rng.random_range(0..n as u32),
            Some(2),
        );
        let (r, c) = (rng.random_range(1..7), rng.random_range(1..9));
        let n = (r * c) as usize;
        push(
            format!("grid {r}x{c}"),
            graph(n, grid(r, c)),
            rng.random_range(0..n as u32),
            None,
        );
        let n = rng.random_range(1..80);
        let m = rng.random_range(0..2 * n);
        push(
            format!("sparse {i} (n={n}, m={m})"),
            graph(n, random_sparse(&mut rng, n, m)),
            rng.random_range(0..n as u32),
            None,
        );
        // Disjoint union of a tree, a cycle and isolated vertices.
        let (a, b, iso) = (
            rng.random_range(1..20),
            rng.random_range(3..20),
            rng.random_range(0..4),
        );
        let mut edges = random_tree(&mut rng, a);
        edges.extend(shifted(
            (0..b as u32).map(|v| (v, (v + 1) % b as u32)).collect(),
            a as u32,
        ));
        let n = a + b + iso;
        push(
            format!("disconnected {i}"),
            graph(n, edges),
            rng.random_range(0..n as u32),
            Some(2),
        );
    }

    // Graphs of random circuits, rooted at the root gate.
    for seed in 0..60 {
        let config = GeneratorConfig::random(seed, 12);
        let eg = random_egraph(&config, seed);
        let conv = Conversion::new(&eg);
        let g = UndirectedGraph::from_circuit(&conv.circuit).unwrap();
        push(format!("circuit {seed}"), g, conv.circuit.root().0, None);
    }
    cases
}

fn backends() -> Vec<Box<dyn Decomposer>> {
    vec![
        Box::new(Goatd::with_budget(GoatdBudget::Count)),
        Box::new(Goatd::with_budget(GoatdBudget::Work(
            Duration::from_millis(20),
        ))),
        Box::new(Arboretum::default()),
        Box::new(Elimination::min_fill()),
        Box::new(Elimination::min_degree()),
    ]
}

/// Checks everything derived from one decomposition of one case.
fn check(case: &Case, td: &TreeDecomposition, ctx: &str) {
    let g = &case.graph;
    td.validate(g).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    if let Some(w) = case.known_width {
        assert_eq!(td.width(), w, "{ctx}: width");
    }

    let nice =
        NiceTreeDecomposition::new(g, td, case.root).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    nice.validate(g).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    nice.to_tree_decomposition()
        .validate(g)
        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
    assert_eq!(nice.width(), td.width(), "{ctx}: nice width");
    assert_eq!(nice.root_vertex(), case.root);
    assert!(nice.bag(nice.root()).is_empty());

    let colouring = nice.colouring();
    colouring
        .validate(&nice)
        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
    assert!(colouring.max_colours() <= td.width() + 1, "{ctx}: colours");
    assert_eq!(nice.bit_colouring().is_ok(), td.width() <= MAX_WIDTH);
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("decompose-tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn every_backend_gives_valid_nice_decompositions() {
    let cases = cases();
    for backend in backends() {
        for case in &cases {
            let ctx = format!("{} on {}", backend.name(), case.name);
            let td = backend
                .decompose(&case.graph)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            check(case, &td, &ctx);
        }
    }
}

#[test]
fn pace_round_trip() {
    for (i, case) in cases().iter().enumerate() {
        let g = &case.graph;
        let mut gr = Vec::new();
        write_gr(g, &mut gr).unwrap();
        assert_eq!(&read_gr(&gr[..]).unwrap(), g, "{}", case.name);

        let td = Arboretum::default().decompose(g).unwrap();
        let mut text = Vec::new();
        write_td(&td, g.num_vertices(), &mut text).unwrap();
        let (back, n) = read_td(&text[..]).unwrap();
        assert_eq!(
            (back.clone(), n),
            (td.clone(), g.num_vertices()),
            "{}",
            case.name
        );

        let path = scratch(&format!("case{i}.td"));
        std::fs::write(&path, &text).unwrap();
        let from_file = PaceTd::new(&path).decompose(g).unwrap();
        assert_eq!(from_file, td, "{}", case.name);
        check(case, &from_file, &format!("pace-td on {}", case.name));
    }
}

#[test]
fn pace_td_rejects_mismatches() {
    let g = graph(3, vec![(0, 1), (1, 2)]);
    let path = scratch("mismatch.td");
    // Wrong vertex count.
    std::fs::write(&path, "s td 1 2 2\nb 1 1 2\n").unwrap();
    assert!(PaceTd::new(&path).decompose(&g).is_err());
    // Edge (1, 2) (PACE 2 3) not covered.
    std::fs::write(&path, "s td 2 2 3\nb 1 1 2\nb 2 3\n1 2\n").unwrap();
    assert!(PaceTd::new(&path).decompose(&g).is_err());
    // Missing file.
    assert!(
        PaceTd::new(scratch("does-not-exist.td"))
            .decompose(&g)
            .is_err()
    );
    // A forest of bags is linked into a tree.
    let g = graph(4, vec![(0, 1), (2, 3)]);
    std::fs::write(&path, "s td 2 2 4\nb 1 1 2\nb 2 3 4\n").unwrap();
    let td = PaceTd::new(&path).decompose(&g).unwrap();
    assert_eq!(td.edges(), &[(0, 1)]);
}

#[test]
fn backends_are_deterministic() {
    let cases = cases();
    for backend in backends() {
        for case in cases.iter().step_by(3) {
            let a = backend.decompose(&case.graph).unwrap();
            let b = backend.decompose(&case.graph).unwrap();
            assert_eq!(a, b, "{} on {}", backend.name(), case.name);
            if case.graph.num_vertices() > 0 {
                let na = NiceTreeDecomposition::new(&case.graph, &a, case.root).unwrap();
                let nb = NiceTreeDecomposition::new(&case.graph, &b, case.root).unwrap();
                assert_eq!(na, nb);
                assert_eq!(na.colouring(), nb.colouring());
            }
        }
    }
}

#[test]
fn empty_graph() {
    let g = graph(0, vec![]);
    for backend in backends() {
        let td = backend.decompose(&g).unwrap();
        td.validate(&g).unwrap();
        assert_eq!(td.num_bags(), 0);
    }
    assert!(NiceTreeDecomposition::new(&g, &TreeDecomposition::new(vec![], vec![]), 0).is_err());
}

#[test]
fn deep_decompositions_do_not_overflow() {
    // A long path gives a deep decomposition; everything is iterative.
    let n = 200_000;
    let g = graph(n, (1..n as u32).map(|v| (v - 1, v)).collect());
    let bags = (1..n as u32).map(|v| vec![v - 1, v]).collect();
    let edges = (1..n - 1).map(|i| (i - 1, i)).collect();
    let td = TreeDecomposition::new(bags, edges);
    let nice = NiceTreeDecomposition::new(&g, &td, 0).unwrap();
    nice.validate(&g).unwrap();
    assert_eq!(nice.width(), 1);
    nice.bit_colouring().unwrap().validate(&nice).unwrap();
}

/// The exact treewidth of a graph with at most 16 vertices, by dynamic programming over vertex
/// sets (Bodlaender, Fomin, Koster, Kratsch and Thilikos): `tw(S)`, the best width of an
/// elimination order that eliminates the set `S` first, is the minimum over `v` in `S` of
/// `max(tw(S - v), |Q(S - v, v)|)`, where `Q(S, v)` is the set of vertices outside `S + v`
/// reachable from `v` through `S`.
fn exact_treewidth(g: &UndirectedGraph) -> usize {
    let n = g.num_vertices();
    assert!(n <= 16);
    if n == 0 {
        return 0;
    }
    let q = |set: u32, v: u32| -> usize {
        let mut seen = 1u32 << v;
        let mut stack = vec![v];
        let mut outside = 0;
        while let Some(x) = stack.pop() {
            for &y in g.neighbours(x) {
                if seen & (1 << y) == 0 {
                    seen |= 1 << y;
                    if set & (1 << y) != 0 {
                        stack.push(y);
                    } else {
                        outside += 1;
                    }
                }
            }
        }
        outside
    };
    let full = (1u32 << n) - 1;
    let mut tw = vec![usize::MAX; 1 << n];
    tw[0] = 0;
    for set in 1..=full {
        let mut best = usize::MAX;
        for v in 0..n as u32 {
            if set & (1 << v) != 0 {
                let rest = set & !(1 << v);
                best = best.min(tw[rest as usize].max(q(rest, v)));
            }
        }
        tw[set as usize] = best;
    }
    tw[full as usize]
}

#[test]
fn lower_bound_and_heuristics_bracket_the_treewidth() {
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let mut met = 0;
    for i in 0..400 {
        let n = rng.random_range(1..=11);
        let m = rng.random_range(0..=n * (n - 1) / 2);
        let g = graph(n, random_sparse(&mut rng, n, m));
        let tw = exact_treewidth(&g);
        let lb = lower_bound(&g, u64::MAX);
        let ctx = format!("graph {i}: {:?}", g.edges().collect::<Vec<_>>());
        assert!(degeneracy(&g) <= lb, "{ctx}");
        assert!(lb <= tw, "lower bound {lb} > treewidth {tw}: {ctx}");
        // A capped lower bound is still a lower bound.
        assert!(lower_bound(&g, 5) <= lb, "{ctx}");
        for e in [Elimination::min_fill(), Elimination::min_degree()] {
            let td = e.decompose(&g).unwrap();
            td.validate(&g).unwrap();
            assert!(td.width() >= tw, "{ctx}");
        }
        met += usize::from(lb == tw);
    }
    // The bound is tight on most small random graphs.
    assert!(met > 200, "{met}");
    for case in cases() {
        let lb = lower_bound(&case.graph, u64::MAX);
        if let Some(w) = case.known_width {
            assert!(lb <= w, "{}", case.name);
        }
        for backend in backends() {
            assert!(
                backend.decompose(&case.graph).unwrap().width() >= lb,
                "{} on {}",
                backend.name(),
                case.name
            );
        }
    }
}
