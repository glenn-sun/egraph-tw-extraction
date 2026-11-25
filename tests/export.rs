//! Tests of the LP and WCNF exports on tiny random e-graphs.
//!
//! The exported files are parsed back and checked independently of the library's encoder:
//!
//! - WCNF: a small branch-and-bound search (itself checked against plain enumeration) finds the
//!   optimum over all variables, auxiliary ones included, which must equal the e-graph optimum;
//!   and for sampled vertex assignments, the hard clauses must be satisfiable exactly when the
//!   assignment is a solution of the relaxed semantics.
//! - LP: structural checks, and for the same sampled 0/1 points, the remaining constraints on
//!   the continuous level variables (difference constraints, decided by Bellman-Ford) must be
//!   feasible exactly when the point is a relaxed solution, with objective equal to its cost.
//!   Together these pin down the LP's 0/1 optimum.
//!
//! The WCNF search has no clause learning, so refuting cyclic labellings can blow up; each search
//! has a node budget, and the few checks that exceed it (a few percent of the optima, on the
//! largest cyclic SCCs) are counted and skipped rather than reported. The ILP tests (feature
//! `ilp`) check the LP file through HiGHS's own reader without such a limit.

mod common;

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use egraph_tw_extraction::brute_force::{solve_circuit, solve_egraph};
use egraph_tw_extraction::export::{
    ExportOptions, LpStats, WcnfStats, is_relaxed_evaluation, write_lp, write_wcnf,
};
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::{Circuit, Conversion, EGraph, VertexId};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn cases() -> u64 {
    std::env::var("EXPORT_TEST_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000)
}

// ---------------------------------------------------------------------------------------------
// WCNF parsing and solving.

#[derive(Debug, Default)]
struct Wcnf {
    num_vars: usize,
    hard: Vec<Vec<i64>>,
    soft: Vec<(u64, Vec<i64>)>,
    /// WCNF variable of each vertex id, from the comment header.
    vertex_var: HashMap<u32, usize>,
}

fn parse_wcnf(text: &str) -> Wcnf {
    let mut w = Wcnf::default();
    for line in text.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        let Some(&first) = toks.first() else { continue };
        if first == "c" {
            // Vertex table rows: "c <var> v<id> <gate> ...".
            if let (Some(var), Some(id)) = (
                toks.get(1).and_then(|t| t.parse::<usize>().ok()),
                toks.get(2)
                    .and_then(|t| t.strip_prefix('v'))
                    .and_then(|t| t.parse::<u32>().ok()),
            ) {
                assert!(w.vertex_var.insert(id, var).is_none(), "duplicate {line}");
            }
            continue;
        }
        assert_ne!(first, "p", "the 2022+ format has no p line");
        let weight = if first == "h" {
            None
        } else {
            Some(first.parse::<u64>().expect("weight"))
        };
        assert_eq!(toks.last(), Some(&"0"), "clause not terminated: {line}");
        let clause: Vec<i64> = toks[1..toks.len() - 1]
            .iter()
            .map(|t| t.parse::<i64>().expect("literal"))
            .collect();
        assert!(clause.iter().all(|&l| l != 0), "{line}");
        for &l in &clause {
            w.num_vars = w.num_vars.max(l.unsigned_abs() as usize);
        }
        match weight {
            None => w.hard.push(clause),
            Some(wt) => {
                assert!(wt > 0, "zero weight: {line}");
                w.soft.push((wt, clause));
            }
        }
    }
    w
}

/// An exact MaxSAT search for tiny formulas: the minimum total weight of falsified soft clauses
/// over all assignments that satisfy every hard clause and agree with `fixed` (`fixed[v]`: 0
/// free, 1 true, -1 false), or `None` if there is none.
///
/// Variables `1..=primary` are decided by branch and bound with unit propagation; soft clauses
/// may only mention them. Once no unsatisfied clause has a free primary variable, the remaining
/// (auxiliary) variables only have to satisfy the remaining hard clauses, which split into
/// independent groups that share no free variable; each group is decided by its own search.
/// Every step is exhaustive, so the result is exact (checked against plain enumeration below).
///
/// Without clause learning, refuting a cyclic labelling can take exponentially many steps, so
/// each call has a budget of [`SEARCH_BUDGET`] search nodes and reports [`OutOfBudget`] when it
/// runs out; callers count those cases instead of checking them.
struct MaxSat<'a> {
    hard: &'a [Vec<i64>],
    soft: &'a [(u64, Vec<i64>)],
    primary: usize,
    value: Vec<i8>,
    best: Option<u64>,
    steps_left: &'a Cell<u64>,
}

/// Search nodes per [`MaxSat::solve`] call (shared with its sub-searches).
const SEARCH_BUDGET: u64 = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutOfBudget;

impl<'a> MaxSat<'a> {
    fn solve(
        hard: &[Vec<i64>],
        soft: &[(u64, Vec<i64>)],
        primary: usize,
        fixed: Vec<i8>,
    ) -> Result<Option<u64>, OutOfBudget> {
        let steps = Cell::new(SEARCH_BUDGET);
        let best = MaxSat::solve_within(hard, soft, primary, fixed, &steps);
        if steps.get() == 0 {
            Err(OutOfBudget)
        } else {
            Ok(best)
        }
    }

    /// The search itself; the result is meaningless once `steps_left` reaches 0.
    fn solve_within(
        hard: &[Vec<i64>],
        soft: &[(u64, Vec<i64>)],
        primary: usize,
        fixed: Vec<i8>,
        steps_left: &Cell<u64>,
    ) -> Option<u64> {
        for (_, c) in soft {
            assert!(c.iter().all(|l| l.unsigned_abs() as usize <= primary));
        }
        let mut s = MaxSat {
            hard,
            soft,
            primary,
            value: fixed,
            best: None,
            steps_left,
        };
        s.search();
        s.best
    }

    fn val(&self, l: i64) -> i8 {
        let v = self.value[l.unsigned_abs() as usize];
        if l > 0 { v } else { -v }
    }

    fn satisfied(&self, c: &[i64]) -> bool {
        c.iter().any(|&l| self.val(l) == 1)
    }

    /// Unit propagation; returns false on a conflict. Assigned variables go on `trail`.
    fn propagate(&mut self, trail: &mut Vec<usize>) -> bool {
        let hard = self.hard;
        loop {
            let mut changed = false;
            for clause in hard {
                if self.satisfied(clause) {
                    continue;
                }
                let mut free = clause.iter().filter(|&&l| self.val(l) == 0);
                match (free.next(), free.next()) {
                    (None, _) => return false,
                    (Some(&l), None) => {
                        let v = l.unsigned_abs() as usize;
                        self.value[v] = if l > 0 { 1 } else { -1 };
                        trail.push(v);
                        changed = true;
                    }
                    _ => {}
                }
            }
            if !changed {
                return true;
            }
        }
    }

    fn falsified_weight(&self) -> u64 {
        self.soft
            .iter()
            .filter(|(_, c)| c.iter().all(|&l| self.val(l) == -1))
            .map(|(w, _)| w)
            .sum()
    }

    /// A free primary variable of a shortest unsatisfied clause (hard clauses first, then soft
    /// ones), or `None` if no unsatisfied clause has one. Free variables outside unsatisfied
    /// clauses affect neither feasibility nor cost, so they never need branching. Shortest
    /// clauses first keeps refutations of cyclic label assignments short.
    fn branch_variable(&self) -> Option<usize> {
        let primary = |l: i64| l.unsigned_abs() as usize <= self.primary;
        let pick = |clauses: &mut dyn Iterator<Item = &Vec<i64>>| {
            clauses
                .filter(|c| !self.satisfied(c))
                .filter_map(|c| {
                    let free = c.iter().filter(|&&l| self.val(l) == 0).count();
                    let lit = c.iter().find(|&&l| self.val(l) == 0 && primary(l))?;
                    Some((free, lit.unsigned_abs() as usize))
                })
                .min_by_key(|&(free, _)| free)
                .map(|(_, v)| v)
        };
        pick(&mut self.hard.iter()).or_else(|| pick(&mut self.soft.iter().map(|(_, c)| c)))
    }

    /// Whether the unsatisfied hard clauses can be satisfied by the free variables, deciding
    /// each group of clauses connected through shared free variables separately.
    fn rest_satisfiable(&self) -> bool {
        let open: Vec<&Vec<i64>> = self.hard.iter().filter(|c| !self.satisfied(c)).collect();
        // Union-find over variables.
        let mut parent: Vec<usize> = (0..self.value.len()).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for c in &open {
            let mut vars = c
                .iter()
                .filter(|&&l| self.val(l) == 0)
                .map(|l| l.unsigned_abs() as usize);
            if let Some(first) = vars.next() {
                for v in vars {
                    let (a, b) = (find(&mut parent, first), find(&mut parent, v));
                    parent[a] = b;
                }
            }
        }
        let mut groups: HashMap<usize, Vec<Vec<i64>>> = HashMap::new();
        for c in open {
            let v = c
                .iter()
                .find(|&&l| self.val(l) == 0)
                .expect("propagation leaves no falsified clause")
                .unsigned_abs() as usize;
            groups
                .entry(find(&mut parent, v))
                .or_default()
                .push(c.clone());
        }
        let mut keys: Vec<usize> = groups.keys().copied().collect();
        keys.sort_unstable();
        keys.iter().all(|k| {
            MaxSat::solve_within(
                &groups[k],
                &[],
                usize::MAX,
                self.value.clone(),
                self.steps_left,
            )
            .is_some()
        })
    }

    fn search(&mut self) {
        if self.steps_left.get() == 0 {
            return;
        }
        self.steps_left.set(self.steps_left.get() - 1);
        let mut trail = Vec::new();
        if self.propagate(&mut trail) {
            let cost = self.falsified_weight();
            if self.best.is_none_or(|b| cost < b) {
                match self.branch_variable() {
                    None => {
                        if self.rest_satisfiable() {
                            self.best = Some(cost);
                        }
                    }
                    Some(v) => {
                        for x in [-1, 1] {
                            self.value[v] = x;
                            self.search();
                            self.value[v] = 0;
                        }
                    }
                }
            }
        }
        for v in trail {
            self.value[v] = 0;
        }
    }
}

/// Plain enumeration, for checking [`MaxSat`] on tiny formulas.
fn enumerate_maxsat(num_vars: usize, hard: &[Vec<i64>], soft: &[(u64, Vec<i64>)]) -> Option<u64> {
    let holds = |mask: u32, c: &[i64]| {
        c.iter()
            .any(|&l| (mask >> (l.unsigned_abs() - 1) & 1 == 1) == (l > 0))
    };
    (0u32..1 << num_vars)
        .filter(|&m| hard.iter().all(|c| holds(m, c)))
        .map(|m| {
            soft.iter()
                .filter(|(_, c)| !holds(m, c))
                .map(|(w, _)| w)
                .sum()
        })
        .min()
}

#[test]
fn maxsat_oracle_matches_enumeration() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut sat = 0;
    for _ in 0..5000 {
        let n = rng.random_range(1..=11usize);
        // Soft clauses only over the first `primary` variables.
        let primary = rng.random_range(1..=n);
        let clause = |rng: &mut ChaCha8Rng, max_var: usize| -> Vec<i64> {
            (0..rng.random_range(1..=3))
                .map(|_| {
                    let v = rng.random_range(1..=max_var as i64);
                    if rng.random_bool(0.5) { v } else { -v }
                })
                .collect()
        };
        let hard: Vec<Vec<i64>> = (0..rng.random_range(0..3 * n))
            .map(|_| clause(&mut rng, n))
            .collect();
        let soft: Vec<(u64, Vec<i64>)> = (0..rng.random_range(0..2 * n))
            .map(|_| (rng.random_range(1..=9), clause(&mut rng, primary)))
            .collect();
        let expected = enumerate_maxsat(n, &hard, &soft);
        assert_eq!(
            MaxSat::solve(&hard, &soft, primary, vec![0; n + 1]),
            Ok(expected),
            "primary {primary}: {hard:?} {soft:?}"
        );
        sat += usize::from(expected.is_some());
    }
    assert!(sat > 1000 && sat < 4900, "{sat} satisfiable");
}

// ---------------------------------------------------------------------------------------------
// LP parsing and evaluation.

#[derive(Debug, Clone, Copy, PartialEq)]
enum Op {
    Le,
    Eq,
}

#[derive(Debug)]
struct Row {
    name: String,
    terms: Vec<(String, f64)>,
    op: Op,
    rhs: f64,
}

#[derive(Debug, Default)]
struct Lp {
    objective: Vec<(String, f64)>,
    rows: Vec<Row>,
    bounds: HashMap<String, (f64, f64)>,
    binaries: Vec<String>,
    /// LP name of each vertex id, from the comment header.
    vertex_name: HashMap<u32, String>,
}

/// Parses a linear expression from tokens like `3 x1 + x2 - 2.5 l3`.
fn parse_terms(tokens: &[&str]) -> Vec<(String, f64)> {
    let mut terms = Vec::new();
    let (mut sign, mut coef) = (1.0, None);
    for &t in tokens {
        match t {
            "+" => sign = 1.0,
            "-" => sign = -1.0,
            _ => {
                if let Ok(c) = t.parse::<f64>() {
                    assert!(coef.is_none(), "two numbers in a row: {tokens:?}");
                    coef = Some(c);
                } else {
                    assert!(t.chars().next().unwrap().is_ascii_alphabetic(), "{t}");
                    terms.push((t.to_owned(), sign * coef.unwrap_or(1.0)));
                    sign = 1.0;
                    coef = None;
                }
            }
        }
    }
    assert!(coef.is_none(), "dangling number: {tokens:?}");
    terms
}

fn parse_lp(text: &str) -> Lp {
    #[derive(PartialEq)]
    enum Section {
        Header,
        Objective,
        Constraints,
        Bounds,
        Binary,
        End,
    }
    let mut lp = Lp::default();
    let mut section = Section::Header;
    let mut objective_tokens: Vec<String> = Vec::new();
    let mut row_tokens: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(comment) = line.strip_prefix('\\') {
            let toks: Vec<&str> = comment.split_whitespace().collect();
            if let (Some(name), Some(id)) = (
                toks.first(),
                toks.get(1)
                    .and_then(|t| t.strip_prefix('v'))
                    .and_then(|t| t.parse::<u32>().ok()),
            ) {
                assert!(lp.vertex_name.insert(id, (*name).to_owned()).is_none());
            }
            continue;
        }
        let trimmed = line.trim();
        match trimmed {
            "Minimize" => section = Section::Objective,
            "Subject To" => section = Section::Constraints,
            "Bounds" => section = Section::Bounds,
            "Binary" => section = Section::Binary,
            "End" => section = Section::End,
            _ => {
                let toks = trimmed.split_whitespace().map(str::to_owned);
                match section {
                    Section::Objective => objective_tokens.extend(toks),
                    Section::Constraints => row_tokens.extend(toks),
                    Section::Bounds => {
                        let t: Vec<String> = toks.collect();
                        assert_eq!(t.len(), 5, "bound line {line}");
                        assert!(t[1] == "<=" && t[3] == "<=");
                        let lo: f64 = t[0].parse().unwrap();
                        let hi: f64 = t[4].parse().unwrap();
                        assert!(lp.bounds.insert(t[2].clone(), (lo, hi)).is_none());
                    }
                    Section::Binary => lp.binaries.extend(toks),
                    Section::Header | Section::End => {
                        assert!(trimmed.is_empty(), "unexpected line {line}")
                    }
                }
            }
        }
    }
    assert!(section == Section::End, "missing End");

    assert_eq!(objective_tokens.first().map(String::as_str), Some("obj:"));
    let toks: Vec<&str> = objective_tokens[1..].iter().map(String::as_str).collect();
    lp.objective = parse_terms(&toks);

    let mut i = 0;
    while i < row_tokens.len() {
        let name = row_tokens[i]
            .strip_suffix(':')
            .unwrap_or_else(|| panic!("row name expected, got {}", row_tokens[i]))
            .to_owned();
        let start = i + 1;
        let mut j = start;
        while !matches!(row_tokens[j].as_str(), "<=" | "=" | ">=") {
            j += 1;
        }
        let op = match row_tokens[j].as_str() {
            "<=" => Op::Le,
            "=" => Op::Eq,
            other => panic!("unexpected operator {other}"),
        };
        let toks: Vec<&str> = row_tokens[start..j].iter().map(String::as_str).collect();
        lp.rows.push(Row {
            name,
            terms: parse_terms(&toks),
            op,
            rhs: row_tokens[j + 1].parse().unwrap(),
        });
        i = j + 2;
    }
    lp
}

/// Structural checks of a parsed LP against its circuit.
fn check_lp_structure(lp: &Lp, circuit: &Circuit, stats: &LpStats) {
    let expected: HashSet<String> = circuit.vertices().map(|v| format!("x{}", v.0)).collect();
    let binaries: HashSet<String> = lp.binaries.iter().cloned().collect();
    assert_eq!(binaries.len(), lp.binaries.len(), "duplicate binaries");
    assert_eq!(binaries, expected);
    for v in circuit.vertices() {
        assert_eq!(lp.vertex_name.get(&v.0), Some(&format!("x{}", v.0)));
    }
    assert_eq!(lp.vertex_name.len(), circuit.num_vertices());
    let mut names = HashSet::new();
    let mut used_levels = HashSet::new();
    for row in &lp.rows {
        assert!(
            names.insert(row.name.as_str()),
            "duplicate row {}",
            row.name
        );
        for (var, _) in &row.terms {
            if lp.bounds.contains_key(var) {
                used_levels.insert(var.as_str());
            } else {
                assert!(binaries.contains(var), "undeclared variable {var}");
            }
        }
    }
    for (var, _) in &lp.objective {
        assert!(binaries.contains(var), "objective uses {var}");
    }
    for (var, &(lo, hi)) in &lp.bounds {
        assert!(var.starts_with('l') && lo == 0.0 && hi >= 1.0, "{var}");
        assert!(used_levels.contains(var.as_str()), "unused level {var}");
    }
    assert_eq!(stats.binary_variables, binaries.len());
    assert_eq!(stats.level_variables, lp.bounds.len());
    assert_eq!(stats.constraints, lp.rows.len());
}

/// Whether the LP is feasible with the binaries fixed to `point` (indexed by vertex id). After
/// substitution every row must be a bound or a difference constraint on the levels, so
/// feasibility is the absence of a negative cycle in the constraint graph (Bellman-Ford).
fn lp_feasible(lp: &Lp, point: &[bool]) -> bool {
    const EPS: f64 = 1e-9;
    let x = |name: &str| -> Option<f64> {
        let id: usize = name.strip_prefix('x')?.parse().ok()?;
        Some(if point[id] { 1.0 } else { 0.0 })
    };
    // Constraint graph: node 0 is the zero reference, then one node per level variable.
    let mut node: HashMap<&str, usize> = HashMap::new();
    for name in lp.bounds.keys() {
        let k = node.len() + 1;
        node.insert(name, k);
    }
    // Edge (a, b, w) encodes l_b - l_a <= w.
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for (name, &(lo, hi)) in &lp.bounds {
        edges.push((0, node[name.as_str()], hi));
        edges.push((node[name.as_str()], 0, -lo));
    }
    for row in &lp.rows {
        let mut constant = 0.0;
        let mut levels: Vec<(usize, f64)> = Vec::new();
        for (var, coef) in &row.terms {
            match x(var) {
                Some(val) if !lp.bounds.contains_key(var) => constant += coef * val,
                _ => levels.push((node[var.as_str()], *coef)),
            }
        }
        let slack = row.rhs - constant;
        match (row.op, levels.as_slice()) {
            (Op::Eq, []) => {
                if slack.abs() > EPS {
                    return false;
                }
            }
            (Op::Le, []) => {
                if slack < -EPS {
                    return false;
                }
            }
            (Op::Le, &[(k, a)]) if a > 0.0 => edges.push((0, k, slack / a)),
            (Op::Le, &[(k, a)]) if a < 0.0 => edges.push((k, 0, slack / -a)),
            (Op::Le, &[(p, a), (q, b)]) if a == -b && a != 0.0 => {
                // a (l_p - l_q) <= slack.
                let (hi, lo) = if a > 0.0 { (p, q) } else { (q, p) };
                edges.push((lo, hi, slack / a.abs()));
            }
            _ => panic!("row {} is not a difference constraint", row.name),
        }
    }
    let n = node.len() + 1;
    let mut dist = vec![0.0f64; n];
    for _ in 0..n {
        let mut changed = false;
        for &(a, b, w) in &edges {
            if dist[a] + w < dist[b] - EPS {
                dist[b] = dist[a] + w;
                changed = true;
            }
        }
        if !changed {
            return true;
        }
    }
    false
}

fn lp_objective(lp: &Lp, point: &[bool]) -> f64 {
    lp.objective
        .iter()
        .map(|(var, coef)| {
            let id: usize = var[1..].parse().unwrap();
            if point[id] { *coef } else { 0.0 }
        })
        .sum()
}

// ---------------------------------------------------------------------------------------------
// The cross-checks.

/// Sample 0/1 points over the vertices: least fixpoints of random variable assignments (valid
/// evaluations, often cyclic or with the root false), their perturbations, the optimum, and
/// uniformly random points.
fn sample_points(
    circuit: &Circuit,
    rng: &mut ChaCha8Rng,
    optimum: Option<&Vec<bool>>,
) -> Vec<Vec<bool>> {
    let live: Vec<VertexId> = circuit.vertices().collect();
    let mut points: Vec<Vec<bool>> = optimum.into_iter().cloned().collect();
    for _ in 0..8 {
        let vars: Vec<bool> = (0..circuit.id_bound())
            .map(|_| rng.random_bool(0.6))
            .collect();
        let mut p = circuit.least_fixpoint(&vars);
        p[circuit.root().index()] = true;
        points.push(p.clone());
        for _ in 0..2 {
            let mut q = p.clone();
            for _ in 0..rng.random_range(1..=2) {
                let v = live[rng.random_range(0..live.len())];
                q[v.index()] ^= true;
            }
            points.push(q);
        }
    }
    for _ in 0..4 {
        points.push(
            (0..circuit.id_bound())
                .map(|_| rng.random_bool(0.5))
                .collect(),
        );
    }
    points
}

#[derive(Default)]
struct Tally {
    feasible: usize,
    infeasible: usize,
    solvable: usize,
    unsolvable: usize,
    aux_vars: usize,
    skipped_optima: usize,
    skipped_points: usize,
}

/// Exports `eg`'s circuit both ways and checks the files against the semantics.
fn check_instance(eg: &EGraph, allow_cycles: bool, rng: &mut ChaCha8Rng, tally: &mut Tally) {
    let ctx = eg.to_json_string();
    let conv = Conversion::new(eg);
    let circuit = &conv.circuit;
    let options = ExportOptions {
        allow_cycles,
        ..ExportOptions::default()
    };

    let mut buf = Vec::new();
    let wstats: WcnfStats = write_wcnf(circuit, &options, &mut buf).unwrap();
    let wcnf = parse_wcnf(&String::from_utf8(buf).unwrap());
    let mut buf = Vec::new();
    let lstats = write_lp(circuit, &options, &mut buf).unwrap();
    let lp = parse_lp(&String::from_utf8(buf).unwrap());
    check_lp_structure(&lp, circuit, &lstats);

    // WCNF bookkeeping.
    assert_eq!(wstats.scale, 1, "generated costs are integers");
    assert!(wstats.exact);
    assert_eq!(wstats.vertex_variables, circuit.num_vertices());
    assert!(wcnf.num_vars <= wstats.variables);
    assert_eq!(wcnf.hard.len(), wstats.hard_clauses);
    assert_eq!(wcnf.soft.len(), wstats.soft_clauses);
    assert_eq!(wcnf.vertex_var.len(), circuit.num_vertices());
    let mut vars: Vec<usize> = wcnf.vertex_var.values().copied().collect();
    vars.sort_unstable();
    assert_eq!(vars, (1..=circuit.num_vertices()).collect::<Vec<_>>());
    tally.aux_vars = tally
        .aux_vars
        .max(wstats.variables - wstats.vertex_variables);
    if allow_cycles {
        assert_eq!(wstats.variables, wstats.vertex_variables);
        assert!(lp.bounds.is_empty());
    }

    // Optimum of the WCNF over all variables.
    let expected = if allow_cycles {
        common::cyclic_optimum(eg)
    } else {
        solve_egraph(eg).unwrap().map(|s| s.cost)
    };
    let wcnf_opt = MaxSat::solve(
        &wcnf.hard,
        &wcnf.soft,
        wstats.vertex_variables,
        vec![0; wstats.variables + 1],
    );
    match wcnf_opt {
        Err(OutOfBudget) => tally.skipped_optima += 1,
        Ok(opt) => assert_eq!(
            opt.map(|w| w as f64),
            expected,
            "WCNF optimum, allow_cycles {allow_cycles}\n{ctx}"
        ),
    }
    if expected.is_some() {
        tally.solvable += 1;
    } else {
        tally.unsolvable += 1;
    }

    // Sampled points: both encodings agree with the definition.
    let optimum = if allow_cycles {
        None
    } else {
        solve_circuit(circuit).unwrap().map(|s| s.evaluation)
    };
    for point in sample_points(circuit, rng, optimum.as_ref()) {
        let relaxed = is_relaxed_evaluation(circuit, &point, allow_cycles);
        if relaxed {
            tally.feasible += 1;
        } else {
            tally.infeasible += 1;
        }
        assert_eq!(
            lp_feasible(&lp, &point),
            relaxed,
            "LP at {point:?}, allow_cycles {allow_cycles}\n{ctx}"
        );
        let cost = circuit.evaluation_cost(&point);
        assert_eq!(lp_objective(&lp, &point), cost);

        let mut fixed = vec![0i8; wstats.variables + 1];
        for v in circuit.vertices() {
            fixed[wcnf.vertex_var[&v.0]] = if point[v.index()] { 1 } else { -1 };
        }
        match MaxSat::solve(&wcnf.hard, &[], wstats.vertex_variables, fixed.clone()) {
            Err(OutOfBudget) => tally.skipped_points += 1,
            Ok(sat) => assert_eq!(
                sat.is_some(),
                relaxed,
                "WCNF at {point:?}, allow_cycles {allow_cycles}\n{ctx}"
            ),
        }
        let weight: u64 = wcnf
            .soft
            .iter()
            .filter(|(_, c)| {
                c.iter()
                    .all(|&l| fixed[l.unsigned_abs() as usize] == -l.signum() as i8)
            })
            .map(|(w, _)| w)
            .sum();
        assert_eq!(weight as f64, cost);
    }
}

fn run(allow_cycles: bool) {
    let mut tally = Tally::default();
    let mut rng = ChaCha8Rng::seed_from_u64(u64::from(allow_cycles));
    for seed in 0..cases() {
        let config = GeneratorConfig::random(seed, 4);
        let eg = random_egraph(&config, seed);
        check_instance(&eg, allow_cycles, &mut rng, &mut tally);
    }
    eprintln!(
        "allow_cycles {allow_cycles}: {} solvable, {} unsolvable, {} relaxed points, {} other \
         points, at most {} auxiliary variables; out of budget: {} optima, {} points",
        tally.solvable,
        tally.unsolvable,
        tally.feasible,
        tally.infeasible,
        tally.aux_vars,
        tally.skipped_optima,
        tally.skipped_points
    );
    // The exhaustive checks may give up on a few instances, but not on many.
    assert!(
        tally.skipped_optima * 20 < cases() as usize,
        "too many optima skipped"
    );
    assert!(tally.skipped_points * 200 < tally.feasible + tally.infeasible);
    assert!(tally.solvable > cases() as usize / 2);
    assert!(tally.feasible > cases() as usize);
    assert!(tally.infeasible > cases() as usize);
    if !allow_cycles {
        assert!(tally.unsolvable > 0);
        assert!(tally.aux_vars > 0);
    }
}

#[test]
fn acyclic_exports_match_brute_force() {
    run(false);
}

#[test]
fn cyclic_allowed_exports_match_brute_force() {
    run(true);
}

/// Fractional costs are scaled and, here, represented exactly.
#[test]
fn fractional_costs_are_scaled() {
    let mut checked = 0;
    for seed in 0..300 {
        let config = GeneratorConfig::random(seed, 4);
        let eg = random_egraph(&config, seed);
        let mut json: serde_json::Value = serde_json::from_str(&eg.to_json_string()).unwrap();
        for node in json["nodes"].as_object_mut().unwrap().values_mut() {
            let c = node["cost"].as_f64().unwrap();
            node["cost"] = serde_json::json!(c * 0.25);
        }
        let eg = EGraph::from_json_str(&json.to_string()).unwrap();
        let circuit = &Conversion::new(&eg).circuit;
        let mut buf = Vec::new();
        let stats = write_wcnf(circuit, &ExportOptions::default(), &mut buf).unwrap();
        let wcnf = parse_wcnf(&String::from_utf8(buf).unwrap());
        let Some(best) = solve_egraph(&eg).unwrap() else {
            continue;
        };
        if best.cost.fract() == 0.0 && circuit.variables().all(|v| circuit.cost(v).fract() == 0.0) {
            continue; // still integral: no scaling
        }
        assert_eq!(stats.scale, 1_000_000);
        assert!(stats.exact && stats.max_rounding_error == 0.0);
        let fixed = vec![0; stats.variables + 1];
        let Ok(opt) = MaxSat::solve(&wcnf.hard, &wcnf.soft, stats.vertex_variables, fixed) else {
            continue; // out of budget
        };
        assert_eq!(opt.map(|w| w as f64), Some(best.cost * 1e6));
        checked += 1;
    }
    assert!(checked > 50, "{checked}");
}
