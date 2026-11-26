//! Circuit simplification.
//!
//! The simplifier rewrites a circuit with the seven *simplification rules* of *E-Graphs as
//! Circuits, and Optimal Extraction via Treewidth* (Sun, Zhang, Ni, 2024), in the sound versions
//! specified and proved in `docs/simplification.md`:
//!
//! 1. [remove unreachable](Rule::RemoveUnreachable): delete vertices with no path to the root;
//! 2. [contract indegree one](Rule::ContractIndegreeOne): merge a gate with a single input into
//!    that input;
//! 3. [contract same gate](Rule::ContractSameGate): merge a gate whose only output has the same
//!    gate type into that output;
//! 4. [same gate no shortcut](Rule::SameGateNoShortcut): delete an edge `w -> u` that is implied
//!    by another path from `w` to `u` through gates of `u`'s type;
//! 5. [factoring](Rule::Factoring): rewrite `(w ∨ y_1) ∧ … ∧ (w ∨ y_k)` into
//!    `w ∨ (y_1 ∧ … ∧ y_k)` (and dually);
//! 6. [remove lone OR loops](Rule::RemoveLoneOrLoops): fix to false a vertex that is true only
//!    on a cycle (needs acyclicity, so it is disabled in `allow_cycles` mode);
//! 7. [collect variables](Rule::CollectVariables): merge variables with the same outputs.
//!
//! [`simplify`] applies the enabled rules in rounds until a round changes nothing. Within a
//! round, each rule is one pass that uses a worklist (rules 2 and 3) or a single sweep (the
//! others) rather than rescanning the whole circuit after every change; all rules except
//! factoring reach their own fixpoint in one pass. Everything is deterministic: the same circuit
//! and options always give the same result.
//!
//! # Correctness
//!
//! Every single rewrite is justified on the circuit as it is at that moment and satisfies the two
//! obligations of `docs/simplification.md`: optimal valid evaluations do not get more expensive
//! (*down*), and every acyclic justification of the result lifts to one of the input whose
//! selected e-nodes are covered by the provenance of the result's true variables (*up*). So the
//! optimum is unchanged, and an optimal solution of the simplified circuit, read back through
//! [`Provenance::selects`](crate::Provenance::selects), yields an optimal extraction.
//!
//! The simplifier maintains the invariant that the [`selects`](crate::Provenance::selects) sets
//! of distinct live variables are pairwise disjoint (variables are only ever merged, never
//! copied), so a variable's cost is exactly the total cost of the e-nodes it selects. The root
//! is never removed or merged away and never gains outputs.

mod collect_variables;
mod contract_indegree_one;
mod contract_same_gate;
mod factoring;
mod remove_lone_or_loops;
mod remove_unreachable;
mod same_gate_no_shortcut;

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::str::FromStr;
use std::time::{Duration, Instant};

use serde::{Serialize, Serializer};

use crate::circuit::{Circuit, CircuitStats, Gate, VertexId};
use crate::error::{Error, Result};

/// A simplification rule. The discriminants are the rule numbers of the paper.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    /// Rule 1: remove vertices that have no path to the root.
    RemoveUnreachable = 1,
    /// Rule 2: contract a non-root vertex with exactly one input (not itself) into that input.
    ContractIndegreeOne = 2,
    /// Rule 3: contract a gate with exactly one output (not itself) of the same gate type into
    /// that output.
    ContractSameGate = 3,
    /// Rule 4: delete an edge `w -> u` if there is another path from `w` to `u` whose
    /// intermediate vertices all have `u`'s gate type.
    SameGateNoShortcut = 4,
    /// Rule 5: factor a common input `w` out of several single-output inputs of opposite gate
    /// type.
    Factoring = 5,
    /// Rule 6: fix to false every vertex that lies on a cycle which would be true whenever the
    /// vertex is (a self-loop, or a cycle through it with at most one non-AND gate).
    RemoveLoneOrLoops = 6,
    /// Rule 7: merge variables with the same outputs, all of which are AND gates.
    CollectVariables = 7,
}

impl Rule {
    /// All rules, in paper order.
    pub const ALL: [Rule; 7] = [
        Rule::RemoveUnreachable,
        Rule::ContractIndegreeOne,
        Rule::ContractSameGate,
        Rule::SameGateNoShortcut,
        Rule::Factoring,
        Rule::RemoveLoneOrLoops,
        Rule::CollectVariables,
    ];

    /// The order in which [`simplify`] applies the rules within a round. It follows the
    /// original prototype: the cheap structural rules first, then the loop and shortcut rules,
    /// then factoring and collecting variables.
    pub const EXECUTION_ORDER: [Rule; 7] = [
        Rule::RemoveUnreachable,
        Rule::ContractIndegreeOne,
        Rule::ContractSameGate,
        Rule::RemoveLoneOrLoops,
        Rule::SameGateNoShortcut,
        Rule::Factoring,
        Rule::CollectVariables,
    ];

    /// The rule's number in the paper (1 to 7).
    pub fn number(self) -> u8 {
        self as u8
    }

    /// The rule's name in kebab case, as accepted by [`FromStr`] (for example
    /// `"contract-indegree-one"`).
    pub fn name(self) -> &'static str {
        match self {
            Rule::RemoveUnreachable => "remove-unreachable",
            Rule::ContractIndegreeOne => "contract-indegree-one",
            Rule::ContractSameGate => "contract-same-gate",
            Rule::SameGateNoShortcut => "same-gate-no-shortcut",
            Rule::Factoring => "factoring",
            Rule::RemoveLoneOrLoops => "remove-lone-or-loops",
            Rule::CollectVariables => "collect-variables",
        }
    }
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Error returned when parsing an unknown rule name.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "unknown simplification rule {0:?} (expected one of remove-unreachable, \
     contract-indegree-one, contract-same-gate, same-gate-no-shortcut, factoring, \
     remove-lone-or-loops, collect-variables, or a rule number 1-7)"
)]
pub struct ParseRuleError(pub String);

impl FromStr for Rule {
    type Err = ParseRuleError;

    /// Parses a rule from its [name](Rule::name) or its number (`"1"` to `"7"`). Underscores
    /// are accepted in place of hyphens, and case is ignored.
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let key = s.trim().to_ascii_lowercase().replace('_', "-");
        Rule::ALL
            .into_iter()
            .find(|r| r.name() == key || r.number().to_string() == key)
            .ok_or_else(|| ParseRuleError(s.to_owned()))
    }
}

impl Serialize for Rule {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

/// Which rules [`simplify`] applies, and its limits.
#[derive(Clone, Debug, PartialEq)]
pub struct SimplifyOptions {
    /// Enable rule 1, [`Rule::RemoveUnreachable`].
    pub remove_unreachable: bool,
    /// Enable rule 2, [`Rule::ContractIndegreeOne`].
    pub contract_indegree_one: bool,
    /// Enable rule 3, [`Rule::ContractSameGate`].
    pub contract_same_gate: bool,
    /// Enable rule 4, [`Rule::SameGateNoShortcut`].
    pub same_gate_no_shortcut: bool,
    /// Enable rule 5, [`Rule::Factoring`].
    pub factoring: bool,
    /// Enable rule 6, [`Rule::RemoveLoneOrLoops`]. Ignored (treated as off) when
    /// [`allow_cycles`](Self::allow_cycles) is set.
    pub remove_lone_or_loops: bool,
    /// Enable rule 7, [`Rule::CollectVariables`].
    pub collect_variables: bool,
    /// Simplify for cyclic-allowed extraction (no acyclicity requirement). This disables rule 6,
    /// which is only sound when solutions must be acyclic; all other rules are sound in both
    /// settings.
    pub allow_cycles: bool,
    /// The maximum number of vertices a single path search of rules 4 and 6 may visit before it
    /// gives up. A search that gives up just does not apply the rule, so a smaller limit makes
    /// the rules weaker but never unsound. It bounds the work per edge (rule 4) or per start
    /// vertex (rule 6).
    pub search_limit: usize,
    /// The maximum number of rounds. [`simplify`] stops early (with
    /// [`SimplifyStats::converged`] false) if the limit is reached; the circuit is then still
    /// a correct simplification, just possibly not a fully simplified one.
    pub max_rounds: usize,
    /// The number of rounds in which factoring (rule 5) factors each gate at most once per
    /// pass, as the original prototype did; in later rounds it factors each gate until it has
    /// no group left. Interleaving factorings at the same gate with the other rules gives
    /// smaller circuits, but needs a round per group, which is too slow for gates with
    /// hundreds of groups. Every benchmark instance converges within 86 rounds under the
    /// interleaved schedule, except one, which needs about 1100.
    pub interleaved_factoring_rounds: usize,
    /// An optional wall-clock budget, checked before every rule pass. When it runs out,
    /// [`simplify`] stops early as with [`max_rounds`](Self::max_rounds).
    pub time_limit: Option<Duration>,
}

impl Default for SimplifyOptions {
    /// All rules enabled, acyclic extraction, `search_limit` 1000, `max_rounds` 1000,
    /// `interleaved_factoring_rounds` 100, no time limit.
    fn default() -> Self {
        Self {
            remove_unreachable: true,
            contract_indegree_one: true,
            contract_same_gate: true,
            same_gate_no_shortcut: true,
            factoring: true,
            remove_lone_or_loops: true,
            collect_variables: true,
            allow_cycles: false,
            search_limit: 1000,
            max_rounds: 1000,
            interleaved_factoring_rounds: 100,
            time_limit: None,
        }
    }
}

impl SimplifyOptions {
    /// All rules enabled (the default).
    pub fn all() -> Self {
        Self::default()
    }

    /// No rules enabled; [`simplify`] then only compacts the circuit.
    pub fn none() -> Self {
        let mut o = Self::default();
        for r in Rule::ALL {
            o.set(r, false);
        }
        o
    }

    /// Only `rule` enabled.
    pub fn only(rule: Rule) -> Self {
        let mut o = Self::none();
        o.set(rule, true);
        o
    }

    /// All rules except `rule` enabled.
    pub fn without(rule: Rule) -> Self {
        let mut o = Self::all();
        o.set(rule, false);
        o
    }

    /// Exactly the rules in a comma-separated list enabled, for example
    /// `"remove-unreachable,contract-indegree-one"` or `"1,2,7"` (see [`Rule::from_str`]).
    /// `"all"` enables every rule, and `"none"` or an empty string enables none. Other options
    /// keep their defaults.
    pub fn from_rule_list(list: &str) -> std::result::Result<Self, ParseRuleError> {
        let list = list.trim();
        match list.to_ascii_lowercase().as_str() {
            "all" => return Ok(Self::all()),
            "" | "none" => return Ok(Self::none()),
            _ => {}
        }
        let mut o = Self::none();
        for item in list.split(',') {
            o.set(item.parse()?, true);
        }
        Ok(o)
    }

    /// Sets the flag of `rule`.
    pub fn set(&mut self, rule: Rule, enabled: bool) {
        let flag = match rule {
            Rule::RemoveUnreachable => &mut self.remove_unreachable,
            Rule::ContractIndegreeOne => &mut self.contract_indegree_one,
            Rule::ContractSameGate => &mut self.contract_same_gate,
            Rule::SameGateNoShortcut => &mut self.same_gate_no_shortcut,
            Rule::Factoring => &mut self.factoring,
            Rule::RemoveLoneOrLoops => &mut self.remove_lone_or_loops,
            Rule::CollectVariables => &mut self.collect_variables,
        };
        *flag = enabled;
    }

    /// Whether `rule` will be applied: its flag is set and, for rule 6, cycles are not allowed.
    pub fn is_enabled(&self, rule: Rule) -> bool {
        match rule {
            Rule::RemoveUnreachable => self.remove_unreachable,
            Rule::ContractIndegreeOne => self.contract_indegree_one,
            Rule::ContractSameGate => self.contract_same_gate,
            Rule::SameGateNoShortcut => self.same_gate_no_shortcut,
            Rule::Factoring => self.factoring,
            Rule::RemoveLoneOrLoops => self.remove_lone_or_loops && !self.allow_cycles,
            Rule::CollectVariables => self.collect_variables,
        }
    }

    /// The rules that will be applied, in [execution order](Rule::EXECUTION_ORDER).
    pub fn enabled_rules(&self) -> Vec<Rule> {
        Rule::EXECUTION_ORDER
            .into_iter()
            .filter(|&r| self.is_enabled(r))
            .collect()
    }
}

fn serialize_seconds<S: Serializer>(
    d: &Duration,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_f64(d.as_secs_f64())
}

/// Statistics of one rule over a whole [`simplify`] run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RuleStats {
    /// The rule.
    pub rule: Rule,
    /// Number of rewrites: vertices removed (rule 1), edges contracted (rules 2 and 3), edges
    /// deleted (rule 4), factorings (rule 5), vertices fixed to false, not counting the ones
    /// that became false by propagation (rule 6), and variables merged away (rule 7).
    pub applications: u64,
    /// Net number of vertices removed by the rule (negative if it added more than it removed,
    /// as factoring does).
    pub vertices_removed: i64,
    /// Net number of edges removed by the rule (negative if it added more than it removed).
    pub edges_removed: i64,
    /// Total time spent in the rule, serialized as seconds.
    #[serde(rename = "seconds", serialize_with = "serialize_seconds")]
    pub time: Duration,
}

/// Statistics of a [`simplify`] run, serializable as JSON.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SimplifyStats {
    /// Circuit size before simplification.
    pub before: CircuitStats,
    /// Circuit size after simplification.
    pub after: CircuitStats,
    /// Number of rounds run (the last one changed nothing if [`converged`](Self::converged)).
    pub rounds: usize,
    /// Whether simplification reached a fixpoint, rather than stopping at
    /// [`SimplifyOptions::max_rounds`] or [`SimplifyOptions::time_limit`].
    pub converged: bool,
    /// Per-rule statistics for the enabled rules, in execution order.
    pub rules: Vec<RuleStats>,
    /// Total time, serialized as seconds.
    #[serde(rename = "seconds", serialize_with = "serialize_seconds")]
    pub time: Duration,
    /// Treewidth upper bound of the circuit before simplification. Not computed by
    /// [`simplify`]; left for the caller to fill in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub treewidth_before: Option<usize>,
    /// Treewidth upper bound after simplification. Not computed by [`simplify`]; left for the
    /// caller to fill in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub treewidth_after: Option<usize>,
}

impl SimplifyStats {
    /// The statistics of `rule`, if it was enabled.
    pub fn rule(&self, rule: Rule) -> Option<&RuleStats> {
        self.rules.iter().find(|r| r.rule == rule)
    }
}

/// Simplifies `circuit` in place with the rules enabled in `options`, then
/// [compacts](Circuit::compact) it, so vertex ids are dense afterwards. Provenance is kept
/// throughout: merged vertices carry the union of the provenances.
///
/// The minimum cost of a satisfying acyclic evaluation (or, with
/// [`allow_cycles`](SimplifyOptions::allow_cycles), of a cyclic justification) is unchanged,
/// and an optimal solution of the result maps back to an optimal extraction through
/// [`Circuit::selected_nodes`] and [`crate::extract::extraction_from_nodes`]. See the
/// [module docs](self).
///
/// # Errors
/// [`Error::Unsatisfiable`] if simplification proves that no satisfying acyclic evaluation
/// exists (rule 6 would have to fix the root to false). The circuit is then left in a
/// consistent but partially simplified and uncompacted state.
pub fn simplify(circuit: &mut Circuit, options: &SimplifyOptions) -> Result<SimplifyStats> {
    let start = Instant::now();
    let before = circuit.stats();
    let rules = options.enabled_rules();
    let mut rule_stats: Vec<RuleStats> = rules
        .iter()
        .map(|&rule| RuleStats {
            rule,
            applications: 0,
            vertices_removed: 0,
            edges_removed: 0,
            time: Duration::ZERO,
        })
        .collect();
    let mut scratch = Scratch::default();
    let deadline = options.time_limit.map(|t| start + t);
    let out_of_time = || deadline.is_some_and(|d| Instant::now() >= d);

    let mut rounds = 0;
    let mut converged = false;
    'rounds: while rounds < options.max_rounds {
        rounds += 1;
        let mut changed = false;
        for (rule, stats) in rules.iter().zip(&mut rule_stats) {
            if out_of_time() {
                break 'rounds;
            }
            let (v0, e0) = (circuit.num_vertices(), circuit.num_edges());
            let t = Instant::now();
            let exhaustive = rounds > options.interleaved_factoring_rounds;
            let applications = apply_rule(*rule, circuit, options, exhaustive, &mut scratch)?;
            stats.time += t.elapsed();
            stats.applications += applications;
            stats.vertices_removed += v0 as i64 - circuit.num_vertices() as i64;
            stats.edges_removed += e0 as i64 - circuit.num_edges() as i64;
            changed |= applications > 0;
            debug_assert_eq!(circuit.validate(), Ok(()), "after {rule}");
        }
        if !changed {
            converged = true;
            break;
        }
    }

    circuit.compact();
    debug_assert_eq!(circuit.validate(), Ok(()));
    debug_assert_eq!(check_disjoint_selects(circuit), Ok(()));
    Ok(SimplifyStats {
        before,
        after: circuit.stats(),
        rounds,
        converged,
        rules: rule_stats,
        time: start.elapsed(),
        treewidth_before: None,
        treewidth_after: None,
    })
}

/// Runs one pass of a rule and returns the number of rewrites. `exhaustive_factoring` lets a
/// factoring pass factor each gate more than once.
fn apply_rule(
    rule: Rule,
    circuit: &mut Circuit,
    options: &SimplifyOptions,
    exhaustive_factoring: bool,
    scratch: &mut Scratch,
) -> Result<u64> {
    let limit = options.search_limit;
    Ok(match rule {
        Rule::RemoveUnreachable => remove_unreachable::run(circuit, scratch),
        Rule::ContractIndegreeOne => contract_indegree_one::run(circuit, scratch),
        Rule::ContractSameGate => contract_same_gate::run(circuit, scratch),
        Rule::SameGateNoShortcut => same_gate_no_shortcut::run(circuit, scratch, limit),
        Rule::Factoring => factoring::run(circuit, scratch, exhaustive_factoring)?,
        Rule::RemoveLoneOrLoops => remove_lone_or_loops::run(circuit, scratch, limit)?,
        Rule::CollectVariables => collect_variables::run(circuit),
    })
}

/// Checks the provenance invariant: the [`selects`](crate::Provenance::selects) sets of
/// distinct live variables are pairwise disjoint, and gates select nothing.
pub fn check_disjoint_selects(circuit: &Circuit) -> std::result::Result<(), String> {
    let mut seen = HashSet::new();
    for v in circuit.vertices() {
        let selects = circuit.provenance(v).selects();
        if circuit.gate(v) != Gate::Variable && !selects.is_empty() {
            return Err(format!("gate {v} selects e-nodes"));
        }
        for &n in selects {
            if !seen.insert(n) {
                return Err(format!("e-node {n:?} is selected by two variables"));
            }
        }
    }
    Ok(())
}

/// Reusable buffers for the rules, sized lazily to the circuit's id bound.
#[derive(Default)]
struct Scratch {
    marks: Marks,
    stack: Vec<VertexId>,
}

/// A set of vertices with O(1) clearing, implemented with generation stamps.
#[derive(Default)]
struct Marks {
    stamp: Vec<u32>,
    current: u32,
}

impl Marks {
    /// Empties the set and makes room for ids below `n`.
    fn clear(&mut self, n: usize) {
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
        }
        if self.current == u32::MAX {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.current = 0;
        }
        self.current += 1;
    }

    /// Adds `v`; returns whether it was absent.
    #[inline]
    fn insert(&mut self, v: VertexId) -> bool {
        let s = &mut self.stamp[v.index()];
        if *s == self.current {
            false
        } else {
            *s = self.current;
            true
        }
    }

    #[inline]
    fn contains(&self, v: VertexId) -> bool {
        self.stamp[v.index()] == self.current
    }
}

/// A FIFO worklist of vertices without duplicates.
struct Worklist {
    queue: VecDeque<VertexId>,
    queued: Vec<bool>,
}

impl Worklist {
    /// A worklist containing all live vertices in increasing id order.
    fn of_all(circuit: &Circuit) -> Self {
        let mut queued = vec![false; circuit.id_bound()];
        let queue: VecDeque<VertexId> = circuit.vertices().collect();
        for v in &queue {
            queued[v.index()] = true;
        }
        Self { queue, queued }
    }

    fn push(&mut self, v: VertexId) {
        if self.queued.len() <= v.index() {
            self.queued.resize(v.index() + 1, false);
        }
        if !std::mem::replace(&mut self.queued[v.index()], true) {
            self.queue.push_back(v);
        }
    }

    fn pop(&mut self) -> Option<VertexId> {
        let v = self.queue.pop_front()?;
        self.queued[v.index()] = false;
        Some(v)
    }
}

/// Fixes `v` to the constant false and propagates, like [`Circuit::fix_false`] but without
/// allocating per call: AND gates with a false input and OR gates whose inputs are all false
/// become false, and every false vertex is removed. Returns the number of removed vertices.
///
/// The caller must make sure `v` is false in every valid acyclic evaluation (or, more
/// generally, in every solution of interest). Propagation preserves this: the gates it removes
/// are false in every valid evaluation in which `v` is false, and can never be in a
/// justification without `v`.
///
/// # Errors
/// [`Error::Unsatisfiable`] if the root would become false; the circuit is then unchanged.
fn fix_false(circuit: &mut Circuit, v: VertexId, scratch: &mut Scratch) -> Result<usize> {
    let Scratch { marks, stack } = scratch;
    marks.clear(circuit.id_bound());
    stack.clear();
    marks.insert(v);
    stack.push(v);
    let mut i = 0;
    while i < stack.len() {
        let x = stack[i];
        i += 1;
        if x == circuit.root() {
            return Err(Error::Unsatisfiable);
        }
        for &w in circuit.outputs(x) {
            if marks.contains(w) {
                continue;
            }
            let becomes_false = match circuit.gate(w) {
                Gate::And => true,
                Gate::Or => circuit.inputs(w).iter().all(|&u| marks.contains(u)),
                Gate::Variable => unreachable!("variables have no inputs"),
            };
            if becomes_false {
                marks.insert(w);
                stack.push(w);
            }
        }
    }
    for &x in stack.iter() {
        circuit.remove_vertex(x);
    }
    Ok(stack.len())
}

#[cfg(test)]
pub(crate) mod test_util {
    //! Small helpers for building circuits by hand in unit tests.

    use crate::circuit::{Circuit, Gate, Provenance, VertexId};
    use crate::egraph::{ClassIdx, NodeIdx};

    /// A circuit builder that gives every variable its own e-node provenance and every gate an
    /// e-class provenance, so tests can check that provenance survives rewrites.
    pub struct Builder {
        pub c: Circuit,
        next: u32,
    }

    impl Builder {
        pub fn new() -> Self {
            Self {
                c: Circuit::new(),
                next: 0,
            }
        }

        pub fn root(&self) -> VertexId {
            self.c.root()
        }

        pub fn var(&mut self, cost: f64) -> VertexId {
            let n = NodeIdx(self.next);
            self.next += 1;
            self.c.add_variable(cost, Provenance::variable(n))
        }

        pub fn and(&mut self, inputs: &[VertexId]) -> VertexId {
            self.gate(Gate::And, inputs)
        }

        pub fn or(&mut self, inputs: &[VertexId]) -> VertexId {
            self.gate(Gate::Or, inputs)
        }

        pub fn gate(&mut self, gate: Gate, inputs: &[VertexId]) -> VertexId {
            let c = ClassIdx(self.next);
            self.next += 1;
            let v = self.c.add_gate(gate, Provenance::or_gate(c));
            for &u in inputs {
                self.c.add_edge(u, v);
            }
            v
        }

        pub fn edge(&mut self, u: VertexId, v: VertexId) {
            self.c.add_edge(u, v);
        }
    }

    /// (validOPT, justOPT) of a circuit, by brute force.
    pub fn optima(c: &Circuit) -> (Option<f64>, Option<f64>) {
        use crate::brute_force::{solve_circuit, solve_circuit_justification};
        (
            solve_circuit(c).unwrap().map(|s| s.cost),
            solve_circuit_justification(c).unwrap().map(|s| s.cost),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::test_util::*;
    use super::*;
    use crate::brute_force::solve_egraph;
    use crate::convert::Conversion;
    use crate::egraph::EGraph;
    use crate::extract::extraction_from_evaluation;

    #[test]
    fn rule_names_round_trip() {
        for r in Rule::ALL {
            assert_eq!(r.name().parse::<Rule>(), Ok(r));
            assert_eq!(r.number().to_string().parse::<Rule>(), Ok(r));
            assert_eq!(r.to_string(), r.name());
        }
        assert_eq!(
            "Contract_Same_Gate".parse::<Rule>(),
            Ok(Rule::ContractSameGate)
        );
        assert!("distributivity".parse::<Rule>().is_err());
        let mut sorted = Rule::EXECUTION_ORDER;
        sorted.sort();
        assert_eq!(sorted, Rule::ALL);
    }

    #[test]
    fn options_from_rule_list() {
        let o = SimplifyOptions::from_rule_list("remove-unreachable, factoring,7").unwrap();
        assert_eq!(
            o.enabled_rules(),
            vec![
                Rule::RemoveUnreachable,
                Rule::Factoring,
                Rule::CollectVariables
            ]
        );
        assert_eq!(SimplifyOptions::from_rule_list("all").unwrap(), {
            SimplifyOptions::all()
        });
        assert!(
            SimplifyOptions::from_rule_list("")
                .unwrap()
                .enabled_rules()
                .is_empty()
        );
        assert!(SimplifyOptions::from_rule_list("1,bogus").is_err());
        let mut cyclic = SimplifyOptions::all();
        cyclic.allow_cycles = true;
        assert!(!cyclic.is_enabled(Rule::RemoveLoneOrLoops));
        assert_eq!(cyclic.enabled_rules().len(), 6);
        assert_eq!(
            SimplifyOptions::without(Rule::Factoring)
                .enabled_rules()
                .len(),
            6
        );
    }

    #[test]
    fn stats_serialize() {
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "f": {"op": "f", "children": ["b"], "eclass": "A", "cost": 1},
                "b": {"op": "b", "eclass": "B", "cost": 3}
            }, "root_eclasses": ["A"]}"#,
        )
        .unwrap();
        let mut c = Conversion::new(&eg).circuit;
        let stats = simplify(&mut c, &SimplifyOptions::default()).unwrap();
        assert!(stats.converged);
        assert_eq!(stats.after, c.stats());
        assert_eq!(stats.before.vertices, 7);
        let removed: i64 = stats.rules.iter().map(|r| r.vertices_removed).sum();
        assert_eq!(
            removed,
            stats.before.vertices as i64 - stats.after.vertices as i64
        );
        let json = serde_json::to_value(&stats).unwrap();
        assert_eq!(json["rules"][0]["rule"], "remove-unreachable");
        assert!(json["seconds"].is_f64());
        assert!(json.get("treewidth_after").is_none());
        // The chain f(b) collapses to the root with one merged variable of cost 4.
        assert_eq!(c.num_vertices(), 2);
        let x = c.variables().next().unwrap();
        assert_eq!(c.cost(x), 4.0);
    }

    /// The root must keep its value: it is never merged away, so a sequence like "contract
    /// the root into its only input, then merge that vertex into another one" cannot happen.
    #[test]
    fn root_is_never_merged_away() {
        // K = {n = f(L)}, L = {l1 (cost 1), l2 = g(K) (cost 1)}; root K. OPT = c(n) + 1.
        let eg = EGraph::from_json_str(
            r#"{"nodes": {
                "n": {"op": "f", "children": ["l1"], "eclass": "K", "cost": 5},
                "l1": {"op": "l1", "eclass": "L", "cost": 1},
                "l2": {"op": "g", "children": ["n"], "eclass": "L", "cost": 1}
            }, "root_eclasses": ["K"]}"#,
        )
        .unwrap();
        assert_eq!(solve_egraph(&eg).unwrap().unwrap().cost, 6.0);
        for options in [SimplifyOptions::all(), {
            let mut o = SimplifyOptions::all();
            o.allow_cycles = true;
            o
        }] {
            let mut c = Conversion::new(&eg).circuit;
            simplify(&mut c, &options).unwrap();
            c.validate().unwrap();
            // Cyclic extraction cannot do better here: both n(l1) and the cycle n(g(K))
            // cost 6.
            let expected = 6.0;
            if !options.allow_cycles {
                let sol = crate::brute_force::solve_circuit(&c).unwrap().unwrap();
                assert_eq!(sol.cost, expected);
                let ex = extraction_from_evaluation(&eg, &c, &sol.evaluation).unwrap();
                ex.check(&eg).unwrap();
                assert_eq!(ex.dag_cost(&eg), 6.0);
            }
            let (_, just) = optima(&c);
            assert_eq!(just, Some(expected));
        }
    }

    #[test]
    fn unsatisfiable_is_reported() {
        // Root <- OR <- AND with a self-loop through the OR: only cyclic solutions.
        let mut b = Builder::new();
        let x = b.var(1.0);
        let o = b.or(&[]);
        let a = b.and(&[x, o]);
        b.edge(a, o);
        let root = b.root();
        b.edge(o, root);
        let mut c = b.c.clone();
        assert!(matches!(
            simplify(&mut c, &SimplifyOptions::all()),
            Err(Error::Unsatisfiable)
        ));
        c.validate().unwrap();
        // With cycles allowed, it is satisfiable at cost 1.
        let mut c = b.c;
        let mut o = SimplifyOptions::all();
        o.allow_cycles = true;
        simplify(&mut c, &o).unwrap();
        let sol = crate::brute_force::solve_circuit_allow_cycles(&c)
            .unwrap()
            .unwrap();
        assert_eq!(sol.cost, 1.0);
    }

    #[test]
    fn fix_false_matches_circuit_method() {
        let mut b = Builder::new();
        let x = b.var(1.0);
        let y = b.var(1.0);
        let a = b.and(&[x]);
        let o = b.or(&[a, y]);
        let o2 = b.or(&[a]);
        let a2 = b.and(&[o2, y]);
        let root = b.root();
        b.edge(o, root);
        b.edge(a2, root);
        let mut c1 = b.c.clone();
        let mut c2 = b.c;
        // Fixing x false kills a, o2 and a2, and hence the root.
        assert!(matches!(c1.fix_false(x), Err(Error::Unsatisfiable)));
        let mut s = Scratch::default();
        assert!(matches!(
            fix_false(&mut c2, x, &mut s),
            Err(Error::Unsatisfiable)
        ));
        assert_eq!(c2.num_vertices(), c1.num_vertices());
        c2.remove_edge(a2, root);
        assert_eq!(fix_false(&mut c2, x, &mut s).unwrap(), 4);
        c2.validate().unwrap();
        assert_eq!(c2.inputs(o), &[y]);
    }
}
