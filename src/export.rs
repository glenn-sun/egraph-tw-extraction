//! Export of the minimum-cost evaluation problem of a circuit as an integer linear program (CPLEX
//! LP format) or as weighted MaxSAT (WCNF).
//!
//! # The model
//!
//! Both formats encode the *relaxed* semantics of a circuit: a set `T` of true vertices such that
//!
//! - the root is true;
//! - every true AND gate has all its inputs true;
//! - every true OR gate has at least one true input (so an OR gate with no inputs is false);
//! - the subgraph induced by `T` has no directed cycle (self-loops count);
//!
//! minimizing the total cost of the true variables. False vertices are unconstrained: unlike a
//! valid evaluation, a false gate may have inputs that would make it true. Every valid,
//! satisfying, acyclic evaluation is such a set, and conversely such a set still certifies that
//! the roots of the e-graph are derivable from the e-nodes it selects, so on the circuit of an
//! e-graph ([`crate::convert`]) the optimum is the optimal acyclic extraction cost, and
//! [`crate::extract::extraction_from_nodes`] turns an optimal solution into an optimal
//! extraction. [`is_relaxed_evaluation`] checks the definition directly.
//!
//! There is one 0/1 variable `x_v` per live vertex `v`. The closure conditions are clauses:
//! `x_root`; `¬x_g ∨ x_u` for every input `u` of an AND gate `g`; `¬x_g ∨ x_u1 ∨ … ∨ x_uk` for an
//! OR gate `g` with inputs `u1, …, uk`.
//!
//! **Acyclicity.** A vertex with a self-loop is on a cycle by itself, so it is fixed to false.
//! Every other cycle stays inside one strongly connected component (SCC) of the circuit with
//! those vertices deleted, so acyclicity is only encoded for the cyclic SCCs of that graph and
//! the edges inside them; vertices on no cycle get no extra variables. For each such SCC with
//! `n` vertices and `m` internal edges, every member `v` gets a *level*, and every internal edge
//! `u -> w` requires `level(u) < level(w)` when both endpoints are true. Levels exist exactly
//! when the true members induce an acyclic graph (take positions in a topological order).
//!
//! - **LP:** the level `l_v` is a continuous variable in `[0, n - 1]`, and an edge `u -> w` gives
//!   the big-M row `l_u - l_w + n x_u + n x_w <= 2n - 1` (with `M = n`): it says
//!   `l_w >= l_u + 1` when both are true and is implied by the bounds otherwise. Continuous levels
//!   suffice because a directed cycle cannot have strictly increasing levels. Size: `n` continuous
//!   variables and `m` rows per SCC.
//! - **WCNF:** the level is a `b`-bit binary number with `b = max(1, ⌈log2 n⌉)` (the *binary
//!   labelling* encoding of acyclicity, see Gebser, Janhunen and Rintanen, *SAT modulo graphs:
//!   acyclicity*, JELIA 2014). An edge `u -> w` gets a strict less-than comparator, scanning the
//!   bits from the most significant one: carry variables `q_{b-2}, …, q_0` mean "the higher bits
//!   are equal, so this bit and the lower ones must still make `u` smaller", and the clauses are
//!   (writing `P_{b-1} = ¬x_u ∨ ¬x_w` and `P_i = ¬q_i` for `i < b - 1`)
//!   `P_i ∨ ¬u_i ∨ w_i` for every bit, `P_i ∨ u_i ∨ w_i ∨ q_{i-1}` and
//!   `P_i ∨ ¬u_i ∨ ¬w_i ∨ q_{i-1}` for `i > 0`, and `P_0 ∨ u_0 ∨ w_0` and `P_0 ∨ ¬u_0 ∨ ¬w_0`.
//!   Size per SCC: `n·b` label variables, `m·(b - 1)` carry variables and `3·m·b` clauses, so
//!   `O((n + m) log n)` overall, which stays manageable for SCCs with thousands of vertices. (An
//!   explicit transitive-closure encoding would need `n²` variables and `Θ(n·m)` clauses per SCC.)
//!
//! With [`ExportOptions::allow_cycles`] the acyclicity part (including fixing self-loop vertices
//! to false) is omitted, which gives the cyclic-allowed setting of Goharshady, Lam and Parreaux
//! (OOPSLA 2024): a set of e-nodes that supports the roots, without requiring a term DAG.
//!
//! # Mapping solutions back
//!
//! Both files start with a comment block that lists, for every live vertex, its variable, gate
//! type, cost and (for variables) the e-nodes it selects ([`crate::Provenance::selects`]). In the
//! LP file the variable of vertex `vK` is named `xK` (and its level `lK`). In the WCNF file the
//! vertices are variables `1..=N` in increasing vertex-id order, followed by the auxiliary
//! variables. A solution's true vertices form an evaluation for
//! [`Circuit::selected_nodes`], whose e-nodes [`crate::extract::extraction_from_nodes`] turns into
//! an extraction.
//!
//! # Costs in WCNF
//!
//! WCNF weights are positive integers. If every cost is an integer (and the total fits), the
//! weights are the costs themselves and the encoding is exact. Otherwise every cost is multiplied
//! by `10^d` (`d` = [`ExportOptions::wcnf_decimals`], default 6) and rounded to the nearest
//! integer; [`WcnfStats`] reports the scale and the rounding error, and a cost that rounds to 0
//! gets no soft clause. The LP file writes costs exactly (shortest round-trip decimal form).
//!
//! Output is deterministic: everything is written in increasing vertex-id order.

use std::io::{self, BufWriter, Write};

use crate::circuit::{Circuit, Gate, VertexId};
use crate::scc::{SccId, Sccs};

/// Options for [`write_lp`] and [`write_wcnf`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportOptions {
    /// Omit acyclicity, giving the cyclic-allowed setting (see the [module docs](self)).
    pub allow_cycles: bool,
    /// For WCNF, the number of decimal digits kept when the costs are not all integers.
    pub wcnf_decimals: u32,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            allow_cycles: false,
            wcnf_decimals: 6,
        }
    }
}

/// Whether the set of true vertices of `eval` (indexed by vertex id) is a solution of the
/// relaxed semantics exported by this module: the root is true, every true AND gate has only
/// true inputs, every true OR gate has a true input, and, unless `allow_cycles`, the true
/// vertices induce an acyclic subgraph (self-loops count as cycles).
///
/// This is checked directly from the definition, independently of the encodings.
pub fn is_relaxed_evaluation(circuit: &Circuit, eval: &[bool], allow_cycles: bool) -> bool {
    assert_eq!(
        eval.len(),
        circuit.id_bound(),
        "evaluation has the wrong length"
    );
    if !eval[circuit.root().index()] {
        return false;
    }
    let closed = circuit
        .vertices()
        .filter(|v| eval[v.index()])
        .all(|v| match circuit.gate(v) {
            Gate::Variable => true,
            Gate::And => circuit.inputs(v).iter().all(|u| eval[u.index()]),
            Gate::Or => circuit.inputs(v).iter().any(|u| eval[u.index()]),
        });
    closed && (allow_cycles || circuit.is_acyclic_evaluation(eval))
}

/// A cyclic part of the circuit on which acyclicity is enforced: the vertices of one cyclic SCC
/// (after deleting self-loop vertices) and the edges between them.
#[derive(Clone, Debug)]
pub(crate) struct OrderedComponent {
    /// Members, sorted by vertex id.
    pub members: Vec<VertexId>,
    /// Edges `(u, w)` with both endpoints in `members`, sorted.
    pub edges: Vec<(VertexId, VertexId)>,
}

/// The solver-independent model shared by the LP writer, the WCNF writer and the ILP solver.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    /// The live vertices in increasing id order; vertex `vertices[i]` is model variable `i`.
    pub vertices: Vec<VertexId>,
    /// Model variable of each vertex id (`u32::MAX` for removed vertices).
    position: Vec<u32>,
    /// The root (fixed to true).
    pub root: VertexId,
    /// Vertices fixed to false: those with a self-loop (empty with `allow_cycles`).
    pub forced_false: Vec<VertexId>,
    /// `(g, u)` for every input `u != g` of every AND gate `g`: `x_g ⇒ x_u`.
    pub and_inputs: Vec<(VertexId, VertexId)>,
    /// `(g, inputs)` for every OR gate `g`: `x_g ⇒ ∨ inputs`. Self-loop inputs are left out;
    /// with `allow_cycles` an OR gate with a self-loop has no constraint and is not listed.
    pub or_inputs: Vec<(VertexId, Vec<VertexId>)>,
    /// `(v, cost)` for every variable with a positive cost.
    pub costs: Vec<(VertexId, f64)>,
    /// The parts on which acyclicity is enforced (empty with `allow_cycles`).
    pub components: Vec<OrderedComponent>,
}

impl Model {
    /// Builds the model of `circuit`.
    pub fn new(circuit: &Circuit, allow_cycles: bool) -> Self {
        let vertices: Vec<VertexId> = circuit.vertices().collect();
        let mut position = vec![u32::MAX; circuit.id_bound()];
        for (i, v) in vertices.iter().enumerate() {
            position[v.index()] = i as u32;
        }
        let forced_false: Vec<VertexId> = if allow_cycles {
            Vec::new()
        } else {
            vertices
                .iter()
                .copied()
                .filter(|&v| circuit.has_self_loop(v))
                .collect()
        };
        let mut and_inputs = Vec::new();
        let mut or_inputs = Vec::new();
        let mut costs = Vec::new();
        for &v in &vertices {
            match circuit.gate(v) {
                Gate::Variable => {
                    if circuit.cost(v) > 0.0 {
                        costs.push((v, circuit.cost(v)));
                    }
                }
                Gate::And => {
                    and_inputs.extend(
                        circuit
                            .inputs(v)
                            .iter()
                            .filter(|&&u| u != v)
                            .map(|&u| (v, u)),
                    );
                }
                Gate::Or => {
                    if allow_cycles && circuit.has_self_loop(v) {
                        continue; // x_v ⇒ x_v ∨ … is a tautology
                    }
                    let inputs = circuit.inputs(v).iter().copied().filter(|&u| u != v);
                    or_inputs.push((v, inputs.collect()));
                }
            }
        }
        let components = if allow_cycles {
            Vec::new()
        } else {
            ordered_components(circuit, &forced_false)
        };
        Self {
            vertices,
            position,
            root: circuit.root(),
            forced_false,
            and_inputs,
            or_inputs,
            costs,
            components,
        }
    }

    /// The model variable (0-based) of vertex `v`.
    #[inline]
    pub fn position(&self, v: VertexId) -> usize {
        let p = self.position[v.index()];
        debug_assert_ne!(p, u32::MAX, "{v} is not a live vertex");
        p as usize
    }
}

/// The cyclic SCCs of `circuit` with the vertices `removed` (the self-loop vertices) deleted.
fn ordered_components(circuit: &Circuit, removed: &[VertexId]) -> Vec<OrderedComponent> {
    let mut reduced = circuit.clone();
    for &v in removed {
        reduced.remove_vertex(v);
    }
    let sccs = &Sccs::new(&reduced);
    let reduced = &reduced;
    let mut components: Vec<OrderedComponent> = (0..sccs.num_components())
        .map(|c| SccId(c as u32))
        .filter(|&c| sccs.is_component_cyclic(c))
        .map(|c| {
            let members = sccs.members(c).to_vec();
            let edges = members
                .iter()
                .flat_map(|&u| {
                    reduced
                        .outputs(u)
                        .iter()
                        .filter(move |&&w| sccs.component(w) == c)
                        .map(move |&w| (u, w))
                })
                .collect();
            OrderedComponent { members, edges }
        })
        .collect();
    // Deterministic order independent of the SCC numbering: by smallest member.
    components.sort_by_key(|c| c.members[0]);
    components
}

/// A variable of the linear model: the 0/1 variable or the level of a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinVar {
    /// `x_v`, binary.
    Binary(VertexId),
    /// `l_v`, continuous.
    Level(VertexId),
}

/// A row `lhs (<= or =) rhs` of the linear model.
#[derive(Clone, Debug)]
pub(crate) struct LinRow {
    pub name: String,
    pub terms: Vec<(LinVar, f64)>,
    pub equality: bool,
    pub rhs: f64,
}

/// The linear model: rows, and the upper bound of each level variable (lower bound 0).
pub(crate) struct LinearModel {
    pub rows: Vec<LinRow>,
    pub levels: Vec<(VertexId, f64)>,
}

impl Model {
    /// The rows and level bounds of the ILP (see the [module docs](self)).
    pub fn linear(&self) -> LinearModel {
        let mut rows = Vec::new();
        rows.push(LinRow {
            name: "root".to_owned(),
            terms: vec![(LinVar::Binary(self.root), 1.0)],
            equality: true,
            rhs: 1.0,
        });
        for &v in &self.forced_false {
            rows.push(LinRow {
                name: format!("s{}", v.0),
                terms: vec![(LinVar::Binary(v), 1.0)],
                equality: true,
                rhs: 0.0,
            });
        }
        for &(g, u) in &self.and_inputs {
            rows.push(LinRow {
                name: format!("a{}_{}", g.0, u.0),
                terms: vec![(LinVar::Binary(g), 1.0), (LinVar::Binary(u), -1.0)],
                equality: false,
                rhs: 0.0,
            });
        }
        for (g, inputs) in &self.or_inputs {
            let mut terms = vec![(LinVar::Binary(*g), 1.0)];
            terms.extend(inputs.iter().map(|&u| (LinVar::Binary(u), -1.0)));
            rows.push(LinRow {
                name: format!("o{}", g.0),
                terms,
                equality: false,
                rhs: 0.0,
            });
        }
        let mut levels = Vec::new();
        for comp in &self.components {
            let n = comp.members.len() as f64;
            levels.extend(comp.members.iter().map(|&v| (v, n - 1.0)));
            for &(u, w) in &comp.edges {
                rows.push(LinRow {
                    name: format!("e{}_{}", u.0, w.0),
                    terms: vec![
                        (LinVar::Level(u), 1.0),
                        (LinVar::Level(w), -1.0),
                        (LinVar::Binary(u), n),
                        (LinVar::Binary(w), n),
                    ],
                    equality: false,
                    rhs: 2.0 * n - 1.0,
                });
            }
        }
        levels.sort_by_key(|&(v, _)| v);
        LinearModel { rows, levels }
    }
}

/// Size of an exported LP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LpStats {
    /// Number of binary variables (one per live vertex).
    pub binary_variables: usize,
    /// Number of continuous level variables (one per vertex in a cyclic SCC).
    pub level_variables: usize,
    /// Number of constraint rows.
    pub constraints: usize,
}

/// Size and cost scaling of an exported WCNF.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WcnfStats {
    /// Total number of variables.
    pub variables: usize,
    /// Number of vertex variables (`1..=vertex_variables`).
    pub vertex_variables: usize,
    /// Number of hard clauses.
    pub hard_clauses: usize,
    /// Number of soft clauses.
    pub soft_clauses: usize,
    /// Weights are costs multiplied by this factor (1 when the costs are exact integers).
    pub scale: u64,
    /// Whether every cost is represented exactly (`weight == cost * scale`).
    pub exact: bool,
    /// The largest `|weight / scale - cost|` over all variables, in cost units.
    pub max_rounding_error: f64,
    /// The sum of `|weight / scale - cost|` over all variables, in cost units: a bound on how
    /// far the cost of any solution can be from its weight divided by `scale`.
    pub total_rounding_error: f64,
    /// Number of positive costs that rounded to weight 0 (and so got no soft clause).
    pub dropped_costs: usize,
}

/// Maximum length of a line of the LP file before it is wrapped.
const LP_LINE: usize = 200;

/// Writes the minimum-cost evaluation problem of `circuit` as an integer linear program in CPLEX
/// LP format (readable by HiGHS, CBC, Gurobi, CPLEX, SCIP, ...). See the [module docs](self) for
/// the model, and the comment header of the file for the variable names.
pub fn write_lp<W: Write>(
    circuit: &Circuit,
    options: &ExportOptions,
    out: W,
) -> io::Result<LpStats> {
    let model = Model::new(circuit, options.allow_cycles);
    let linear = model.linear();
    let mut out = BufWriter::new(out);

    writeln!(
        out,
        "\\ Minimum-cost {} evaluation of a circuit (egraph-tw-extraction).",
        if options.allow_cycles {
            "cyclic-allowed"
        } else {
            "acyclic"
        }
    )?;
    writeln!(
        out,
        "\\ Binary xK is circuit vertex vK (1 = true); continuous lK is its level in a cyclic SCC."
    )?;
    writeln!(
        out,
        "\\ {} vertices, {} level variables, {} rows.",
        model.vertices.len(),
        linear.levels.len(),
        linear.rows.len()
    )?;
    write_vertex_table(&mut out, circuit, &model, "\\", |v| format!("x{}", v.0))?;

    writeln!(out, "Minimize")?;
    let mut line = LineWriter::new(&mut out, " obj:")?;
    if model.costs.is_empty() {
        line.push(&format!(" 0 x{}", model.root.0))?;
    }
    for (i, &(v, cost)) in model.costs.iter().enumerate() {
        let sign = if i == 0 { "" } else { "+ " };
        line.push(&format!(" {sign}{cost} x{}", v.0))?;
    }
    line.finish()?;

    writeln!(out, "Subject To")?;
    for row in &linear.rows {
        let mut line = LineWriter::new(&mut out, &format!(" {}:", row.name))?;
        for (i, &(var, coef)) in row.terms.iter().enumerate() {
            line.push(&lp_term(var, coef, i == 0))?;
        }
        let op = if row.equality { "=" } else { "<=" };
        line.push(&format!(" {op} {}", row.rhs))?;
        line.finish()?;
    }

    if !linear.levels.is_empty() {
        writeln!(out, "Bounds")?;
        for &(v, hi) in &linear.levels {
            writeln!(out, " 0 <= l{} <= {hi}", v.0)?;
        }
    }
    writeln!(out, "Binary")?;
    let mut line = LineWriter::new(&mut out, "")?;
    for &v in &model.vertices {
        line.push(&format!(" x{}", v.0))?;
    }
    line.finish()?;
    writeln!(out, "End")?;
    out.flush()?;

    Ok(LpStats {
        binary_variables: model.vertices.len(),
        level_variables: linear.levels.len(),
        constraints: linear.rows.len(),
    })
}

fn lp_term(var: LinVar, coef: f64, first: bool) -> String {
    let name = match var {
        LinVar::Binary(v) => format!("x{}", v.0),
        LinVar::Level(v) => format!("l{}", v.0),
    };
    let sign = if coef < 0.0 {
        "- "
    } else if first {
        ""
    } else {
        "+ "
    };
    let abs = coef.abs();
    if abs == 1.0 {
        format!(" {sign}{name}")
    } else {
        format!(" {sign}{abs} {name}")
    }
}

/// Writes tokens on lines of bounded length; continuation lines start with a space.
struct LineWriter<'a, W: Write> {
    out: &'a mut W,
    len: usize,
}

impl<'a, W: Write> LineWriter<'a, W> {
    fn new(out: &'a mut W, start: &str) -> io::Result<Self> {
        out.write_all(start.as_bytes())?;
        Ok(Self {
            out,
            len: start.len(),
        })
    }

    fn push(&mut self, token: &str) -> io::Result<()> {
        if self.len > 0 && self.len + token.len() > LP_LINE {
            self.out.write_all(b"\n")?;
            self.len = 0;
        }
        self.out.write_all(token.as_bytes())?;
        self.len += token.len();
        Ok(())
    }

    fn finish(self) -> io::Result<()> {
        self.out.write_all(b"\n")
    }
}

/// Writes one comment line per live vertex: its name in the file, gate, cost and selected
/// e-nodes.
fn write_vertex_table<W: Write>(
    out: &mut W,
    circuit: &Circuit,
    model: &Model,
    comment: &str,
    name: impl Fn(VertexId) -> String,
) -> io::Result<()> {
    writeln!(
        out,
        "{comment} Vertex table: <name> <vertex> <gate> [cost <c> selects <e-node indices>]"
    )?;
    for &v in &model.vertices {
        let gate = match circuit.gate(v) {
            Gate::Variable => "variable",
            Gate::And if v == model.root => "root",
            Gate::And => "and",
            Gate::Or => "or",
        };
        write!(out, "{comment} {} {v} {gate}", name(v))?;
        if circuit.gate(v) == Gate::Variable {
            write!(out, " cost {} selects", circuit.cost(v))?;
            for n in circuit.provenance(v).selects() {
                write!(out, " {n}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

/// The integer weights of the positive costs, and the statistics of the rounding.
fn wcnf_weights(model: &Model, decimals: u32) -> io::Result<(Vec<u64>, WcnfStats)> {
    const MAX_TOTAL: f64 = 9.0e18; // MaxSAT Evaluation: the sum of the weights is below 2^63.
    let all_integers = model
        .costs
        .iter()
        .all(|&(_, c)| c.fract() == 0.0 && c <= 2f64.powi(53));
    let scale: u64 = if all_integers {
        1
    } else {
        10u64.checked_pow(decimals).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "wcnf_decimals is too large")
        })?
    };
    let mut stats = WcnfStats {
        scale,
        exact: true,
        ..WcnfStats::default()
    };
    let mut total = 0.0;
    let weights = model
        .costs
        .iter()
        .map(|&(_, c)| {
            let w = (c * scale as f64).round();
            total += w;
            let err = (w / scale as f64 - c).abs();
            if err != 0.0 {
                stats.exact = false;
            }
            stats.max_rounding_error = stats.max_rounding_error.max(err);
            stats.total_rounding_error += err;
            if w == 0.0 {
                stats.dropped_costs += 1;
            }
            w as u64
        })
        .collect();
    if total > MAX_TOTAL {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("total WCNF weight {total} exceeds 2^63; use fewer decimals"),
        ));
    }
    Ok((weights, stats))
}

/// Writes the minimum-cost evaluation problem of `circuit` as weighted partial MaxSAT in the
/// WCNF format of the MaxSAT Evaluations since 2022: a hard clause is `h <literals> 0`, a soft
/// clause is `<weight> <literals> 0`, there is no `p` line, and `c` lines are comments. The
/// cost of a solution is the total weight of its falsified soft clauses (one unit clause `¬x_v`
/// per variable with a positive cost). See the [module docs](self) for the encoding and the
/// cost scaling, and the comment header of the file for the variable numbering.
///
/// # Errors
/// I/O errors of `out`, and [`io::ErrorKind::InvalidInput`] if the scaled weights would not fit
/// the format (their sum must be below 2^63).
pub fn write_wcnf<W: Write>(
    circuit: &Circuit,
    options: &ExportOptions,
    out: W,
) -> io::Result<WcnfStats> {
    let model = Model::new(circuit, options.allow_cycles);
    let (weights, mut stats) = wcnf_weights(&model, options.wcnf_decimals)?;
    let lit = |v: VertexId| model.position(v) as i64 + 1;

    // Hard clauses, built in memory so the header can state the sizes.
    let mut hard: Vec<Vec<i64>> = Vec::new();
    hard.push(vec![lit(model.root)]);
    hard.extend(model.forced_false.iter().map(|&v| vec![-lit(v)]));
    hard.extend(model.and_inputs.iter().map(|&(g, u)| vec![-lit(g), lit(u)]));
    for (g, inputs) in &model.or_inputs {
        let mut clause = vec![-lit(*g)];
        clause.extend(inputs.iter().map(|&u| lit(u)));
        hard.push(clause);
    }
    let mut next_var = model.vertices.len() as i64 + 1;
    for comp in &model.components {
        encode_binary_labels(comp, &lit, &mut next_var, &mut hard);
    }

    stats.vertex_variables = model.vertices.len();
    stats.variables = (next_var - 1) as usize;
    stats.hard_clauses = hard.len();
    stats.soft_clauses = weights.iter().filter(|&&w| w > 0).count();

    let mut out = BufWriter::new(out);
    writeln!(
        out,
        "c Minimum-cost {} evaluation of a circuit (egraph-tw-extraction).",
        if options.allow_cycles {
            "cyclic-allowed"
        } else {
            "acyclic"
        }
    )?;
    writeln!(
        out,
        "c Format: MaxSAT Evaluation WCNF (2022+): 'h <lits> 0' hard, '<weight> <lits> 0' soft."
    )?;
    writeln!(
        out,
        "c {} variables: 1..={} are circuit vertices (true = in the solution), the rest are",
        stats.variables, stats.vertex_variables
    )?;
    writeln!(
        out,
        "c auxiliary (binary-labelling acyclicity). {} hard and {} soft clauses.",
        stats.hard_clauses, stats.soft_clauses
    )?;
    if stats.exact {
        writeln!(out, "c Weight = cost x {} (exact).", stats.scale)?;
    } else {
        writeln!(
            out,
            "c Weight = round(cost x {}); max rounding error {} and total {} (cost units); {} costs dropped.",
            stats.scale, stats.max_rounding_error, stats.total_rounding_error, stats.dropped_costs
        )?;
    }
    write_vertex_table(&mut out, circuit, &model, "c", |v| lit(v).to_string())?;

    let mut buf = String::new();
    for clause in &hard {
        buf.clear();
        buf.push('h');
        for &l in clause {
            buf.push(' ');
            buf.push_str(&l.to_string());
        }
        buf.push_str(" 0\n");
        out.write_all(buf.as_bytes())?;
    }
    for (&(v, _), &w) in model.costs.iter().zip(&weights) {
        if w > 0 {
            writeln!(out, "{w} -{} 0", lit(v))?;
        }
    }
    out.flush()?;
    Ok(stats)
}

/// The number of bits of the binary labels of an SCC with `n >= 1` vertices: `max(1, ⌈log2 n⌉)`.
fn label_bits(n: usize) -> u32 {
    (usize::BITS - (n.max(2) - 1).leading_zeros()).max(1)
}

/// Appends the binary-labelling acyclicity clauses of one component (see the [module
/// docs](self)), allocating label and carry variables from `next_var`.
fn encode_binary_labels(
    comp: &OrderedComponent,
    lit: &impl Fn(VertexId) -> i64,
    next_var: &mut i64,
    hard: &mut Vec<Vec<i64>>,
) {
    let b = label_bits(comp.members.len()) as usize;
    // Label bit i of member k is variable label_base + k*b + i.
    let label_base = *next_var;
    *next_var += (comp.members.len() * b) as i64;
    let label = |v: VertexId, i: usize| -> i64 {
        let k = comp
            .members
            .binary_search(&v)
            .expect("edge endpoints are members");
        label_base + (k * b + i) as i64
    };
    for &(u, w) in &comp.edges {
        // carry[i] is q_i for i < b - 1.
        let carry: Vec<i64> = (0..b - 1).map(|i| *next_var + i as i64).collect();
        *next_var += (b - 1) as i64;
        let premise = |i: usize| -> Vec<i64> {
            if i == b - 1 {
                vec![-lit(u), -lit(w)]
            } else {
                vec![-carry[i]]
            }
        };
        for i in (0..b).rev() {
            let (ui, wi) = (label(u, i), label(w, i));
            let with = |rest: &[i64]| {
                let mut c = premise(i);
                c.extend_from_slice(rest);
                c
            };
            // u_i <= w_i.
            hard.push(with(&[-ui, wi]));
            if i > 0 {
                // Equal bits pass the comparison on to the next bit.
                hard.push(with(&[ui, wi, carry[i - 1]]));
                hard.push(with(&[-ui, -wi, carry[i - 1]]));
            } else {
                // The last bit must decide: not both 0, not both 1.
                hard.push(with(&[ui, wi]));
                hard.push(with(&[-ui, -wi]));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Provenance;

    #[test]
    fn label_bits_cover_levels() {
        for n in 1..300usize {
            let b = label_bits(n);
            assert!(b >= 1 && (1usize << b) >= n, "n = {n}");
            assert!(b == 1 || (1usize << (b - 1)) < n, "n = {n} not tight");
        }
    }

    /// root <- o (OR) <- a (AND) <- x; a <-> o2 (OR) cycle, o2 also fed by y; z has a self-loop
    /// AND gate.
    fn sample() -> Circuit {
        let mut c = Circuit::new();
        let o = c.add_gate(Gate::Or, Provenance::none());
        let a = c.add_gate(Gate::And, Provenance::none());
        let x = c.add_variable(2.0, Provenance::none());
        let o2 = c.add_gate(Gate::Or, Provenance::none());
        let y = c.add_variable(0.5, Provenance::none());
        let s = c.add_gate(Gate::And, Provenance::none());
        c.add_edge(o, c.root());
        c.add_edge(a, o);
        c.add_edge(x, a);
        c.add_edge(o2, a);
        c.add_edge(a, o2);
        c.add_edge(y, o2);
        c.add_edge(s, s);
        c.add_edge(s, o);
        c
    }

    #[test]
    fn model_shape() {
        let c = sample();
        let m = Model::new(&c, false);
        assert_eq!(m.forced_false, vec![VertexId(6)]);
        assert_eq!(m.components.len(), 1);
        assert_eq!(m.components[0].members, vec![VertexId(2), VertexId(4)]);
        assert_eq!(
            m.components[0].edges,
            vec![(VertexId(2), VertexId(4)), (VertexId(4), VertexId(2))]
        );
        let m = Model::new(&c, true);
        assert!(m.forced_false.is_empty() && m.components.is_empty());
        // The self-loop AND gate keeps no implication to itself.
        assert!(m.and_inputs.iter().all(|&(g, u)| g != u));
    }

    #[test]
    fn lp_is_deterministic_and_well_formed() {
        let c = sample();
        let mut a = Vec::new();
        let stats = write_lp(&c, &ExportOptions::default(), &mut a).unwrap();
        let mut b = Vec::new();
        write_lp(&c, &ExportOptions::default(), &mut b).unwrap();
        assert_eq!(a, b);
        let text = String::from_utf8(a).unwrap();
        assert!(text.contains("\nMinimize\n obj: 2 x3 + 0.5 x5\n"));
        assert!(text.contains(" e2_4: l2 - l4 + 2 x2 + 2 x4 <= 3\n"));
        assert!(text.contains(" s6: x6 = 0\n"));
        assert!(text.trim_end().ends_with("End"));
        assert_eq!(
            stats,
            LpStats {
                binary_variables: 7,
                level_variables: 2,
                constraints: 1 + 1 + 3 + 2 + 2,
            }
        );
    }

    #[test]
    fn wcnf_scaling() {
        let c = sample();
        let mut out = Vec::new();
        let stats = write_wcnf(&c, &ExportOptions::default(), &mut out).unwrap();
        assert_eq!(stats.scale, 1_000_000);
        assert!(stats.exact);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("\n2000000 -4 0\n500000 -6 0"));
        // Two members, one bit: 2 edges x 3 clauses.
        assert_eq!(stats.variables, 7 + 2);
        assert_eq!(stats.hard_clauses, 1 + 1 + 3 + 2 + 6);

        let mut c = Circuit::new();
        let x = c.add_variable(1.0 / 3.0, Provenance::none());
        let z = c.add_variable(1e-9, Provenance::none());
        c.add_edge(x, c.root());
        c.add_edge(z, c.root());
        let opts = ExportOptions {
            wcnf_decimals: 2,
            ..ExportOptions::default()
        };
        let stats = write_wcnf(&c, &opts, &mut Vec::new()).unwrap();
        assert_eq!(stats.scale, 100);
        assert!(!stats.exact);
        assert_eq!(stats.dropped_costs, 1);
        assert_eq!(stats.soft_clauses, 1);
        assert!((stats.max_rounding_error - (1.0 / 3.0 - 0.33)).abs() < 1e-12);
    }

    #[test]
    fn relaxed_evaluation_definition() {
        let c = sample();
        let mut t = vec![false; c.id_bound()];
        assert!(!is_relaxed_evaluation(&c, &t, false));
        // root, o, a, x, o2, y: closed, but a <-> o2 is a cycle.
        t[..6].fill(true);
        assert!(!is_relaxed_evaluation(&c, &t, false));
        assert!(is_relaxed_evaluation(&c, &t, true));
        // root, o, s: s supports o through its self-loop, which is only allowed in cyclic mode.
        let mut s = vec![false; c.id_bound()];
        s[0] = true;
        s[1] = true;
        s[6] = true;
        assert!(!is_relaxed_evaluation(&c, &s, false));
        assert!(is_relaxed_evaluation(&c, &s, true));
    }
}
