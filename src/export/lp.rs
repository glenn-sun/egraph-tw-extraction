//! The integer linear program of a circuit, in CPLEX LP format.

use std::collections::{HashMap, HashSet};
use std::io::{self, BufWriter, Read, Write};

use super::model::{Model, write_selected_nodes};
use super::{ExportOptions, invalid, map_back};
use crate::circuit::{Circuit, VertexId};
use crate::egraph::{EGraph, Extraction};
use crate::error::Result;

// The binary `xK` is vertex vK. In a cyclic SCC with `n` vertices, the continuous level `lK` in
// `[0, n - 1]` of vK orders the true vertices: the row `l_u - l_w + n x_u + n x_w <= 2n - 1` of
// an edge `u -> w` says `l_w >= l_u + 1` if both are true, and follows from the bounds otherwise.

/// A row `terms <= rhs` or `terms = rhs`.
struct Row {
    name: String,
    terms: Vec<(f64, String)>,
    equality: bool,
    rhs: f64,
}

fn binary(v: VertexId) -> String {
    format!("x{}", v.0)
}

fn level(v: VertexId) -> String {
    format!("l{}", v.0)
}

/// The levels with their upper bounds (lower bound 0), in vertex order.
fn levels(model: &Model) -> Vec<(VertexId, usize)> {
    let mut levels: Vec<(VertexId, usize)> = Vec::new();
    for comp in &model.components {
        let n = comp.members.len();
        levels.extend(comp.members.iter().map(|&v| (v, n - 1)));
    }
    levels.sort_by_key(|&(v, _)| v);
    levels
}

fn num_rows(model: &Model) -> usize {
    let edges: usize = model.components.iter().map(|c| c.edges.len()).sum();
    1 + model.forced_false.len() + model.and_inputs.len() + model.or_inputs.len() + edges
}

/// Calls `visit` on every row.
fn for_each_row(model: &Model, mut visit: impl FnMut(Row) -> io::Result<()>) -> io::Result<()> {
    let mut row = |name: String, terms: Vec<(f64, String)>, equality: bool, rhs: f64| {
        visit(Row {
            name,
            terms,
            equality,
            rhs,
        })
    };
    row(
        "root".to_owned(),
        vec![(1.0, binary(model.root))],
        true,
        1.0,
    )?;
    for &v in &model.forced_false {
        row(format!("s{}", v.0), vec![(1.0, binary(v))], true, 0.0)?;
    }
    for &(g, u) in &model.and_inputs {
        let terms = vec![(1.0, binary(g)), (-1.0, binary(u))];
        row(format!("a{}_{}", g.0, u.0), terms, false, 0.0)?;
    }
    for (g, inputs) in &model.or_inputs {
        let mut terms = vec![(1.0, binary(*g))];
        terms.extend(inputs.iter().map(|&u| (-1.0, binary(u))));
        row(format!("o{}", g.0), terms, false, 0.0)?;
    }
    for comp in &model.components {
        let n = comp.members.len() as f64;
        for &(u, w) in &comp.edges {
            let terms = vec![
                (1.0, level(u)),
                (-1.0, level(w)),
                (n, binary(u)),
                (n, binary(w)),
            ];
            row(format!("d{}_{}", u.0, w.0), terms, false, 2.0 * n - 1.0)?;
        }
    }
    Ok(())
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

/// Maximum length of a line of the LP file before it is wrapped.
const LP_LINE: usize = 200;

/// Writes the problem of `circuit` as an integer linear program in CPLEX LP format.
pub fn write_lp<W: Write>(
    circuit: &Circuit,
    original: &EGraph,
    options: &ExportOptions,
    out: W,
) -> io::Result<LpStats> {
    let model = Model::new(circuit, options.allow_cycles);
    let levels = levels(&model);
    let num_rows = num_rows(&model);
    let mut out = BufWriter::new(out);

    write_selected_nodes(&mut out, circuit, original, "\\", binary)?;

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
    for_each_row(&model, |row| {
        let mut line = LineWriter::new(&mut out, &format!(" {}:", row.name))?;
        for (i, (coef, var)) in row.terms.iter().enumerate() {
            line.push(&lp_term(*coef, var, i == 0))?;
        }
        let op = if row.equality { "=" } else { "<=" };
        line.push(&format!(" {op} {}", row.rhs))?;
        line.finish()
    })?;

    if !levels.is_empty() {
        writeln!(out, "Bounds")?;
        for &(v, hi) in &levels {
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
        level_variables: levels.len(),
        constraints: num_rows,
    })
}

fn lp_term(coef: f64, var: &str, first: bool) -> String {
    let sign = if coef < 0.0 {
        "- "
    } else if first {
        ""
    } else {
        "+ "
    };
    let abs = coef.abs();
    if abs == 1.0 {
        format!(" {sign}{var}")
    } else {
        format!(" {sign}{abs} {var}")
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

/// Reads a solution file of [`write_lp`]'s problem (HiGHS, CBC, Gurobi or SCIP) and maps it back.
pub fn read_lp(
    original: &EGraph,
    circuit: &Circuit,
    options: &ExportOptions,
    mut input: impl Read,
) -> Result<Extraction> {
    let mut text = String::new();
    input.read_to_string(&mut text)?;
    let model = Model::new(circuit, options.allow_cycles);
    let eval = parse_solution(circuit, &model, &text)?;
    map_back(original, circuit, &eval, options.allow_cycles)
}

// A value is a line `name value ...` (HiGHS, Gurobi, SCIP) or `index name value ...` (CBC, which
// may put `**` first). Of HiGHS's sections only the primal columns are read; other lines without
// a number in the value's place are headers.
fn parse_solution(circuit: &Circuit, model: &Model, text: &str) -> Result<Vec<bool>> {
    let vertex: HashMap<String, VertexId> =
        model.vertices.iter().map(|&v| (binary(v), v)).collect();
    let mut others: HashSet<String> = levels(model).iter().map(|&(v, _)| level(v)).collect();
    for_each_row(model, |row| {
        others.insert(row.name);
        Ok(())
    })?;
    let mut values: Vec<Option<bool>> = vec![None; circuit.id_bound()];
    let mut in_columns = true;
    for line in text.lines() {
        let line = line.trim();
        if let Some(comment) = line.strip_prefix('#') {
            match comment.split_whitespace().next() {
                Some("Columns") => in_columns = true,
                Some("Primal" | "Rows") => in_columns = false,
                Some("Dual" | "Basis") => break,
                _ => {}
            }
            continue;
        }
        if !in_columns {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if [
            "infeasible",
            "integer infeasible",
            "solution status: infeasible",
        ]
        .iter()
        .any(|p| lower.starts_with(p))
        {
            return Err(invalid(format!(
                "the solver found no feasible solution ({line:?})"
            )));
        }
        let mut tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.first() == Some(&"**") {
            tokens.remove(0);
        }
        if tokens.len() >= 3 && tokens[0].parse::<u64>().is_ok() {
            tokens.remove(0);
        }
        let [name, value, ..] = tokens[..] else {
            if tokens.first().is_some_and(|t| vertex.contains_key(*t)) {
                return Err(invalid(format!("no value in line {line:?}")));
            }
            continue;
        };
        let known = vertex.get(name).copied();
        match value.parse::<f64>() {
            Ok(x) if x.is_finite() => {
                let Some(v) = known else {
                    if others.contains(name) {
                        continue;
                    }
                    return Err(invalid(format!("unknown variable {name:?}")));
                };
                let x = x > 0.5;
                if values[v.index()].replace(x).is_some_and(|old| old != x) {
                    return Err(invalid(format!("two values for variable {name:?}")));
                }
            }
            _ if known.is_some() => {
                return Err(invalid(format!("no value in line {line:?}")));
            }
            _ => {}
        }
    }
    if values.iter().all(Option::is_none) {
        return Err(invalid("no values of the problem's variables"));
    }
    Ok(values.into_iter().map(|x| x == Some(true)).collect())
}

#[cfg(test)]
mod tests {
    use super::super::{sample, sample_egraph};
    use super::*;

    #[test]
    fn lp_is_deterministic_and_well_formed() {
        let c = sample();
        let mut a = Vec::new();
        let stats = write_lp(&c, &sample_egraph(), &ExportOptions::default(), &mut a).unwrap();
        let mut b = Vec::new();
        write_lp(&c, &sample_egraph(), &ExportOptions::default(), &mut b).unwrap();
        assert_eq!(a, b);
        let text = String::from_utf8(a).unwrap();
        assert!(text.contains("\nMinimize\n obj: 2 x3 + 0.5 x5\n"));
        assert!(text.contains(" d2_4: l2 - l4 + 2 x2 + 2 x4 <= 3\n"));
        assert!(text.contains(" s6: x6 = 0\n"));
        assert!(text.contains("\\ x3: \"x \\\\\\\"1\"\n"));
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

    fn parse(text: &str) -> std::result::Result<Vec<usize>, String> {
        let c = sample();
        let model = Model::new(&c, false);
        match parse_solution(&c, &model, text) {
            Ok(t) => Ok((0..t.len()).filter(|&i| t[i]).collect()),
            Err(e) => Err(e.to_string()),
        }
    }

    #[test]
    fn solution_formats() {
        // HiGHS: rows, dual values and the basis are skipped.
        let highs = "Model status\nOptimal\n\n# Primal solution values\nFeasible\nObjective 2.5\n\
            Objective_bound 2.5\nMIP_rel_gap 0\n\
            # Columns 9\nx0 1\nx1 0.9999999\nx2 1\nx3 1\nx4 -0\nx5 1e-07\nx6 0\nl2 0\nl4 1\n\
            # Rows 9\nroot 1\nx6 1\n\n# Dual solution values\nFeasible\n# Columns 9\nx6 1\n\
            # Rows 9\nroot 2.5\n\n# Basis\nHiGHS v1\nNone\n";
        assert_eq!(parse(highs), Ok(vec![0, 1, 2, 3]));
        // CBC, with rows printed too.
        let cbc = "Optimal - objective value 2.50000000\n      0 root   1   0\n\
            \x20     0 x3                      1                       2\n\
            **      1 x0            1     0\n      7 l4   1   0\n";
        assert_eq!(parse(cbc), Ok(vec![0, 3]));
        let cbc = "Optimal (within gap tolerance) - objective value 2\n 0 x0 1 0\n";
        assert_eq!(parse(cbc), Ok(vec![0]));
        let cbc = "Stopped on time - objective value 2.50000000\n 0 x0 1 0\n";
        assert_eq!(parse(cbc), Ok(vec![0]));
        let gurobi = "# Solution for model obj\n# Objective value = 2.5\nx3 1\nx5 0\nx0 1\nl2 0\n";
        assert_eq!(parse(gurobi), Ok(vec![0, 3]));
        let scip = "solution status: optimal solution found\nobjective value:       2.5\n\
            x3      1 \t(obj:2)\nx0   1 \t(obj:0)\n";
        assert_eq!(parse(scip), Ok(vec![0, 3]));
    }

    #[test]
    fn solution_errors() {
        for (text, message) in [
            ("", "no values"),
            (
                "Model status\nInfeasible\n\n# Primal solution values\nNone\n",
                "no feasible",
            ),
            ("Infeasible - objective value 0\n 0 x0 1 0\n", "no feasible"),
            (
                "solution status: infeasible\nno solution available\n",
                "no feasible",
            ),
            ("x0 1\nx99 0\n", "unknown variable \"x99\""),
            ("x0 1\nx00 1\n", "unknown variable \"x00\""),
            ("x0 1\ny 1\n", "unknown variable \"y\""),
            ("x0 one\n", "no value"),
            ("x0 nan\n", "no value"),
            ("x0\n", "no value"),
            ("x0 1\nx0 0\n", "two values"),
            ("l2 1\nroot 1\n", "no values"),
            ("{\"choices\": {}}", "no values"),
        ] {
            let e = parse(text).unwrap_err();
            assert!(e.contains(message), "{text:?}: {e}");
        }
    }
}
