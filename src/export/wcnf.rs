//! The weighted MaxSAT problem of a circuit, in WCNF format.

use std::io::{self, BufWriter, Read, Write};

use super::model::{Model, OrderedComponent, write_selected_nodes};
use super::{ExportOptions, invalid, map_back};
use crate::circuit::{Circuit, VertexId};
use crate::egraph::{EGraph, Extraction};
use crate::error::Result;

// Vertices are variables 1..=N in id order. In a cyclic SCC with n vertices, every vertex gets a
// binary label of b = max(1, ceil(log2 n)) bits, and every edge u -> w a comparator that makes
// u's label smaller than w's if both are true: with carries q_i ("the bits above i are equal")
// and P_{b-1} = -u | -w, P_i = -q_i otherwise, the clauses are `P_i | -u_i | w_i`, and below the
// top `P_i | (u_i = w_i fails) | q_{i-1}`; the last bit must differ.
//
// Weights are the costs if these are all integers; otherwise the costs times 10^decimals,
// rounded (a cost that rounds to 0 gets no soft clause).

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
    /// The sum of `|weight / scale - cost|` over all variables, in cost units.
    pub total_rounding_error: f64,
    /// Number of positive costs that rounded to weight 0 (and so got no soft clause).
    pub dropped_costs: usize,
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

/// Writes the problem of `circuit` as weighted MaxSAT in WCNF format (MaxSAT Evaluation 2022+).
pub fn write_wcnf<W: Write>(
    circuit: &Circuit,
    original: &EGraph,
    options: &ExportOptions,
    out: W,
) -> io::Result<WcnfStats> {
    let model = Model::new(circuit, options.allow_cycles);
    let (weights, mut stats) = wcnf_weights(&model, options.wcnf_decimals)?;
    let lit = |v: VertexId| model.position(v) as i64 + 1;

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

    debug_assert_eq!(next_var - 1, num_variables(&model) as i64);

    stats.vertex_variables = model.vertices.len();
    stats.variables = (next_var - 1) as usize;
    stats.hard_clauses = hard.len();
    stats.soft_clauses = weights.iter().filter(|&&w| w > 0).count();

    let mut out = BufWriter::new(out);
    write_selected_nodes(&mut out, circuit, original, "c", |v| lit(v).to_string())?;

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

/// The number of WCNF variables.
fn num_variables(model: &Model) -> usize {
    let auxiliary = model.components.iter().map(|comp| {
        let b = label_bits(comp.members.len()) as usize;
        comp.members.len() * b + comp.edges.len() * (b - 1)
    });
    model.vertices.len() + auxiliary.sum::<usize>()
}

/// Appends the binary-labelling acyclicity clauses of one component, allocating label and carry
/// variables from `next_var`.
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

/// Reads a MaxSAT solver's output for [`write_wcnf`]'s problem and maps its model back.
pub fn read_wcnf(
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

// The `v` lines hold either one string of 0s and 1s (since the MaxSAT Evaluation 2022) or
// literals, possibly with a final 0. A lone token of 0s and 1s is a string: as literals it would
// be a single true variable, and the root is variable 1. Variables not listed are false.
fn parse_solution(circuit: &Circuit, model: &Model, text: &str) -> Result<Vec<bool>> {
    let mut tokens: Vec<&str> = Vec::new();
    let mut has_values = false;
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                has_values = true;
                tokens.extend(words);
            }
            Some("s") if line.contains("UNSATISFIABLE") => {
                return Err(invalid("the solver reports UNSATISFIABLE"));
            }
            _ => {}
        }
    }
    if !has_values {
        return Err(invalid("no \"v\" line"));
    }
    let num_variables = num_variables(model);
    let mut values: Vec<Option<bool>> = vec![None; num_variables + 1];
    let unknown = |v: &dyn std::fmt::Display| {
        invalid(format!(
            "unknown variable {v} (the problem has {num_variables})"
        ))
    };
    if let [bits] = tokens[..]
        && bits.bytes().all(|b| matches!(b, b'0' | b'1'))
    {
        if bits.len() > num_variables {
            return Err(unknown(&bits.len()));
        }
        for (i, b) in bits.bytes().enumerate() {
            values[i + 1] = Some(b == b'1');
        }
    } else {
        for t in tokens {
            let literal: i64 = t
                .parse()
                .map_err(|_| invalid(format!("invalid literal {t:?}")))?;
            let var = literal.unsigned_abs() as usize;
            if var > num_variables {
                return Err(unknown(&var));
            }
            if literal != 0
                && values[var]
                    .replace(literal > 0)
                    .is_some_and(|old| old != (literal > 0))
            {
                return Err(invalid(format!("both values for variable {var}")));
            }
        }
    }
    let mut eval = vec![false; circuit.id_bound()];
    for &v in &model.vertices {
        eval[v.index()] = values[model.position(v) + 1] == Some(true);
    }
    Ok(eval)
}

#[cfg(test)]
mod tests {
    use super::super::{sample, sample_egraph};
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

    #[test]
    fn wcnf_scaling() {
        let c = sample();
        let mut out = Vec::new();
        let stats = write_wcnf(&c, &sample_egraph(), &ExportOptions::default(), &mut out).unwrap();
        assert_eq!(stats.scale, 1_000_000);
        assert!(stats.exact);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("\n2000000 -4 0\n500000 -6 0"));
        assert!(text.contains("c 4: \"x \\\\\\\"1\"\n"));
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
        let stats = write_wcnf(&c, &sample_egraph(), &opts, &mut Vec::new()).unwrap();
        assert_eq!(stats.scale, 100);
        assert!(!stats.exact);
        assert_eq!(stats.dropped_costs, 1);
        assert_eq!(stats.soft_clauses, 1);
        assert!((stats.max_rounding_error - (1.0 / 3.0 - 0.33)).abs() < 1e-12);
    }

    #[test]
    fn weights_that_do_not_fit_are_an_error() {
        let mut c = Circuit::new();
        let x = c.add_variable(0.5, Provenance::none());
        let y = c.add_variable(1e18, Provenance::none());
        c.add_edge(x, c.root());
        c.add_edge(y, c.root());
        let e = write_wcnf(
            &c,
            &sample_egraph(),
            &ExportOptions::default(),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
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
        let head = "c hi\no 2500000\ns OPTIMUM FOUND\n";
        for v in [
            "v 110100010\n",
            "v 1101000\n",
            "v 1 2 -3 4 -5 -6 -7 8 -9 0\n",
            "v 1 2 -3 4\nv -5 -6 -7\nv 8 -9 0\n",
            "v 1 2 4\nv 0\n",
            "v 1 2 4 4\r\n",
        ] {
            assert_eq!(parse(&format!("{head}{v}")), Ok(vec![0, 1, 3]), "{v}");
        }
        assert_eq!(parse("v 1"), Ok(vec![0]));
        assert_eq!(parse("v 1 0"), Ok(vec![0]));
        assert_eq!(parse("v 0"), Ok(vec![]));
        assert_eq!(parse("v"), Ok(vec![]));
    }

    #[test]
    fn solution_errors() {
        for (text, message) in [
            ("", "no \"v\" line"),
            ("s UNKNOWN\n", "no \"v\" line"),
            ("s UNSATISFIABLE\n", "UNSATISFIABLE"),
            ("v 1101000101\n", "unknown variable 10"),
            ("v 1 2 -10 0\n", "unknown variable 10"),
            ("v 1 x2 0\n", "invalid literal \"x2\""),
            ("v 1 -1 0\n", "both values"),
            ("v -9223372036854775808 1\n", "unknown variable"),
        ] {
            let e = parse(text).unwrap_err();
            assert!(e.contains(message), "{text:?}: {e}");
        }
    }
}
