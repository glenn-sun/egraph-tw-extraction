//! The PACE 2017 treewidth file formats, and a [`Decomposer`] that reads a `.td` file.
//!
//! These let any external tree decomposition solver be used: write the graph with
//! [`write_gr`], run the solver on it, and read its output with [`PaceTd`] (or [`read_td`]).
//!
//! **Vertex numbering.** PACE numbers vertices and bags from 1. Graph vertex `v` of an
//! [`UndirectedGraph`] (0-based) is PACE vertex `v + 1`, and bag `i` of a
//! [`TreeDecomposition`] is PACE bag `i + 1`. For a graph built by
//! [`UndirectedGraph::from_circuit`], PACE vertex `v + 1` is therefore circuit vertex
//! `VertexId(v)`. The readers and writers here do the conversion.
//!
//! Formats (lines starting with `c` are comments and are skipped, as are blank lines):
//!
//! - `.gr`: a header `p tw <vertices> <edges>`, then one line `<u> <v>` per edge.
//! - `.td`: a header `s td <bags> <max bag size> <vertices>`, then one line
//!   `b <bag> <vertex>...` per bag, then one line `<bag> <bag>` per tree edge.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;

use super::{DecomposeError, Decomposer, TreeDecomposition, UndirectedGraph};
use crate::error::Result;

/// Writes `graph` in PACE `.gr` format.
///
/// # Errors
/// Any error of `out`.
pub fn write_gr(graph: &UndirectedGraph, mut out: impl Write) -> io::Result<()> {
    let mut out = io::BufWriter::new(&mut out);
    writeln!(out, "p tw {} {}", graph.num_vertices(), graph.num_edges())?;
    for (u, v) in graph.edges() {
        writeln!(out, "{} {}", u + 1, v + 1)?;
    }
    out.flush()
}

/// Writes `td`, a decomposition of a graph with `num_vertices` vertices, in PACE `.td` format.
///
/// # Errors
/// Any error of `out`.
pub fn write_td(
    td: &TreeDecomposition,
    num_vertices: usize,
    mut out: impl Write,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(&mut out);
    writeln!(
        out,
        "s td {} {} {}",
        td.num_bags(),
        td.max_bag_size(),
        num_vertices
    )?;
    for (i, bag) in td.bags().iter().enumerate() {
        write!(out, "b {}", i + 1)?;
        for &v in bag {
            write!(out, " {}", v + 1)?;
        }
        writeln!(out)?;
    }
    for &(a, b) in td.edges() {
        writeln!(out, "{} {}", a + 1, b + 1)?;
    }
    out.flush()
}

/// Reads a graph in PACE `.gr` format.
///
/// # Errors
/// [`DecomposeError::Pace`] for malformed input (missing or repeated header, wrong number of
/// edges, out-of-range or non-numeric vertices), or an I/O error.
pub fn read_gr(input: impl Read) -> Result<UndirectedGraph> {
    let mut header: Option<(usize, usize)> = None;
    let mut edges = Vec::new();
    for (line_no, line) in lines(input) {
        let line = line?;
        let mut tokens = line.split_whitespace();
        let Some(first) = tokens.next() else { continue };
        if first.starts_with('c') {
            continue;
        }
        if first == "p" {
            if header.is_some() {
                return Err(pace_error(line_no, "repeated header line"));
            }
            if tokens.next() != Some("tw") {
                return Err(pace_error(
                    line_no,
                    "expected header `p tw <vertices> <edges>`",
                ));
            }
            let n = number(tokens.next(), line_no, "vertex count")?;
            let m = number(tokens.next(), line_no, "edge count")?;
            no_more(tokens, line_no)?;
            if u32::try_from(n).is_err() {
                return Err(pace_error(line_no, "too many vertices"));
            }
            header = Some((n, m));
            continue;
        }
        let Some((n, _)) = header else {
            return Err(pace_error(
                line_no,
                "edge before the header line `p tw ...`",
            ));
        };
        let u = vertex(Some(first), n, line_no)?;
        let v = vertex(tokens.next(), n, line_no)?;
        no_more(tokens, line_no)?;
        edges.push((u, v));
    }
    let Some((n, m)) = header else {
        return Err(pace_error(
            0,
            "missing header line `p tw <vertices> <edges>`",
        ));
    };
    if edges.len() != m {
        return Err(pace_error(
            0,
            format!(
                "the header announces {m} edges but {} were listed",
                edges.len()
            ),
        ));
    }
    Ok(UndirectedGraph::new(n, edges)?)
}

/// Reads a tree decomposition in PACE `.td` format. Returns the decomposition and the vertex
/// count from the header. The result is *not* validated against any graph; use
/// [`TreeDecomposition::validate`] (or [`PaceTd`], which does).
///
/// # Errors
/// [`DecomposeError::Pace`] for malformed input (missing header, bags missing, repeated or out
/// of range, a maximum bag size that does not match the bags, out-of-range vertices, non-numeric
/// tokens), or an I/O error.
pub fn read_td(input: impl Read) -> Result<(TreeDecomposition, usize)> {
    let mut header: Option<(usize, usize, usize)> = None;
    let mut bags: Vec<Option<Vec<u32>>> = Vec::new();
    let mut edges = Vec::new();
    for (line_no, line) in lines(input) {
        let line = line?;
        let mut tokens = line.split_whitespace();
        let Some(first) = tokens.next() else { continue };
        if first.starts_with('c') {
            continue;
        }
        if first == "s" {
            if header.is_some() {
                return Err(pace_error(line_no, "repeated header line"));
            }
            if tokens.next() != Some("td") {
                return Err(pace_error(
                    line_no,
                    "expected header `s td <bags> <max bag size> <vertices>`",
                ));
            }
            let k = number(tokens.next(), line_no, "bag count")?;
            let w = number(tokens.next(), line_no, "maximum bag size")?;
            let n = number(tokens.next(), line_no, "vertex count")?;
            no_more(tokens, line_no)?;
            if u32::try_from(n).is_err() {
                return Err(pace_error(line_no, "too many vertices"));
            }
            header = Some((k, w, n));
            bags = vec![None; k];
            continue;
        }
        let Some((k, _, n)) = header else {
            return Err(pace_error(
                line_no,
                "content before the header line `s td ...`",
            ));
        };
        if first == "b" {
            let i = bag_index(tokens.next(), k, line_no)?;
            if bags[i].is_some() {
                return Err(pace_error(line_no, format!("bag {} listed twice", i + 1)));
            }
            let mut bag = Vec::new();
            for t in tokens {
                bag.push(vertex(Some(t), n, line_no)?);
            }
            bags[i] = Some(bag);
        } else {
            let a = bag_index(Some(first), k, line_no)?;
            let b = bag_index(tokens.next(), k, line_no)?;
            no_more(tokens, line_no)?;
            edges.push((a, b));
        }
    }
    let Some((_, w, n)) = header else {
        return Err(pace_error(
            0,
            "missing header line `s td <bags> <max bag size> <vertices>`",
        ));
    };
    let bags = bags
        .into_iter()
        .enumerate()
        .map(|(i, b)| b.ok_or_else(|| pace_error(0, format!("bag {} is not listed", i + 1))))
        .collect::<Result<Vec<_>>>()?;
    let td = TreeDecomposition::new(bags, edges);
    if td.max_bag_size() != w {
        return Err(pace_error(
            0,
            format!(
                "the header announces maximum bag size {w} but the largest bag has {} vertices",
                td.max_bag_size()
            ),
        ));
    }
    Ok((td, n))
}

/// A [`Decomposer`] that reads a tree decomposition from a PACE `.td` file, for example one
/// written by an external solver run on the output of [`write_gr`].
///
/// The decomposition is checked against the graph: the vertex count in the file must match,
/// and the result must pass [`TreeDecomposition::validate`]. Two harmless repairs are made
/// first, as for every backend: a forest of bags (as some solvers produce for disconnected
/// graphs) is linked into a tree, and a vertex without edges that is in no bag gets a bag of
/// its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PaceTd {
    /// The `.td` file to read.
    pub path: PathBuf,
}

impl PaceTd {
    /// Reads decompositions from `path`.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }
}

impl Decomposer for PaceTd {
    fn name(&self) -> &'static str {
        "pace-td"
    }

    fn decompose(&self, graph: &UndirectedGraph) -> Result<TreeDecomposition> {
        let (td, n) = read_td(File::open(&self.path)?)?;
        if n != graph.num_vertices() {
            return Err(DecomposeError::VertexCountMismatch {
                file: n,
                graph: graph.num_vertices(),
            }
            .into());
        }
        let td = td.complete(graph);
        td.validate(graph)?;
        Ok(td)
    }
}

/// The lines of `input`, numbered from 1.
fn lines(input: impl Read) -> impl Iterator<Item = (usize, io::Result<String>)> {
    BufReader::new(input)
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l))
}

fn pace_error(line: usize, message: impl Into<String>) -> crate::Error {
    DecomposeError::Pace {
        line,
        message: message.into(),
    }
    .into()
}

fn number(token: Option<&str>, line: usize, what: &str) -> Result<usize> {
    let token = token.ok_or_else(|| pace_error(line, format!("missing {what}")))?;
    token.parse().map_err(|_| {
        pace_error(
            line,
            format!("{what} {token:?} is not a non-negative integer"),
        )
    })
}

/// Parses a 1-based PACE vertex into a 0-based vertex below `n`.
fn vertex(token: Option<&str>, n: usize, line: usize) -> Result<u32> {
    let v = number(token, line, "vertex")?;
    if v == 0 || v > n {
        return Err(pace_error(line, format!("vertex {v} is outside 1..={n}")));
    }
    Ok((v - 1) as u32)
}

/// Parses a 1-based PACE bag id into a 0-based index below `k`.
fn bag_index(token: Option<&str>, k: usize, line: usize) -> Result<usize> {
    let i = number(token, line, "bag id")?;
    if i == 0 || i > k {
        return Err(pace_error(line, format!("bag {i} is outside 1..={k}")));
    }
    Ok(i - 1)
}

fn no_more<'a>(mut tokens: impl Iterator<Item = &'a str>, line: usize) -> Result<()> {
    match tokens.next() {
        None => Ok(()),
        Some(t) => Err(pace_error(line, format!("unexpected token {t:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let g = UndirectedGraph::new(4, [(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
        let mut gr = Vec::new();
        write_gr(&g, &mut gr).unwrap();
        assert_eq!(
            String::from_utf8(gr.clone()).unwrap(),
            "p tw 4 4\n1 2\n1 4\n2 3\n3 4\n"
        );
        assert_eq!(read_gr(&gr[..]).unwrap(), g);

        let td = TreeDecomposition::new(vec![vec![0, 1, 2], vec![0, 2, 3]], vec![(0, 1)]);
        td.validate(&g).unwrap();
        let mut text = Vec::new();
        write_td(&td, 4, &mut text).unwrap();
        assert_eq!(
            String::from_utf8(text.clone()).unwrap(),
            "s td 2 3 4\nb 1 1 2 3\nb 2 1 3 4\n1 2\n"
        );
        let (back, n) = read_td(&text[..]).unwrap();
        assert_eq!(n, 4);
        assert_eq!(back, td);
    }

    #[test]
    fn comments_and_errors() {
        let (td, n) = read_td("c hello\ns td 1 1 1\n\nb 1 1\n".as_bytes()).unwrap();
        assert_eq!((td.num_bags(), n), (1, 1));
        for bad in [
            "",
            "b 1 1\n",
            "s td 1 1 1\n",
            "s td 1 1 1\nb 1 2\n",
            "s td 1 2 1\nb 1 1\n",
            "s td 1 1 1\nb 1 1\nb 1 1\n",
            "s td 2 1 2\nb 1 1\nb 2 2\n1 3\n",
            "s td 1 1 1\nb x 1\n",
        ] {
            assert!(read_td(bad.as_bytes()).is_err(), "{bad:?}");
        }
        for bad in ["", "p tw 2 1\n", "p tw 2 1\n1 3\n", "1 2\n", "p td 2 0\n"] {
            assert!(read_gr(bad.as_bytes()).is_err(), "{bad:?}");
        }
    }
}
