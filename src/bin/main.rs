//! Command-line interface (preliminary): loads an e-graph, prints statistics and the cost of a
//! greedy DAG extraction.

use anyhow::{Context, bail};
use egraph_tw_extraction::{Conversion, EGraph, Sccs, greedy};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(path), None) = (args.next(), args.next()) else {
        bail!("usage: egraph-tw-extraction <egraph.json>");
    };
    let egraph = EGraph::from_path(&path).with_context(|| format!("failed to load {path}"))?;
    println!(
        "e-graph: {} e-nodes, {} e-classes, {} roots",
        egraph.num_nodes(),
        egraph.num_classes(),
        egraph.roots().len()
    );

    let conversion = Conversion::new(&egraph);
    println!("circuit: {}", conversion.circuit.stats());
    let sccs = Sccs::new(&conversion.circuit).stats();
    println!(
        "SCCs: {} ({} cyclic, largest {}, {} cyclic vertices)",
        sccs.components, sccs.nontrivial, sccs.largest, sccs.cyclic_vertices
    );

    let Some(extraction) = greedy::greedy_dag(&egraph) else {
        bail!("no acyclic extraction exists");
    };
    extraction.check(&egraph)?;
    println!("greedy dag cost: {}", extraction.dag_cost(&egraph));
    println!("greedy tree cost: {}", extraction.tree_cost(&egraph));
    Ok(())
}
