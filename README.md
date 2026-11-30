# Treewidth-based extraction for e-graphs

This repository contains code for optimal e-graph extraction by dynamic programming over tree decompositions. It implements the algorithm described in
*E-Graphs as Circuits, and Optimal Extraction via
Treewidth* by Glenn Sun, Yihong Zhang, and Haobin Ni. For more details, see [arXiv:2408.17042](https://arxiv.org/abs/2408.17042). The code found here is a modernized version of the original implementation from [another repository](https://github.com/glenn-sun/egg-extraction-gym/tree/glenn-treewidth), implementing the same algorithm but with slightly optimized data structures, UX improvements, and other minor changes.

This work was supported by NSF grants CCF-1836724, CCF-2006359, CNS-2232339, and CCF-2312195. 

*This repository contains code written by generative AI. Authors retain full responsibility over code and text.*

## Usage

### Installation

To install, have Rust 1.88 or newer and run the following commands.

```sh
git clone https://github.com/glenn-sun/egraph-tw-extraction
cd egraph-tw-extraction
cargo build --release          # binary: target/release/egraph-tw-extraction
```

To test that it is installed correctly, clone [extraction-gym](https://github.com/egraphs-good/extraction-gym) to obtain sample instances and test as follows.

```sh
git clone https://github.com/egraphs-good/extraction-gym
cargo test
```

### CLI Usage

The extractor accepts input e-graphs in the [JSON format](https://github.com/egraphs-good/egraph-serialize) used by [extraction-gym](https://github.com/egraphs-good/extraction-gym). For example, with extraction-gym cloned as above, run the following command.

```sh
target/release/egraph-tw-extraction extraction-gym/data/dummy_examples/choice.json --out result.json --stats stats.json
```

Consider using `--timeout` and `--memory-limit` in order to prevent the extractor from using too many system resources on large instances. Because the algorithm uses space that is exponential in treewidth, large instances can easily exceed your system's RAM capacity. For additional command line options, see `--help`. 

### Library Usage

For use as a Rust library, add the following lines to your `Cargo.toml`. 

```toml
[dependencies]
egraph-tw-extraction = { git = "https://github.com/glenn-sun/egraph-tw-extraction" }
```

Below is a sample usage of the extractor as a library. `SolveOptions` has the same available options as the command line, excluding file output/export/read options. 

```rust
use egraph_tw_extraction::{EGraph, SolveOptions, Status, solve};

fn main() -> egraph_tw_extraction::Result<()> {
    let egraph = EGraph::from_path("egraph.json")?;
    let solution = solve(&egraph, &SolveOptions::default())?;
    match solution.status {
        Status::Optimal => {
            let extraction = solution.extraction.unwrap();
            println!("optimal DAG cost {}", extraction.dag_cost(&egraph));
        }
        other => println!("not solved: {other}"),
    }
    Ok(())
}
```

### Export options

Our extractor first performs simplification before running treewidth-based extraction. You can export the simplified problem in order to use other solvers. We support export as an e-graph in the same JSON format as the input (`export::write_egraph`, `--write-egraph`), as an integer linear program
in CPLEX LP format (`export::write_lp`, `--write-lp`), or as a weighted MaxSAT problem in WCNF format (`export::write_wcnf`, `--write-wcnf`). 

After solving a simplified problem with an external solver, the variables/classes in the solution may not match the original instance. The mapping is provided in the exported instances, and we provide the ability to map an external solution back to the original input space (`export::read_*`, `--read-*`).

## Repository layout

```text
src/lib.rs           crate root
src/solve.rs         the whole pipeline, from e-graph to extraction
src/egraph.rs        e-graphs and extractions: loading, validity, DAG and tree cost
src/circuit.rs       circuits of AND gates, OR gates and variables
src/convert.rs       e-graph to circuit
src/simplify/        the seven simplification rules
src/scc.rs           strongly connected components of a circuit
src/decompose/       tree decompositions, and the PACE file formats
src/nice.rs          nice tree decompositions
src/dp/              the main dynamic program
src/greedy.rs        greedy extraction, for the pruning bound and the fallback
src/extract.rs       selected e-nodes to extraction
src/export/          export of the simplified problem, and mapping solutions back
src/memory.rs        heap measurement, for the memory limit
src/error.rs         error types
src/brute_force.rs   exhaustive solvers, for testing
src/generate.rs      random e-graphs, for testing
src/bin/main.rs      the command-line tool
tests/               integration tests
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
