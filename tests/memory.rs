//! The memory limit with actual heap counting ([`CountingAllocator`] installed, as in the
//! command-line tool). This is a separate test binary with a single test, because the counter
//! sees every allocation of the process, including those of tests running in parallel.

use std::sync::Arc;

use egraph_tw_extraction::decompose::{Decomposer, TreeDecomposition, UndirectedGraph};
use egraph_tw_extraction::dp::Limit;
use egraph_tw_extraction::generate::{GeneratorConfig, random_egraph};
use egraph_tw_extraction::memory::{self, CountingAllocator};
use egraph_tw_extraction::{
    Conversion, DecomposerChoice, EGraph, SimplifyOptions, SolveOptions, Status, solve,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Every vertex in one bag: the DP's tables then grow like `2^k` along the insert chain.
struct SingleBag;

impl Decomposer for SingleBag {
    fn name(&self) -> &'static str {
        "single-bag"
    }

    fn decompose(
        &self,
        graph: &UndirectedGraph,
    ) -> egraph_tw_extraction::Result<TreeDecomposition> {
        Ok(TreeDecomposition::single_bag(graph))
    }
}

/// A random e-graph whose raw circuit has between 50 and 64 vertices.
fn wide_egraph() -> EGraph {
    for seed in 0.. {
        let config = GeneratorConfig {
            num_classes: 8,
            max_nodes_per_class: 4,
            max_children: 2,
            ..GeneratorConfig::default()
        };
        let eg = random_egraph(&config, seed);
        let n = Conversion::new(&eg).circuit.num_vertices();
        if (50..=64).contains(&n) {
            return eg;
        }
    }
    unreachable!()
}

#[test]
fn memory_limit_holds_against_the_real_heap() {
    assert!(
        memory::live_bytes().is_some(),
        "the counting allocator is installed"
    );
    let eg = wide_egraph();
    let base = SolveOptions {
        simplify: SimplifyOptions::none(),
        decomposer: DecomposerChoice::Custom(Arc::new(SingleBag)),
        prune: false,
        ..SolveOptions::default()
    };
    for limit_mb in [1usize, 16, 64] {
        let limit = limit_mb << 20;
        memory::reset_peak();
        let sol = solve(
            &eg,
            &SolveOptions {
                memory_limit: Some(limit),
                ..base.clone()
            },
        )
        .unwrap();
        let peak = memory::peak_bytes().unwrap();
        eprintln!("limit {limit}: {}, peak heap {peak}", sol.status);
        match sol.status {
            Status::OutOfMemory => {
                assert_eq!(sol.stats.dp_limit, Some(Limit::Memory));
                assert!(sol.extraction.is_none());
                assert!(sol.stats.dp.as_ref().unwrap().peak_heap_bytes.is_some());
            }
            // A cap large enough to finish is fine too, as long as it was respected.
            Status::Optimal => {}
            s => panic!("unexpected status {s}"),
        }
        // The process heap never went (much) past the cap: allocations are checked before
        // they are made, and between checks only a bounded number of states is added.
        assert!(
            peak <= limit + limit / 8 + (1 << 20),
            "peak heap {peak} bytes with a limit of {limit}"
        );
    }
    // The 1 MiB cap is below what the single bag needs.
    let sol = solve(
        &eg,
        &SolveOptions {
            memory_limit: Some(1 << 20),
            ..base
        },
    )
    .unwrap();
    assert_eq!(sol.status, Status::OutOfMemory);
}
