//! Greedy extraction under the memory limit, with actual heap counting ([`CountingAllocator`]
//! installed, as in the command-line tool). A separate test binary with a single test, because
//! the counter sees every allocation of the process.

use egraph_tw_extraction::greedy::{Limit, greedy_dag_until};
use egraph_tw_extraction::memory::{self, CountingAllocator};
use egraph_tw_extraction::{
    EGraph, EGraphBuilder, GreedyInput, GreedyStatus, SolveOptions, Status, solve,
};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// E-class `i` holds a leaf of cost `100 i` and, for `i > 1`, an e-node of cost 10 over
/// e-classes `i - 1` and `i - 2`: greedy's derivation sets grow to all `len` e-classes.
fn ladder(len: usize) -> EGraph {
    let mut b = EGraphBuilder::new();
    for i in (0..len).rev() {
        let class = format!("class{i}");
        b.add_node(
            format!("leaf{i}"),
            "leaf",
            &class,
            100.0 * i as f64,
            Vec::<String>::new(),
        );
        if i > 1 {
            b.add_node(
                format!("pair{i}"),
                "pair",
                &class,
                10.0,
                [format!("leaf{}", i - 1), format!("leaf{}", i - 2)],
            );
        }
    }
    b.add_root(format!("class{}", len - 1));
    b.build().unwrap()
}

#[test]
fn greedy_stops_at_the_memory_limit() {
    let eg = ladder(3000);
    let limit = memory::live_bytes().expect("the counting allocator is installed") + (8 << 20);
    memory::reset_peak();
    let result = greedy_dag_until(&eg, None, Some(limit));
    assert_eq!(result, Err(Limit::Memory));
    let peak = memory::peak_bytes().unwrap();
    assert!(
        peak <= limit + (1 << 20),
        "peak heap {peak} with a limit of {limit}"
    );

    // In the pipeline, greedy on the input e-graph stops the same way (it needs about 20 MiB
    // here) and the DP runs without a bound, under the same limit.
    let options = SolveOptions {
        memory_limit: Some(memory::live_bytes().unwrap() + (16 << 20)),
        greedy_on: GreedyInput::Original,
        prune_min_width: None,
        ..SolveOptions::default()
    };
    let sol = solve(&eg, &options).unwrap();
    assert_eq!(sol.stats.greedy, GreedyStatus::Memory);
    assert!(sol.greedy.is_none() && sol.stats.pruning_bound.is_none());
    assert_eq!(sol.status, Status::Optimal);
    assert_eq!(sol.dag_cost, Some(30080.0));
}
