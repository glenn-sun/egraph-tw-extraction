//! The `goatd` backend.

use std::time::{Duration, Instant};

use goatd::portfolio::{self, PortfolioConfig};

use super::{DecomposeError, Decomposer, TreeDecomposition, UndirectedGraph, finish};
use crate::error::Result;

/// How long the [`Goatd`] portfolio may run, and on which clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoatdBudget {
    /// No clock: goatd's schedule bounded by a count of candidates (at most 100 sampled
    /// restarts, no FlowCutter candidate). Deterministic, but its running time grows with the
    /// graph and is not bounded in advance.
    Count,
    /// A budget measured in charged graph work rather than wall time (goatd's `meter`): the
    /// full budgeted schedule, including the trailing FlowCutter candidate, runs until the
    /// work equivalent of this duration has been spent (goatd calibrates about 775,000 work
    /// units per millisecond). The portfolio stops starting candidates at half the budget and
    /// ends at the full budget.
    ///
    /// The same graph, seed and budget always give the same decomposition, independent of
    /// machine load. The one exception is a wall-clock safety limit inside the vendored
    /// FlowCutter code, equal to the budget, which could fire first on a machine much slower
    /// than goatd's calibration.
    Work(Duration),
    /// A wall-clock budget, with the same schedule as [`GoatdBudget::Work`]. Not
    /// deterministic: the result depends on machine speed and load.
    WallClock(Duration),
}

/// The `goatd` portfolio: greedy elimination orders, nested dissection and FlowCutter under one
/// budget, keeping the narrowest decomposition (ties broken by total bag size).
///
/// The default is seed 0 and a work budget of one second ([`GoatdBudget::Work`]), which is
/// deterministic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Goatd {
    /// The seed of the portfolio's randomized orders.
    pub seed: u64,
    /// The budget and its clock.
    pub budget: GoatdBudget,
}

impl Default for Goatd {
    fn default() -> Self {
        Self {
            seed: 0,
            budget: GoatdBudget::Work(Duration::from_secs(1)),
        }
    }
}

impl Goatd {
    const NAME: &'static str = "goatd";

    /// The default configuration with a different budget.
    pub fn with_budget(budget: GoatdBudget) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    fn config(budget: Duration) -> PortfolioConfig {
        PortfolioConfig::standard_with_budget(budget / 2).with_hard_budget(budget)
    }
}

impl Decomposer for Goatd {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn decompose(&self, graph: &UndirectedGraph) -> Result<TreeDecomposition> {
        let n = graph.num_vertices();
        if n == 0 {
            return Ok(TreeDecomposition::new(Vec::new(), Vec::new()));
        }
        let backend_error = |e: goatd::Error| DecomposeError::Backend {
            backend: Self::NAME,
            message: e.to_string(),
        };
        // `UndirectedGraph::new` guarantees that `n` fits in u32.
        let g = goatd::Graph::try_new(n as u32, graph.edges()).map_err(backend_error)?;
        let weights = vec![1u32; n];
        let td = match self.budget {
            GoatdBudget::Count => {
                portfolio::decompose(&g, &weights, self.seed, PortfolioConfig::standard())
            }
            GoatdBudget::Work(budget) => {
                if budget.is_zero() {
                    return Err(zero_budget());
                }
                let _meter = goatd::meter::arm(Instant::now());
                portfolio::decompose(&g, &weights, self.seed, Self::config(budget))
            }
            GoatdBudget::WallClock(budget) => {
                if budget.is_zero() {
                    return Err(zero_budget());
                }
                portfolio::decompose(&g, &weights, self.seed, Self::config(budget))
            }
        }
        .map_err(backend_error)?;
        let bags = td.bags().iter().map(|b| b.vertices().to_vec()).collect();
        let edges = td.tree_edges().collect();
        finish(Self::NAME, TreeDecomposition::new(bags, edges), graph)
    }
}

fn zero_budget() -> crate::Error {
    DecomposeError::Backend {
        backend: Goatd::NAME,
        message: "the budget must be positive".into(),
    }
    .into()
}
