//! The dynamic program over a nice tree decomposition.
//!
//! [`solve`] computes a minimum-cost *relaxed evaluation* of a circuit: a set `T` of true
//! vertices that contains the root, contains all inputs of every AND gate in `T` and some input
//! of every OR gate in `T`, and induces an acyclic subgraph (self-loops count as cycles). The
//! design, the invariant of the tables and the correctness proof are in `docs/dp.md`; this
//! module follows it section by section:
//!
//! - **Summary** (§3). A table entry is keyed by the summary of a partial evaluation at its
//!   bag: `eval` (the true bag vertices), `known` (the true bag OR gates that already have a
//!   true processed input) and reachability rows between true bag vertices of the same
//!   nontrivial SCC. All three are `u64` masks over the colours of
//!   [`NiceTreeDecomposition::bit_colouring`], so bags have at most 64 vertices.
//! - **Costs** (§4). A variable's cost is charged once, at its forget bag.
//! - **Transitions** (§5). Leaf, insert (with the AND, self-loop and cycle checks), forget
//!   (with the OR check) and join (union of `known`, transitive closure of the rows).
//! - **Tables** (§7.2). Each bag's table is built in an `FxHashMap` and then stored as a
//!   vector sorted by summary; a child's table is dropped as soon as its parent's is complete.
//! - **Back-pointers** (§7.1). Surviving entries get a record in an append-only arena, in
//!   canonical key order; the arena is compacted when most of it has become unreachable. The
//!   optimal evaluation is reconstructed with an explicit stack, without recursion.
//! - **Determinism** (§7.4). Among candidates of exactly equal cost, the one with the smallest
//!   back-pointer ids wins, and ids are assigned in key order, so the result does not depend on
//!   hash-map iteration order or the platform.
//! - **Pruning** (§7.3). Given an upper bound `B` (see [`pruning_bound`]), a candidate whose
//!   represented evaluation already costs more than `B` is dropped.
//! - **Limits** (§7.5). A deadline, a work limit and a memory cap (checked against the real
//!   heap when [`CountingAllocator`](crate::memory::CountingAllocator) is installed, and before
//!   every large allocation) stop the DP cleanly with [`DpOutcome::Incomplete`].
//!
//! In `allow_cycles` mode (§1.8 and §5.6) there are no rows and self-loops are allowed: the
//! result is then a minimum-cost set closed under the AND and OR conditions, cycles permitted.
//!
//! With [`Reachability::Order`] (`docs/dp-order.md`), the rows encode a strict linear order
//! of the true bag vertices of each nontrivial SCC instead of their reachability: the row of
//! `x` is the mask of the same-SCC true bag vertices after `x`. Inserting a true cyclic vertex
//! emits one candidate per admissible slot between its true in- and out-neighbours (§4.2),
//! forget is unchanged (§4.3), and a join pairs only entries with equal `eval` and equal rows,
//! with no transitive closure (§4.4). Everything else is shared with the reach modes.

mod arena;
mod state;

use std::time::{Duration, Instant};

use rustc_hash::FxHashMap;
use serde::Serialize;

use self::arena::{Arena, ArenaFull, Record};
use self::state::{
    INLINE_ROWS, Rows, Slots, State, bits, close_transitively, insert_in_order, rank,
};
use crate::circuit::{Circuit, Gate, VertexId};
use crate::error::{Error, Result};
use crate::memory::live_bytes;
use crate::nice::{BagKind, Colouring, MAX_BAG_SIZE, MAX_WIDTH, NiceTreeDecomposition};
use crate::scc::Sccs;

/// Relative tolerance of [`pruning_bound`].
pub const PRUNING_RELATIVE_TOLERANCE: f64 = 1e-6;

/// Absolute tolerance of [`pruning_bound`].
pub const PRUNING_ABSOLUTE_TOLERANCE: f64 = 1e-9;

/// The pruning bound to use with an upper bound `upper` on the optimum, typically the DAG cost
/// of a greedy extraction: `upper * (1 + 1e-6) + 1e-9`.
///
/// The tolerance only absorbs floating-point rounding. The same costs are summed in different
/// orders by the DP (in bag order), by the extraction's [`dag_cost`](crate::Extraction::dag_cost)
/// (in class order), and by the simplifier when collect variables merges variables, so the
/// DP's value of the optimal solution can exceed the greedy cost of the same set of e-nodes
/// by a few ulps. Pruning with the bare greedy cost could then discard an optimal solution
/// that ties with greedy. A larger tolerance only weakens pruning, never correctness.
pub fn pruning_bound(upper: f64) -> f64 {
    upper * (1.0 + PRUNING_RELATIVE_TOLERANCE) + PRUNING_ABSOLUTE_TOLERANCE
}

/// The default memory limit of the DP: 4 GiB (on 32-bit targets, whose address space is at
/// most 4 GiB anyway, `usize::MAX`).
pub const DEFAULT_MEMORY_LIMIT: usize = if usize::BITS >= 64 {
    // Lossless: `usize` has at least 64 bits here.
    (4u64 << 30) as usize
} else {
    usize::MAX
};

/// How the DP's summary ensures acyclicity: which pairs of true bag vertices it tracks
/// reachability between (`docs/dp.md` §3), or a linear order of them (`docs/dp-order.md`).
///
/// All settings give the same optimum (possibly with a different optimal extraction).
/// [`Scc`](Self::Scc) is never slower than [`All`](Self::All), and usually much faster;
/// [`All`](Self::All) exists for comparison with the summary of the 2024 preprint. Whether
/// [`Order`](Self::Order) or [`Scc`](Self::Scc) has smaller tables depends on the instance
/// (`docs/dp-order.md` §6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Reachability {
    /// Only between vertices of the same nontrivial SCC, along edges inside it (the default).
    /// Any path between two vertices of one SCC stays inside it, so no cycle is missed.
    #[default]
    Scc,
    /// Between all true bag vertices, along all edges (the summary of the 2024 preprint).
    /// Implemented by treating the whole circuit as a single nontrivial SCC, for which the
    /// argument of `docs/dp.md` holds unchanged.
    All,
    /// No reachability: a strict linear order of the true bag vertices of each nontrivial SCC,
    /// consistent with some topological order of the true vertices below the bag (the
    /// technique of Bonamy et al., WG 2018; `docs/dp-order.md`). Same SCCs as
    /// [`Scc`](Self::Scc); at most `2^O(w log w)` states per bag instead of `2^O(w^2)`.
    Order,
}

/// Options of [`solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct DpOptions {
    /// Allow cycles: drop the acyclicity requirement (`docs/dp.md` §1.8).
    pub allow_cycles: bool,
    /// Which reachability (or order) the summary tracks (irrelevant with `allow_cycles`).
    pub reachability: Reachability,
    /// The pruning bound: candidates whose represented evaluation costs more than this are
    /// dropped. It must be at least the optimum (or `None` for no pruning); see
    /// [`pruning_bound`].
    pub bound: Option<f64>,
    /// Stop with [`Limit::Deadline`] once this instant has passed. Checked before every bag,
    /// before sorting a completed table, and every 1024 candidates (see
    /// [`DpStats::candidates`]).
    pub deadline: Option<Instant>,
    /// Stop with [`Limit::Work`] after this many candidates (a deterministic measure of work,
    /// unlike the deadline).
    pub max_candidates: Option<u64>,
    /// Stop with [`Limit::Memory`] before memory use would exceed this many bytes (`None`: no
    /// limit). With [`CountingAllocator`](crate::memory::CountingAllocator) installed as the
    /// global allocator, this is the whole process's live heap, checked every 1024 candidates
    /// and before every large allocation of the DP. Otherwise it is the DP's estimate of its
    /// tables and arena ([`DpStats::peak_bytes`]), which is deterministic but approximate.
    pub memory_limit: Option<usize>,
}

impl Default for DpOptions {
    /// Acyclic, SCC reachability, no pruning, no deadline or work limit, a memory limit of
    /// [`DEFAULT_MEMORY_LIMIT`].
    fn default() -> Self {
        Self {
            allow_cycles: false,
            reachability: Reachability::Scc,
            bound: None,
            deadline: None,
            max_candidates: None,
            memory_limit: Some(DEFAULT_MEMORY_LIMIT),
        }
    }
}

/// A limit that stopped the DP before it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Limit {
    /// [`DpOptions::deadline`] passed.
    Deadline,
    /// [`DpOptions::memory_limit`] was exceeded.
    Memory,
    /// The back-pointer arena ran out of 32-bit ids.
    ArenaFull,
    /// [`DpOptions::max_candidates`] was exceeded.
    Work,
}

/// What [`solve`] found.
#[derive(Clone, Debug, PartialEq)]
pub enum DpOutcome {
    /// An optimal relaxed evaluation.
    Optimal {
        /// Its cost, the sum of the costs of its true variables, summed in the DP's order.
        cost: f64,
        /// Its true vertices, sorted.
        true_vertices: Vec<VertexId>,
    },
    /// The circuit has no relaxed evaluation of cost at most the pruning bound (or none at all
    /// without a bound).
    NoSolution,
    /// The DP stopped at a limit; nothing is known about the optimum.
    Incomplete(Limit),
}

/// Statistics of a [`solve`] run. Everything except `time` is deterministic.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct DpStats {
    /// Number of bags processed.
    pub bags: usize,
    /// The largest number of entries of a completed table.
    pub max_states: usize,
    /// The total number of entries over all completed tables.
    pub total_states: u64,
    /// The number of entries of every completed table, in bag (post-) order.
    pub bag_states: Vec<usize>,
    /// The number of candidates generated, including those rejected by a check or pruned: two
    /// per child entry at an insert bag (one for the root), one per child entry at a forget
    /// bag, one per pair of entries with equal `eval` at a join bag. With
    /// [`Reachability::Order`], an insert bag also counts one for each admissible slot after
    /// the first, and a join bag only pairs with equal `eval` *and* equal rows (the only pairs
    /// it generates). The counts of different modes therefore measure different work.
    pub candidates: u64,
    /// The largest number of records the back-pointer arena held at once.
    pub peak_arena_records: usize,
    /// How many times the arena was compacted.
    pub arena_compactions: usize,
    /// The peak of the DP's estimate of its memory (tables and arena) in bytes, as seen at the
    /// limit checks. Deterministic.
    pub peak_bytes: usize,
    /// The peak live heap of the process seen at the limit checks, if
    /// [`CountingAllocator`](crate::memory::CountingAllocator) is installed. Not
    /// deterministic in general (it includes everything else the process allocates).
    pub peak_heap_bytes: Option<usize>,
    /// Wall-clock time, serialized as seconds.
    #[serde(rename = "seconds", serialize_with = "serialize_seconds")]
    pub time: Duration,
}

fn serialize_seconds<S: serde::Serializer>(
    d: &Duration,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    serializer.serialize_f64(d.as_secs_f64())
}

/// The result of [`solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct DpResult {
    /// What was found.
    pub outcome: DpOutcome,
    /// Statistics.
    pub stats: DpStats,
}

/// Runs the dynamic program.
///
/// The inputs must belong together: `circuit` is compacted (dense vertex ids), `sccs` are its
/// strongly connected components, `nice` is a nice tree decomposition of
/// [`UndirectedGraph::from_circuit(circuit)`](crate::UndirectedGraph::from_circuit) rooted at
/// the circuit's root (see [`NiceTreeDecomposition::new`]), and `colouring` is its
/// [`colouring`](NiceTreeDecomposition::colouring). The returned evaluation is checked
/// independently (it must be a relaxed evaluation of `circuit` with the reported cost) before
/// it is returned.
///
/// # Errors
/// - [`Error::WidthTooLarge`] if a bag has more than 64 vertices.
/// - [`Error::Internal`] if the inputs do not fit together or a consistency check fails.
pub fn solve(
    circuit: &Circuit,
    sccs: &Sccs,
    nice: &NiceTreeDecomposition,
    colouring: &Colouring,
    options: &DpOptions,
) -> Result<DpResult> {
    Ok(solve_impl(circuit, sccs, nice, colouring, options, false)?.0)
}

/// One entry of a completed table, as recorded by [`solve_recording_tables`].
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct TableEntry {
    /// The true bag vertices, as a mask over colours.
    pub eval: u64,
    /// The true bag OR gates with a true processed input.
    pub known: u64,
    /// One row per true cyclic bag vertex, in colour order (`docs/dp.md` §3.3; with
    /// [`Reachability::Order`], `docs/dp-order.md` §2.2).
    pub rows: Vec<u64>,
    /// The cost of the true forgotten variables.
    pub cost: f64,
}

/// [`solve`], also returning the entries of every completed table, in bag order, each table
/// sorted by key. For tests that compare the tables of different modes; it keeps every table
/// in memory.
///
/// # Errors
/// As for [`solve`].
#[doc(hidden)]
pub fn solve_recording_tables(
    circuit: &Circuit,
    sccs: &Sccs,
    nice: &NiceTreeDecomposition,
    colouring: &Colouring,
    options: &DpOptions,
) -> Result<(DpResult, Vec<Vec<TableEntry>>)> {
    solve_impl(circuit, sccs, nice, colouring, options, true)
}

fn solve_impl(
    circuit: &Circuit,
    sccs: &Sccs,
    nice: &NiceTreeDecomposition,
    colouring: &Colouring,
    options: &DpOptions,
    record: bool,
) -> Result<(DpResult, Vec<Vec<TableEntry>>)> {
    let start = Instant::now();
    let n = circuit.num_vertices();
    if circuit.id_bound() != n {
        return Err(Error::Internal(
            "the DP needs a compacted circuit (dense vertex ids)".into(),
        ));
    }
    if nice.num_vertices() != n || colouring.colours().len() != n {
        return Err(Error::Internal(format!(
            "the decomposition has {} vertices and the colouring {}, but the circuit has {n}",
            nice.num_vertices(),
            colouring.colours().len()
        )));
    }
    if nice.root_vertex() != circuit.root().0 {
        return Err(Error::Internal(
            "the decomposition is not rooted at the circuit's root".into(),
        ));
    }
    if nice.max_bag_size() > MAX_BAG_SIZE || colouring.max_colours() > MAX_BAG_SIZE {
        return Err(Error::WidthTooLarge {
            width: nice.width(),
            max_width: MAX_WIDTH,
        });
    }

    let mut dp = Dp::new(circuit, sccs, nice, colouring, options);
    if record {
        dp.recorded = Some(Vec::new());
    }
    let outcome = match dp.run() {
        Ok(()) => dp.result()?,
        Err(Stop::Limit(limit)) => DpOutcome::Incomplete(limit),
    };
    let mut stats = dp.stats;
    stats.peak_arena_records = dp.arena.peak();
    stats.arena_compactions = dp.arena.compactions();
    stats.time = start.elapsed();
    Ok((DpResult { outcome, stats }, dp.recorded.unwrap_or_default()))
}

/// Static data of a circuit vertex, gathered once.
#[derive(Clone, Copy, Debug)]
struct VertexInfo {
    gate: Gate,
    cost: f64,
    /// Bit position in bag masks.
    colour: u32,
    /// Its SCC (0 for every vertex with [`Reachability::All`]).
    scc: u32,
    /// In an SCC of at least two vertices (every vertex with [`Reachability::All`]): its
    /// reachability is tracked.
    cyclic: bool,
    self_loop: bool,
}

/// A completed table entry.
#[derive(Clone, Debug)]
struct Entry {
    state: State,
    /// The cost of the true forgotten variables.
    cost: f64,
    /// The record id of the back-pointer.
    id: u32,
}

/// A completed table: entries sorted by state, so grouped by `eval`.
struct Table {
    entries: Vec<Entry>,
    /// The estimated bytes of `entries`.
    bytes: usize,
}

/// The back-pointer of a candidate, before it is committed to the arena.
#[derive(Clone, Copy, Debug)]
enum Back {
    Leaf,
    Insert { child: u32, value: bool },
    Forget { child: u32 },
    Join { left: u32, right: u32 },
}

impl Back {
    /// The canonical tie key of `docs/dp.md` §7.4: among candidates of equal cost for the same
    /// summary, the smallest key wins. All candidates of one table have the same variant.
    #[inline]
    fn tie(self) -> u64 {
        match self {
            Back::Leaf => 0,
            Back::Insert { child, value } => (u64::from(child) << 1) | u64::from(value),
            Back::Forget { child } => u64::from(child),
            Back::Join { left, right } => (u64::from(left) << 32) | u64::from(right),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    cost: f64,
    back: Back,
}

/// Why the DP stopped early.
enum Stop {
    Limit(Limit),
}

impl From<ArenaFull> for Stop {
    fn from(_: ArenaFull) -> Self {
        Stop::Limit(Limit::ArenaFull)
    }
}

/// Candidates between two limit checks.
const CHECK_INTERVAL: u64 = 1 << 10;

/// Compact the arena when it holds more than this many records, more than
/// [`COMPACT_RATIO`] times the number of live table entries, and more than twice as many
/// records as were left by the previous compaction. The last condition makes compaction cost
/// amortized constant time per record even when most records stay reachable.
const COMPACT_MIN_RECORDS: usize = 1 << 20;
const COMPACT_RATIO: usize = 4;

/// Estimated bytes per entry of a table under construction: the key and value, one control
/// byte, and the slack of a hash table at its maximum load factor of 7/8.
const BUILD_ENTRY_BYTES: usize =
    (std::mem::size_of::<State>() + std::mem::size_of::<Candidate>() + 1) * 8 / 7;

/// The table under construction for one bag.
struct Builder {
    map: FxHashMap<State, Candidate>,
    /// Heap bytes owned by the keys of `map`.
    heap_bytes: usize,
}

impl Builder {
    fn new() -> Self {
        Self {
            map: FxHashMap::default(),
            heap_bytes: 0,
        }
    }

    fn bytes(&self) -> usize {
        self.map.capacity() * BUILD_ENTRY_BYTES + self.heap_bytes
    }

    /// Adds a candidate: kept if its summary is new, or if it is cheaper than the stored one
    /// (or equally cheap with a smaller tie key).
    #[inline]
    fn offer(&mut self, state: State, cost: f64, back: Back) {
        use std::collections::hash_map::Entry as MapEntry;
        match self.map.entry(state) {
            MapEntry::Occupied(mut e) => {
                let c = e.get_mut();
                if cost < c.cost || (cost == c.cost && back.tie() < c.back.tie()) {
                    *c = Candidate { cost, back };
                }
            }
            MapEntry::Vacant(e) => {
                self.heap_bytes += e.key().heap_bytes();
                e.insert(Candidate { cost, back });
            }
        }
    }
}

/// The masks and flags of the bag being processed (`docs/dp.md` §3.3), computed from the
/// child's vertex set `X_c` when the bag is processed rather than stored for every bag.
#[derive(Clone, Copy, Debug, Default)]
struct BagMasks {
    /// The inputs and outputs of the inserted vertex in `X_c`.
    inputs: u64,
    outputs: u64,
    and: u64,
    or: u64,
    /// The vertices of `X_c` in nontrivial SCCs.
    cyclic: u64,
    /// The vertices of `X_c` in the inserted vertex's SCC, if that SCC is nontrivial.
    same: u64,
    /// The variables of `X_c`.
    variables: u64,
}

struct Dp<'a> {
    circuit: &'a Circuit,
    nice: &'a NiceTreeDecomposition,
    info: Vec<VertexInfo>,
    allow_cycles: bool,
    /// [`Reachability::Order`] without `allow_cycles`: the rows are linear orders.
    order: bool,
    bound: f64,
    deadline: Option<Instant>,
    memory_limit: usize,
    arena: Arena,
    /// Completed tables of bags whose parent has not been processed yet.
    stack: Vec<Table>,
    /// Bytes of the tables on `stack` plus the child tables of the bag being processed.
    table_bytes: usize,
    /// Entries of the tables on `stack`.
    live_entries: usize,
    /// Records left by the last arena compaction.
    compacted_size: usize,
    /// Stop with [`Limit::Work`] after this many candidates.
    max_candidates: u64,
    /// Cost of each colour's variable in the current bag (0 for gates).
    colour_cost: [f64; 64],
    stats: DpStats,
    /// Every completed table, if recording (see [`solve_recording_tables`]).
    recorded: Option<Vec<Vec<TableEntry>>>,
    /// A buffer of the order-mode join.
    join_scratch: Vec<u32>,
}

impl<'a> Dp<'a> {
    fn new(
        circuit: &'a Circuit,
        sccs: &Sccs,
        nice: &'a NiceTreeDecomposition,
        colouring: &Colouring,
        options: &DpOptions,
    ) -> Self {
        let all = options.reachability == Reachability::All;
        let info = circuit
            .vertices()
            .map(|v| {
                let scc = sccs.component(v);
                VertexInfo {
                    gate: circuit.gate(v),
                    cost: circuit.cost(v),
                    colour: colouring.colour(v.0),
                    // With `Reachability::All`, the whole circuit acts as one nontrivial SCC.
                    scc: if all { 0 } else { scc.0 },
                    cyclic: all || sccs.is_nontrivial(scc),
                    self_loop: circuit.has_self_loop(v),
                }
            })
            .collect();
        Self {
            circuit,
            nice,
            info,
            allow_cycles: options.allow_cycles,
            order: !options.allow_cycles && options.reachability == Reachability::Order,
            bound: options.bound.unwrap_or(f64::INFINITY),
            deadline: options.deadline,
            memory_limit: options.memory_limit.unwrap_or(usize::MAX),
            arena: Arena::default(),
            stack: Vec::new(),
            table_bytes: 0,
            live_entries: 0,
            compacted_size: 0,
            max_candidates: options.max_candidates.unwrap_or(u64::MAX),
            colour_cost: [0.0; 64],
            stats: DpStats::default(),
            recorded: None,
            join_scratch: Vec::new(),
        }
    }

    #[inline]
    fn bit(&self, v: u32) -> u64 {
        1u64 << self.info[v as usize].colour
    }

    /// Checks the deadline and the memory cap. `building` is the estimated size of the table
    /// under construction and `pending` the size of an allocation about to be made.
    ///
    /// With [`CountingAllocator`](crate::memory::CountingAllocator) installed, the cap is
    /// checked against the process's actual live heap; otherwise against the DP's estimate.
    fn check_limits(&mut self, building: usize, pending: usize) -> Result<(), Stop> {
        let estimate = self.table_bytes + self.arena.bytes() + building;
        self.stats.peak_bytes = self.stats.peak_bytes.max(estimate);
        let bytes = match live_bytes() {
            Some(live) => {
                let peak = self.stats.peak_heap_bytes.get_or_insert(0);
                *peak = (*peak).max(live);
                live
            }
            None => estimate,
        };
        if bytes.saturating_add(pending) > self.memory_limit {
            return Err(Stop::Limit(Limit::Memory));
        }
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Stop::Limit(Limit::Deadline));
        }
        Ok(())
    }

    /// Counts a candidate and checks the limits every [`CHECK_INTERVAL`] candidates, and
    /// before the table under construction grows (a hash-table resize briefly holds the old
    /// and the new storage, which can be a large allocation).
    #[inline]
    fn tick(&mut self, builder: &Builder) -> Result<(), Stop> {
        self.stats.candidates += 1;
        if builder.map.len() == builder.map.capacity() {
            let growth = 2 * builder.map.capacity().max(4) * BUILD_ENTRY_BYTES;
            self.check_limits(builder.bytes(), growth)?;
        } else if self.stats.candidates.is_multiple_of(CHECK_INTERVAL) {
            self.check_limits(builder.bytes(), 0)?;
        }
        if self.stats.candidates > self.max_candidates {
            return Err(Stop::Limit(Limit::Work));
        }
        Ok(())
    }

    fn pop_table(&mut self) -> Table {
        let t = self.stack.pop().expect("a child table is on the stack");
        self.live_entries -= t.entries.len();
        // The child's bytes stay in `table_bytes` until the parent is complete.
        t
    }

    /// Turns a builder into a completed table, committing back-pointers to the arena in key
    /// order, and pushes it. `released` are the bytes of the child tables, now dropped.
    fn push_table(&mut self, builder: Builder, released: usize) -> Result<(), Stop> {
        let n = builder.map.len();
        // The entries, their back-pointers, and possibly a larger arena are allocated while
        // the hash table is still alive, and sorting a large table takes a while: check first.
        let pending = n * (std::mem::size_of::<Entry>() + std::mem::size_of::<Back>())
            + self.arena.growth_bytes(n);
        self.check_limits(builder.bytes(), pending)?;
        // While sorting, an entry's `id` is the index of its back-pointer in `backs`.
        let mut backs: Vec<Back> = Vec::with_capacity(n);
        let mut entries: Vec<Entry> = Vec::with_capacity(n);
        let mut bytes = n * std::mem::size_of::<Entry>();
        for (state, c) in builder.map {
            bytes += state.heap_bytes();
            entries.push(Entry {
                state,
                cost: c.cost,
                id: backs.len() as u32,
            });
            backs.push(c.back);
        }
        entries.sort_unstable_by(|a, b| a.state.cmp(&b.state));
        self.arena.reserve(n);
        for e in &mut entries {
            e.id = match backs[e.id as usize] {
                Back::Leaf => self.arena.push(Record::Leaf)?,
                Back::Insert { child, value } => {
                    self.arena.push(Record::Insert { child, value })?
                }
                Back::Forget { child } => child,
                Back::Join { left, right } => self.arena.push(Record::Join { left, right })?,
            };
        }
        drop(backs);
        self.table_bytes = self.table_bytes - released + bytes;
        self.stats.max_states = self.stats.max_states.max(entries.len());
        self.stats.total_states += entries.len() as u64;
        self.stats.bag_states.push(entries.len());
        if let Some(recorded) = &mut self.recorded {
            recorded.push(
                entries
                    .iter()
                    .map(|e| TableEntry {
                        eval: e.state.eval,
                        known: e.state.known,
                        rows: e.state.rows.to_vec(),
                        cost: e.cost,
                    })
                    .collect(),
            );
        }
        self.live_entries += entries.len();
        self.stack.push(Table { entries, bytes });
        if self.arena.len() > COMPACT_MIN_RECORDS
            && self.arena.len() > COMPACT_RATIO * self.live_entries
            && self.arena.len() > 2 * self.compacted_size
        {
            // Compaction needs a mark and a renumbering per record, a new arena of at most
            // the old size, and a pointer per live entry.
            let pending = self.arena.len() * (1 + 4 + std::mem::size_of::<Record>())
                + self.live_entries * std::mem::size_of::<usize>();
            self.check_limits(0, pending)?;
            let mut live: Vec<&mut u32> = self
                .stack
                .iter_mut()
                .flat_map(|t| t.entries.iter_mut().map(|e| &mut e.id))
                .collect();
            self.arena.compact(&mut live);
            self.compacted_size = self.arena.len();
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), Stop> {
        for i in 0..self.nice.num_bags() {
            self.check_limits(0, 0)?;
            self.stats.bags += 1;
            match self.nice.kind(i) {
                BagKind::Leaf => {
                    let mut b = Builder::new();
                    b.offer(State::default(), 0.0, Back::Leaf);
                    self.push_table(b, 0)?;
                }
                BagKind::Insert(u) => {
                    let child = self.pop_table();
                    let released = child.bytes;
                    let b = self.insert(i, u, child)?;
                    self.push_table(b, released)?;
                }
                BagKind::Forget(u) => {
                    let child = self.pop_table();
                    let released = child.bytes;
                    let b = self.forget(i, u, child)?;
                    self.push_table(b, released)?;
                }
                BagKind::Join { .. } => {
                    let right = self.pop_table();
                    let left = self.pop_table();
                    let released = left.bytes + right.bytes;
                    let b = self.join(i, &left, &right)?;
                    drop((left, right));
                    self.push_table(b, released)?;
                }
            }
        }
        Ok(())
    }

    /// The masks of bag `X_c` (the child of bag `i`) relative to vertex `u` (inserted at `i`),
    /// and the colour costs of its variables.
    fn masks(&mut self, child_bag: &[u32], u: Option<u32>) -> BagMasks {
        let mut m = BagMasks::default();
        let ui = u.map(|u| self.info[u as usize]);
        for &w in child_bag {
            let wi = self.info[w as usize];
            let bw = 1u64 << wi.colour;
            match wi.gate {
                Gate::And => m.and |= bw,
                Gate::Or => m.or |= bw,
                Gate::Variable => {
                    m.variables |= bw;
                    self.colour_cost[wi.colour as usize] = wi.cost;
                }
            }
            if wi.cyclic {
                m.cyclic |= bw;
                if ui.is_some_and(|ui| ui.cyclic && ui.scc == wi.scc) {
                    m.same |= bw;
                }
            }
            if let Some(u) = u {
                let (uv, wv) = (VertexId(u), VertexId(w));
                if self.circuit.has_edge(wv, uv) {
                    m.inputs |= bw;
                }
                if self.circuit.has_edge(uv, wv) {
                    m.outputs |= bw;
                }
            }
        }
        m
    }

    /// The total cost of the true variables among `eval & variables` (in colour order).
    #[inline]
    fn var_cost(&self, eval: u64, variables: u64) -> f64 {
        bits(eval & variables)
            .map(|c| self.colour_cost[c as usize])
            .sum()
    }

    /// Insert bag `i` of `u` (`docs/dp.md` §5.2).
    fn insert(&mut self, i: usize, u: u32, child: Table) -> Result<Builder, Stop> {
        let m = self.masks(self.nice.bag(i - 1), Some(u));
        let ui = self.info[u as usize];
        let b = self.bit(u);
        let is_root = u == self.circuit.root().0;
        let prune_true = ui.gate == Gate::Variable && self.bound.is_finite();
        // Order mode, u cyclic: one candidate per admissible slot (`docs/dp-order.md` §4.2).
        let slotted = self.order && ui.cyclic;
        let mut builder = Builder::new();
        for Entry { state, cost, id } in child.entries {
            let a = state.eval;
            // u := 1. Pruning only needs checking when u is a variable: otherwise the
            // represented cost is unchanged, and the child entry passed the same check.
            self.tick(&builder)?;
            let back = Back::Insert {
                child: id,
                value: true,
            };
            let kept = !prune_true || cost + self.var_cost(a, m.variables) + ui.cost <= self.bound;
            if slotted {
                // (Variables have no inputs, so they are never cyclic and never pruned here.)
                if kept && let Some(known) = self.insert_true_known(&state, &m, ui, b) {
                    let owners = a & m.cyclic;
                    let chain = a & m.same;
                    let (p, q) = (m.inputs & chain, m.outputs & chain);
                    if let Some(slots) = Slots::new(&state.rows, owners, chain, p, q) {
                        for (k, before) in slots.befores().enumerate() {
                            // The first slot was counted with the u := 1 option.
                            if k > 0 {
                                self.tick(&builder)?;
                            }
                            let rows =
                                insert_in_order(&state.rows, owners, ui.colour, chain, before);
                            let next = State {
                                eval: a | b,
                                known,
                                rows,
                            };
                            builder.offer(next, cost, back);
                        }
                    }
                }
            } else if kept && let Some(next) = self.insert_true(&state, &m, ui, b) {
                builder.offer(next, cost, back);
            }
            // u := 0: rejected if a true AND output of u is in the bag; never for the root.
            if !is_root {
                self.tick(&builder)?;
                if m.outputs & a & m.and == 0 {
                    builder.offer(
                        state,
                        cost,
                        Back::Insert {
                            child: id,
                            value: false,
                        },
                    );
                }
            }
        }
        Ok(builder)
    }

    /// Steps 1-3 of inserting `u` as true into `state` (`docs/dp.md` §5.2): the self-loop and
    /// AND checks, and the new `known`; `None` if a check fails.
    #[inline]
    fn insert_true_known(
        &self,
        state: &State,
        m: &BagMasks,
        ui: VertexInfo,
        b: u64,
    ) -> Option<u64> {
        let a = state.eval;
        // 1. A self-loop on a true vertex is a cycle.
        if !self.allow_cycles && ui.self_loop {
            return None;
        }
        // 2. A true AND needs every processed input true.
        if ui.gate == Gate::And && m.inputs & !a != 0 {
            return None;
        }
        // 3. True OR outputs of u in the bag become known, and u itself if it is an OR with a
        //    true processed input (or, with cycles allowed, a self-loop).
        let mut known = state.known | (m.outputs & a & m.or);
        if ui.gate == Gate::Or && (m.inputs & a != 0 || ui.self_loop) {
            known |= b;
        }
        Some(known)
    }

    /// The summary after inserting `u` as true into `state`, or `None` if that is invalid
    /// (the reach modes; in order mode only for a non-cyclic `u`).
    #[inline]
    fn insert_true(&self, state: &State, m: &BagMasks, ui: VertexInfo, b: u64) -> Option<State> {
        let a = state.eval;
        let known = self.insert_true_known(state, m, ui, b)?;
        // 4. Reachability inside u's SCC.
        let rows = if !self.allow_cycles && ui.cyclic {
            let owners = a & m.cyclic;
            let p = m.inputs & a & m.same;
            let q = m.outputs & a & m.same;
            let (mut pred, mut succ) = (p, q);
            for (row, c) in state.rows.iter().zip(bits(owners)) {
                if row & p != 0 {
                    pred |= 1u64 << c;
                }
                if q & (1u64 << c) != 0 {
                    succ |= row;
                }
            }
            if pred & succ != 0 {
                return None;
            }
            let at = rank(owners, ui.colour);
            let mut rows = Rows::with_capacity(state.rows.len() + 1);
            for (k, (&row, c)) in state.rows.iter().zip(bits(owners)).enumerate() {
                if k == at {
                    rows.push(succ);
                }
                rows.push(if pred & (1u64 << c) != 0 {
                    row | succ | b
                } else {
                    row
                });
            }
            if at == state.rows.len() {
                rows.push(succ);
            }
            rows
        } else {
            state.rows.clone()
        };
        Some(State {
            eval: a | b,
            known,
            rows,
        })
    }

    /// Forget bag of `u` (`docs/dp.md` §5.3).
    fn forget(&mut self, i: usize, u: u32, child: Table) -> Result<Builder, Stop> {
        let ui = self.info[u as usize];
        let b = self.bit(u);
        // CYC_c: the cyclic vertices of the child bag, for the row index of u.
        let cyclic_c = if !self.allow_cycles && ui.cyclic {
            self.masks(self.nice.bag(i - 1), None).cyclic
        } else {
            0
        };
        let mut builder = Builder::new();
        for Entry {
            mut state,
            mut cost,
            id,
        } in child.entries
        {
            self.tick(&builder)?;
            let a = state.eval;
            if a & b != 0 {
                // A true OR must have a true input by now: all its inputs are processed.
                if ui.gate == Gate::Or && state.known & b == 0 {
                    continue;
                }
                state.eval &= !b;
                state.known &= !b;
                if !self.allow_cycles && ui.cyclic {
                    state.rows.remove(rank(a & cyclic_c, ui.colour));
                    for row in &mut state.rows {
                        *row &= !b;
                    }
                    if state.rows.spilled() && state.rows.len() <= INLINE_ROWS {
                        state.rows.shrink_to_fit();
                    }
                }
                cost += ui.cost;
            }
            builder.offer(state, cost, Back::Forget { child: id });
        }
        Ok(builder)
    }

    /// Join bag `i` (`docs/dp.md` §5.4): combines entries with equal `eval`.
    fn join(&mut self, i: usize, left: &Table, right: &Table) -> Result<Builder, Stop> {
        let m = self.masks(self.nice.bag(i), None);
        let (l, r) = (&left.entries, &right.entries);
        let mut builder = Builder::new();
        let (mut li, mut ri) = (0, 0);
        while li < l.len() && ri < r.len() {
            let (la, ra) = (l[li].state.eval, r[ri].state.eval);
            if la != ra {
                // Skip the group with the smaller eval.
                if la < ra {
                    li += l[li..].partition_point(|e| e.state.eval == la);
                } else {
                    ri += r[ri..].partition_point(|e| e.state.eval == ra);
                }
                continue;
            }
            let l_end = li + l[li..].partition_point(|e| e.state.eval == la);
            let r_end = ri + r[ri..].partition_point(|e| e.state.eval == la);
            let bag_cost = self.var_cost(la, m.variables);
            let owners = la & m.cyclic;
            if self.order {
                self.join_orders(&mut builder, &l[li..l_end], &r[ri..r_end], bag_cost, owners)?;
                li = l_end;
                ri = r_end;
                continue;
            }
            for le in &l[li..l_end] {
                for re in &r[ri..r_end] {
                    self.tick(&builder)?;
                    let cost = le.cost + re.cost;
                    if cost + bag_cost > self.bound {
                        continue;
                    }
                    let rows = if le.state.rows == re.state.rows {
                        le.state.rows.clone()
                    } else {
                        let mut rows: Rows = le
                            .state
                            .rows
                            .iter()
                            .zip(&re.state.rows)
                            .map(|(x, y)| x | y)
                            .collect();
                        if !close_transitively(&mut rows, owners) {
                            continue;
                        }
                        rows
                    };
                    let state = State {
                        eval: la,
                        known: le.state.known | re.state.known,
                        rows,
                    };
                    builder.offer(
                        state,
                        cost,
                        Back::Join {
                            left: le.id,
                            right: re.id,
                        },
                    );
                }
            }
            li = l_end;
            ri = r_end;
        }
        Ok(builder)
    }

    /// The order-mode join of two groups of entries with equal `eval` (`docs/dp-order.md`
    /// §4.4, §7.2): pairs only entries with equal rows (equal linear orders), with `known`
    /// ORed, costs added and no closure. The right group is sorted by `(rows, known)` and
    /// each left entry looks up its equal-rows range in it.
    fn join_orders(
        &mut self,
        builder: &mut Builder,
        l: &[Entry],
        r: &[Entry],
        bag_cost: f64,
        owners: u64,
    ) -> Result<(), Stop> {
        // Indices into `r`, in a buffer reused across groups.
        let mut sorted = std::mem::take(&mut self.join_scratch);
        sorted.clear();
        sorted.extend(0..r.len() as u32);
        let key = |i: &u32| (&r[*i as usize].state.rows, r[*i as usize].state.known);
        sorted.sort_unstable_by(|x, y| key(x).cmp(&key(y)));
        for le in l {
            let start = sorted.partition_point(|&i| r[i as usize].state.rows < le.state.rows);
            for re in sorted[start..]
                .iter()
                .map(|&i| &r[i as usize])
                .take_while(|re| re.state.rows == le.state.rows)
            {
                if let Err(stop) = self.tick(builder) {
                    self.join_scratch = sorted;
                    return Err(stop);
                }
                let cost = le.cost + re.cost;
                if cost + bag_cost > self.bound {
                    continue;
                }
                let state = State {
                    eval: le.state.eval,
                    known: le.state.known | re.state.known,
                    rows: le.state.rows.clone(),
                };
                builder.offer(
                    state,
                    cost,
                    Back::Join {
                        left: le.id,
                        right: re.id,
                    },
                );
            }
        }
        self.join_scratch = sorted;
        if cfg!(debug_assertions) {
            debug_check_unmatched_orders(l, r, owners);
        }
        Ok(())
    }

    /// Reads the root table and reconstructs the optimal evaluation.
    fn result(&self) -> Result<DpOutcome> {
        let root = self.nice.root();
        let table = self
            .stack
            .last()
            .ok_or_else(|| Error::Internal("no root table".into()))?;
        if self.stack.len() != 1 || table.entries.len() > 1 {
            return Err(Error::Internal(
                "the root table is not a single empty summary".into(),
            ));
        }
        let Some(entry) = table.entries.first() else {
            return Ok(DpOutcome::NoSolution);
        };
        let n = self.circuit.num_vertices();
        let mut truth = vec![false; n];
        let mut todo = vec![(root, entry.id)];
        let corrupt = |i: usize| Error::Internal(format!("back-pointer of bag {i} is corrupt"));
        while let Some((i, id)) = todo.pop() {
            match (self.nice.kind(i), self.arena.get(id)) {
                (BagKind::Leaf, Record::Leaf) => {}
                (BagKind::Forget(_), _) => todo.push((i - 1, id)),
                (BagKind::Insert(u), Record::Insert { child, value }) => {
                    truth[u as usize] |= value;
                    todo.push((i - 1, child));
                }
                (BagKind::Join { left }, Record::Join { left: l, right: r }) => {
                    todo.push((left as usize, l));
                    todo.push((i - 1, r));
                }
                _ => return Err(corrupt(i)),
            }
        }
        verify_relaxed(self.circuit, &truth, self.allow_cycles, entry.cost)?;
        Ok(DpOutcome::Optimal {
            cost: entry.cost,
            true_vertices: (0..n as u32)
                .filter(|&v| truth[v as usize])
                .map(VertexId)
                .collect(),
        })
    }
}

/// Pairs of entries of one `eval` group compared by the debug check of the order-mode join.
const DEBUG_CHECK_MAX_PAIRS: usize = 1 << 16;

/// A debug check of the order-mode join (`docs/dp-order.md` §4.4): every pair of entries of
/// one `eval` group with different rows would have been rejected by the reach join's closure,
/// since two different linear orders of one set reverse some pair. So the order join, which
/// never generates such pairs, loses nothing that the reach join would have kept. Skipped for
/// groups with more than [`DEBUG_CHECK_MAX_PAIRS`] pairs.
fn debug_check_unmatched_orders(l: &[Entry], r: &[Entry], owners: u64) {
    if l.len().saturating_mul(r.len()) > DEBUG_CHECK_MAX_PAIRS {
        return;
    }
    for le in l {
        for re in r.iter().filter(|re| re.state.rows != le.state.rows) {
            let mut rows: Rows = le
                .state
                .rows
                .iter()
                .zip(&re.state.rows)
                .map(|(x, y)| x | y)
                .collect();
            assert!(
                !close_transitively(&mut rows, owners),
                "two different orders combine without a cycle: {:?} and {:?}",
                le.state,
                re.state
            );
        }
    }
}

/// Checks that `truth` is a relaxed evaluation of `circuit` (cyclic if `allow_cycles`) whose
/// cost matches `cost` up to rounding.
fn verify_relaxed(circuit: &Circuit, truth: &[bool], allow_cycles: bool, cost: f64) -> Result<()> {
    let bad = |what: String| Err(Error::Internal(format!("DP solution is invalid: {what}")));
    if !truth[circuit.root().index()] {
        return bad("the root is false".into());
    }
    for v in circuit.vertices().filter(|v| truth[v.index()]) {
        let mut inputs = circuit.inputs(v).iter().map(|u| truth[u.index()]);
        let ok = match circuit.gate(v) {
            Gate::Variable => true,
            Gate::And => inputs.all(|t| t),
            Gate::Or => inputs.any(|t| t),
        };
        if !ok {
            return bad(format!("true gate {v} is not justified"));
        }
    }
    if !allow_cycles && !circuit.is_acyclic_evaluation(truth) {
        return bad("the true vertices contain a cycle".into());
    }
    let actual = circuit.evaluation_cost(truth);
    if !costs_match(actual, cost) {
        return bad(format!("its cost is {actual}, but the DP reported {cost}"));
    }
    Ok(())
}

/// Whether two sums of the same non-negative costs agree up to a relative error of `1e-9`
/// (they differ only by rounding, since they add the same numbers in different orders).
pub fn costs_match(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs())
}
