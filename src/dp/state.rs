//! The summary (DP state) and its bitset encoding (`docs/dp.md` §3.3), and the slot
//! enumeration of the order state (`docs/dp-order.md` §4.2).

use smallvec::SmallVec;

/// Reachability rows of a summary: one `u64` row per true cyclic bag vertex, in increasing
/// colour order. Up to four rows are stored inline, without a heap allocation.
pub(crate) type Rows = SmallVec<[u64; INLINE_ROWS]>;

/// Rows stored inline in a [`State`].
pub(crate) const INLINE_ROWS: usize = 4;

/// The summary of a partial relaxed evaluation at a bag.
///
/// - `eval`: the true bag vertices.
/// - `known`: the true bag OR gates that already have a true processed input.
/// - `rows`: for each true bag vertex in a nontrivial SCC (in increasing colour order), the
///   mask of the true bag vertices of the same SCC that it reaches by a path of true vertices.
///   With [`Reachability::Order`](super::Reachability::Order), the mask of the true bag
///   vertices of the same SCC that come *after* it in the state's linear order of that SCC
///   (`docs/dp-order.md` §2.2), so the rows of one SCC have popcounts `0, 1, ..., m - 1`.
///
/// Which rows exist is determined by `eval` and the bag, so equal summaries have equal
/// encodings. The derived order (by `eval`, then `known`, then the rows lexicographically) is
/// the canonical key order used for record ids.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct State {
    pub eval: u64,
    pub known: u64,
    pub rows: Rows,
}

impl State {
    /// Heap bytes owned by this state, beyond `size_of::<State>()`.
    #[inline]
    pub fn heap_bytes(&self) -> usize {
        if self.rows.spilled() {
            self.rows.capacity() * std::mem::size_of::<u64>()
        } else {
            0
        }
    }
}

/// The mask of colours strictly below `colour`.
#[inline]
pub(crate) fn below(colour: u32) -> u64 {
    (1u64 << colour) - 1
}

/// The index of the row of `colour` among the rows of the vertices in `owners` (a mask of true
/// cyclic bag vertices): the number of owners of smaller colour.
#[inline]
pub(crate) fn rank(owners: u64, colour: u32) -> usize {
    (owners & below(colour)).count_ones() as usize
}

/// Iterates over the set bits of a mask, as colours, in increasing order.
#[inline]
pub(crate) fn bits(mut mask: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if mask == 0 {
            None
        } else {
            let c = mask.trailing_zeros();
            mask &= mask - 1;
            Some(c)
        }
    })
}

/// Closes `rows` transitively (Warshall, with the intermediate vertex as the outer loop) and
/// returns `false` if some vertex then reaches itself. `owners` lists the colour of each row,
/// in order.
pub(crate) fn close_transitively(rows: &mut [u64], owners: u64) -> bool {
    for (k, ck) in bits(owners).enumerate() {
        let bit = 1u64 << ck;
        let row_k = rows[k];
        for row in rows.iter_mut() {
            if *row & bit != 0 {
                *row |= row_k;
            }
        }
    }
    bits(owners)
        .zip(rows.iter())
        .all(|(c, &row)| row & (1u64 << c) == 0)
}

/// The linear order of the true bag vertices of the inserted vertex's SCC in an order state,
/// and the admissible slots of the inserted vertex (`docs/dp-order.md` §4.2).
#[derive(Clone, Debug)]
pub(crate) struct Slots {
    /// The smallest admissible slot.
    pub lo: usize,
    /// The largest admissible slot.
    pub hi: usize,
    /// `chain[p]` is the bit of the vertex at position `p` (`0` beyond the chain's length).
    chain: [u64; 64],
}

impl Slots {
    /// Computes the positions of the chain `chain_set` (a submask of `owners`, the true cyclic
    /// bag vertices whose rows `rows` are, in colour order) and the admissible slots of a
    /// vertex whose true in- and out-neighbours in the chain are `p` and `q`. Returns `None`
    /// if there is no admissible slot (`lo > hi`, which includes `p & q != 0`).
    ///
    /// The position of `x` is `m - 1 - popcount(row(x))`, with `m = popcount(chain_set)`;
    /// `lo` is one more than the largest position in `p` (`0` if `p` is empty), `hi` the
    /// smallest position in `q` (`m` if `q` is empty).
    pub fn new(rows: &[u64], owners: u64, chain_set: u64, p: u64, q: u64) -> Option<Self> {
        debug_assert!(chain_set & !owners == 0 && (p | q) & !chain_set == 0);
        let m = chain_set.count_ones() as usize;
        let mut chain = [0u64; 64];
        let (mut lo, mut hi) = (0, m);
        for c in bits(chain_set) {
            let bit = 1u64 << c;
            let row = rows[rank(owners, c)];
            debug_assert!(row & !chain_set == 0, "an order row leaves its chain");
            let pos = m - 1 - row.count_ones() as usize;
            debug_assert!(chain[pos] == 0, "the rows do not encode a linear order");
            chain[pos] = bit;
            if p & bit != 0 {
                lo = lo.max(pos + 1);
            }
            if q & bit != 0 {
                hi = hi.min(pos);
            }
        }
        (lo <= hi).then_some(Self { lo, hi, chain })
    }

    /// For each admissible slot `s`, in increasing order, `Before_s`: the mask of the chain's
    /// vertices at positions below `s`. Built incrementally.
    pub fn befores(&self) -> impl Iterator<Item = u64> + '_ {
        let mut before = self.chain[..self.lo].iter().fold(0, |acc, &bit| acc | bit);
        (self.lo..=self.hi).map(move |s| {
            let out = before;
            // `s <= m <= 63`: the chain excludes the inserted vertex.
            before |= self.chain[s];
            out
        })
    }
}

/// The rows after placing a cyclic vertex of colour `colour` in the chain `chain_set` with
/// predecessors `before` (`docs/dp-order.md` §4.2): bit `colour` is added to the rows of
/// `before`, and the vertex's own row, `chain_set & !before`, is inserted at its rank among
/// `owners` (the true cyclic bag vertices whose rows `rows` are, without the new vertex).
pub(crate) fn insert_in_order(
    rows: &[u64],
    owners: u64,
    colour: u32,
    chain_set: u64,
    before: u64,
) -> Rows {
    let b = 1u64 << colour;
    let at = rank(owners, colour);
    let own = chain_set & !before;
    let mut out = Rows::with_capacity(rows.len() + 1);
    for (k, (&row, c)) in rows.iter().zip(bits(owners)).enumerate() {
        if k == at {
            out.push(own);
        }
        out.push(if before & (1u64 << c) != 0 {
            row | b
        } else {
            row
        });
    }
    if at == rows.len() {
        out.push(own);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_helpers() {
        assert_eq!(bits(0b1010_0110).collect::<Vec<_>>(), vec![1, 2, 5, 7]);
        assert_eq!(rank(0b1010_0110, 5), 2);
        assert_eq!(rank(0b1010_0110, 0), 0);
        assert_eq!(below(63), u64::MAX >> 1);
    }

    #[test]
    fn closure_detects_cycles() {
        // Colours 0, 2, 3: 0 -> 2, 2 -> 3.
        let owners = 0b1101;
        let mut rows = [0b0100, 0b1000, 0];
        assert!(close_transitively(&mut rows, owners));
        assert_eq!(rows, [0b1100, 0b1000, 0]);
        // Adding 3 -> 0 closes a cycle.
        let mut rows = [0b0100, 0b1000, 0b0001];
        assert!(!close_transitively(&mut rows, owners));
    }

    #[test]
    fn canonical_order() {
        let a = State {
            eval: 1,
            known: 0,
            rows: Rows::from_slice(&[2]),
        };
        let b = State {
            eval: 1,
            known: 1,
            rows: Rows::new(),
        };
        assert!(a < b);
        assert_eq!(State::default().heap_bytes(), 0);
    }

    /// The order rows of chains: each list of colours is one SCC's chain, first to last.
    fn chain_rows(chains: &[&[u32]]) -> (u64, Vec<u64>) {
        let owners: u64 = chains
            .iter()
            .flat_map(|c| c.iter())
            .map(|&c| 1u64 << c)
            .sum();
        let rows = bits(owners)
            .map(|c| {
                let chain = chains.iter().find(|ch| ch.contains(&c)).unwrap();
                let i = chain.iter().position(|&x| x == c).unwrap();
                chain[i + 1..].iter().map(|&x| 1u64 << x).sum()
            })
            .collect();
        (owners, rows)
    }

    /// The slots `(lo, hi, Before_s for each s)` of a vertex with in- and out-neighbours `p`
    /// and `q` in the chain `order`, with `other` the chain of another SCC.
    fn slots_of(order: &[u32], other: &[u32], p: u64, q: u64) -> Option<(usize, usize, Vec<u64>)> {
        let chain_set: u64 = order.iter().map(|&c| 1u64 << c).sum();
        let (owners, rows) = chain_rows(&[order, other]);
        let slots = Slots::new(&rows, owners, chain_set, p, q)?;
        Some((slots.lo, slots.hi, slots.befores().collect()))
    }

    #[test]
    fn slots_without_a_chain() {
        // m = 0: one slot with nothing before it, also with another SCC's rows around.
        assert_eq!(slots_of(&[], &[], 0, 0), Some((0, 0, vec![0])));
        assert_eq!(slots_of(&[], &[1, 4], 0, 0), Some((0, 0, vec![0])));
        // Inserting colour 2 between the other SCC's colours 1 and 4 leaves their rows alone.
        let (owners, rows) = chain_rows(&[&[1, 4]]);
        let new = insert_in_order(&rows, owners, 2, 0, 0);
        assert_eq!(new.as_slice(), &[1 << 4, 0, 0]);
    }

    #[test]
    fn slots_with_empty_sides() {
        // The chain 5 < 1 < 3 (positions 0, 1, 2); another SCC's vertex 0.
        let order = [5, 1, 3];
        let (b1, b3, b5) = (1u64 << 1, 1u64 << 3, 1u64 << 5);
        // P and Q empty: slots 0..=3.
        assert_eq!(
            slots_of(&order, &[0], 0, 0),
            Some((0, 3, vec![0, b5, b5 | b1, b5 | b1 | b3]))
        );
        // P = {1} (position 1), Q empty: slots 2..=3.
        assert_eq!(
            slots_of(&order, &[0], b1, 0),
            Some((2, 3, vec![b5 | b1, b5 | b1 | b3]))
        );
        // P empty, Q = {1}: slots 0..=1.
        assert_eq!(slots_of(&order, &[], 0, b1), Some((0, 1, vec![0, b5])));
        // P = {5}, Q = {3}: slots 1..=2.
        assert_eq!(
            slots_of(&order, &[], b5, b3),
            Some((1, 2, vec![b5, b5 | b1]))
        );
        // P = {5}, Q = {1}: exactly slot 1. P = {5, 1}, Q = {3}: exactly slot 2.
        assert_eq!(slots_of(&order, &[], b5, b1), Some((1, 1, vec![b5])));
        assert_eq!(
            slots_of(&order, &[], b5 | b1, b3),
            Some((2, 2, vec![b5 | b1]))
        );
    }

    #[test]
    fn slots_rejected() {
        let order = [5, 1, 3];
        let (b1, b3, b5) = (1u64 << 1, 1u64 << 3, 1u64 << 5);
        // P and Q intersect: a 2-cycle.
        assert!(slots_of(&order, &[], b1, b1).is_none());
        assert!(slots_of(&[2], &[], 1 << 2, 1 << 2).is_none());
        // lo > hi: an in-neighbour after an out-neighbour.
        assert!(slots_of(&order, &[], b3, b5).is_none());
        assert!(slots_of(&order, &[0], b1, b5).is_none());
    }

    #[test]
    fn insertion_keeps_a_linear_order() {
        // The chain 5 < 1 < 3 and another SCC's chain 0 < 4; insert colour 2 at every slot.
        let order = [5u32, 1, 3];
        let chain_set: u64 = (1 << 5) | (1 << 1) | (1 << 3);
        let (owners, rows) = chain_rows(&[&order, &[0, 4]]);
        let slots = Slots::new(&rows, owners, chain_set, 0, 0).unwrap();
        let mut count = 0;
        for (s, before) in slots.befores().enumerate() {
            let new = insert_in_order(&rows, owners, 2, chain_set, before);
            let mut expected = order.to_vec();
            expected.insert(s, 2);
            let (new_owners, want) = chain_rows(&[&expected, &[0, 4]]);
            assert_eq!(new_owners, owners | 1 << 2);
            assert_eq!(new.as_slice(), want.as_slice(), "slot {s}");
            count += 1;
        }
        assert_eq!(count, 4);
    }
}
