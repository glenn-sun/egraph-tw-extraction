//! The summary (DP state) and its bitset encoding (`docs/dp.md` §3.3).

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
}
