//! The back-pointer arena (`docs/dp.md` §7.1).
//!
//! Every table entry at a leaf, insert or join bag owns one [`Record`] saying how it was
//! built; an entry at a forget bag reuses its child's record. Records are pushed when a table
//! is complete, in canonical key order, so record ids are a function of the table contents.
//! A child's records always have smaller ids than its parent's, so decreasing id order is a
//! top-down order, which is what [`Arena::compact`] relies on.

/// How a table entry was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Record {
    /// The single entry of a leaf bag.
    Leaf,
    /// An insert bag's entry, from the child entry `child`, with the inserted vertex true iff
    /// `value`.
    Insert { child: u32, value: bool },
    /// A join bag's entry, from the entries `left` and `right` of its two children.
    Join { left: u32, right: u32 },
}

/// An append-only store of [`Record`]s addressed by `u32` ids.
#[derive(Debug, Default)]
pub(crate) struct Arena {
    records: Vec<Record>,
    /// The largest number of records held at once.
    peak: usize,
    compactions: usize,
}

/// The arena already holds `u32::MAX` records, so no new id can be issued.
#[derive(Debug)]
pub(crate) struct ArenaFull;

impl Arena {
    /// The number of records.
    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// The largest number of records held at once.
    pub fn peak(&self) -> usize {
        self.peak
    }

    /// How many times [`compact`](Self::compact) ran.
    pub fn compactions(&self) -> usize {
        self.compactions
    }

    /// The bytes a [`reserve`](Self::reserve) of `additional` records would newly allocate.
    pub fn growth_bytes(&self, additional: usize) -> usize {
        let needed = self.records.len() + additional;
        if needed <= self.records.capacity() {
            0
        } else {
            needed.max(2 * self.records.capacity()) * std::mem::size_of::<Record>()
        }
    }

    /// Makes room for `additional` more records, growing geometrically.
    pub fn reserve(&mut self, additional: usize) {
        let needed = self.records.len() + additional;
        if needed > self.records.capacity() {
            let target = needed.max(2 * self.records.capacity());
            self.records.reserve_exact(target - self.records.len());
        }
    }

    /// Approximate heap bytes used by the records.
    pub fn bytes(&self) -> usize {
        self.records.capacity() * std::mem::size_of::<Record>()
    }

    /// Appends a record and returns its id. Ids never wrap: once `u32::MAX` records are held,
    /// this fails.
    #[inline]
    pub fn push(&mut self, record: Record) -> Result<u32, ArenaFull> {
        let id = u32::try_from(self.records.len())
            .ok()
            .filter(|&id| id < u32::MAX)
            .ok_or(ArenaFull)?;
        self.records.push(record);
        self.peak = self.peak.max(self.records.len());
        Ok(id)
    }

    /// The record with id `id`.
    #[inline]
    pub fn get(&self, id: u32) -> Record {
        self.records[id as usize]
    }

    /// Drops every record not reachable from the ids in `live`, renumbers the rest in
    /// increasing id order (which preserves the relative order of ids, and with it the
    /// canonical tie-breaking), and rewrites the ids in `live`.
    pub fn compact(&mut self, live: &mut [&mut u32]) {
        let n = self.records.len();
        let mut keep = vec![false; n];
        for id in live.iter() {
            keep[**id as usize] = true;
        }
        // Children have smaller ids than parents, so one top-down sweep marks everything
        // reachable.
        for id in (0..n).rev() {
            if !keep[id] {
                continue;
            }
            match self.records[id] {
                Record::Leaf => {}
                Record::Insert { child, .. } => keep[child as usize] = true,
                Record::Join { left, right } => {
                    keep[left as usize] = true;
                    keep[right as usize] = true;
                }
            }
        }
        let mut new_id = vec![u32::MAX; n];
        let mut records = Vec::with_capacity(keep.iter().filter(|&&k| k).count());
        for id in 0..n {
            if !keep[id] {
                continue;
            }
            new_id[id] = records.len() as u32;
            records.push(match self.records[id] {
                Record::Leaf => Record::Leaf,
                Record::Insert { child, value } => Record::Insert {
                    child: new_id[child as usize],
                    value,
                },
                Record::Join { left, right } => Record::Join {
                    left: new_id[left as usize],
                    right: new_id[right as usize],
                },
            });
        }
        for id in live.iter_mut() {
            **id = new_id[**id as usize];
        }
        self.records = records;
        self.compactions += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compaction_keeps_reachable_records_in_order() {
        let mut a = Arena::default();
        let leaf = a.push(Record::Leaf).unwrap();
        let dead = a.push(Record::Leaf).unwrap();
        let x = a
            .push(Record::Insert {
                child: leaf,
                value: true,
            })
            .unwrap();
        let _dead2 = a
            .push(Record::Insert {
                child: dead,
                value: false,
            })
            .unwrap();
        let j = a
            .push(Record::Join {
                left: x,
                right: leaf,
            })
            .unwrap();
        let (mut j, mut x) = (j, x);
        a.compact(&mut [&mut j, &mut x]);
        assert_eq!(a.len(), 3);
        assert_eq!((j, x), (2, 1));
        assert_eq!(a.get(0), Record::Leaf);
        assert_eq!(
            a.get(1),
            Record::Insert {
                child: 0,
                value: true
            }
        );
        assert_eq!(a.get(2), Record::Join { left: 1, right: 0 });
        assert_eq!(a.peak(), 5);
        assert_eq!(a.compactions(), 1);
    }
}
