//! Evaluates on the host how many records each unit has.

use itertools::Itertools;

use super::Counted;
use crate::{
    compiler::{TALLY_CHILDREN, census_class, census_class_max},
    gl::TexelRange,
};

/// Maximum number of texels of a level that the host reads back. Waiting for the GPU takes far
/// longer than reading this many.
const MAX_READ_TEXELS: u32 = 512;
/// Minimum number of points that packing a log has to save, whatever the size of the launch.
///
/// This and [`MIN_SPARED_POINTS_PER_UNIT`] were measured with `benchmarks/src/bin/uneven_units.rs`,
/// which times launches with and without packing. They are the break-even point of an integrated
/// GPU. A faster GPU needs twice this value, but none of the benchmark's launches loses 0.05 ms
/// there.
const MIN_SPARED_POINTS: u64 = 1 << 19;
/// Additional number of points to save per unit.
const MIN_SPARED_POINTS_PER_UNIT: u64 = 16;
/// Maximum number of records in a launch per record saved, since packing copies the records.
///
/// The value matches the rounding of [`Counted::Most`], which adds up to a quarter to a count, so
/// launches with similar units keep their plans.
const MAX_RECORDS_PER_SPARED: u64 = 4;

/// Location of the levels of a tally on its two pages. The leaves and every second level above them
/// are on the first page, the others on the second.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TallyTree {
    /// Texels of each level, leaves first. The last level has at most [`TALLY_CHILDREN`] texels.
    pub levels: Vec<TexelRange>,
}

/// Totals of the units below a texel of a tally.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TallyNode {
    /// Number of records.
    pub record_count: u32,
    /// Number of fragments these take if each unit starts a new one.
    pub fragment_count: u32,
    /// Largest record count of a unit.
    pub most: u32,
}

/// The records of some units, which are logged and then written together.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordBatch {
    /// Index of the first record in the whole tally.
    pub first_record: u32,
    /// Number of records.
    pub record_count: u32,
    /// Index of the first fragment in the whole tally.
    pub first_fragment: u32,
    /// Number of fragments.
    pub fragment_count: u32,
}

/// How the records of a launch are distributed over its units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordSpread {
    /// Number of units.
    pub unit_count: u64,
    /// Total number of records.
    pub record_count: u64,
    /// Largest record count of a unit.
    pub most: u32,
}

impl TallyTree {
    /// Creates the levels for `unit_count` units.
    pub fn new(unit_count: u32) -> Self {
        let mut levels: Vec<TexelRange> = Vec::new();
        let mut texel_count = unit_count;
        loop {
            // Levels alternate between the pages, so this one follows the level two below it.
            let below = levels.len().checked_sub(2).map(|level| levels[level]);
            let start = below.map_or(0, |level| level.end);
            levels.push(TexelRange {
                start,
                end: start + texel_count,
            });
            if texel_count <= TALLY_CHILDREN {
                return Self { levels };
            }
            texel_count = texel_count.div_ceil(TALLY_CHILDREN);
        }
    }

    /// Returns the first level that is short enough for the host to read.
    pub fn read_level(&self) -> usize {
        let is_short = |level: &TexelRange| level.end - level.start <= MAX_READ_TEXELS;
        let found = self.levels.iter().position(is_short);
        found.expect("the last level should be short")
    }

    /// Returns the number of texels on each page. There is a second page if there is more than one
    /// level.
    pub fn page_texel_counts(&self) -> impl Iterator<Item = u32> {
        let last_levels = self.levels.len().saturating_sub(2)..self.levels.len();
        let ends = last_levels.map(|level| (level % 2, self.levels[level].end));
        ends.sorted().map(|(_, end)| end)
    }
}

impl RecordBatch {
    /// Splits the records of `nodes` into batches of whole nodes that take at most `room`
    /// fragments. Returns `None` if a single node takes more, or if a count overflows a word.
    pub fn of_nodes(nodes: &[TallyNode], room: u32) -> Option<Vec<Self>> {
        let mut batches = Vec::new();
        let mut batch = Self::default();
        for node in nodes {
            if node.fragment_count > room {
                return None;
            }
            if batch.fragment_count + node.fragment_count > room {
                batches.push(batch);
                batch = Self {
                    first_record: batch.first_record + batch.record_count,
                    first_fragment: batch.first_fragment + batch.fragment_count,
                    ..Self::default()
                };
            }
            batch.record_count = batch.record_count.checked_add(node.record_count)?;
            batch.fragment_count += node.fragment_count;
            batch.first_record.checked_add(batch.record_count)?;
            batch.first_fragment.checked_add(batch.fragment_count)?;
        }
        batches.extend((batch.record_count > 0).then_some(batch));
        Some(batches)
    }
}

impl RecordSpread {
    /// Adds the `unit_count` units below `nodes`.
    pub fn joined(self, unit_count: u32, nodes: &[TallyNode]) -> Self {
        let records = nodes.iter().map(|node| u64::from(node.record_count));
        let most = nodes.iter().map(|node| node.most).max();
        Self {
            unit_count: self.unit_count + u64::from(unit_count),
            record_count: self.record_count + records.sum::<u64>(),
            most: self.most.max(most.unwrap_or(0)),
        }
    }

    /// Returns the count to plan the launch with. `points_per_record` is the approximate number of
    /// points drawn for each record.
    ///
    /// The log is packed if that pays off. `is_told` overrides this decision, but a launch without
    /// records is never packed.
    pub fn to_counted(self, points_per_record: u32, is_told: Option<bool>) -> Counted {
        let drawn = self.unit_count.saturating_mul(self.most.into());
        let spared = drawn.saturating_sub(self.record_count);
        let price = MIN_SPARED_POINTS + self.unit_count * MIN_SPARED_POINTS_PER_UNIT;
        let pays = spared.saturating_mul(points_per_record.into()) >= price
            && spared.saturating_mul(MAX_RECORDS_PER_SPARED) >= self.record_count;
        match self.most {
            0 => Counted::Most(0),
            _ if is_told.unwrap_or(pays) => Counted::Packed,
            most => Counted::Most(census_class_max(census_class(most))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(record_count: u32, fragment_count: u32) -> TallyNode {
        TallyNode {
            record_count,
            fragment_count,
            most: record_count,
        }
    }

    #[test]
    fn levels_take_turns_on_two_pages_and_overlap_nowhere() {
        for units in [1, 8, 9, 64, 65, 513, 100_032, 1 << 20] {
            let tree = TallyTree::new(units);
            let sizes = tree.levels.iter().map(|level| level.end - level.start);
            let sizes = sizes.collect_vec();
            assert_eq!(sizes[0], units);
            assert!(sizes.iter().tuple_windows().all(|(below, above)| {
                *below > TALLY_CHILDREN && *above == below.div_ceil(TALLY_CHILDREN)
            }));
            assert!(sizes[sizes.len() - 1] <= TALLY_CHILDREN);
            for parity in 0..2 {
                let levels = tree.levels.iter().skip(parity).step_by(2);
                assert!(
                    levels
                        .tuple_windows()
                        .all(|(one, next)| one.end == next.start)
                );
            }
            let pages = tree.page_texel_counts().collect_vec();
            let end = |parity: usize| {
                let levels = tree.levels.iter().skip(parity).step_by(2);
                levels.map(|level| level.end).max()
            };
            assert_eq!(pages, [end(0), end(1)].into_iter().flatten().collect_vec());
        }
    }

    #[test]
    fn the_host_reads_the_first_short_level() {
        let read = [1, 512, 513, 100_032, 1 << 20].map(|units| {
            let tree = TallyTree::new(units);
            let level = tree.levels[tree.read_level()];
            (tree.read_level(), level.end - level.start)
        });
        assert_eq!(read, [(0, 1), (0, 512), (1, 65), (3, 196), (4, 256)]);
    }

    #[test]
    fn batches_hold_whole_nodes_and_every_record() {
        let nodes = [node(5, 3), node(0, 0), node(9, 4), node(2, 2), node(40, 7)];
        let batches = RecordBatch::of_nodes(&nodes, 7).expect("every node should fit");
        let batch = |first_record, record_count, first_fragment, fragment_count| RecordBatch {
            first_record,
            record_count,
            first_fragment,
            fragment_count,
        };
        let expected = [batch(0, 14, 0, 7), batch(14, 2, 7, 2), batch(16, 40, 9, 7)];
        assert_eq!(batches, expected);
        assert_eq!(RecordBatch::of_nodes(&[node(0, 0); 3], 7), Some(Vec::new()));
    }

    #[test]
    fn a_node_past_the_room_or_a_sum_past_a_word_makes_no_batch() {
        assert_eq!(RecordBatch::of_nodes(&[node(8, 8)], 7), None);
        let huge = node(u32::MAX / 2, 1);
        assert_eq!(RecordBatch::of_nodes(&[huge; 3], 1), None);
        assert_eq!(RecordBatch::of_nodes(&[huge; 3], 9), None);
    }

    #[test]
    fn logs_are_packed_where_most_units_have_far_fewer_records_than_one() {
        let counted = |unit_count, record_count, most| {
            let spread = RecordSpread {
                unit_count,
                record_count,
                most,
            };
            move |is_told| spread.to_counted(4, is_told)
        };
        assert_eq!(counted(10_000, 13_000, 300)(None), Counted::Packed);
        assert_eq!(
            counted(10_000, 13_000, 300)(Some(false)),
            Counted::Most(319)
        );
        assert_eq!(counted(100, 130, 300)(None), Counted::Most(319));
        assert_eq!(counted(1_000_000, 1_000_300, 4)(None), Counted::Most(4));
        assert_eq!(counted(10_000, 2_500_000, 300)(None), Counted::Most(319));
        assert_eq!(counted(100, 900, 9)(Some(true)), Counted::Packed);
        assert_eq!(counted(100, 0, 0)(Some(true)), Counted::Most(0));
    }
}
