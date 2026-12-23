//! Kernels in which some units have far more records than others. The results have to match running
//! the units one after another.

use core::ops::Range;

use cubecl_core::{self as cubecl, prelude::*};

use crate::{
    compute::RecordPacker,
    setting::setting,
    tests::atomics::{argument, buffer, client},
};

/// Number of records of the unit with the most.
const MOST: u32 = 300;
/// Number of words that the units share.
const MET_WORDS: u32 = 37;
/// Distance between the shared words, chosen for the same reason as [`SPREAD_WORDS`].
const MET_STRIDE: u32 = 70;
/// Number of words for each kind of fold.
const FOLD_WORDS: u32 = 64;
/// Product of the number of units and the number of words in a buffer. At this size, a pass that
/// runs every unit for each texel costs more than a log.
const SPREAD_WORDS: usize = 1 << 23;

/// The records of a launch. Each unit stores or folds one contiguous range of them.
struct Spans {
    starts: Vec<u32>,
    lengths: Vec<u32>,
}

impl Spans {
    /// Creates consecutive spans with the given `lengths`.
    fn new(lengths: Vec<u32>) -> Self {
        let starts = lengths.iter().scan(0, |end, length| {
            let start = *end;
            *end += length;
            Some(start)
        });
        Self {
            starts: starts.collect(),
            lengths,
        }
    }

    /// Creates spans for `unit_count` units, a multiple of four. The unit `long` has [`MOST`]
    /// records, and `length` gives the number for the others.
    fn with_long(unit_count: u32, long: u32, length: fn(u32) -> u32) -> Self {
        let lengths = (0..unit_count).map(|unit| if unit == long { MOST } else { length(unit) });
        Self::new(lengths.collect())
    }

    fn record_count(&self) -> u32 {
        self.lengths.iter().sum()
    }

    /// Returns the initial contents of a buffer with at least one word per record.
    fn words(&self) -> Vec<u32> {
        let spread = SPREAD_WORDS / self.lengths.len();
        vec![7; spread.max(self.record_count() as usize) + 5]
    }

    /// Iterates over the units with their numbers and records.
    fn iter(&self) -> impl Iterator<Item = (u32, Range<u32>)> {
        let spans = self.starts.iter().zip(&self.lengths);
        (0..).zip(spans.map(|(start, length)| *start..start + length))
    }

    /// Checks that the log was packed, with `records_per_store` records for each one in the spans.
    /// Does nothing if a setting overrides how logs are packed.
    fn assert_packed(&self, records_per_store: u32) {
        let is_told = ["CUBECL_WEBGL_PACKED_LOGS", "CUBECL_WEBGL_LOG_FRAGMENTS"];
        if is_told.iter().any(|name| setting(name).is_some()) {
            return;
        }
        let expected = (
            self.lengths.len() as u32,
            self.record_count() * records_per_store,
        );
        let packed = RecordPacker::packed();
        assert!(packed.contains(&expected), "{expected:?} in {packed:?}");
    }

    /// Runs a kernel on a buffer with `words`, bound as a whole `BINDINGS` times, and returns the
    /// buffer's contents.
    fn ran<const BINDINGS: usize>(
        &self,
        words: &[u32],
        launch: impl FnOnce(&Client, CubeCount, CubeDim, [BufferArg; 2], [BufferArg; BINDINGS]),
    ) -> Vec<u32> {
        let client = client();
        let unit_count = self.lengths.len();
        let changed = buffer(&client, words);
        let spans = [&self.starts, &self.lengths]
            .map(|numbers| argument(&buffer(&client, numbers), unit_count));
        let bound = core::array::from_fn(|_| argument(&changed, words.len()));
        let count = CubeCount::Static(unit_count as u32 / 4, 1, 1);
        launch(&client, count, CubeDim::new_1d(4), spans, bound);
        let bytes = client.read_one(changed).expect("the kernel should run");
        u32::from_bytes(&bytes).to_vec()
    }
}

/// Returns the value that a unit stores for the record `at`.
#[cube]
fn stored_by(unit: u32, at: u32) -> u32 {
    unit * 1000 + at
}

fn expected_by(unit: u32, at: u32) -> u32 {
    unit * 1000 + at
}

#[cube(launch)]
fn fill(starts: &[u32], lengths: &[u32], output: &mut [u32]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        output[at as usize] = stored_by(ABSOLUTE_POS as u32, at);
    }
}

/// Checks that each unit of `spans` fills its own span and nothing else changes.
fn check_filled(spans: &Spans) {
    let words = spans.words();
    let left = spans.ran(&words, |client, count, dim, [starts, lengths], [output]| {
        fill::launch(client, count, dim, starts, lengths, output)
    });
    let mut expected = words;
    for (unit, span) in spans.iter() {
        for at in span {
            expected[at as usize] = expected_by(unit, at);
        }
    }
    assert!(left == expected, "the units should fill their spans");
}

#[test]
fn a_unit_with_many_stores_may_be_anywhere_among_idle_ones() {
    for long in [0, 611, 2003] {
        let spans = Spans::with_long(2004, long, |_| 0);
        check_filled(&spans);
        spans.assert_packed(1);
    }
}

#[test]
fn a_unit_with_many_stores_may_be_anywhere_among_units_with_a_few() {
    for long in [0, 5000, 9999] {
        let spans = Spans::with_long(10_000, long, |unit| unit % 3);
        check_filled(&spans);
        spans.assert_packed(1);
    }
}

#[test]
fn units_that_store_nothing_leave_everything() {
    check_filled(&Spans::new(vec![0; 2000]));
}

#[test]
fn a_launch_of_a_few_units_shares_their_stores_out() {
    for unit_count in [4, 32, 36, 256, 260] {
        check_filled(&Spans::with_long(unit_count, 1, |unit| {
            u32::from(unit == 2)
        }));
    }
}

#[test]
fn more_units_than_a_tally_and_more_records_than_a_batch_are_all_stored() {
    let spans = Spans::with_long((1 << 20) + 400, 700_000, |_| 1);
    check_filled(&spans);
}

#[cube(launch)]
fn meet(starts: &[u32], lengths: &[u32], output: &mut [u32]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        output[(at * at % MET_WORDS * MET_STRIDE) as usize] = stored_by(ABSOLUTE_POS as u32, at);
    }
}

#[test]
fn the_last_store_of_the_last_unit_wins_a_word() {
    let spans = Spans::with_long(3000, 1700, |unit| unit % 5 / 3);
    let words = spans.words();
    let left = spans.ran(&words, |client, count, dim, [starts, lengths], [output]| {
        meet::launch(client, count, dim, starts, lengths, output)
    });
    let mut expected = words;
    for (unit, span) in spans.iter() {
        for at in span {
            expected[(at * at % MET_WORDS * MET_STRIDE) as usize] = expected_by(unit, at);
        }
    }
    assert_eq!(left, expected);
    spans.assert_packed(1);
}

#[cube(launch)]
fn fill_vectors<N: Size>(starts: &[u32], lengths: &[u32], output: &mut [Vector<u32, N>]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        output[at as usize] = Vector::new(stored_by(ABSOLUTE_POS as u32, at));
    }
}

#[test]
fn vectors_are_packed_whole() {
    for (width, unit_count) in [(2, 10_000), (4, 10_004)] {
        let spans = Spans::with_long(unit_count, 77, |unit| unit % 2);
        let words = [&spans.words()[..]; 4][..width].concat();
        let left = spans.ran(&words, |client, count, dim, [starts, lengths], [output]| {
            fill_vectors::launch(client, count, dim, width, starts, lengths, output)
        });
        let mut expected = words;
        for (unit, span) in spans.iter() {
            for at in span {
                expected[at as usize * width..][..width].fill(expected_by(unit, at));
            }
        }
        assert!(left == expected, "vectors of {width} should be whole");
        spans.assert_packed(1);
    }
}

#[cube(launch)]
fn fill_both(starts: &[u32], lengths: &[u32], first: &mut [u32], second: &mut [u32]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        first[at as usize] = stored_by(ABSOLUTE_POS as u32, at);
        if at % 3 == 0 {
            second[(at + 1) as usize] = at;
        }
    }
}

#[test]
fn stores_through_two_bindings_of_a_buffer_keep_their_order() {
    let spans = Spans::with_long(2400, 2399, |unit| unit % 4 / 3);
    let words = spans.words();
    let bound = |client: &Client, count, dim, [starts, lengths]: [BufferArg; 2], bound| {
        let [first, second]: [BufferArg; 2] = bound;
        fill_both::launch(client, count, dim, starts, lengths, first, second)
    };
    let left = spans.ran(&words, bound);
    let mut expected = words;
    for (unit, span) in spans.iter() {
        for at in span {
            expected[at as usize] = expected_by(unit, at);
            if at % 3 == 0 {
                expected[at as usize + 1] = at;
            }
        }
    }
    assert_eq!(left, expected);
}

#[cube(launch)]
fn fold_each(starts: &[u32], lengths: &[u32], words: &mut [Atomic<u32>]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        let value = stored_by(ABSOLUTE_POS as u32, at);
        let word = (at * 7 % FOLD_WORDS) as usize;
        let row = FOLD_WORDS as usize;
        words[word].fetch_add(value);
        words[row + word].fetch_min(value);
        words[2 * row + word].fetch_max(value);
        words[3 * row + word].fetch_or(value);
        words[4 * row + word].fetch_and(value);
        words[5 * row + word].fetch_xor(value);
        words[6 * row].fetch_add(1);
    }
}

/// Checks that every record of `spans` is folded into its words once.
fn check_folded(spans: &Spans) {
    let row = FOLD_WORDS as usize;
    let mut words = vec![0; 7 * row];
    words[row..2 * row].fill(u32::MAX);
    words[4 * row..5 * row].fill(u32::MAX);
    let left = spans.ran(&words, |client, count, dim, [starts, lengths], [words]| {
        fold_each::launch(client, count, dim, starts, lengths, words)
    });
    let mut expected = words;
    for (unit, span) in spans.iter() {
        for at in span {
            let value = expected_by(unit, at);
            let word = (at * 7 % FOLD_WORDS) as usize;
            expected[word] = expected[word].wrapping_add(value);
            expected[row + word] = expected[row + word].min(value);
            expected[2 * row + word] = expected[2 * row + word].max(value);
            expected[3 * row + word] |= value;
            expected[4 * row + word] &= value;
            expected[5 * row + word] ^= value;
            expected[6 * row] += 1;
        }
    }
    assert_eq!(left, expected, "{} units", spans.lengths.len());
}

#[test]
fn every_kind_of_fold_takes_each_record_once() {
    check_folded(&Spans::with_long(4000, 1234, |unit| unit % 7 / 5));
}

#[test]
fn a_few_units_share_their_folds_out() {
    for unit_count in [4, 8, 12, 64, 68, 512, 516] {
        check_folded(&Spans::with_long(unit_count, 1, |unit| {
            u32::from(unit == 2)
        }));
    }
}

#[test]
fn units_there_are_none_of_do_not_run() {
    let client = client();
    let lengths = [vec![3, 0, 5, 2], vec![u32::MAX; 1 << 14]].concat();
    let [starts, lengths] = [&vec![0; lengths.len()], &lengths].map(|words| {
        let words = buffer(&client, words);
        argument(&words, 4)
    });
    let folded = buffer(&client, &[0; 7 * FOLD_WORDS as usize]);
    let (count, dim) = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(4));
    let words = argument(&folded, 7 * FOLD_WORDS as usize);
    fold_each::launch(&client, count, dim, starts, lengths, words);
    let bytes = client.read_one(folded).expect("the kernel should run");
    assert_eq!(u32::from_bytes(&bytes)[6 * FOLD_WORDS as usize], 10);
}

#[cube(launch)]
fn fold_and_fill(starts: &[u32], lengths: &[u32], sums: &mut [Atomic<u32>], output: &mut [u32]) {
    let start = starts[ABSOLUTE_POS];
    for at in start..start + lengths[ABSOLUTE_POS] {
        sums[(at % MET_WORDS) as usize].fetch_add(at);
        output[at as usize] = stored_by(ABSOLUTE_POS as u32, at);
    }
}

#[test]
fn stores_and_folds_share_a_packed_log() {
    let spans = Spans::with_long(5000, 4321, |unit| u32::from(unit % 9 == 0));
    let sums = buffer(&client(), &[0; MET_WORDS as usize]);
    let words = spans.words();
    let left = spans.ran(&words, |client, count, dim, [starts, lengths], [output]| {
        let sums = argument(&sums, MET_WORDS as usize);
        fold_and_fill::launch(client, count, dim, starts, lengths, sums, output)
    });
    let mut expected = words;
    let mut expected_sums = [0; MET_WORDS as usize];
    for (unit, span) in spans.iter() {
        for at in span {
            expected_sums[(at % MET_WORDS) as usize] += at;
            expected[at as usize] = expected_by(unit, at);
        }
    }
    assert!(left == expected, "the units should fill their spans");
    let sums = client().read_one(sums).expect("the kernel should run");
    assert_eq!(u32::from_bytes(&sums), expected_sums);
    spans.assert_packed(2);
}
