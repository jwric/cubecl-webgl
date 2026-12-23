//! Stores to adjacent words, at addresses only known on the GPU. The results have to match running
//! the units one after another.

use cubecl_core::{self as cubecl, prelude::*};

use crate::{
    compute::RecordPacker,
    setting::setting,
    tests::atomics::{argument, buffer, client, numbers},
};

/// Number of units.
const UNITS: u32 = 4096;
/// Number of texels they store to. There are fewer than units, so some units share a texel.
const TEXELS: u32 = 3000;
/// Initial value of every word.
const BEFORE: u32 = 7;
/// Number of words in the buffer after those bound to the kernel.
const WORDS_PAST: usize = 9;
const WORD_BYTES: u64 = 4;

/// A launch whose units each read a place from a buffer and store there.
struct Places {
    /// The texel of each unit. Some are outside the bound words.
    places: Vec<u32>,
    /// Number of words bound to the kernel.
    word_count: usize,
}

impl Places {
    /// Picks places among [`TEXELS`] texels, the last of which are past the end of `word_count`
    /// words.
    fn new(word_count: usize) -> Self {
        let places = numbers(UNITS).into_iter().map(|number| number % TEXELS);
        Self {
            places: places.collect(),
            word_count,
        }
    }

    /// Gives each unit a place of its own, inside the bound words.
    fn apart() -> Self {
        let places = (0..UNITS).map(|unit| unit * 2731 % UNITS);
        Self {
            places: places.collect(),
            word_count: UNITS as usize * 4,
        }
    }

    /// Runs a kernel on the places, with the words bound `BINDINGS` times, and checks the result
    /// against `store`. For each unit, `store` receives the unit's number, its place, and a
    /// function that stores a value to a word.
    fn check<const BINDINGS: usize>(
        &self,
        launch: impl FnOnce(&Client, CubeCount, CubeDim, BufferArg, [BufferArg; BINDINGS]),
        store: impl Fn(u32, u32, &mut dyn FnMut(u32, u32)),
    ) {
        let client = client();
        let before = vec![BEFORE; self.word_count + WORDS_PAST];
        let words = buffer(&client, &before);
        let places = argument(&buffer(&client, &self.places), self.places.len());
        let given = words.clone().offset_end(WORDS_PAST as u64 * WORD_BYTES);
        let bound = core::array::from_fn(|_| argument(&given, self.word_count));
        let count = CubeCount::Static(UNITS / 64, 1, 1);
        launch(&client, count, CubeDim::new_1d(64), places, bound);
        let bytes = client.read_one(words).expect("the kernel should run");
        let mut expected = before;
        for (unit, place) in (0..).zip(&self.places) {
            let inside = &mut expected[..self.word_count];
            store(unit, *place, &mut |word, value| {
                if let Some(held) = inside.get_mut(word as usize) {
                    *held = value;
                }
            });
        }
        let left = u32::from_bytes(&bytes);
        let wrong = left
            .iter()
            .zip(&expected)
            .position(|(one, other)| one != other);
        assert_eq!(wrong, None, "the first wrong word of {}", self.word_count);
    }
}

/// Returns buffer lengths that end with a texel and inside one.
fn word_counts() -> [usize; 4] {
    let whole = TEXELS as usize * 4 - 400;
    [whole, whole + 1, whole + 2, whole + 3]
}

#[cube(launch)]
fn paint(places: &[u32], start: u32, output: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    let at = (start + places[ABSOLUTE_POS] * 4) as usize;
    output[at] = unit;
    output[at + 1] = unit + 10000;
    output[at + 2] = unit + 20000;
    output[at + 3] = unit + 30000;
}

#[test]
fn four_words_go_where_their_first_does_wherever_the_buffer_ends() {
    for word_count in word_counts() {
        for start in 0..5 {
            Places::new(word_count).check(
                |client, count, dim, places, [output]| {
                    paint::launch(client, count, dim, places, start, output)
                },
                |unit, place, store| {
                    for lane in 0..4 {
                        store(start + place * 4 + lane, unit + lane * 10000);
                    }
                },
            );
        }
    }
}

#[cube(launch)]
fn trail(places: &[u32], output: &mut [u32], #[comptime] store_count: u32) {
    let at = places[ABSOLUTE_POS] * 4;
    #[unroll]
    for step in 0..store_count {
        output[(at + step) as usize] = ABSOLUTE_POS as u32 * 8 + step;
    }
}

#[test]
fn runs_of_any_length_are_stored_whole() {
    for store_count in 1..8 {
        Places::new(word_counts()[0]).check(
            |client, count, dim, places, [output]| {
                trail::launch(client, count, dim, places, output, store_count)
            },
            |unit, place, store| {
                for step in 0..store_count {
                    store(place * 4 + step, unit * 8 + step);
                }
            },
        );
    }
}

#[cube(launch)]
fn change_between(places: &[u32], output: &mut [u32]) {
    let at = places[ABSOLUTE_POS] as usize * 4;
    let mut value = ABSOLUTE_POS as u32;
    output[at] = value;
    value += 5;
    output[at + 1] = value;
    value *= 3;
    output[at + 2] = value;
    value += output[at + 2];
    output[at + 3] = value + output[at];
    value = 0;
    if value > 0 {
        output[0] = value;
    }
}

#[test]
fn each_store_keeps_the_value_it_was_given() {
    // In shared places, a unit could load what another one stored.
    Places::apart().check(
        |client, count, dim, places, [output]| {
            change_between::launch(client, count, dim, places, output)
        },
        |unit, place, store| {
            let third = (unit + 5) * 3;
            let values = [unit, unit + 5, third, third * 2 + unit];
            for (lane, value) in (0..).zip(values) {
                store(place * 4 + lane, value);
            }
        },
    );
}

#[cube(launch)]
fn skip_some(places: &[u32], output: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    let at = places[ABSOLUTE_POS] as usize * 4;
    output[at] = unit;
    if unit.is_multiple_of(3) {
        output[at + 1] = unit + 1;
    }
    output[at + 2] = unit + 2;
    if unit.is_multiple_of(5) {
        terminate!();
    }
    output[at + 3] = unit + 3;
}

#[test]
fn a_store_under_a_condition_is_not_made_for_the_others() {
    Places::new(word_counts()[0]).check(
        |client, count, dim, places, [output]| {
            skip_some::launch(client, count, dim, places, output)
        },
        |unit, place, store| {
            let holds = [true, unit.is_multiple_of(3), true, !unit.is_multiple_of(5)];
            let stored = (0..4).filter(|lane| holds[*lane as usize]);
            stored.for_each(|lane| store(place * 4 + lane, unit + lane));
        },
    );
}

#[cube(launch)]
fn choose(places: &[u32], output: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    let at = places[ABSOLUTE_POS] as usize * 4;
    if unit.is_multiple_of(3) {
        output[at] = unit;
    } else {
        output[at + 1] = unit;
    }
    output[at + 2] = unit;
}

#[test]
fn stores_of_two_branches_stay_apart() {
    Places::new(word_counts()[0]).check(
        |client, count, dim, places, [output]| choose::launch(client, count, dim, places, output),
        |unit, place, store| {
            store(place * 4 + u32::from(!unit.is_multiple_of(3)), unit);
            store(place * 4 + 2, unit);
        },
    );
}

#[cube(launch)]
fn cross(places: &[u32], first: &mut [u32], second: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    let at = places[ABSOLUTE_POS] as usize * 4;
    first[at] = unit;
    second[at + 1] = unit + 100;
    first[at + 1] = unit + 200;
    second[at] = unit + 300;
    second[at + 1] = unit + 400;
    first[at] = unit + 500;
    second[at + 2] = unit + 600;
    first[at + 1] = unit + 700;
    first[at + 2] = unit + 800;
}

#[test]
fn stores_through_two_bindings_of_a_buffer_keep_their_order() {
    Places::new(word_counts()[0]).check(
        |client, count, dim, places, [first, second]| {
            cross::launch(client, count, dim, places, first, second)
        },
        |unit, place, store| {
            for (lane, step) in [(0, 500), (1, 700), (2, 800)] {
                store(place * 4 + lane, unit + step);
            }
        },
    );
}

#[cube(launch)]
fn paint_and_sum(places: &[u32], output: &mut [u32], sum: &mut [Atomic<u32>]) {
    let unit = ABSOLUTE_POS as u32;
    let at = places[ABSOLUTE_POS] as usize * 4;
    output[at] = unit;
    output[at + 1] = unit + 1;
    sum[0].fetch_add(unit);
    output[at + 2] = unit + 2;
    output[at + 3] = unit + 3;
}

#[test]
fn stores_side_by_side_share_a_log_with_a_fold() {
    let sum = buffer(&client(), &[0]);
    Places::new(word_counts()[0]).check(
        |client, count, dim, places, [output]| {
            paint_and_sum::launch(client, count, dim, places, output, argument(&sum, 1))
        },
        |unit, place, store| (0..4).for_each(|lane| store(place * 4 + lane, unit + lane)),
    );
    let bytes = client().read_one(sum).expect("the kernel should run");
    assert_eq!(u32::from_bytes(&bytes), [UNITS * (UNITS - 1) / 2]);
}

/// Number of texels that the unit with the most fills.
const MOST: u32 = 300;

#[cube(launch)]
fn fill(starts: &[u32], lengths: &[u32], start: u32, output: &mut [u32]) {
    let first = starts[ABSOLUTE_POS];
    for texel in first..first + lengths[ABSOLUTE_POS] {
        let at = (start + texel * 4) as usize;
        output[at] = texel;
        output[at + 1] = texel + 1;
        output[at + 2] = texel + 2;
        output[at + 3] = texel + 3;
    }
}

/// Checks that each of `unit_count` units, a multiple of four, fills its own texels from the word
/// `start` on. One unit has far more texels than the others, so the log has to be packed, with
/// `records_per_texel` records for each texel.
fn check_filled(unit_count: u32, start: u32, records_per_texel: u32) {
    let lengths = (0..unit_count).map(|unit| if unit == 611 { MOST } else { unit % 9 / 8 });
    let lengths: Vec<u32> = lengths.collect();
    let starts = lengths.iter().scan(0, |end, length| {
        let start = *end;
        *end += length;
        Some(start)
    });
    let starts: Vec<u32> = starts.collect();
    let texel_count: u32 = lengths.iter().sum();
    // With this many words, running every unit for each texel costs more than a log.
    let mut expected = vec![BEFORE; (1 << 23) / unit_count as usize * 4];
    let client = client();
    let words = buffer(&client, &expected);
    let [starts, lengths] =
        [&starts, &lengths].map(|words| argument(&buffer(&client, words), words.len()));
    let count = CubeCount::Static(unit_count / 4, 1, 1);
    let output = argument(&words, expected.len());
    let dim = CubeDim::new_1d(4);
    fill::launch(&client, count, dim, starts, lengths, start, output);
    for texel in 0..texel_count {
        for lane in 0..4 {
            expected[(start + texel * 4 + lane) as usize] = texel + lane;
        }
    }
    let bytes = client.read_one(words).expect("the kernel should run");
    assert!(
        u32::from_bytes(&bytes) == expected,
        "the units should fill their texels"
    );
    let is_told = ["CUBECL_WEBGL_PACKED_LOGS", "CUBECL_WEBGL_LOG_FRAGMENTS"];
    let is_told = is_told.iter().any(|name| setting(name).is_some());
    let packed = (unit_count, texel_count * records_per_texel);
    let all = RecordPacker::packed();
    assert!(is_told || all.contains(&packed), "{packed:?} in {all:?}");
}

#[test]
fn a_texel_is_one_record_where_its_words_start_one() {
    check_filled(2012, 8, 1);
}

#[test]
fn a_texel_from_the_half_of_another_on_is_two_records() {
    check_filled(2016, 6, 2);
}

#[test]
fn a_texel_from_an_odd_word_on_is_four_records() {
    check_filled(2020, 3, 4);
}
