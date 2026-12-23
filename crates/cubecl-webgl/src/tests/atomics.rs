//! Atomic operations on words that units share. The results have to match some order of the units.

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_server::runtime::Runtime;

use crate::WebGlRuntime;

/// Units per cube in every test.
const DIM: u32 = 4;
/// Number of words that the units share.
const WORDS: u32 = 7;

pub fn client() -> Client {
    WebGlRuntime::client(&Default::default())
}

pub fn buffer(client: &Client, values: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(values))
}

pub fn argument(handle: &Handle, length: usize) -> BufferArg {
    // SAFETY: no test binds more elements than its buffer holds.
    unsafe { BufferArg::from_raw_parts(handle.clone(), length) }
}

pub fn numbers(length: u32) -> Vec<u32> {
    (0..length)
        .map(|at| at.wrapping_mul(0x9E37_79B9) >> 7)
        .collect()
}

/// The results of a launch.
pub struct Outcome {
    /// The shared words.
    pub words: Vec<u32>,
    /// The word that each unit stored for itself.
    pub output: Vec<u32>,
}

/// Runs a kernel on `words`, with one unit for each element of `input`.
pub fn ran(
    words: &[u32],
    input: &[u32],
    launch: impl FnOnce(&Client, CubeCount, CubeDim, [BufferArg; 3]),
) -> Result<Outcome, String> {
    let client = client();
    let shared = buffer(&client, words);
    let output = buffer(&client, &vec![99; input.len()]);
    let bound = [
        argument(&buffer(&client, input), input.len()),
        argument(&shared, words.len()),
        argument(&output, input.len()),
    ];
    let count = CubeCount::Static(input.len() as u32 / DIM, 1, 1);
    launch(&client, count, CubeDim::new_1d(DIM), bound);
    let read = |handle| {
        let bytes = client.read_one(handle);
        let bytes = bytes.map_err(|error| format!("{error}"))?;
        Ok::<_, String>(u32::from_bytes(&bytes).to_vec())
    };
    Ok(Outcome {
        words: read(shared)?,
        output: read(output)?,
    })
}

/// Returns the units of `input` that use each word.
fn meeting(input: &[u32]) -> Vec<Vec<u32>> {
    let of = |word| (0..).zip(input).filter(move |it| it.1 % WORDS == word);
    (0..WORDS)
        .map(|word| of(word).map(|(unit, _)| unit).collect())
        .collect()
}

#[cube(launch)]
fn count_each(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    words[(value % WORDS) as usize].fetch_add(value);
    output[ABSOLUTE_POS] = value;
}

#[test]
fn sums_nobody_looks_back_at_are_exact_and_wrap() {
    let mut input = numbers(4 * 5000);
    input[..2000].fill(u32::MAX);
    let start: Vec<u32> = (0..WORDS).map(|word| word * 1000).collect();
    let outcome = ran(
        &start,
        &input,
        |client, count, dim, [input, words, output]| {
            count_each::launch(client, count, dim, input, words, output)
        },
    );
    let outcome = outcome.expect("the kernel should run");
    let mut expected = start;
    input.iter().for_each(|value| {
        let word = &mut expected[(value % WORDS) as usize];
        *word = word.wrapping_add(*value);
    });
    assert_eq!(outcome.words, expected);
    assert_eq!(outcome.output, input);
}

#[test]
fn more_units_than_a_draw_blends_still_sum_exactly() {
    // Every digit has its maximum value, and all but the last few units use the same word. The sums
    // of its digits would exceed 2^24 in a single draw.
    let count = (1 << 20) + (1 << 17);
    let mut input = vec![u32::MAX; count];
    input[count - 5..].fill(1);
    let start = [0; WORDS as usize];
    let outcome = ran(
        &start,
        &input,
        |client, count, dim, [input, words, output]| {
            count_each::launch(client, count, dim, input, words, output)
        },
    );
    let mut expected = start;
    expected[(u32::MAX % WORDS) as usize] = (count as u32 - 5).wrapping_neg();
    expected[1] = 5;
    assert_eq!(outcome.expect("the kernel should run").words, expected);
}

#[cube(launch)]
fn append(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    let rest = value % 3;
    if rest > 0 {
        let slot = words[2].fetch_add(1);
        output[slot as usize] = value;
    }
}

#[test]
fn a_counter_gives_every_unit_a_slot_of_its_own() {
    let input = numbers(4 * 3000);
    let outcome = ran(&[5, 6, 0, 8], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        append::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let mut kept: Vec<u32> = input
        .into_iter()
        .filter(|value| !value.is_multiple_of(3))
        .collect();
    let (appended, rest) = outcome.output.split_at(kept.len());
    let mut appended = appended.to_vec();
    appended.sort_unstable();
    kept.sort_unstable();
    assert_eq!(appended, kept);
    assert!(rest.iter().all(|value| *value == 99));
    assert_eq!(outcome.words, [5, 6, kept.len() as u32, 8]);
}

#[cube(launch)]
fn number_in_word(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let word = input[ABSOLUTE_POS] % WORDS;
    output[ABSOLUTE_POS] = words[word as usize].fetch_add(1);
}

/// Checks that the units of each word got the numbers from zero up.
fn check_numbers(input: &[u32]) {
    let outcome = ran(&[0; WORDS as usize], input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        number_in_word::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    for (units, total) in meeting(input).iter().zip(outcome.words) {
        assert_eq!(total, units.len() as u32);
        let got = units.iter().map(|unit| outcome.output[*unit as usize]);
        let mut got: Vec<u32> = got.collect();
        got.sort_unstable();
        assert_eq!(got, (0..total).collect::<Vec<_>>());
    }
}

#[test]
fn many_units_of_a_word_get_numbers_of_their_own() {
    check_numbers(&numbers(4 * 3000));
}

#[test]
fn a_few_units_of_a_word_get_numbers_of_their_own() {
    check_numbers(&numbers(16));
}

#[cube(launch)]
fn combine(
    input: &[u32],
    words: &mut [Atomic<u32>],
    output: &mut [u32],
    #[comptime] operation: u32,
    #[comptime] is_used: bool,
) {
    let value = input[ABSOLUTE_POS];
    let word = &words[(value % WORDS) as usize];
    let held = match operation {
        0 => word.fetch_min(value),
        1 => word.fetch_max(value),
        2 => word.fetch_and(value | 0xFF),
        3 => word.fetch_or(value),
        4 => word.fetch_xor(value),
        _ => word.fetch_sub(value),
    };
    if is_used {
        output[ABSOLUTE_POS] = held;
    }
}

/// Checks the result of each operation on the words. `is_used` selects whether units use the
/// returned values.
fn check_operations(is_used: bool) {
    let operations: [fn(u32, u32) -> u32; 6] = [
        |held, value| held.min(value),
        |held, value| held.max(value),
        |held, value| held & (value | 0xFF),
        |held, value| held | value,
        |held, value| held ^ value,
        |held, value| held.wrapping_sub(value),
    ];
    let input = numbers(4 * 500);
    let start = [
        0x0F0F_0F0F,
        0,
        u32::MAX,
        0x8000_0001,
        1 << 20,
        77,
        0x1234_5678,
    ];
    for (number, operation) in (0..).zip(operations) {
        let outcome = ran(&start, &input, |client, count, dim, bound| {
            let [input, words, output] = bound;
            combine::launch(client, count, dim, input, words, output, number, is_used)
        });
        let mut expected = start;
        input.iter().for_each(|value| {
            let word = &mut expected[(value % WORDS) as usize];
            *word = operation(*word, *value);
        });
        let outcome = outcome.expect("the kernel should run");
        assert_eq!(outcome.words, expected, "operation {number}");
    }
}

#[test]
fn every_operation_nobody_looks_back_at_combines_all_units() {
    check_operations(false);
}

#[test]
fn every_operation_units_look_back_at_combines_all_units() {
    check_operations(true);
}

#[cube(launch)]
fn combine_signed(input: &[u32], words: &mut [Atomic<i32>], output: &mut [u32]) {
    let value = i32::reinterpret(input[ABSOLUTE_POS] << 7);
    words[0].fetch_min(value);
    words[1].fetch_max(value);
    output[ABSOLUTE_POS] = u32::reinterpret(words[2].fetch_min(value));
}

#[test]
fn signed_numbers_compare_as_such() {
    let input = numbers(4 * 100);
    let outcome = ran(&[0; 3], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        combine_signed::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let values: Vec<i32> = input.iter().map(|value| (value << 7) as i32).collect();
    let least = values.iter().copied().fold(0, i32::min);
    let greatest = values.iter().copied().fold(0, i32::max);
    assert!(least < 0 && greatest > 0);
    let words: Vec<i32> = outcome.words.iter().map(|word| *word as i32).collect();
    assert_eq!(words, [least, greatest, least]);
}

#[cube(launch)]
fn combine_floats(input: &[u32], words: &mut [Atomic<f32>], output: &mut [u32]) {
    let value = f32::cast_from(input[ABSOLUTE_POS] % 1000) - 300.0;
    words[0].fetch_add(value);
    words[1].fetch_min(value);
    words[2].fetch_max(value);
    words[3].fetch_sub(value);
    words[4].fetch_max(value);
    let held = words[5].fetch_add(value);
    output[ABSOLUTE_POS] = u32::cast_from(held > -1.0e9f32);
}

#[test]
fn floats_add_and_compare() {
    let input = numbers(4 * 100);
    let start = [0.5, 0.0, 0.0, 0.0, f32::NAN, 0.0].map(f32::to_bits);
    let outcome = ran(&start, &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        combine_floats::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let values: Vec<f32> = input
        .iter()
        .map(|value| (value % 1000) as f32 - 300.0)
        .collect();
    // Every partial sum is exact.
    let sum: f32 = values.iter().sum();
    let least = values.iter().copied().fold(0.0, f32::min);
    let greatest = values.iter().copied().fold(0.0, f32::max);
    let words: Vec<f32> = outcome
        .words
        .iter()
        .map(|word| f32::from_bits(*word))
        .collect();
    assert_eq!(words, [sum + 0.5, least, greatest, -sum, greatest, sum]);
}

#[cube(launch)]
fn swap(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let word = input[ABSOLUTE_POS] % WORDS;
    output[ABSOLUTE_POS] = words[word as usize].exchange(ABSOLUTE_POS as u32 + 100);
}

#[test]
fn exchanges_lose_and_repeat_nothing() {
    let input = numbers(4 * 300);
    let start: Vec<u32> = (0..WORDS).collect();
    let outcome = ran(&start, &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        swap::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    for (word, units) in meeting(&input).iter().enumerate() {
        let got = units.iter().map(|unit| outcome.output[*unit as usize]);
        let mut seen: Vec<u32> = got.chain([outcome.words[word]]).collect();
        let put = units.iter().map(|unit| unit + 100);
        let mut there: Vec<u32> = put.chain([start[word]]).collect();
        seen.sort_unstable();
        there.sort_unstable();
        assert_eq!(seen, there);
    }
}

#[cube(launch)]
fn take_first(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let word = input[ABSOLUTE_POS] % WORDS;
    let own = ABSOLUTE_POS as u32 + 1;
    output[ABSOLUTE_POS] = words[word as usize].compare_exchange_weak(0, own);
}

#[test]
fn one_unit_wins_each_compare_exchange() {
    let input = numbers(4 * 300);
    let outcome = ran(&[0; WORDS as usize], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        take_first::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    for (word, units) in meeting(&input).iter().enumerate() {
        let winner = outcome.words[word];
        assert!(units.contains(&(winner - 1)));
        for unit in units {
            let expected = if *unit == winner - 1 { 0 } else { winner };
            assert_eq!(outcome.output[*unit as usize], expected);
        }
    }
}

#[cube(launch)]
fn add_by_exchange(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let word = &words[(input[ABSOLUTE_POS] % WORDS) as usize];
    let mut held = word.load();
    let mut is_done = false;
    while !is_done {
        let seen = word.compare_exchange_weak(held, held + 1);
        is_done = seen == held;
        held = seen;
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn a_loop_of_compare_exchanges_adds() {
    let input = numbers(4 * 50);
    let outcome = ran(&[0; WORDS as usize], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        add_by_exchange::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let totals = meeting(&input).into_iter().map(|units| units.len() as u32);
    assert_eq!(outcome.words, totals.collect::<Vec<_>>());
}

#[cube(launch)]
fn spin(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    while words[0].load() == 0 {}
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
}

#[test]
fn waiting_for_a_store_that_never_comes_is_an_error() {
    let outcome = ran(&[0; 4], &numbers(4), |client, count, dim, bound| {
        let [input, words, output] = bound;
        spin::launch(client, count, dim, input, words, output)
    });
    let error = outcome.err().expect("the loop should not end");
    assert!(error.contains("goes on after"), "{error}");
}

#[cube(launch)]
fn lock(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    while words[0].exchange(1) == 1 {}
    output[0] += input[ABSOLUTE_POS];
    words[0].store(0);
}

#[test]
fn a_lock_others_wait_for_in_a_loop_is_an_error() {
    // The unit that holds the lock only continues once every unit has left the loop, which none of
    // the others can.
    let outcome = ran(&[0; 4], &numbers(4), |client, count, dim, bound| {
        let [input, words, output] = bound;
        lock::launch(client, count, dim, input, words, output)
    });
    let error = outcome.err().expect("the loop should not end");
    assert!(error.contains("goes on after"), "{error}");
}

#[cube(launch)]
fn wait_for_first(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    if ABSOLUTE_POS == 0 {
        words[0].store(input[0] + 1);
    } else {
        while words[0].load() == 0 {}
    }
    output[ABSOLUTE_POS] = words[0].load();
}

#[test]
fn a_unit_may_wait_for_what_another_stores() {
    let input = numbers(4 * 20);
    let outcome = ran(&[0; 4], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        wait_for_first::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.output, vec![input[0] + 1; input.len()]);
}

#[cube(launch)]
fn share_sums(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let shared = Shared::<[Atomic<u32>]>::new_slice(2usize);
    if UNIT_POS == 0 {
        shared[0].store(0);
        shared[1].store(1000);
    }
    sync_cube();
    let value = input[ABSOLUTE_POS] % 100;
    shared[0].fetch_add(value);
    let held = shared[1].fetch_sub(value);
    sync_cube();
    words[0].fetch_max(held);
    output[ABSOLUTE_POS] = shared[0].load() + shared[1].load();
}

#[test]
fn cubes_have_atomic_words_of_their_own() {
    let input = numbers(4 * 300);
    let outcome = ran(&[0; 4], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        share_sums::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.output, vec![1000; input.len()]);
    assert_eq!(outcome.words, [1000, 0, 0, 0]);
}

#[cube(launch)]
fn count_alone(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let shared = Shared::<[Atomic<u32>]>::new_slice(1usize);
    shared[0].store(input[CUBE_POS]);
    let mut sum = 0;
    for round in 0..5u32 {
        sum += shared[0].fetch_add(round);
    }
    words[0].fetch_add(1);
    output[CUBE_POS] = sum + shared[0].load();
}

#[test]
fn a_unit_alone_in_its_cube_shares_words_with_itself() {
    let input = numbers(40);
    let outcome = ran(&[0; 4], &input, |client, _, _, bound| {
        let [input, words, output] = bound;
        let count = CubeCount::Static(40, 1, 1);
        count_alone::launch(client, count, CubeDim::new_1d(1), input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let expected = input.iter().map(|value| value * 6 + 1 + 3 + 6 + 10);
    assert_eq!(outcome.output, expected.collect::<Vec<_>>());
    assert_eq!(outcome.words[0], 40);
}

#[cube(launch)]
fn count_in_rounds(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let mut sum = 0;
    for round in 0..WORDS {
        if input[ABSOLUTE_POS] % 2 == round % 2 {
            sum += words[round as usize].fetch_add(1);
        }
    }
    output[ABSOLUTE_POS] = sum;
}

#[test]
fn a_loop_counts_on_a_word_of_each_iteration() {
    let input = numbers(4 * 100);
    let outcome = ran(&[0; WORDS as usize], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        count_in_rounds::launch(client, count, dim, input, words, output)
    });
    let outcome = outcome.expect("the kernel should run");
    let odd = input.iter().filter(|value| *value % 2 == 1).count() as u32;
    let even = input.len() as u32 - odd;
    let expected: Vec<u32> = (0..WORDS).map(|it| [even, odd][it as usize % 2]).collect();
    assert_eq!(outcome.words, expected);
    let sum = |count: u32, rounds: u32| rounds * (count * count.saturating_sub(1) / 2);
    assert_eq!(
        outcome.output.iter().sum::<u32>(),
        sum(even, 4) + sum(odd, 3)
    );
}

#[test]
fn words_may_start_anywhere_in_a_page() {
    let client = client();
    let input = numbers(4 * 100);
    let all = buffer(&client, &[7; 256]);
    let part = all.clone().offset_start(128 * 4).offset_end(120 * 4);
    let output = buffer(&client, &vec![0; input.len()]);
    count_each::launch(
        &client,
        CubeCount::Static(100, 1, 1),
        CubeDim::new_1d(DIM),
        argument(&buffer(&client, &input), input.len()),
        argument(&part, 8),
        argument(&output, input.len()),
    );
    let mut expected = [7u32; 256];
    input.iter().for_each(|value| {
        let word = &mut expected[128 + (value % WORDS) as usize];
        *word = word.wrapping_add(*value);
    });
    let bytes = client.read_one(all).expect("the kernel should run");
    assert_eq!(u32::from_bytes(&bytes), expected);
}

#[cube(launch)]
fn count_vectors(input: &[u32], words: &mut [Atomic<Vector<u32, Const<2>>>], output: &mut [u32]) {
    words[0].fetch_add(Vector::new(1));
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
}

#[test]
fn an_atomic_vector_is_refused_by_name() {
    let outcome = ran(&[0; 4], &numbers(4), |client, count, dim, bound| {
        let [input, words, output] = bound;
        count_vectors::launch(client, count, dim, input, words, output)
    });
    let error = outcome.err().expect("it should be refused");
    assert!(error.contains("atomics"), "{error}");
}
