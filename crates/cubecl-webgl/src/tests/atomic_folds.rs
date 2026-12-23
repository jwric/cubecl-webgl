//! Atomic operations whose results are unused. The outcome has to match what every order of the
//! units gives.

use cubecl_core::{self as cubecl, prelude::*};

use crate::tests::atomics::{argument, buffer, client, numbers, ran};

/// Side of the square that units cover parts of.
const SIDE: u32 = 8;
/// Number of words that the units share.
const WORDS: u32 = 7;

#[cube(launch)]
fn cover(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    let first_x = value % 5;
    let first_y = value / 5 % 5;
    let past_x = first_x + value / 25 % 4;
    let past_y = first_y + value / 100 % 4;
    for y in first_y..past_y {
        for x in first_x..past_x {
            let at = y * SIDE + x;
            words[at as usize].fetch_add(value);
            words[(SIDE * SIDE + at) as usize].fetch_add(1);
        }
    }
    output[ABSOLUTE_POS] = value;
}

#[test]
fn loops_only_the_device_ends_count_every_iteration() {
    let input = numbers(4 * 700);
    let start = [3; (2 * SIDE * SIDE) as usize];
    let outcome = ran(&start, &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        cover::launch(client, count, dim, input, words, output)
    });
    let mut expected = start;
    for value in &input {
        let [x, y] = [value % 5, value / 5 % 5];
        let [width, height] = [value / 25 % 4, value / 100 % 4];
        for at in (y..y + height).flat_map(|y| (x..x + width).map(move |x| y * SIDE + x)) {
            let sum = &mut expected[at as usize];
            *sum = sum.wrapping_add(*value);
            expected[(SIDE * SIDE + at) as usize] += 1;
        }
    }
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.words, expected);
    assert_eq!(outcome.output, input);
}

#[cube(launch)]
fn sum_down(input: &[u32], words: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    for round in 0..value & 0xfff_ffffu32 {
        words[((value + round) % WORDS) as usize].fetch_add(round + 1);
    }
    output[ABSOLUTE_POS] = value;
}

#[test]
fn a_loop_that_could_be_far_longer_than_it_is_runs() {
    let input: Vec<u32> = (0..4 * 200)
        .map(|unit| ((unit % 9) << 28) | (unit % 5))
        .collect();
    let outcome = ran(&[0; WORDS as usize], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        sum_down::launch(client, count, dim, input, words, output)
    });
    let mut expected = [0u32; WORDS as usize];
    for value in &input {
        for round in 0..value & 0xfff_ffff {
            expected[(value.wrapping_add(round) % WORDS) as usize] += round + 1;
        }
    }
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.words, expected);
}

#[cube(launch)]
fn sum_rounds(
    input: &[u32],
    words: &mut [Atomic<u32>],
    output: &mut [u32],
    #[comptime] rounds: u32,
    #[comptime] stride: u32,
) {
    let value = input[ABSOLUTE_POS];
    for round in 0..rounds {
        let word = round * stride % WORDS;
        words[word as usize].fetch_add(value + round);
    }
    output[ABSOLUTE_POS] = value;
}

/// Checks the sums after `unit_count` units ran `rounds` rounds, each round `stride` words further
/// than the last.
fn check_rounds(unit_count: u32, rounds: u32, stride: u32) {
    // Every digit is close to its maximum.
    let input = vec![u32::MAX - rounds; unit_count as usize];
    let outcome = ran(&[0; WORDS as usize], &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        sum_rounds::launch(client, count, dim, input, words, output, rounds, stride)
    });
    let mut expected = [0u32; WORDS as usize];
    for round in 0..rounds {
        let word = round * stride % WORDS;
        let added = (u32::MAX - rounds + round).wrapping_mul(unit_count);
        let sum = &mut expected[word as usize];
        *sum = sum.wrapping_add(added);
    }
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.words, expected);
}

#[test]
fn more_records_than_a_draw_blends_sum_exactly() {
    check_rounds(4096, 600, 1);
}

#[test]
fn more_records_than_a_log_holds_are_folded_a_batch_at_a_time() {
    check_rounds((1 << 20) + 64, 9, 1);
}

#[test]
fn every_iteration_on_one_word_is_joined() {
    check_rounds(4 * 300, 5, 0);
}

#[cube(launch)]
fn change_own(
    input: &[u32],
    words: &mut [Atomic<u32>],
    output: &mut [u32],
    #[comptime] steps: u32,
) {
    let value = input[ABSOLUTE_POS];
    let word = &words[ABSOLUTE_POS];
    match steps {
        0 => {
            word.fetch_add(value);
            output[ABSOLUTE_POS] = word.load();
        }
        1 => {
            word.fetch_add(value);
            if value % 2 != 1 {
                word.store(value / 2);
            }
        }
        _ => {
            for round in 0..4u32 {
                word.fetch_or(value << round);
                if value % 3 != round {
                    word.fetch_add(round + 1);
                }
                word.fetch_max(1000);
                word.fetch_sub(value % 100);
            }
        }
    }
}

/// Checks the word of each unit after `change_own` with `steps`. `expected` computes it from the
/// word's first value and the unit's input. Returns the output of the units.
fn check_own(steps: u32, expected: fn(u32, u32) -> u32) -> Vec<u32> {
    let input = numbers(4 * 100);
    let start: Vec<u32> = (0..400).map(|at| at * 11).collect();
    let outcome = ran(&start, &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        change_own::launch(client, count, dim, input, words, output, steps)
    });
    let outcome = outcome.expect("the kernel should run");
    let each = start.into_iter().zip(input);
    let expected: Vec<u32> = each.map(|(held, value)| expected(held, value)).collect();
    assert_eq!(outcome.words, expected);
    outcome.output
}

#[test]
fn a_unit_loads_the_sum_it_added_to() {
    let loaded = check_own(0, |held, value| held + value);
    let start = (0..400).map(|at| at * 11);
    let sums = start.zip(numbers(400)).map(|(held, value)| held + value);
    assert_eq!(loaded, sums.collect::<Vec<_>>());
}

#[test]
fn a_store_replaces_the_sum_before_it() {
    check_own(1, |held, value| match value % 2 {
        0 => value / 2,
        _ => held + value,
    });
}

#[test]
fn unlike_operations_of_a_unit_keep_their_order() {
    check_own(2, |held, value| {
        (0..4).fold(held, |held, round| {
            let held = held | value << round;
            let held = held.wrapping_add(if value % 3 != round { round + 1 } else { 0 });
            held.max(1000).wrapping_sub(value % 100)
        })
    });
}

#[cube(launch)]
fn change_both(
    input: &[u32],
    first: &mut [Atomic<u32>],
    second: &mut [Atomic<u32>],
    #[comptime] is_apart: bool,
) {
    let value = input[ABSOLUTE_POS];
    let (one, other) = (&first[ABSOLUTE_POS], &second[ABSOLUTE_POS]);
    one.fetch_min(value);
    other.fetch_add(value % 9);
    one.fetch_xor(value / 2);
    if is_apart {
        one.fetch_and(value | 0xFFF);
        one.fetch_max(77);
        one.fetch_sub(5);
        one.fetch_or(value % 4);
        other.fetch_min(value);
        other.fetch_xor(value / 2);
        other.fetch_and(value | 0xFFF);
        other.fetch_max(77);
        other.fetch_sub(5);
        other.fetch_or(value % 4);
    }
    other.fetch_max(9);
}

/// Runs `change_both` on two bindings of one buffer, the second of which starts at `second_word`,
/// and returns the buffer.
fn changed_both(second_word: u64, is_apart: bool) -> Vec<u32> {
    let (client, input) = (client(), numbers(4 * 16));
    let all = buffer(&client, &[1 << 20; 128]);
    let word_bytes = |words: u64| words * 4;
    let first = all.clone().offset_end(word_bytes(64));
    let second = all.clone().offset_start(word_bytes(second_word));
    let second = second.offset_end(word_bytes(64 - second_word));
    change_both::launch(
        &client,
        CubeCount::Static(16, 1, 1),
        CubeDim::new_1d(4),
        argument(&buffer(&client, &input), 64),
        argument(&first, 64),
        argument(&second, 64),
        is_apart,
    );
    let bytes = client.read_one(all).expect("the kernel should run");
    u32::from_bytes(&bytes).to_vec()
}

#[test]
fn a_word_changed_through_two_bindings_keeps_the_order() {
    let words = changed_both(0, false);
    let expected = numbers(64).into_iter().map(|value| {
        let held = (1 << 20).min(value) + value % 9;
        (held ^ (value / 2)).max(9)
    });
    assert_eq!(words[..64], expected.collect::<Vec<_>>());
}

#[test]
fn more_kinds_of_operations_than_a_record_names_all_run() {
    let words = changed_both(64, true);
    let last = |held: u32, value: u32| ((held & (value | 0xFFF)).max(77) - 5) | (value % 4);
    let first = numbers(64).into_iter().map(|value| {
        let held = (1 << 20).min(value) ^ (value / 2);
        last(held, value)
    });
    let second = numbers(64).into_iter().map(|value| {
        let held = ((1 << 20) + value % 9).min(value) ^ (value / 2);
        last(held, value).max(9)
    });
    assert_eq!(words, first.chain(second).collect::<Vec<_>>());
}

#[cube(launch)]
fn sum_floats(input: &[u32], words: &mut [Atomic<f32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS] % 64;
    for round in 0..value % 6 {
        let word = &words[(round % 3) as usize];
        word.fetch_add(f32::cast_from(value) * 0.25);
        word.fetch_sub(f32::cast_from(round));
    }
    output[ABSOLUTE_POS] = value;
}

#[test]
fn floats_of_every_iteration_add_up() {
    let input = numbers(4 * 200);
    let start = [0.5f32, 1.0, -8.0].map(f32::to_bits);
    let outcome = ran(&start, &input, |client, count, dim, bound| {
        let [input, words, output] = bound;
        sum_floats::launch(client, count, dim, input, words, output)
    });
    // Every partial sum is exact.
    let mut expected = [0.5f32, 1.0, -8.0];
    for value in input.iter().map(|value| value % 64) {
        for round in 0..value % 6 {
            expected[round as usize % 3] += value as f32 * 0.25 - round as f32;
        }
    }
    let outcome = outcome.expect("the kernel should run");
    assert_eq!(outcome.words, expected.map(f32::to_bits));
}
