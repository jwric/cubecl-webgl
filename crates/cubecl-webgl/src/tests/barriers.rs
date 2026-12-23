//! Kernels with barriers and shared memory, checked against plain Rust.

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_server::runtime::Runtime;

use crate::WebGlRuntime;

/// Units per cube in every test.
const DIM: u32 = 4;

fn client() -> Client {
    WebGlRuntime::client(&Default::default())
}

fn buffer(client: &Client, values: &[u32]) -> Handle {
    client.create_from_slice(u32::as_bytes(values))
}

fn argument(handle: &Handle, length: usize) -> BufferArg {
    // SAFETY: every test binds as many elements as its buffer holds.
    unsafe { BufferArg::from_raw_parts(handle.clone(), length) }
}

fn line(cubes: u32) -> (CubeCount, CubeDim) {
    (CubeCount::Static(cubes, 1, 1), CubeDim::new_1d(DIM))
}

/// Runs a kernel on `input` and returns its output, which has the same length.
fn ran(input: &[u32], launch: impl FnOnce(&Client, [BufferArg; 2])) -> Result<Vec<u32>, String> {
    let client = client();
    let output = buffer(&client, &vec![99; input.len()]);
    let bound = [&buffer(&client, input), &output].map(|handle| argument(handle, input.len()));
    launch(&client, bound);
    let bytes = client.read_one(output);
    let bytes = bytes.map_err(|error| format!("{error}"))?;
    Ok(u32::from_bytes(&bytes).to_vec())
}

fn numbers(length: u32) -> Vec<u32> {
    (0..length).map(|at| at * 40503 % 1009).collect()
}

/// Applies `each` to the part of `input` that belongs to each cube.
fn by_cube(input: &[u32], each: impl Fn(&[u32]) -> [u32; DIM as usize]) -> Vec<u32> {
    let (cubes, _) = input.as_chunks::<{ DIM as usize }>();
    cubes.iter().flat_map(|cube| each(cube)).collect()
}

#[cube(launch)]
fn reverse(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    shared[UNIT_POS as usize] = input[ABSOLUTE_POS];
    sync_cube();
    output[ABSOLUTE_POS] = shared[(3 - UNIT_POS) as usize];
}

#[test]
fn units_see_what_others_shared_before_a_barrier() {
    let input = numbers(4 * 700);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(700);
        reverse::launch(client, count, dim, input, output);
    });
    let expected = by_cube(&input, |cube| [cube[3], cube[2], cube[1], cube[0]]);
    assert_eq!(output, Ok(expected));
}

#[test]
fn cubes_along_every_axis_share_their_own_memory() {
    let input = numbers(4 * 3 * 5 * 2);
    let output = ran(&input, |client, [input, output]| {
        let count = CubeCount::Static(3, 5, 2);
        reverse::launch(client, count, CubeDim::new_1d(DIM), input, output);
    });
    let expected = by_cube(&input, |cube| [cube[3], cube[2], cube[1], cube[0]]);
    assert_eq!(output, Ok(expected));
}

/// Keeps a value, a vector, an array and a condition across a barrier.
#[cube(launch)]
fn keep(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let loaded = input[ABSOLUTE_POS];
    let vector = Vector::<u32, Const<2>>::new(loaded + 1);
    let mut array = Array::<u32>::new(3usize);
    for at in 0..3u32 {
        array[at as usize] = loaded * at;
    }
    let is_odd = loaded % 2 == 1;
    shared[UNIT_POS as usize] = loaded;
    sync_cube();
    let other = shared[((UNIT_POS + 1) % 4) as usize];
    array[(other % 3) as usize] += 5;
    let mut sum = vector.extract(0usize) + vector.extract(1usize) + array[0] + array[1] + array[2];
    if is_odd {
        sum += other;
    }
    output[ABSOLUTE_POS] = sum;
}

#[test]
fn a_unit_keeps_its_values_over_a_barrier() {
    let input = numbers(4 * 9);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(9);
        keep::launch(client, count, dim, input, output);
    });
    let expected = by_cube(&input, |cube| {
        core::array::from_fn(|unit| {
            let (own, other) = (cube[unit], cube[(unit + 1) % 4]);
            2 * (own + 1) + 3 * own + 5 + if own % 2 == 1 { other } else { 0 }
        })
    });
    assert_eq!(output, Ok(expected));
}

/// Stores to a local array at dynamic indices, and loads from constant indices in between. NVIDIA's
/// compiler returns an old value for these loads if the array is in a struct.
#[cube(launch)]
fn overwrite_array(input: &[u32], output: &mut [u32]) {
    let loaded = input[ABSOLUTE_POS];
    let mut array = Array::<u32>::new(3usize);
    array[(ABSOLUTE_POS as u32 % 3) as usize] = 0;
    let first = array[0];
    array[(first % 3) as usize] = 1;
    output[ABSOLUTE_POS] = loaded * array[0] + first + array[1] + array[2];
}

#[test]
fn a_local_array_holds_what_was_stored_last() {
    let input = numbers(4 * 9);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(9);
        overwrite_array::launch(client, count, dim, input, output);
    });
    assert_eq!(output, Ok(input));
}

/// A number and an array, with the layout they have in memory.
#[derive(CubeType, CubeTypeMut, Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Shelf {
    at: u32,
    items: [u32; 3],
}

/// Does the same with an array in a struct loaded from a buffer, and once more after a barrier.
#[cube(launch)]
fn overwrite_shelf(input: &[Shelf], output: &mut [Shelf]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut shelf = input[ABSOLUTE_POS];
    shelf.items[(shelf.at % 3) as usize] = 0;
    let first = shelf.items[0];
    shelf.items[(first % 3) as usize] = 1;
    let second = shelf.items[0];
    shared[UNIT_POS as usize] = second;
    sync_cube();
    let other = shared[((UNIT_POS + 1) % 4) as usize];
    shelf.items[(other % 3) as usize] = 5;
    shelf.at = shelf.items[1] + second;
    output[ABSOLUTE_POS] = shelf;
}

/// Returns what `overwrite_shelf` stores for a cube.
fn overwritten(mut cube: [[u32; 4]; DIM as usize]) -> [[u32; 4]; DIM as usize] {
    let item = |index: u32| 1 + index as usize % 3;
    let seconds = cube.each_mut().map(|shelf| {
        shelf[item(shelf[0])] = 0;
        shelf[item(shelf[1])] = 1;
        shelf[1]
    });
    for (unit, shelf) in cube.iter_mut().enumerate() {
        shelf[item(seconds[(unit + 1) % DIM as usize])] = 5;
        shelf[0] = shelf[2] + seconds[unit];
    }
    cube
}

#[test]
fn an_array_in_a_local_struct_holds_what_was_stored_last() {
    let shelves = DIM * 9;
    let input: Vec<u32> = (0..shelves)
        .flat_map(|at| [at * 7, at % 2, at % 5, at % 4])
        .collect();
    let client = client();
    let output = buffer(&client, &vec![99; input.len()]);
    let bound = [&buffer(&client, &input), &output];
    let [from, to] = bound.map(|handle| argument(handle, shelves as usize));
    let (count, dim) = line(9);
    overwrite_shelf::launch(&client, count, dim, from, to);
    let bytes = client
        .read_one(output)
        .expect("the shelves should be written");
    let (units, _) = input.as_chunks::<4>();
    let (cubes, _) = units.as_chunks::<{ DIM as usize }>();
    let expected = cubes.iter().flat_map(|cube| overwritten(*cube));
    let expected: Vec<u32> = expected.flatten().collect();
    assert_eq!(u32::from_bytes(&bytes), expected);
}

/// Passes values around the cube `rounds` times.
#[cube(launch)]
fn pass_around(input: &[u32], output: &mut [u32], rounds: u32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    for round in 0..rounds {
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + 1) % 4) as usize] + round;
        sync_cube();
    }
    output[ABSOLUTE_POS] = held;
}

/// Returns the values of a cube after `rounds` rounds of [`pass_around`].
fn passed(cube: &[u32], rounds: u32) -> [u32; 4] {
    let start: [u32; 4] = core::array::from_fn(|unit| cube[unit]);
    (0..rounds).fold(start, |held, round| {
        core::array::from_fn(|unit| held[(unit + 1) % 4] + round)
    })
}

#[test]
fn the_host_counts_a_loop_with_a_barrier() {
    let input = numbers(4 * 6);
    for rounds in [0, 1, 7] {
        let output = ran(&input, |client, [input, output]| {
            let (count, dim) = line(6);
            pass_around::launch(client, count, dim, input, output, rounds);
        });
        let expected = by_cube(&input, |cube| passed(cube, rounds));
        assert_eq!(output, Ok(expected), "{rounds} rounds");
    }
}

/// Like [`pass_around`], but the first value of each cube gives the number of rounds, up to `most`.
#[cube(launch)]
fn pass_as_told(input: &[u32], output: &mut [u32], most: u32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let rounds = input[CUBE_POS * 4] % 9;
    for round in 0..rounds {
        if round == most {
            break;
        }
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + 1) % 4) as usize] + round;
        sync_cube();
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn each_cube_counts_a_loop_with_a_barrier() {
    let input = numbers(4 * 30);
    for most in [3, 100] {
        let output = ran(&input, |client, [input, output]| {
            let (count, dim) = line(30);
            pass_as_told::launch(client, count, dim, input, output, most);
        });
        let expected = by_cube(&input, |cube| passed(cube, (cube[0] % 9).min(most)));
        assert_eq!(output, Ok(expected), "at most {most}");
    }
}

/// Waits only in cubes whose first value is even.
#[cube(launch)]
fn wait_in_some(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let own = input[ABSOLUTE_POS];
    let mut result = own;
    if input[CUBE_POS * 4] % 2 == 1 {
        result *= 2;
    } else {
        shared[UNIT_POS as usize] = own;
        sync_cube();
        result = shared[(3 - UNIT_POS) as usize] + 1;
    }
    output[ABSOLUTE_POS] = result + own;
}

#[test]
fn a_barrier_may_be_where_only_some_cubes_go() {
    let input = numbers(4 * 40);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(40);
        wait_in_some::launch(client, count, dim, input, output);
    });
    let expected = by_cube(&input, |cube| {
        core::array::from_fn(|unit| match cube[0] % 2 {
            0 => cube[3 - unit] + 1 + cube[unit],
            _ => cube[unit] * 3,
        })
    });
    assert_eq!(output, Ok(expected));
}

/// Uses so much shared memory that a launch with many cubes needs several batches.
#[cube(launch)]
fn share_much(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(8000usize);
    let place = input[ABSOLUTE_POS] % 2000 * 4;
    shared[(place + UNIT_POS) as usize] = CUBE_POS as u32 * 10 + UNIT_POS;
    sync_cube();
    let other = (UNIT_POS + 1) % 4;
    let place = input[CUBE_POS * 4 + other as usize] % 2000 * 4;
    output[ABSOLUTE_POS] = shared[(place + other) as usize];
}

#[test]
fn cubes_run_in_batches_that_change_nothing() {
    let cubes = 5000;
    let input = numbers(4 * cubes);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(cubes);
        share_much::launch(client, count, dim, input, output);
    });
    let expected: Vec<u32> = (0..cubes)
        .flat_map(|cube| (0..4).map(move |unit| cube * 10 + (unit + 1) % 4))
        .collect();
    assert_eq!(output, Ok(expected));
}

#[cube(launch)]
fn wait_for_ever(input: &[u32], output: &mut [u32]) {
    let mut held = input[ABSOLUTE_POS];
    while held != 5000 {
        sync_cube();
        held = (held + 1) % 5000;
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn a_loop_that_never_ends_is_an_error() {
    let output = ran(&[1, 2, 3, 4], |client, [input, output]| {
        let (count, dim) = line(1);
        wait_for_ever::launch(client, count, dim, input, output);
    });
    let error = output.expect_err("the launch should be refused");
    assert!(error.contains("goes on after"), "{error}");
}

/// Stores the multiples of three below the first input value, one after the other. Each `variant`
/// is a separate kernel.
#[cube(launch)]
fn store_until_told(input: &[u32], output: &mut [u32], #[comptime] variant: u32) {
    let mut array = Array::<u32>::new(3usize);
    for at in 0..3u32 {
        array[at as usize] = variant;
    }
    let mut at = 0u32;
    while at < input[0] {
        output[ABSOLUTE_POS] = at;
        array[(at % 3) as usize] = input[(array[0] % 7) as usize];
        sync_cube();
        at += 3;
    }
    output[ABSOLUTE_POS] += array[1];
}

#[test]
fn a_loop_goes_on_until_its_last_unit_leaves() {
    let input = [5, 1, 1, 1, 1, 1, 1, 1].repeat(40);
    for variant in 0..12 {
        let output = ran(&input, |client, [input, output]| {
            let (count, dim) = line(80);
            store_until_told::launch(client, count, dim, input, output, variant);
        });
        assert_eq!(output, Ok(vec![3 + variant; input.len()]), "{variant}");
    }
}

/// Reads shared memory before anything is stored there, then leaves values for the next launch to
/// find.
#[cube(launch)]
fn take_shared(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let found = shared[UNIT_POS as usize];
    sync_cube();
    shared[((UNIT_POS + 1) % 4) as usize] = input[ABSOLUTE_POS];
    sync_cube();
    output[ABSOLUTE_POS] = found + shared[UNIT_POS as usize];
}

#[test]
fn shared_memory_starts_at_zero() {
    let input = numbers(4 * 50);
    let expected = by_cube(&input, |cube| [cube[3], cube[0], cube[1], cube[2]]);
    for launch in 0..3 {
        let output = ran(&input, |client, [input, output]| {
            let (count, dim) = line(50);
            take_shared::launch(client, count, dim, input, output);
        });
        assert_eq!(output, Ok(expected.clone()), "launch {launch}");
    }
}

const TILE: usize = 1024;

/// Stores the prefix sums of a tile in reverse order, in cubes of one unit.
#[cube(launch)]
fn lone_unit_scan(input: &[u32], output: &mut [u32]) {
    let mut stage = Shared::<[u32]>::new_slice(TILE);
    let start = CUBE_POS * TILE;
    for at in 0..TILE {
        stage[at] = input[start + at];
    }
    sync_cube();
    let mut sum = 0u32;
    for at in 0..TILE {
        sum += stage[at];
        stage[at] = sum;
    }
    sync_cube();
    for at in 0..TILE {
        output[start + at] = stage[TILE - 1 - at];
    }
}

#[test]
fn a_lone_unit_keeps_much_in_shared_memory() {
    let input = numbers(3 * TILE as u32);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = (CubeCount::Static(3, 1, 1), CubeDim::new_1d(1));
        lone_unit_scan::launch(client, count, dim, input, output);
    });
    let expected = input.chunks(TILE).flat_map(|tile| {
        let sums = tile.iter().scan(0, |sum, value| {
            *sum += value;
            Some(*sum)
        });
        let sums: Vec<u32> = sums.collect();
        sums.into_iter().rev()
    });
    assert_eq!(output, Ok(expected.collect()));
}

/// Units return from a branch, from a loop and from a loop with a barrier.
#[cube(launch)]
fn leave_early(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mine = input[ABSOLUTE_POS];
    output[ABSOLUTE_POS] = 1000 + mine;
    if mine.is_multiple_of(5) {
        terminate!();
    }
    let mut total = mine;
    for round in 0..4u32 {
        shared[UNIT_POS as usize] = total;
        sync_cube();
        total += shared[((UNIT_POS + 1) % 4) as usize];
        output[ABSOLUTE_POS] = total;
        if total % 7 == round {
            terminate!();
        }
        sync_cube();
    }
    output[ABSOLUTE_POS] = total + 500_000;
}

/// Returns what [`leave_early`] stores for a cube.
fn left(cube: &[u32]) -> [u32; DIM as usize] {
    let mut shared = [0; DIM as usize];
    let mut totals: [u32; DIM as usize] = cube.try_into().expect("a cube should have four units");
    let mut output = totals.map(|total| 1000 + total);
    let mut is_here = totals.map(|total| total % 5 != 0);
    for round in 0..4 {
        let here = is_here;
        let units = || (0..DIM as usize).filter(|unit| here[*unit]);
        units().for_each(|unit| shared[unit] = totals[unit]);
        for unit in units() {
            totals[unit] += shared[(unit + 1) % 4];
            output[unit] = totals[unit];
            is_here[unit] = totals[unit] % 7 != round;
        }
    }
    let ends = (0..DIM as usize).filter(|unit| is_here[*unit]);
    ends.for_each(|unit| output[unit] = totals[unit] + 500_000);
    output
}

#[test]
fn a_unit_may_leave_a_kernel_with_barriers_early() {
    let input: Vec<u32> = (0..4 * 200).map(|at| at * 40503 % 1009 + 1).collect();
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(200);
        leave_early::launch(client, count, dim, input, output);
    });
    assert_eq!(output, Ok(by_cube(&input, left)));
}

/// Reads an element of a large array before anything is stored there, then stores to it.
#[cube(launch)]
fn look_before_storing(input: &[u32], output: &mut [u32]) {
    let mut own = Array::<u32>::new(600usize);
    let mine = (input[ABSOLUTE_POS] % 600) as usize;
    let before = own[mine];
    own[mine] = 9;
    output[ABSOLUTE_POS] = before + own[mine];
}

#[test]
fn a_large_array_starts_at_zero() {
    let input = numbers(4 * 30);
    for launch in 0..3 {
        let output = ran(&input, |client, [input, output]| {
            let (count, dim) = line(30);
            look_before_storing::launch(client, count, dim, input, output);
        });
        assert_eq!(output, Ok(vec![9; input.len()]), "launch {launch}");
    }
}

/// Reads and then stores an element of a new large array, three times.
#[cube(launch)]
fn look_before_storing_again(input: &[u32], output: &mut [u32]) {
    let mut total = 0u32;
    for turn in 0..3u32 {
        let mut own = Array::<u32>::new(2048usize);
        let mine = ((input[ABSOLUTE_POS] + turn / 2) % 2048) as usize;
        total = total * 10 + own[mine] * 100;
        own[mine] = turn + 1;
        total += own[mine];
    }
    output[ABSOLUTE_POS] = total;
}

#[test]
fn a_large_array_starts_at_zero_in_each_iteration() {
    let input = numbers(4 * 30);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(30);
        look_before_storing_again::launch(client, count, dim, input, output);
    });
    assert_eq!(output, Ok(vec![123; input.len()]));
}

/// Copies a large local array as a whole.
#[cube(launch)]
fn copy_much(input: &[u32], output: &mut [u32]) {
    let mut own = Array::<u32>::new(600usize);
    let mine = (input[ABSOLUTE_POS] % 600) as usize;
    own[mine] = 9;
    let copy = own;
    own[mine] = 7;
    output[ABSOLUTE_POS] = copy[mine] + own[mine];
}

#[test]
fn a_large_array_moved_as_one_value_is_refused_by_name() {
    let refused = ran(&numbers(4), |client, [input, output]| {
        let (count, dim) = line(1);
        copy_much::launch(client, count, dim, input, output);
    });
    let message = refused.expect_err("the copy should be refused");
    assert!(message.contains("an array of 600 words"), "{message}");
}

/// Fills a local array that is too large for a shader variable.
#[cube(launch)]
fn keep_much(input: &[u32], output: &mut [u32]) {
    let mut own = Array::<u32>::new(600usize);
    for at in 0..600u32 {
        own[at as usize] = at * 3;
    }
    let mine = input[ABSOLUTE_POS] % 600;
    own[mine as usize] += 7;
    let mut total = 0u32;
    for at in 0..600u32 {
        total += own[((at * 7 + mine) % 600) as usize] * (at % 5);
    }
    output[ABSOLUTE_POS] = total;
}

#[test]
fn a_unit_keeps_much_in_an_array_of_its_own() {
    let input = numbers(4 * 30);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(30);
        keep_much::launch(client, count, dim, input, output);
    });
    let expected = input.iter().map(|number| {
        let mine = number % 600;
        let own = |at: u32| at * 3 + if at == mine { 7 } else { 0 };
        let each = (0..600).map(|at| own((at * 7 + mine) % 600) * (at % 5));
        each.sum::<u32>()
    });
    assert_eq!(output, Ok(expected.collect()));
}

/// Computes prefix sums over runs that double in length, with two barriers per round.
#[cube(launch)]
fn sums_to_unit(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let unit = UNIT_POS as usize;
    shared[unit] = input[ABSOLUTE_POS];
    sync_cube();
    let mut reach = 1usize;
    for _ in 0..2u32 {
        let mut sum = shared[unit];
        if unit >= reach {
            sum += shared[unit - reach];
        }
        sync_cube();
        shared[unit] = sum;
        sync_cube();
        reach *= 2;
    }
    output[ABSOLUTE_POS] = shared[unit];
}

#[test]
fn units_load_before_a_barrier_what_others_store_over_after_it() {
    let input = numbers(4 * 700);
    let output = ran(&input, |client, [input, output]| {
        let (count, dim) = line(700);
        sums_to_unit::launch(client, count, dim, input, output);
    });
    let expected = by_cube(&input, |cube| {
        let mut sum = 0;
        core::array::from_fn(|unit| {
            sum += cube[unit];
            sum
        })
    });
    assert_eq!(output, Ok(expected));
}

/// Moves each value to the previous unit in its cube of three, in place. The addresses come from a
/// buffer, so the stores are logged.
#[cube(launch)]
fn turn_in_place(places: &[u32], values: &mut [u32]) {
    let next = CUBE_POS * 3 + (UNIT_POS as usize + 1) % 3;
    let found = values[next];
    sync_storage();
    values[places[ABSOLUTE_POS] as usize] = found;
}

#[test]
fn a_barrier_holds_in_a_cube_whose_stores_are_put_in_place_at_two_times() {
    let client = client();
    // The number of units that fit in the log isn't a multiple of three.
    let cubes = 1 << 19;
    let numbers: Vec<u32> = (0..3 * cubes).collect();
    let (places, values) = (buffer(&client, &numbers), buffer(&client, &numbers));
    let bound = [&places, &values].map(|handle| argument(handle, numbers.len()));
    let [places, bound_values] = bound;
    let count = CubeCount::Static(1 << 10, 1 << 9, 1);
    turn_in_place::launch(&client, count, CubeDim::new_1d(3), places, bound_values);
    let bytes = client.read_one(values).expect("the launch should run");
    let turned = |at: &u32| at / 3 * 3 + (at + 1) % 3;
    let expected: Vec<u32> = numbers.iter().map(turned).collect();
    let actual = u32::from_bytes(&bytes);
    let wrong = actual
        .iter()
        .zip(&expected)
        .position(|(one, other)| one != other);
    assert_eq!(wrong, None);
}
