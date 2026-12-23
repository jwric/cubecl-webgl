//! Four kernels that cover what a runtime may get wrong, and one that browsers refuse on WebGPU,
//! each with its expected output.

use cubecl_core::{self as cubecl, prelude::*, server::Handle};

const LENGTH: usize = 4096;
/// The number of units in a cube.
const DIM: u32 = 16;
/// The number of counters, which units of all cubes share.
const LOW_VALUES: u32 = 16;

/// A launched kernel and what it should compute.
pub struct Launched {
    pub name: &'static str,
    /// The buffer it writes, of 32-bit words.
    pub output: Handle,
    pub expected: Vec<u32>,
    /// Whether the order of the output is open. `expected` is sorted then.
    pub is_in_any_order: bool,
}

#[cube(launch)]
fn blur_line(input: &[f32], output: &mut [f32], weight: f32) {
    let last = input.len() - 1;
    let before = input[ABSOLUTE_POS.saturating_sub(1)];
    let after = input[(ABSOLUTE_POS + 1).min(last)];
    output[ABSOLUTE_POS] = (before + input[ABSOLUTE_POS] * 2.0f32 + after) * weight;
}

/// Averages each number with its neighbors, which is exact for whole numbers.
pub fn blur(client: &Client) -> Launched {
    let input: Vec<f32> = numbers().iter().map(|number| *number as f32).collect();
    let output = client.empty(size_of_val(input.as_slice()));
    let (count, dim) = line();
    let read = client.create_from_slice(f32::as_bytes(&input));
    blur_line::launch(client, count, dim, bound(&read), bound(&output), 0.25);
    let at = |place: usize| input[place.min(LENGTH - 1)];
    let mean =
        |place: usize| (at(place.saturating_sub(1)) + at(place) * 2.0 + at(place + 1)) * 0.25;
    Launched {
        name: "blur",
        output,
        expected: (0..LENGTH).map(|place| mean(place).to_bits()).collect(),
        is_in_any_order: false,
    }
}

#[cube(launch)]
fn reverse_each(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(16usize);
    shared[UNIT_POS as usize] = input[ABSOLUTE_POS];
    sync_cube();
    output[ABSOLUTE_POS] = shared[(DIM - 1 - UNIT_POS) as usize];
}

/// Reverses the numbers of each cube through shared memory.
pub fn reverse_cubes(client: &Client) -> Launched {
    let input = numbers();
    let output = client.empty(size_of_val(input.as_slice()));
    let (count, dim) = line();
    let read = client.create_from_slice(u32::as_bytes(&input));
    reverse_each::launch(client, count, dim, bound(&read), bound(&output));
    let cubes = input.chunks(DIM as usize);
    Launched {
        name: "reverse",
        output,
        expected: cubes.flat_map(|cube| cube.iter().rev().copied()).collect(),
        is_in_any_order: false,
    }
}

#[cube(launch)]
fn count_each(input: &[u32], counts: &mut [Atomic<u32>]) {
    counts[(input[ABSOLUTE_POS] % 16) as usize].fetch_add(1);
}

/// Counts the numbers by their low four bits, with atomics.
pub fn count_low_bits(client: &Client) -> Launched {
    let input = numbers();
    let mut expected = vec![0; LOW_VALUES as usize];
    let output = client.create_from_slice(u32::as_bytes(&expected));
    let (count, dim) = line();
    let read = client.create_from_slice(u32::as_bytes(&input));
    // SAFETY: the buffer holds a word for each value.
    let counts = unsafe { BufferArg::from_raw_parts(output.clone(), expected.len()) };
    count_each::launch(client, count, dim, bound(&read), counts);
    input
        .iter()
        .for_each(|number| expected[(number % LOW_VALUES) as usize] += 1);
    Launched {
        name: "count",
        output,
        expected,
        is_in_any_order: false,
    }
}

#[cube(launch)]
#[allow(clippy::manual_is_multiple_of, reason = "a kernel has no such call")]
fn append_some(input: &[u32], next: &mut [Atomic<u32>], output: &mut [u32]) {
    let number = input[ABSOLUTE_POS];
    if number % 3 > 0 {
        let slot = next[0].fetch_add(1);
        output[slot as usize] = number;
    }
}

/// Collects the numbers that are not multiples of three, in slots from an atomic counter.
pub fn append(client: &Client) -> Launched {
    let input = numbers();
    let output = client.create_from_slice(u32::as_bytes(&[0; LENGTH]));
    let next = client.create_from_slice(u32::as_bytes(&[0; 4]));
    let (count, dim) = line();
    let read = client.create_from_slice(u32::as_bytes(&input));
    // SAFETY: the buffer holds four words.
    let next = unsafe { BufferArg::from_raw_parts(next, 4) };
    append_some::launch(client, count, dim, bound(&read), next, bound(&output));
    let mut expected: Vec<u32> = input
        .iter()
        .map(|number| if number % 3 > 0 { *number } else { 0 })
        .collect();
    expected.sort_unstable();
    Launched {
        name: "append",
        output,
        expected,
        is_in_any_order: true,
    }
}

#[cube(launch)]
fn pass_each_on(input: &[u32], rounds: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(16usize);
    let unit = UNIT_POS as usize;
    shared[unit] = input[ABSOLUTE_POS];
    for _ in 0..rounds[ABSOLUTE_POS] {
        sync_cube();
        let next = shared[(unit + 1) % 16];
        sync_cube();
        shared[unit] = next;
    }
    output[ABSOLUTE_POS] = shared[unit];
}

/// Rotates the numbers of each cube, one place per round. Each unit reads the number of rounds from
/// a buffer. It is the same for all units, but a browser cannot know that, so it refuses the barrier
/// in the loop as non-uniform.
pub fn pass_on(client: &Client) -> Launched {
    const ROUNDS: u32 = 3;
    let input = numbers();
    let output = client.empty(size_of_val(input.as_slice()));
    let (count, dim) = line();
    let read = client.create_from_slice(u32::as_bytes(&input));
    let rounds = client.create_from_slice(u32::as_bytes(&[ROUNDS; LENGTH]));
    let (read, rounds, written) = (bound(&read), bound(&rounds), bound(&output));
    pass_each_on::launch(client, count, dim, read, rounds, written);
    let mut expected = input;
    for cube in expected.chunks_mut(DIM as usize) {
        cube.rotate_left(ROUNDS as usize);
    }
    Launched {
        name: "pass on",
        output,
        expected,
        is_in_any_order: false,
    }
}

fn numbers() -> Vec<u32> {
    (0..LENGTH as u32).map(|at| at * 40503 % 1009 + 1).collect()
}

fn line() -> (CubeCount, CubeDim) {
    (
        CubeCount::Static(LENGTH as u32 / DIM, 1, 1),
        CubeDim::new_1d(DIM),
    )
}

fn bound(buffer: &Handle) -> BufferArg {
    // SAFETY: every buffer bound this way holds a word for each number.
    unsafe { BufferArg::from_raw_parts(buffer.clone(), LENGTH) }
}
