//! Kernels with barriers whose loops and variables the host can evaluate. The results are compared
//! with plain Rust, and some tests check how much was left to the units.

use std::sync::Arc;

use cubecl_core::{self as cubecl, Compiler, prelude::*, server::Handle};
use cubecl_ir::{DeviceProperties, TargetProperties};
use cubecl_server::runtime::Runtime;

use crate::{
    WebGlRuntime,
    compiler::{GlslCompiler, Phases, Step},
    host::KeptOrder,
};

/// Units per cube in every test.
const DIM: usize = 4;
/// Cubes in every launch.
const CUBES: usize = 30;

/// The client and the size of a launch.
struct Grid {
    client: Client,
    count: CubeCount,
    dim: CubeDim,
}

/// The properties that a kernel is created with.
type Target = (Arc<DeviceProperties>, Arc<TargetProperties>);

fn grid() -> Grid {
    Grid {
        client: WebGlRuntime::client(&Default::default()),
        count: CubeCount::Static(CUBES as u32, 1, 1),
        dim: CubeDim::new_1d(DIM as u32),
    }
}

/// Creates a buffer with [`numbers`] and another one of the same length.
fn buffers(grid: &Grid) -> [Handle; 2] {
    let buffer = |values: &[u32]| grid.client.create_from_slice(u32::as_bytes(values));
    [buffer(&numbers()), buffer(&[99; CUBES * DIM])]
}

fn argument(handle: &Handle) -> BufferArg {
    // SAFETY: every buffer here holds one value per unit.
    unsafe { BufferArg::from_raw_parts(handle.clone(), CUBES * DIM) }
}

fn numbers() -> Vec<u32> {
    (0..(CUBES * DIM) as u32)
        .map(|at| at * 40503 % 1009)
        .collect()
}

/// Runs a kernel on [`numbers`] and returns its output.
fn ran(launch: impl FnOnce(&Grid, [BufferArg; 2])) -> Result<Vec<u32>, String> {
    let grid = grid();
    let [input, output] = buffers(&grid);
    launch(&grid, [&input, &output].map(argument));
    let bytes = grid.client.read_one(output);
    let bytes = bytes.map_err(|error| format!("{error}"))?;
    Ok(u32::from_bytes(&bytes).to_vec())
}

/// Applies `each` to the part of [`numbers`] that belongs to each cube.
fn by_cube(each: impl Fn([u32; DIM]) -> [u32; DIM]) -> Result<Vec<u32>, String> {
    let input = numbers();
    let (cubes, _) = input.as_chunks::<DIM>();
    Ok(cubes.iter().flat_map(|cube| each(*cube)).collect())
}

/// Returns the values of a cube after each unit took the value of the unit `step` places after it.
fn passed(held: [u32; DIM], step: usize) -> [u32; DIM] {
    core::array::from_fn(|unit| held[(unit + step) % DIM])
}

/// Compiles the kernel that `make` creates and returns its phases.
fn phases<K: CubeKernel>(make: impl FnOnce(&Grid, Target, [BufferArg; 2]) -> K) -> Phases {
    let grid = grid();
    let properties = grid.client.properties_shared();
    let target = (properties, grid.client.target_properties_shared());
    let bound = buffers(&grid);
    let kernel = make(&grid, target, bound.each_ref().map(argument));
    let compiled = GlslCompiler.compile(kernel.define(), &KeptOrder::default());
    let compiled = compiled.expect("the kernel should compile");
    compiled.phases.expect("the kernel should run in pieces")
}

/// Returns how many loops in `steps`, including nested ones, end on a condition that only the units
/// can evaluate.
fn unknown_loops(steps: &[Step]) -> usize {
    let counts = steps.iter().map(|step| match step {
        Step::Run(_) | Step::Atomic(_) | Step::Set(_) => 0,
        Step::Counted(counted) => unknown_loops(&counted.steps),
        Step::While(repeated) => 1 + unknown_loops(&repeated.steps),
        Step::Loop(repeated) => unknown_loops(&repeated.before) + unknown_loops(&repeated.after),
    });
    counts.sum()
}

#[cube(launch, create_dummy_kernel)]
fn sum_before(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut sum = input[ABSOLUTE_POS];
    let mut reach = 1u32;
    while reach < 4 {
        shared[UNIT_POS as usize] = sum;
        sync_cube();
        if UNIT_POS >= reach {
            sum += shared[(UNIT_POS - reach) as usize];
        }
        sync_cube();
        reach *= 2;
    }
    output[ABSOLUTE_POS] = sum;
}

#[test]
fn a_reach_that_doubles_is_kept_by_the_host() {
    let output = ran(|grid, [input, output]| {
        sum_before::launch(&grid.client, grid.count.clone(), grid.dim, input, output);
    });
    let sums = |cube: [u32; DIM]| core::array::from_fn(|unit| cube[..=unit].iter().sum());
    assert_eq!(output, by_cube(sums));
    let phases = phases(|grid, (properties, target), [input, output]| {
        let (count, dim) = (grid.count.clone(), grid.dim);
        sum_before::create_dummy_kernel(properties, target, count, dim, input, output)
    });
    assert_eq!(unknown_loops(&phases.steps), 0);
    // The sum, and whether the unit has ended.
    assert!(phases.state.word_count <= 2, "{:?}", phases.state);
}

/// Passes values around for `rounds` rounds. The exit is between two barriers.
#[cube(launch, create_dummy_kernel)]
fn leave_midway(input: &[u32], output: &mut [u32], rounds: u32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut round = 0u32;
    loop {
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + 1) % 4) as usize];
        if round >= rounds {
            break;
        }
        round += 1;
        held += round;
        sync_cube();
    }
    output[ABSOLUTE_POS] = held * 10 + round;
}

#[test]
fn the_host_leaves_a_loop_midway() {
    for rounds in [0, 1, 6] {
        let output = ran(|grid, [input, output]| {
            let (count, dim) = (grid.count.clone(), grid.dim);
            leave_midway::launch(&grid.client, count, dim, input, output, rounds);
        });
        let expected = by_cube(|cube| {
            let held = (1..=rounds).fold(cube, |held, round| passed(held, 1).map(|at| at + round));
            passed(held, 1).map(|held| held * 10 + rounds)
        });
        assert_eq!(output, expected, "{rounds} rounds");
    }
    let phases = phases(|grid, (properties, target), [input, output]| {
        let (count, dim) = (grid.count.clone(), grid.dim);
        leave_midway::create_dummy_kernel(properties, target, count, dim, input, output, 3)
    });
    assert_eq!(unknown_loops(&phases.steps), 0);
}

/// Passes values around by a step that one unit increases in each round.
#[cube(launch)]
fn step_apart(input: &[u32], output: &mut [u32], rounds: u32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut step = 1u32;
    for _ in 0..rounds {
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + step) % 4) as usize];
        sync_cube();
        if UNIT_POS == 2 {
            step += 1;
        }
    }
    output[ABSOLUTE_POS] = held * 10 + step;
}

#[test]
fn a_number_some_units_change_is_their_own() {
    let rounds = 5;
    let output = ran(|grid, [input, output]| {
        let (count, dim) = (grid.count.clone(), grid.dim);
        step_apart::launch(&grid.client, count, dim, input, output, rounds);
    });
    let step_of = |unit: usize, round: u32| if unit == 2 { 1 + round } else { 1 };
    let expected = by_cube(|cube| {
        let held = (0..rounds).fold(cube, |held, round| {
            core::array::from_fn(|unit| held[(unit + step_of(unit, round) as usize) % DIM])
        });
        core::array::from_fn(|unit| held[unit] * 10 + step_of(unit, rounds))
    });
    assert_eq!(output, expected);
}

/// Passes values around by a step that only changes in cubes whose first value is odd, before and
/// after a barrier.
#[cube(launch)]
fn step_in_some(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut step = 1u32;
    if input[CUBE_POS * 4] % 2 == 1 {
        step = 2;
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + step) % 4) as usize];
        sync_cube();
        step += 1;
    }
    shared[UNIT_POS as usize] = held;
    sync_cube();
    output[ABSOLUTE_POS] = shared[((UNIT_POS + step) % 4) as usize] * 10 + step;
}

#[test]
fn a_number_some_cubes_change_is_their_own() {
    let output = ran(|grid, [input, output]| {
        step_in_some::launch(&grid.client, grid.count.clone(), grid.dim, input, output);
    });
    let expected = by_cube(|cube| match cube[0] % 2 {
        1 => passed(passed(cube, 2), 3).map(|held| held * 10 + 3),
        _ => passed(cube, 1).map(|held| held * 10 + 1),
    });
    assert_eq!(output, expected);
}

/// Runs a loop whose bound is a variable that changes both before the loop and inside it.
#[cube(launch, create_dummy_kernel)]
fn count_anew(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut rounds = 0u32;
    for _ in 0..3u32 {
        rounds += 1;
        let end = rounds;
        for round in 0..end {
            shared[UNIT_POS as usize] = held + round;
            sync_cube();
            held = shared[((UNIT_POS + 1) % 4) as usize];
            sync_cube();
            // The loop has already read its bound, so this only affects the next loop.
            rounds += 1;
        }
    }
    output[ABSOLUTE_POS] = held * 100 + rounds;
}

#[test]
fn a_loop_goes_by_what_its_bounds_were_when_it_began() {
    let output = ran(|grid, [input, output]| {
        count_anew::launch(&grid.client, grid.count.clone(), grid.dim, input, output);
    });
    let expected = by_cube(|cube| {
        let rounds = [1, 3, 7].into_iter().flat_map(|rounds| 0..rounds);
        let held = rounds.fold(cube, |held, round| passed(held.map(|held| held + round), 1));
        held.map(|held| held * 100 + 14)
    });
    assert_eq!(output, expected);
    let phases = phases(|grid, (properties, target), [input, output]| {
        let (count, dim) = (grid.count.clone(), grid.dim);
        count_anew::create_dummy_kernel(properties, target, count, dim, input, output)
    });
    assert_eq!(unknown_loops(&phases.steps), 0);
}

/// Controls a loop with a number that goes below zero and with a boolean.
#[cube(launch)]
fn count_down(input: &[u32], output: &mut [u32], first: i32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut left = first;
    let mut is_even = true;
    while left >= -2 {
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + 1) % 4) as usize];
        if is_even {
            shared[UNIT_POS as usize] = held * 2;
            sync_cube();
            held = shared[((UNIT_POS + 2) % 4) as usize];
        }
        is_even = !is_even;
        left -= 1;
        sync_cube();
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn the_host_keeps_signed_numbers_and_values_of_truth() {
    for first in [-3, 2] {
        let output = ran(|grid, [input, output]| {
            let (count, dim) = (grid.count.clone(), grid.dim);
            count_down::launch(&grid.client, count, dim, input, output, first);
        });
        let expected = by_cube(|cube| {
            (0..first + 3).fold(cube, |held, round| match round % 2 {
                0 => passed(passed(held, 1).map(|held| held.wrapping_mul(2)), 2),
                _ => passed(held, 1),
            })
        });
        assert_eq!(output, expected, "from {first}");
    }
}

/// Uses two variables that are computed from each other at the start of each round.
#[cube(launch)]
fn swap_numbers(input: &[u32], output: &mut [u32], rounds: u32) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut near = 1u32;
    let mut far = 2u32;
    let mut round = 0u32;
    while round < rounds {
        let other = near;
        near = far + 1;
        far = other;
        round += 1;
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + near) % 4) as usize] + far;
        sync_cube();
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn numbers_made_of_each_other_change_at_once() {
    let output = ran(|grid, [input, output]| {
        let (count, dim) = (grid.count.clone(), grid.dim);
        swap_numbers::launch(&grid.client, count, dim, input, output, 5);
    });
    let expected = by_cube(|cube| {
        let steps = [(3, 1), (2, 3), (4, 2), (3, 4), (5, 3)];
        steps.into_iter().fold(cube, |held, (near, far)| {
            passed(held, near).map(|held| held + far)
        })
    });
    assert_eq!(output, expected);
}

/// Never leaves its loop, which the host can't detect any better than the units.
#[cube(launch)]
fn go_round_for_ever(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    let mut held = input[ABSOLUTE_POS];
    let mut round = 1u32;
    while round != 0 {
        shared[UNIT_POS as usize] = held;
        sync_cube();
        held = shared[((UNIT_POS + round) % 4) as usize];
        sync_cube();
        round = 3 - round;
    }
    output[ABSOLUTE_POS] = held;
}

#[test]
fn a_loop_the_host_never_leaves_is_an_error() {
    let output = ran(|grid, [input, output]| {
        go_round_for_ever::launch(&grid.client, grid.count.clone(), grid.dim, input, output);
    });
    let error = output.expect_err("the launch should be refused");
    assert!(error.contains("goes on after"), "{error}");
}
