//! The test kernel that shows whether a runtime works.

use cubecl_core::{self as cubecl, prelude::*};

use super::RuntimeRefusal;

const DIM: u32 = 16;
const CUBE_COUNT: u32 = 4;
const UNIT_COUNT: usize = (DIM * CUBE_COUNT) as usize;
const FACTOR: f32 = 1.5;

/// Scales and reverses each cube's part of `input` through shared memory, and adds up the positions
/// of each cube's units in `sums`.
#[cube(launch)]
fn turn_and_count(input: &[f32], output: &mut [f32], sums: &mut [Atomic<u32>], factor: f32) {
    let mut shared = Shared::<[f32]>::new_slice(16usize);
    shared[UNIT_POS as usize] = input[ABSOLUTE_POS] * factor + 0.5f32;
    sync_cube();
    output[ABSOLUTE_POS] = shared[(DIM - 1 - UNIT_POS) as usize];
    sums[CUBE_POS].fetch_add(ABSOLUTE_POS as u32);
}

/// Runs a small kernel on a client and checks every word of its output.
///
/// # Guarantees
///
/// - The kernel covers the features that runtimes tend to get wrong: an input and an output buffer,
///   atomic additions, a scalar, floats, shared memory and a barrier.
/// - Every result is exact in 32 bits, so any difference is an error and not rounding.
pub struct TrialRunner {
    /// One element per unit.
    input: Vec<f32>,
    /// The expected words of the output, followed by those of the sums.
    expected: Vec<u32>,
}

impl TrialRunner {
    pub fn new() -> Self {
        let input: Vec<f32> = (1..=UNIT_COUNT).map(|number| number as f32).collect();
        let cubes = input.chunks(DIM as usize);
        let turned = cubes.flat_map(|cube| cube.iter().rev());
        let turned = turned.map(|number| (number * FACTOR + 0.5).to_bits());
        let units = |cube: u32| cube * DIM..(cube + 1) * DIM;
        let sums = (0..CUBE_COUNT).map(|cube| units(cube).sum());
        let expected = turned.chain(sums).collect();
        Self { input, expected }
    }

    /// Launches the kernel on `client`, waits for the results and checks them.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeRefusal::Lost`], [`RuntimeRefusal::TrialFailed`] or
    /// [`RuntimeRefusal::TrialWrong`].
    pub async fn run(&self, client: &Client) -> Result<(), RuntimeRefusal> {
        let input = client.create_from_slice(f32::as_bytes(&self.input));
        let output = client.empty(size_of_val(self.input.as_slice()));
        let sums = client.create_from_slice(u32::as_bytes(&[0; CUBE_COUNT as usize]));
        turn_and_count::launch(
            client,
            CubeCount::Static(CUBE_COUNT, 1, 1),
            CubeDim::new_1d(DIM),
            // SAFETY: each buffer has the length it is bound with, one word per unit or cube.
            unsafe { BufferArg::from_raw_parts(input, UNIT_COUNT) },
            unsafe { BufferArg::from_raw_parts(output.clone(), UNIT_COUNT) },
            unsafe { BufferArg::from_raw_parts(sums.clone(), CUBE_COUNT as usize) },
            FACTOR,
        );
        let read = client.read_async(vec![output, sums]).await?;
        let found: Vec<u32> = read
            .iter()
            .flat_map(|bytes| u32::from_bytes(bytes))
            .copied()
            .collect();
        if found.len() != self.expected.len() {
            let (words, needed) = (found.len(), self.expected.len());
            let reason = format!("it gave {words} words, not {needed}");
            return Err(RuntimeRefusal::TrialFailed(reason));
        }
        let mut pairs = found.iter().zip(&self.expected).enumerate();
        match pairs.find(|(_, (found, expected))| found != expected) {
            Some((index, (found, expected))) => Err(RuntimeRefusal::TrialWrong {
                index,
                found: *found,
                expected: *expected,
            }),
            None => Ok(()),
        }
    }
}
