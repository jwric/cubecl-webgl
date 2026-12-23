//! Times launches in which one unit writes more records than the others, to find out when a packed
//! log pays off.
//!
//! Run it on an idle machine, once with each of the two layouts:
//!
//! ```sh
//! CUBECL_WEBGL_PACKED_LOGS=always cargo run --release -p benchmarks --bin uneven_units
//! CUBECL_WEBGL_PACKED_LOGS=never cargo run --release -p benchmarks --bin uneven_units
//! ```
//!
//! A line has the number of units, the records of most units, the records of the longest unit in
//! percent of that, and the median times in milliseconds of a launch that stores and of one that
//! adds, each until a sync returns.

use std::time::{Duration, Instant};

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_server::runtime::Runtime;
use cubecl_webgl::WebGlRuntime;

const ROUNDS: usize = 9;
const WARMUP: usize = 3;
/// How many launches share one sync.
const ROW: usize = 4;
/// How long the GPU works before anything is timed, to raise its clocks.
const WAKING_TIME: Duration = Duration::from_millis(1200);
const BINS: u32 = 4096;
const UNIT_COUNTS: [u32; 5] = [64, 1 << 10, 10 << 10, 100 << 10, 1 << 20];
/// How many records most units have.
const TYPICAL: [u32; 3] = [1, 4, 16];
/// How many records the longest unit has, in percent of the others.
const LONGEST_PERCENT: [u32; 8] = [100, 150, 200, 300, 400, 800, 1600, 6400];
/// The most records a unit is given.
const MOST: u32 = 1024;

#[cube(launch)]
fn fill(starts: &[u32], ends: &[u32], output: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    for at in starts[ABSOLUTE_POS]..ends[ABSOLUTE_POS] {
        output[at as usize] = unit;
    }
}

#[cube(launch)]
fn count(starts: &[u32], ends: &[u32], bins: &mut [Atomic<u32>]) {
    for at in starts[ABSOLUTE_POS]..ends[ABSOLUTE_POS] {
        bins[(at % BINS) as usize].fetch_add(1);
    }
}

fn argument(handle: &Handle, length: usize) -> BufferArg {
    // SAFETY: every buffer is bound whole.
    unsafe { BufferArg::from_raw_parts(handle.clone(), length) }
}

fn wait(client: &Client) {
    let done = cubecl_environment::future::block_on(client.sync());
    done.expect("the launches should run");
}

/// The median time of a launch in milliseconds, of rows of [`ROW`].
fn timed(client: &Client, launch: impl Fn()) -> f64 {
    let times = (0..WARMUP + ROUNDS).map(|_| {
        let start = Instant::now();
        (0..ROW).for_each(|_| launch());
        wait(client);
        start.elapsed()
    });
    let mut times: Vec<Duration> = times.skip(WARMUP).collect();
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3 / ROW as f64
}

/// Times both kernels on `lengths`.
fn time_lengths(client: &Client, lengths: &[u32]) -> [f64; 2] {
    let mut total = 0;
    let mut starts = Vec::with_capacity(lengths.len());
    let mut ends = Vec::with_capacity(lengths.len());
    for length in lengths {
        starts.push(total);
        total += length;
        ends.push(total);
    }
    let [starts, ends] =
        [starts, ends].map(|words| client.create_from_slice(u32::as_bytes(&words)));
    let output = client.empty(total as usize * size_of::<u32>());
    let bins = client.create_from_slice(u32::as_bytes(&[0; BINS as usize]));
    let cubes = CubeCount::Static(lengths.len() as u32 / 64, 1, 1);
    let dim = CubeDim::new_1d(64);
    let spans = || [&starts, &ends].map(|handle| argument(handle, lengths.len()));
    let stored = timed(client, || {
        let [starts, ends] = spans();
        let output = argument(&output, total as usize);
        fill::launch(client, cubes.clone(), dim, starts, ends, output);
    });
    let folded = timed(client, || {
        let [starts, ends] = spans();
        let bins = argument(&bins, BINS as usize);
        count::launch(client, cubes.clone(), dim, starts, ends, bins);
    });
    [stored, folded]
}

fn main() {
    let client = WebGlRuntime::client(&Default::default());
    println!("{}", client.properties().identity.name);
    let waking = Instant::now();
    while waking.elapsed() < WAKING_TIME {
        time_lengths(&client, &[4; 64 << 10]);
    }
    for unit_count in UNIT_COUNTS {
        for typical in TYPICAL {
            for percent in LONGEST_PERCENT {
                let longest = typical * percent / 100;
                let is_large = u64::from(unit_count) * u64::from(longest) > 1 << 26;
                if longest > MOST || is_large || (percent > 100 && longest == typical) {
                    continue;
                }
                let mut lengths = vec![typical; unit_count as usize];
                lengths[unit_count as usize / 2] = longest;
                let [stored, folded] = time_lengths(&client, &lengths);
                println!("{unit_count} {typical} {percent} {stored:.3} {folded:.3}");
            }
        }
    }
}
