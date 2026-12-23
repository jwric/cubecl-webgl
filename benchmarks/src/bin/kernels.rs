//! Times typical kernels on `cubecl-webgl` against the same work in plain Rust, on one thread and
//! on all cores.
//!
//! Run it with `cargo run --release -p benchmarks --bin kernels` on an idle machine. Each time is
//! that of a warm launch on data that is already on the device, until a sync returns.
//!
//! `cargo xtask browser bench` runs it in a browser, where plain Rust has one thread. With
//! `--webgpu` it runs on WebGL2 and on CubeCL's WebGPU runtime instead, without the CPU.
//!
//! If `TRACKING_REPORT` names a file, each kernel is reported to it as a task. The report is
//! written between the timed parts.

use std::thread;

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_environment::time::{Duration, Instant};
use tracking_jsonl::{JsonlSubscriber, WriterGuard};

const ROUNDS: usize = 9;
const WARMUP: usize = 2;
/// How many launches share one sync in the `in a row` column.
const ROW: usize = 8;
/// How long a kernel runs before it is timed. An idle GPU lowers its clocks, and can take most of
/// a second to raise them again.
const WAKING_TIME: Duration = Duration::from_millis(1200);
const TILE: usize = 256;
const SIDE: usize = 1024;
const MATRIX: usize = 512;
const BINS: usize = 256;
/// How many units have a span of their own.
const SPANS: usize = 100 << 10;
/// How long the longest span is where they are not alike.
const LONGEST_SPAN: usize = 300;

#[cube(launch)]
fn scale(input: &[f32], output: &mut [f32]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 3.0f32 + 1.0f32;
}

#[cube(launch)]
fn wave(input: &[f32], output: &mut [f32]) {
    let mut value = input[ABSOLUTE_POS];
    for _ in 0..32u32 {
        value = value.sin() * 0.5f32 + (value * value + 1.0f32).sqrt();
    }
    output[ABSOLUTE_POS] = value;
}

/// The mean of the 5 by 5 values around each, the edge's repeated past it.
#[cube(launch)]
fn blur(input: &[f32], output: &mut [f32]) {
    let x = (ABSOLUTE_POS % SIDE) as i32;
    let y = (ABSOLUTE_POS / SIDE) as i32;
    let last = SIDE as i32 - 1;
    let mut sum = 0.0f32;
    for dy in -2i32..3i32 {
        for dx in -2i32..3i32 {
            let at_x = (x + dx).max(0i32).min(last) as usize;
            let at_y = (y + dy).max(0i32).min(last) as usize;
            sum += input[at_y * SIDE + at_x];
        }
    }
    output[ABSOLUTE_POS] = sum / 25.0f32;
}

/// The blur by the units' places in the launch, which are those of the values.
#[cube(launch)]
fn blur_in_squares(input: &[f32], output: &mut [f32]) {
    let x = ABSOLUTE_POS_X as i32;
    let y = ABSOLUTE_POS_Y as i32;
    let last = SIDE as i32 - 1;
    let mut sum = 0.0f32;
    for dy in -2i32..3i32 {
        for dx in -2i32..3i32 {
            let at_x = (x + dx).max(0i32).min(last) as usize;
            let at_y = (y + dy).max(0i32).min(last) as usize;
            sum += input[at_y * SIDE + at_x];
        }
    }
    output[ABSOLUTE_POS_Y as usize * SIDE + ABSOLUTE_POS_X as usize] = sum / 25.0f32;
}

/// The running sum of each tile, one unit for all of it.
#[cube(launch)]
fn row_scan(input: &[u32], output: &mut [u32]) {
    let mut sum = 0u32;
    for at in 0..TILE {
        sum += input[ABSOLUTE_POS * TILE + at];
        output[ABSOLUTE_POS * TILE + at] = sum;
    }
}

#[cube(launch)]
fn multiply(left: &[f32], right: &[f32], output: &mut [f32]) {
    let row = ABSOLUTE_POS / MATRIX;
    let column = ABSOLUTE_POS % MATRIX;
    let mut sum = 0.0f32;
    for at in 0..MATRIX {
        sum += left[row * MATRIX + at] * right[at * MATRIX + column];
    }
    output[ABSOLUTE_POS] = sum;
}

#[cube(launch)]
fn scatter(input: &[u32], places: &[u32], output: &mut [u32]) {
    output[places[ABSOLUTE_POS] as usize] = input[ABSOLUTE_POS];
}

/// Four channels for each unit, at a place that is loaded.
#[cube(launch)]
fn scatter_pixels(input: &[f32], places: &[u32], output: &mut [f32]) {
    let value = input[ABSOLUTE_POS];
    let at = places[ABSOLUTE_POS] as usize * 4;
    output[at] = value;
    output[at + 1] = value * 0.5;
    output[at + 2] = value * 0.25;
    output[at + 3] = 1.0;
}

/// The running sum of each tile, a unit for each value: 17 barriers.
#[cube(launch)]
fn tile_scan(input: &[u32], output: &mut [u32]) {
    let mut slots = Shared::<[u32]>::new_slice(TILE);
    let unit = UNIT_POS as usize;
    slots[unit] = input[ABSOLUTE_POS];
    sync_cube();
    let mut reach = 1usize;
    for _ in 0..8u32 {
        let mut sum = slots[unit];
        if unit >= reach {
            sum += slots[unit - reach];
        }
        sync_cube();
        slots[unit] = sum;
        sync_cube();
        reach *= 2;
    }
    output[ABSOLUTE_POS] = slots[unit];
}

#[cube(launch)]
fn clear(output: &mut [u32]) {
    output[ABSOLUTE_POS] = 0;
}

/// How many values each bin has. Nobody looks at what the atomics return.
#[cube(launch)]
fn histogram(input: &[u32], bins: &mut [Atomic<u32>]) {
    bins[input[ABSOLUTE_POS] as usize % BINS].fetch_add(1);
}

/// The sum of all values. Nobody looks at what the atomics return.
#[cube(launch)]
fn sum_all(input: &[u32], sum: &mut [Atomic<u32>]) {
    sum[0].fetch_add(input[ABSOLUTE_POS]);
}

/// The odd values, each in the slot a counter gives it.
#[cube(launch)]
fn append_odd(input: &[u32], counter: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    if value % 2 == 1 {
        let slot = counter[0].fetch_add(1);
        output[slot as usize] = value;
    }
}

/// The count of the value's bin when each unit came to it.
#[cube(launch)]
fn number_in_bin(input: &[u32], bins: &mut [Atomic<u32>], output: &mut [u32]) {
    let value = input[ABSOLUTE_POS];
    output[ABSOLUTE_POS] = bins[value as usize % BINS].fetch_add(1);
}

/// Each unit adds one to every bin of its span.
#[cube(launch)]
fn count_spans(starts: &[u32], ends: &[u32], bins: &mut [Atomic<u32>]) {
    for at in starts[ABSOLUTE_POS]..ends[ABSOLUTE_POS] {
        bins[at as usize].fetch_add(1);
    }
}

/// Each unit stores its number all over its span.
#[cube(launch)]
fn fill_spans(starts: &[u32], ends: &[u32], output: &mut [u32]) {
    let unit = ABSOLUTE_POS as u32;
    for at in starts[ABSOLUTE_POS]..ends[ABSOLUTE_POS] {
        output[at as usize] = unit;
    }
}

fn floats(count: usize) -> Vec<f32> {
    (0..count)
        .map(|at| (at * 40503 % 1009) as f32 / 1009.0)
        .collect()
}

fn numbers(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|at| at.wrapping_mul(40503) % 1009)
        .collect()
}

fn counted_bins(values: &[u32]) -> [u32; BINS] {
    let mut bins = [0; BINS];
    for value in values {
        bins[*value as usize % BINS] += 1;
    }
    bins
}

fn median(mut times: Vec<Duration>) -> f64 {
    times.sort();
    times[times.len() / 2].as_secs_f64() * 1e3
}

/// The median time in milliseconds of `run`, warm.
fn timed(mut run: impl FnMut()) -> f64 {
    let times = (0..WARMUP + ROUNDS).map(|_| {
        let start = Instant::now();
        run();
        start.elapsed()
    });
    median(times.skip(WARMUP).collect())
}

/// How many of `found` are not near what is expected in their place, or have none there.
fn apart<T>(found: &[T], expected: &[T], is_near: impl Fn(&T, &T) -> bool) -> usize {
    let pairs = found.iter().zip(expected);
    let wrong = pairs.filter(|(found, expected)| !is_near(found, expected));
    wrong.count() + found.len().abs_diff(expected.len())
}

fn apart_in_place(found: &[u32], expected: &[u32]) -> usize {
    apart(found, expected, |found, expected| found == expected)
}

/// How many are not among the expected, whose places depend on which unit came first.
fn apart_in_any_order(found: &[u32], expected: &[u32]) -> usize {
    let [mut found, mut expected] = [found.to_vec(), expected.to_vec()];
    found.sort_unstable();
    expected.sort_unstable();
    apart_in_place(&found, &expected)
}

/// What `work` makes of each of `parts`, each on a thread of its own when there are several.
fn on_threads<P: Send, T: Send>(
    parts: impl ExactSizeIterator<Item = P>,
    work: impl Fn(P) -> T + Sync,
) -> Vec<T> {
    if parts.len() == 1 {
        return parts.map(work).collect();
    }
    let work = &work;
    thread::scope(|scope| {
        let threads: Vec<_> = parts.map(|part| scope.spawn(move || work(part))).collect();
        let made = threads.into_iter().map(|thread| thread.join());
        made.map(|made| made.expect("the work should not panic"))
            .collect()
    })
}

/// Fill `output` in `threads` parts of whole `row`s with `fill`, which is given where its part
/// starts.
fn filled<T: Send>(
    output: &mut [T],
    row: usize,
    threads: usize,
    fill: impl Fn(usize, &mut [T]) + Sync,
) {
    let part = (output.len() / row).div_ceil(threads) * row;
    let parts = output.chunks_mut(part).enumerate();
    on_threads(parts, |(index, values)| fill(index * part, values));
}

#[cfg(not(target_family = "wasm"))]
fn say(line: &str) {
    println!("{line}");
}

#[cfg(target_family = "wasm")]
fn say(line: &str) {
    page::on_note(line);
}

/// The interface between the module and the page that loads it.
#[cfg(target_family = "wasm")]
mod page {
    use cubecl_webgl::{ChosenClient, ClientRequest, RuntimeKind};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_name = onNote)]
        pub fn on_note(line: &str);
        #[wasm_bindgen(js_name = onPanic)]
        fn on_panic(message: &str);
    }

    unsafe extern "C" {
        /// Runs the static constructors of every linked crate.
        fn __wasm_call_ctors();
    }

    /// Prepare the module.
    pub fn start() {
        // SAFETY: this runs once, before anything that relies on the constructors. Without the
        // call, the linker makes every export run them again.
        unsafe { __wasm_call_ctors() };
        std::panic::set_hook(Box::new(|panic| on_panic(&panic.to_string())));
    }

    /// Time every kernel on `runtime`, "WebGPU" or "WebGL2", and on the CPU when `has_cpu`.
    #[wasm_bindgen]
    pub async fn time_kernels(runtime: String, has_cpu: bool) -> Result<(), String> {
        let kinds = [RuntimeKind::WebGpu, RuntimeKind::WebGl];
        let runtime = kinds.into_iter().find(|kind| kind.to_string() == runtime);
        let request = ClientRequest {
            runtime,
            ..Default::default()
        };
        let chosen = ChosenClient::open(request).await;
        let chosen = chosen.map_err(|error| error.to_string())?;
        super::say(&chosen.to_string());
        super::time_all(chosen.client().clone(), has_cpu).await;
        Ok(())
    }
}

struct Bench {
    client: Client,
    cores: usize,
    /// Whether to time the CPU, which computes the expected values in any case.
    has_cpu: bool,
    /// Writes the report of `TRACKING_REPORT`, if it is set.
    report: Option<WriterGuard>,
}

impl Bench {
    fn buffer<T: CubeElement>(&self, values: &[T]) -> (Handle, usize) {
        (
            self.client.create_from_slice(T::as_bytes(values)),
            values.len(),
        )
    }

    /// Write the report up to here. This must not overlap with anything timed.
    fn write_report(&self) {
        if let Some(report) = &self.report {
            report.flush().expect("the report should be written");
        }
    }

    async fn sync(&self) {
        let synced = self.client.sync().await;
        synced.expect("the launches should succeed");
    }

    /// The median time in milliseconds of `count` launches and the wait for the last, warm.
    async fn timed_launches(&self, launch: &impl Fn(&Client), count: usize) -> f64 {
        let mut times = Vec::with_capacity(ROUNDS);
        for round in 0..WARMUP + ROUNDS {
            let start = Instant::now();
            (0..count).for_each(|_| launch(&self.client));
            self.sync().await;
            if round >= WARMUP {
                times.push(start.elapsed());
            }
        }
        median(times)
    }

    /// Print the times of `launch`, which writes `output`, and of `fill`, which fills the same
    /// values in whole `row`s, and check that they agree.
    async fn compare<T: CubeElement + PartialEq + Default + Send>(
        &self,
        name: &str,
        output: &(Handle, usize),
        row: usize,
        launch: impl Fn(&Client),
        fill: impl Fn(usize, &mut [T]) + Sync,
        is_near: impl Fn(&T, &T) -> bool,
    ) {
        let work = |values: &mut [T], threads| filled(values, row, threads, &fill);
        let wrong = |found: &[T], expected: &[T]| apart(found, expected, &is_near);
        self.compare_work(name, output, launch, work, wrong).await;
    }

    /// Print the times of `launch`, which writes `output`, and of `work`, which makes the same
    /// values on as many threads as it is told, and check that they agree.
    async fn compare_work<T: CubeElement + PartialEq + Default + Send>(
        &self,
        name: &str,
        output: &(Handle, usize),
        launch: impl Fn(&Client),
        work: impl Fn(&mut [T], usize),
        wrong: impl Fn(&[T], &[T]) -> usize,
    ) {
        let kernel = tracking::task(name.to_owned()).entered();
        self.write_report();
        let start = Instant::now();
        launch(&self.client);
        self.sync().await;
        let first = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        while start.elapsed() < WAKING_TIME {
            launch(&self.client);
            self.sync().await;
        }
        let device = self.timed_launches(&launch, 1).await;
        let in_row = self.timed_launches(&launch, ROW).await / ROW as f64;
        let mut asked = Vec::with_capacity(ROUNDS);
        for _ in 0..ROUNDS {
            let start = Instant::now();
            launch(&self.client);
            asked.push(start.elapsed());
            self.sync().await;
        }
        let asked = median(asked);
        let mut expected = vec![T::default(); output.1];
        work(&mut expected, 1);
        let [one, all] = match self.has_cpu {
            true => [1, self.cores].map(|threads| timed(|| work(&mut expected, threads))),
            false => [f64::NAN; 2],
        };
        let read = self.client.read_async(vec![output.0.clone()]).await;
        let bytes = &read.expect("the output should read back")[0];
        let wrong = wrong(T::from_bytes(bytes), &expected);
        say(&format!(
            "{name:<34} {device:>9.3} {in_row:>9.3} {asked:>9.3} {one:>9.3} {all:>9.3} {:>8.1}x {:>8.1}x {first:>10.1} {wrong:>7}",
            one / device,
            all / device
        ));
        let times = [
            ("device", device),
            ("in_row", in_row),
            ("asked", asked),
            ("one_thread", one),
            ("all_threads", all),
            ("first_run", first),
        ];
        for (name, ms) in times.into_iter().filter(|(_, ms)| !ms.is_nan()) {
            kernel.metric(name).unit("ms").lower_is_better().record(ms);
        }
        if wrong > 0 {
            kernel.fail(format!("{wrong} values are wrong"));
        }
        drop(kernel);
        self.write_report();
    }
}

fn argument((handle, count): &(Handle, usize)) -> BufferArg {
    // SAFETY: the handle was made for `count` values.
    unsafe { BufferArg::from_raw_parts(handle.clone(), *count) }
}

fn grid(units: usize) -> (CubeCount, CubeDim) {
    (
        CubeCount::Static(units.div_ceil(TILE) as u32, 1, 1),
        CubeDim::new_1d(TILE as u32),
    )
}

#[cfg(target_family = "wasm")]
fn main() {
    page::start();
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    use cubecl_server::runtime::Runtime;
    use cubecl_webgl::{WebGlDevice, WebGlRuntime};

    let client = WebGlRuntime::client(&WebGlDevice::default());
    cubecl_environment::future::block_on(time_all(client, true));
}

/// Time every kernel on `client`, and the same work on the CPU when `has_cpu`.
async fn time_all(client: Client, has_cpu: bool) {
    let cores = thread::available_parallelism().map_or(1, |cores| cores.get());
    say(&format!(
        "{} against {cores} threads, ms, median of {ROUNDS}",
        client.properties().identity.name
    ));
    say(&format!(
        "{:<34} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>7}",
        "kernel",
        "device",
        "in a row",
        "asked",
        "1 thread",
        "all",
        "over 1",
        "over all",
        "first run",
        "wrong"
    ));
    let report = JsonlSubscriber::builder().flush_manually().from_env();
    let (subscriber, report) = report.expect("the report should open").unzip();
    tracking::set_global_subscriber(subscriber).expect("nothing else should hear the tasks");
    let device = client.properties().identity.name.to_string();
    let bench = Bench {
        client,
        cores,
        has_cpu,
        report,
    };
    let _kernels = tracking::task("kernels")
        .attr("device", device)
        .attr("threads", cores as u64)
        .attr("rounds", ROUNDS as u64)
        .entered();
    let near = |a: &f32, b: &f32| (a - b).abs() <= 1e-3 * b.abs().max(1.0);

    let count = 1 << 22;
    let input = floats(count);
    let (source, output) = (bench.buffer(&input), bench.buffer(&vec![0f32; count]));
    let (cubes, dim) = grid(count);
    let launch = |client: &Client| {
        scale::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&output),
        )
    };
    let fill = |start: usize, part: &mut [f32]| {
        for (value, input) in part.iter_mut().zip(&input[start..]) {
            *value = input * 3.0 + 1.0;
        }
    };
    bench
        .compare("scale, 4 M", &output, 1, launch, fill, near)
        .await;

    let count = 1 << 20;
    let input = floats(count);
    let (source, output) = (bench.buffer(&input), bench.buffer(&vec![0f32; count]));
    let (cubes, dim) = grid(count);
    let launch = |client: &Client| {
        wave::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&output),
        )
    };
    let fill = |start: usize, part: &mut [f32]| {
        for (value, input) in part.iter_mut().zip(&input[start..]) {
            *value = (0..32).fold(*input, |value, _| {
                value.sin() * 0.5 + (value * value + 1.0).sqrt()
            });
        }
    };
    bench
        .compare(
            "sine and root 32 times, 1 M",
            &output,
            1,
            launch,
            fill,
            near,
        )
        .await;

    let launch = |client: &Client| {
        blur::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&output),
        )
    };
    let fill = |start: usize, part: &mut [f32]| {
        let last = SIDE as i32 - 1;
        for (at, value) in part.iter_mut().enumerate() {
            let (x, y) = (((start + at) % SIDE) as i32, ((start + at) / SIDE) as i32);
            let mut sum = 0.0;
            for dy in -2..3 {
                for dx in -2..3 {
                    let (at_x, at_y) = (
                        (x + dx).clamp(0, last) as usize,
                        (y + dy).clamp(0, last) as usize,
                    );
                    sum += input[at_y * SIDE + at_x];
                }
            }
            *value = sum / 25.0;
        }
    };
    bench
        .compare("blur 5 x 5, 1024 x 1024", &output, SIDE, launch, fill, near)
        .await;
    let launch = |client: &Client| {
        blur_in_squares::launch(
            client,
            CubeCount::Static(SIDE as u32 / 8, SIDE as u32 / 8, 1),
            CubeDim::new_2d(8, 8),
            argument(&source),
            argument(&output),
        )
    };
    bench
        .compare("blur in cubes of 8 x 8", &output, SIDE, launch, fill, near)
        .await;

    let count = MATRIX * MATRIX;
    let input = floats(count);
    let (source, output) = (bench.buffer(&input), bench.buffer(&vec![0f32; count]));
    // The same values once more: a browser's WebGPU may refuse a launch that binds one buffer twice.
    let right = bench.buffer(&input);
    let (cubes, dim) = grid(count);
    let launch = |client: &Client| {
        multiply::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&right),
            argument(&output),
        )
    };
    // In the order that suits a CPU's caches and lanes.
    let fill = |start: usize, part: &mut [f32]| {
        part.fill(0.0);
        for (index, row) in part.chunks_mut(MATRIX).enumerate() {
            let left = &input[start + index * MATRIX..][..MATRIX];
            for (factor, right) in left.iter().zip(input.chunks(MATRIX)) {
                for (value, right) in row.iter_mut().zip(right) {
                    *value += factor * right;
                }
            }
        }
    };
    bench
        .compare(
            "matrix product, 512 x 512",
            &output,
            MATRIX,
            launch,
            fill,
            near,
        )
        .await;

    let count = 1 << 20;
    let input = numbers(count);
    let places: Vec<u32> = (0..count as u32)
        .map(|at| at.wrapping_mul(40503) % count as u32)
        .collect();
    let mut sources = vec![0u32; count];
    for (at, place) in places.iter().enumerate() {
        sources[*place as usize] = at as u32;
    }
    let (source, target) = (bench.buffer(&input), bench.buffer(&places));
    let output = bench.buffer(&vec![0u32; count]);
    let (cubes, dim) = grid(count);
    let launch = |client: &Client| {
        scatter::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&target),
            argument(&output),
        )
    };
    // The same permutation read backwards, which several threads can share.
    let fill = |start: usize, part: &mut [u32]| {
        for (value, from) in part.iter_mut().zip(&sources[start..]) {
            *value = input[*from as usize];
        }
    };
    bench
        .compare("scatter, 1 M", &output, 1, launch, fill, |a, b| a == b)
        .await;

    let values = floats(count);
    let (shades, pixels) = (bench.buffer(&values), bench.buffer(&vec![0f32; count * 4]));
    let launch = |client: &Client| {
        scatter_pixels::launch(
            client,
            cubes.clone(),
            dim,
            argument(&shades),
            argument(&target),
            argument(&pixels),
        )
    };
    let fill = |start: usize, part: &mut [f32]| {
        for (pixel, from) in part.chunks_mut(4).zip(&sources[start / 4..]) {
            let value = values[*from as usize];
            pixel.copy_from_slice(&[value, value * 0.5, value * 0.25, 1.0]);
        }
    };
    bench
        .compare(
            "scatter of pixels, 1 M",
            &pixels,
            4,
            launch,
            fill,
            |a, b| a == b,
        )
        .await;

    let launch = |client: &Client| {
        tile_scan::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&output),
        )
    };
    let fill = |start: usize, part: &mut [u32]| {
        for (tile, input) in part.chunks_mut(TILE).zip(input[start..].chunks(TILE)) {
            let mut sum = 0u32;
            for (value, input) in tile.iter_mut().zip(input) {
                sum = sum.wrapping_add(*input);
                *value = sum;
            }
        }
    };
    bench
        .compare(
            "scan of 256s, 17 barriers, 1 M",
            &output,
            TILE,
            launch,
            fill,
            |a, b| a == b,
        )
        .await;
    let launch = |client: &Client| {
        let rows = CubeCount::Static((count / TILE / 64) as u32, 1, 1);
        row_scan::launch(
            client,
            rows,
            CubeDim::new_1d(64),
            argument(&source),
            argument(&output),
        )
    };
    bench
        .compare(
            "scan of 256s, a unit each, 1 M",
            &output,
            TILE,
            launch,
            fill,
            |a, b| a == b,
        )
        .await;
    let bins = bench.buffer(&vec![0u32; BINS]);
    let one = CubeDim::new_1d(1);
    let clear_bins = |client: &Client| {
        let count = CubeCount::Static(BINS as u32, 1, 1);
        clear::launch(client, count, one, argument(&bins))
    };
    let launch = |client: &Client| {
        clear_bins(client);
        histogram::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&bins),
        )
    };
    let work = |bins: &mut [u32], threads: usize| {
        let counted = on_threads(input.chunks(count.div_ceil(threads)), counted_bins);
        bins.fill(0);
        for part in counted {
            bins.iter_mut()
                .zip(part)
                .for_each(|(bin, part)| *bin += part);
        }
    };
    bench
        .compare_work("histogram of 256, 1 M", &bins, launch, work, apart_in_place)
        .await;

    let counter = bench.buffer(&[0u32]);
    let appended = bench.buffer(&vec![0u32; count]);
    let clear_counter = |client: &Client| {
        clear::launch(client, CubeCount::Static(1, 1, 1), one, argument(&counter))
    };
    let launch = |client: &Client| {
        clear_counter(client);
        sum_all::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&counter),
        )
    };
    let work = |sum: &mut [u32], threads: usize| {
        let parts = input.chunks(count.div_ceil(threads));
        let sums = on_threads(parts, |part| part.iter().sum::<u32>());
        sum[0] = sums.iter().sum();
    };
    bench
        .compare_work(
            "sum on one word, 1 M",
            &counter,
            launch,
            work,
            apart_in_place,
        )
        .await;

    let launch = |client: &Client| {
        clear_counter(client);
        append_odd::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&counter),
            argument(&appended),
        )
    };
    let work = |output: &mut [u32], threads: usize| {
        let odd = |part: &[u32]| part.iter().filter(|value| *value % 2 == 1).count();
        let mut rest = output;
        let parts = input.chunks(count.div_ceil(threads)).map(|part| {
            let (own, others) = std::mem::take(&mut rest).split_at_mut(odd(part));
            rest = others;
            (own, part)
        });
        on_threads(parts, |(own, part)| {
            let odd = part.iter().filter(|value| *value % 2 == 1);
            own.iter_mut()
                .zip(odd)
                .for_each(|(slot, value)| *slot = *value);
        });
    };
    bench
        .compare_work(
            "append the odd ones, 1 M",
            &appended,
            launch,
            work,
            apart_in_any_order,
        )
        .await;

    let launch = |client: &Client| {
        clear_bins(client);
        number_in_bin::launch(
            client,
            cubes.clone(),
            dim,
            argument(&source),
            argument(&bins),
            argument(&output),
        )
    };
    // One thread alone, as each number depends on the ones before.
    let work = |output: &mut [u32], _: usize| {
        let mut bins = [0u32; BINS];
        for (number, value) in output.iter_mut().zip(&input) {
            let bin = &mut bins[*value as usize % BINS];
            *number = *bin;
            *bin += 1;
        }
    };
    bench
        .compare_work(
            "numbers in 256 bins, 1 M",
            &output,
            launch,
            work,
            apart_in_any_order,
        )
        .await;

    let alike = vec![4; SPANS];
    // One long span among a hundred thousand of none to three.
    let unlike = (0..SPANS).map(|unit| match unit {
        5000 => LONGEST_SPAN,
        _ => unit * 40503 % 1009 % 4,
    });
    let unlike: Vec<usize> = unlike.collect();
    let (cubes, dim) = grid(SPANS);
    for (name, lengths) in [("4 each", alike), ("one long", unlike)] {
        let ends = lengths.iter().scan(0, |end, length| {
            *end += length;
            Some(*end as u32)
        });
        let ends: Vec<u32> = ends.collect();
        let starts: Vec<u32> = ends
            .iter()
            .zip(&lengths)
            .map(|(end, length)| end - *length as u32)
            .collect();
        let covered = bench.buffer(&vec![0u32; ends[SPANS - 1] as usize]);
        let (from, to) = (bench.buffer(&starts), bench.buffer(&ends));
        let launch = |client: &Client| {
            fill_spans::launch(
                client,
                cubes.clone(),
                dim,
                argument(&from),
                argument(&to),
                argument(&covered),
            )
        };
        let spans = || {
            starts
                .iter()
                .zip(&ends)
                .map(|(start, end)| *start as usize..*end as usize)
        };
        // One thread alone, as a part of the output is no part of the units.
        let work = |output: &mut [u32], _: usize| {
            for (unit, span) in (0..).zip(spans()) {
                output[span].fill(unit);
            }
        };
        let title = format!("fill spans, {name}, 100 k");
        bench
            .compare_work(&title, &covered, launch, work, apart_in_place)
            .await;

        // Every span starts in the first few bins, so that many units meet on them.
        let bins = bench.buffer(&vec![0u32; BINS + LONGEST_SPAN]);
        let starts: Vec<u32> = starts.iter().map(|start| start % BINS as u32).collect();
        let ends: Vec<u32> = starts
            .iter()
            .zip(&lengths)
            .map(|(start, length)| start + *length as u32)
            .collect();
        let (from, to) = (bench.buffer(&starts), bench.buffer(&ends));
        let launch = |client: &Client| {
            let count = CubeCount::Static(bins.1 as u32, 1, 1);
            clear::launch(client, count, one, argument(&bins));
            count_spans::launch(
                client,
                cubes.clone(),
                dim,
                argument(&from),
                argument(&to),
                argument(&bins),
            )
        };
        // One thread alone, as units share the bins.
        let work = |bins: &mut [u32], _: usize| {
            bins.fill(0);
            for (start, end) in starts.iter().zip(&ends) {
                let span = &mut bins[*start as usize..*end as usize];
                span.iter_mut().for_each(|bin| *bin += 1);
            }
        };
        let title = format!("count in spans, {name}, 100 k");
        bench
            .compare_work(&title, &bins, launch, work, apart_in_place)
            .await;
    }
}
