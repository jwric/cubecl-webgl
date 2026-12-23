//! Checks that memory survives when the GPU goes to sleep while the CPU is working. A GPU that is
//! idle for some seconds is powered down, and its driver has to restore the contents of its memory.

use std::{
    env, fs,
    hint::black_box,
    process::{Child, Command},
};

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_environment::future::block_on;
use cubecl_server::runtime::Runtime;
use tracking::Task;

use crate::{WebGlRuntime, tests::report::in_task};

/// Names the file with the power state of the GPU, such as
/// `/sys/bus/pci/devices/0000:03:00.0/power/runtime_status`.
const STATUS_VARIABLE: &str = "CUBECL_WEBGL_SLEEP_STATUS";
const ROUNDS_VARIABLE: &str = "CUBECL_WEBGL_SLEEP_ROUNDS";
const PROCESSES_VARIABLE: &str = "CUBECL_WEBGL_SLEEP_PROCESSES";
/// Set in the child processes that do the work.
const CHILD_VARIABLE: &str = "CUBECL_WEBGL_SLEEP_CHILD";
const PAGE_COUNT: usize = 200;
/// Maximum number of pieces of work that the CPU does until the GPU is asleep.
const MAX_WORK_COUNT: usize = 400;

/// Reverses the input and adds `by` to each word.
#[cube(launch)]
fn turn_and_add(input: &[u32], output: &mut [u32], by: u32) {
    if ABSOLUTE_POS < input.len() {
        output[input.len() - 1 - ABSOLUTE_POS] = input[ABSOLUTE_POS] + by;
    }
}

/// Adds `by` to each word in place.
#[cube(launch)]
fn add(data: &mut [u32], by: u32) {
    if ABSOLUTE_POS < data.len() {
        data[ABSOLUTE_POS] += by;
    }
}

/// A buffer and its expected contents.
struct Kept {
    handle: Handle,
    expected: Vec<u32>,
}

impl Kept {
    fn new(client: &Client, number: usize) -> Self {
        let length = 64 + number * 257 % 30_000;
        let expected: Vec<u32> = (0..length as u32)
            .map(|index| (index + number as u32).wrapping_mul(0x9E37_79B9))
            .collect();
        Self {
            handle: client.create_from_slice(u32::as_bytes(&expected)),
            expected,
        }
    }

    fn launch(&mut self, client: &Client, by: u32) {
        let length = self.expected.len();
        let cubes = CubeCount::Static(length.div_ceil(4) as u32, 1, 1);
        let turned = client.empty(length * 4);
        // SAFETY: both buffers hold `length` words.
        let argument =
            |handle: &Handle| unsafe { BufferArg::from_raw_parts(handle.clone(), length) };
        let dim = CubeDim::new_1d(4);
        turn_and_add::launch(
            client,
            cubes.clone(),
            dim,
            argument(&self.handle),
            argument(&turned),
            by,
        );
        add::launch(client, cubes, dim, argument(&turned), by);
        self.handle = turned;
        self.expected.reverse();
        for word in &mut self.expected {
            *word = word.wrapping_add(by).wrapping_add(by);
        }
    }

    /// Returns how many words differ from the expected ones.
    fn wrong_count(&self, client: &Client) -> usize {
        let bytes = client.read_one(self.handle.clone());
        let bytes = bytes.expect("the buffer should be written");
        let pairs = u32::from_bytes(&bytes).iter().zip(&self.expected);
        pairs.filter(|(found, expected)| found != expected).count()
    }
}

/// Keeps the CPU busy until `is_asleep`, and returns whether that happened.
fn work_until(is_asleep: impl Fn() -> bool) -> bool {
    (0..MAX_WORK_COUNT).any(|_| {
        let sum = (0..4_000_000u32).fold(0.0f32, |sum, index| (sum + index as f32).sin());
        black_box(sum);
        is_asleep()
    })
}

/// Launches kernels on each of `kept` and returns how many of them then have wrong contents. Those
/// are recorded in `task` and replaced.
fn run_all(client: &Client, kept: &mut [Kept], when: &str, task: &Task) -> usize {
    kept.iter_mut().for_each(|kept| kept.launch(client, 1));
    let mut wrong_buffers = 0;
    for (number, kept) in kept.iter_mut().enumerate() {
        let wrong_count = kept.wrong_count(client);
        if wrong_count > 0 {
            let length = kept.expected.len();
            println!("{when}: {wrong_count} of {length} words of buffer {number} are wrong");
            let wrong = task.event("wrong").attr("when", when);
            let wrong = wrong
                .attr("buffer", number as u64)
                .attr("length", length as u64);
            wrong.attr("wrong_words", wrong_count as u64).record();
            wrong_buffers += 1;
            *kept = Kept::new(client, number);
        }
    }
    wrong_buffers
}

fn count(variable: &str, default: u32) -> u32 {
    env::var(variable).map_or(default, |count| count.parse().expect("a count"))
}

/// Keeps buffers while the GPU sleeps, and also wakes it with new ones. Each round is a step of
/// `task`.
fn keep_over_sleeps(rounds: u32, task: &Task) {
    let status = env::var(STATUS_VARIABLE).expect("the card's status file should be named");
    // Any state but `active` counts, since another process may have started to wake the GPU.
    let is_asleep = || fs::read_to_string(&status).is_ok_and(|it| it.trim() != "active");
    let client = WebGlRuntime::client(&Default::default());
    let made = |client: &Client| -> Vec<Kept> {
        let numbers = 0..PAGE_COUNT;
        numbers.map(|number| Kept::new(client, number)).collect()
    };
    let mut kept = made(&client);
    let (mut sleeps, mut wrong_buffers) = (0, 0);
    for round in 0..rounds {
        kept.iter_mut().for_each(|kept| kept.launch(&client, round));
        block_on(client.sync()).expect("the work should be done");
        let has_slept = work_until(is_asleep);
        sleeps += u32::from(has_slept);
        // An upload wakes the GPU in even rounds, and a launch in odd ones.
        let mut fresh = match round % 2 {
            0 => made(&client),
            _ => Vec::new(),
        };
        let when = |what: &str| format!("round {round}, slept {has_slept}, {what}");
        wrong_buffers += run_all(&client, &mut fresh, &when("new"), task);
        wrong_buffers += run_all(&client, &mut kept, &when("kept"), task);
        task.inc(1);
        task.set_message(format!("asleep in {sleeps} rounds"));
    }
    task.metric("sleeps").record(f64::from(sleeps));
    task.metric("wrong_buffers")
        .lower_is_better()
        .record(wrong_buffers as f64);
    println!("{wrong_buffers} buffers wrong in {rounds} rounds, the card slept in {sleeps}");
    assert_eq!(wrong_buffers, 0);
}

#[test]
#[ignore = "takes minutes, and only a card that sleeps when idle can fail it"]
fn memory_outlives_a_card_that_sleeps() {
    let rounds = count(ROUNDS_VARIABLE, 20);
    if let Ok(number) = env::var(CHILD_VARIABLE) {
        let describe = || {
            let task = tracking::task("process").attr("number", number);
            task.total(rounds.into()).unit("rounds")
        };
        return in_task(describe, |task| keep_over_sleeps(rounds, task));
    }
    let test = env::current_exe().expect("a test should know its program");
    let name = "tests::idle_device::memory_outlives_a_card_that_sleeps";
    let process_count = count(PROCESSES_VARIABLE, 6);
    let describe = || {
        let task = tracking::task("card that sleeps");
        task.total(process_count.into()).unit("processes")
    };
    in_task(describe, |task| {
        let start = |number: u32| {
            let mut command = Command::new(&test);
            command
                .args([name, "--exact", "--ignored", "--nocapture"])
                .env(CHILD_VARIABLE, number.to_string());
            task.propagate(&mut command);
            command.spawn().expect("a test should start again")
        };
        let processes: Vec<Child> = (0..process_count).map(start).collect();
        let is_right = |mut process: Child| {
            let status = process.wait().expect("a process should end");
            task.inc(1);
            status.success()
        };
        let are_right: Vec<bool> = processes.into_iter().map(is_right).collect();
        assert!(!are_right.contains(&false), "some buffer was wrong");
    });
}
