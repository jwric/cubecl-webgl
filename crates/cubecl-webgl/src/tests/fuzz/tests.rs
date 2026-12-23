//! Tests that generate random programs and run them.

use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::{
    env,
    process::{Child, Command, Stdio},
    thread,
};

#[cfg(not(target_family = "wasm"))]
use tracking::Task;

use super::{
    generator::{Case, Features, Generator},
    random::Random,
    runner::{Outcome, Runner},
    shrinker::Shrinker,
};
#[cfg(not(target_family = "wasm"))]
use crate::tests::report::in_task;
use crate::{compute::RecordPacker, setting::setting};

/// Sets the number of programs per test.
const PROGRAMS_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_PROGRAMS";
const DEFAULT_PROGRAM_COUNT: u64 = 200;
/// Sets the first seed. The default is 0.
const SEED_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_SEED";
/// Sets how often each program runs. The default is once. Repeating helps to find programs that
/// only fail sometimes.
const REPEATS_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_REPEATS";
/// Skips shrinking a failing program if set to 0. Shrinking can take minutes.
const SHRINK_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_SHRINK";
/// Sets the number of processes that share the programs of a test. Most of the work is compiling,
/// and a driver compiles one program at a time.
#[cfg(not(target_family = "wasm"))]
const PROCESSES_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_PROCESSES";
#[cfg(not(target_family = "wasm"))]
const MAX_DEFAULT_PROCESS_COUNT: usize = 8;
/// Set in child processes to the number of their share of the programs.
#[cfg(not(target_family = "wasm"))]
const SHARE_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_SHARE";
/// Prints each seed before its program runs, if set.
#[cfg(not(target_family = "wasm"))]
const PROGRESS_VARIABLE: &str = "CUBECL_WEBGL_FUZZ_PROGRESS";
/// Maximum number of cases to generate for a seed before giving up on it.
const MAX_ATTEMPTS: u32 = 200;

fn variable(name: &str, default: u64) -> u64 {
    setting(name).map_or(default, |value| {
        value.parse().expect("the variable should be a number")
    })
}

/// Runs the programs of the test `name`, generated with `features`.
#[cfg(target_family = "wasm")]
fn fuzz(_name: &str, features: Features) {
    let first = variable(SEED_VARIABLE, 0);
    let seeds = first..first + variable(PROGRAMS_VARIABLE, DEFAULT_PROGRAM_COUNT);
    let tally = fuzz_seeds(seeds, features);
    let refused: usize = tally.refused.values().sum();
    crate::tests::page::note(&format!(
        "{} {refused} {} {}",
        tally.run_count, tally.open_count, tally.packed_count
    ));
}

/// Runs the programs of the test `name`, generated with `features`.
#[cfg(not(target_family = "wasm"))]
fn fuzz(name: &str, features: Features) {
    let most = thread::available_parallelism().map_or(1, |count| count.get() / 2);
    let most = most.clamp(1, MAX_DEFAULT_PROCESS_COUNT) as u64;
    let process_count = variable(PROCESSES_VARIABLE, most);
    match env::var(SHARE_VARIABLE).is_ok() {
        true => fuzz_share(features, variable(SHARE_VARIABLE, 0), process_count),
        false => {
            let describe = || {
                tracking::task("random programs")
                    .attr("test", name.rsplit("::").next())
                    .attr("first_seed", variable(SEED_VARIABLE, 0))
                    .attr(
                        "programs",
                        variable(PROGRAMS_VARIABLE, DEFAULT_PROGRAM_COUNT),
                    )
                    .total(process_count)
                    .unit("processes")
            };
            in_task(describe, |task| fuzz_all(name, process_count, task));
        }
    }
}

/// Runs the test `name` in `process_count` processes, each with its share of the programs. Their
/// tasks are children of `task`.
#[cfg(not(target_family = "wasm"))]
fn fuzz_all(name: &str, process_count: u64, task: &Task) {
    let test = env::current_exe().expect("a test should know its program");
    // Don't capture the progress, because it is the only output if a process hangs in the driver.
    let output = || match env::var(PROGRESS_VARIABLE).is_ok() {
        true => Stdio::inherit(),
        false => Stdio::piped(),
    };
    let start = |share: u64| {
        let mut command = Command::new(&test);
        command
            .args([name, "--exact", "--nocapture"])
            .env(SHARE_VARIABLE, share.to_string())
            .env(PROCESSES_VARIABLE, process_count.to_string())
            .stdout(output())
            .stderr(output());
        task.propagate(&mut command);
        command.spawn().expect("a test should start again")
    };
    let processes: Vec<Child> = (0..process_count).map(start).collect();
    let is_right = |process: Child| {
        let output = process.wait_with_output();
        let output = output.expect("a process should end");
        println!("{}", String::from_utf8_lossy(&output.stdout));
        println!("{}", String::from_utf8_lossy(&output.stderr));
        task.inc(1);
        output.status.success()
    };
    // Wait for every process before failing.
    let are_right: Vec<bool> = processes.into_iter().map(is_right).collect();
    assert!(!are_right.contains(&false), "a program came out wrong");
}

/// Runs the programs of every `process_count`th seed, starting with number `share`.
#[cfg(not(target_family = "wasm"))]
fn fuzz_share(features: Features, share: u64, process_count: u64) {
    let first = variable(SEED_VARIABLE, 0);
    let seeds = first..first + variable(PROGRAMS_VARIABLE, DEFAULT_PROGRAM_COUNT);
    let is_told = env::var(PROGRESS_VARIABLE).is_ok();
    let seeds = seeds.skip(share as usize).step_by(process_count as usize);
    let count = seeds.clone().count() as u64;
    let describe = || tracking::task("share").attr("number", share).total(count);
    let tally = in_task(describe, |task| {
        // If a program ends the process, the last seed reported is its own.
        let seeds = seeds.zip(0..).map(|(seed, done)| {
            task.set_done(done);
            task.set_message(format!("seed {seed}"));
            let progress = is_told.then(|| format!("seed {seed}"));
            progress.into_iter().for_each(|line| println!("{line}"));
            seed
        });
        let tally = fuzz_seeds(seeds, features);
        task.set_done(count);
        task.set_message("");
        report(&tally, task);
        tally
    });
    println!(
        "{} programs from seed {first} on; refused: {:?}; open: {}; packed: {}",
        tally.run_count, tally.refused, tally.open_count, tally.packed_count
    );
}

/// Records the outcomes in `tally` as metrics and events of `task`.
#[cfg(not(target_family = "wasm"))]
fn report(tally: &Tally, task: &Task) {
    task.metric("ran").record(tally.run_count as f64);
    task.metric("open").record(tally.open_count as f64);
    task.metric("packed").record(tally.packed_count as f64);
    for (reason, count) in &tally.refused {
        let refused = task.event("refused").attr("reason", reason);
        refused.attr("programs", *count as u64).record();
    }
}

/// Counts of how the programs of some seeds came out. None of them failed.
#[derive(Debug, Default)]
pub struct Tally {
    /// Number of programs that were launched, whatever their outcome.
    pub run_count: usize,
    /// Number of programs with the outcome [`Outcome::Open`].
    pub open_count: usize,
    /// Number of programs with a packed log.
    pub packed_count: usize,
    /// Number of programs that the runtime refused, by reason.
    pub refused: BTreeMap<String, usize>,
}

/// Runs a program with `features` for each of `seeds`.
///
/// # Assumptions
///
/// - Nothing else in this process launches kernels.
///
/// # Panics
///
/// Panics if a program fails, after shrinking it.
pub fn fuzz_seeds(seeds: impl Iterator<Item = u64>, features: Features) -> Tally {
    let runner = Runner::alone();
    let mut tally = Tally::default();
    for seed in seeds {
        let packed_count = RecordPacker::packed().len();
        let Some((case, outcome)) = first_defined(&runner, seed, features) else {
            continue;
        };
        tally.run_count += 1;
        tally.packed_count += usize::from(RecordPacker::packed().len() > packed_count);
        match outcome {
            Outcome::Same => {}
            Outcome::Open => tally.open_count += 1,
            Outcome::Refused(reason) => *tally.refused.entry(reason).or_default() += 1,
            Outcome::Wrong(reason) => fail(&runner, seed, case, &reason),
        }
    }
    tally
}

/// Returns the first case of `seed` with a defined result, and its outcome.
fn first_defined(runner: &Runner, seed: u64, features: Features) -> Option<(Case, Outcome)> {
    let (case, first) = (0..MAX_ATTEMPTS).find_map(|attempt| {
        let random = Random::from_seed(seed << 32 | u64::from(attempt));
        let case = Generator::new(random, features).generate();
        let outcome = runner.run(&case).ok()?;
        Some((case, outcome))
    })?;
    let again = (1..variable(REPEATS_VARIABLE, 1)).filter_map(|_| runner.run(&case).ok());
    let wrong = again.filter(|outcome| matches!(outcome, Outcome::Wrong(_)));
    let wrong: Vec<Outcome> = wrong.collect();
    if !wrong.is_empty() {
        println!("seed {seed}: wrong {} times", wrong.len());
    }
    let outcome = wrong.into_iter().next().unwrap_or(first);
    Some((case, outcome))
}

/// How often a failing program runs again, to check whether it always fails.
const AGAIN: usize = 10;

fn fail(runner: &Runner, seed: u64, case: Case, reason: &str) -> ! {
    let fails = |case: &Case| runner.run(case).is_ok_and(|found| found.fails_like(reason));
    let failed_again = (0..AGAIN).filter(|_| fails(&case)).count();
    if failed_again == 0 {
        let Case { program, launch } = case;
        panic!("seed {seed}: {reason}\nright {AGAIN} times since\n{program:?}\n{launch:?}");
    }
    let smallest = match variable(SHRINK_VARIABLE, 1) {
        0 => case,
        _ => Shrinker::default().shrink(case, fails),
    };
    log::debug!("cubecl-webgl: the smallest case again");
    let outcome = runner.run(&smallest);
    let Case { program, launch } = smallest;
    panic!(
        "seed {seed}: {reason}\nwrong {failed_again} of {AGAIN} times again\nas small as it goes: {outcome:?}\n{program:?}\n{launch:?}"
    );
}

/// Seeds of programs that failed in the past, and whether they have barriers.
const FIXED_SEEDS: [(u64, bool); 3] = [(1976, true), (25, false), (124, false)];

#[test_log::test]
fn programs_that_once_came_out_wrong_come_out_right() {
    let runner = Runner::new();
    for (seed, barriers) in FIXED_SEEDS {
        let features = Features {
            barriers,
            ..Features::default()
        };
        let found = first_defined(&runner, seed, features);
        let (case, outcome) = found.expect("the seed should make a program");
        if let Outcome::Wrong(reason) = outcome {
            fail(&runner, seed, case, &reason);
        }
    }
}

#[test_log::test]
fn plain_kernels_leave_what_the_interpreter_does() {
    let name = "tests::fuzz::tests::plain_kernels_leave_what_the_interpreter_does";
    let features = Features {
        spans: true,
        rows: true,
        ..Features::default()
    };
    fuzz(name, features);
}

#[test_log::test]
fn kernels_with_barriers_leave_what_the_interpreter_does() {
    let name = "tests::fuzz::tests::kernels_with_barriers_leave_what_the_interpreter_does";
    let features = Features {
        barriers: true,
        spans: true,
        rows: true,
        ..Features::default()
    };
    fuzz(name, features);
}

#[test_log::test]
fn some_order_explains_what_atomics_return() {
    let name = "tests::fuzz::tests::some_order_explains_what_atomics_return";
    let features = Features {
        atomics: true,
        spans: true,
        rows: true,
        ..Features::default()
    };
    fuzz(name, features);
}

#[test_log::test]
fn some_order_explains_what_atomics_return_between_barriers() {
    let name = "tests::fuzz::tests::some_order_explains_what_atomics_return_between_barriers";
    let features = Features {
        barriers: true,
        atomics: true,
        spans: true,
        rows: true,
    };
    fuzz(name, features);
}
