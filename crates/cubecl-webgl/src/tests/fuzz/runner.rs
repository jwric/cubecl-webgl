//! Runs a case on the GPU and compares the result with the interpreter's.

use cubecl_core::prelude::*;
use cubecl_server::{
    execution::{ProcessMode, ProcessModeOverride, StatisticsCollector},
    runtime::Runtime,
};

use super::{
    generator::Case,
    hang_watcher::HangWatcher,
    interpreter::{Interpreter, Memory, Undefined},
    kernel::fuzz_kernel,
    launch::Slice,
};
use crate::WebGlRuntime;

const WORD_BYTES: u64 = 4;
/// Maximum number of wrong words in a failure message.
const MAX_SHOWN_WORDS: usize = 8;

/// One in this many cases is compiled before it is launched, if the runner is alone.
const CASES_PER_COMPILED_AHEAD: u64 = 4;

/// The outcome of a case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The result matches the interpreter's.
    Same,
    /// The runtime doesn't support the kernel, for the given reason.
    Refused(String),
    /// The result doesn't match the interpreter's, or the launch failed.
    Wrong(String),
    /// With the values that the atomic operations returned, the result is undefined.
    Open,
}

/// Runs cases on the GPU.
pub struct Runner {
    client: Client,
    watcher: HangWatcher,
    /// Whether nothing else in this process launches kernels.
    is_alone: bool,
}

impl Runner {
    /// Creates a runner on the default device. Other threads may launch kernels at the same time.
    pub fn new() -> Self {
        Self {
            client: WebGlRuntime::client(&Default::default()),
            watcher: HangWatcher::new(),
            is_alone: false,
        }
    }

    /// Creates a runner on the default device that compiles some cases before it launches them.
    ///
    /// # Assumptions
    ///
    /// - Nothing else in this process launches kernels. While a case is compiled, no launch of any
    ///   thread runs.
    pub fn alone() -> Self {
        Self {
            is_alone: true,
            ..Self::new()
        }
    }

    /// Runs `case` and compares the result with the interpreter's.
    ///
    /// # Errors
    ///
    /// Returns the reason if the result of the case is undefined.
    pub fn run(&self, case: &Case) -> Result<Outcome, Undefined> {
        let expected = Interpreter::new(&case.program, &case.launch).interpret()?;
        let text = format!("{case:?}");
        let read = self.watcher.watch(text, || self.read(case));
        let actual = match read {
            Ok(actual) => actual,
            Err(outcome) => return Ok(outcome),
        };
        if case.program.notes == 0 {
            return Ok(compared(&actual, &expected));
        }
        // Interpret the program again with the values that the atomic operations returned on the
        // GPU.
        let noted = &actual[case.launch.notes_buffer()];
        let replayed = Interpreter::from_notes(&case.program, &case.launch, noted).interpret();
        Ok(replayed.map_or(Outcome::Open, |expected| compared(&actual, &expected)))
    }
}

impl Runner {
    /// Returns the contents of every buffer after `case`, or the outcome if one can't be read.
    fn read(&self, case: &Case) -> Result<Vec<Vec<u32>>, Outcome> {
        let read = |handle| {
            let bytes = self.client.read_one(handle).map_err(|error| {
                let text = format!("{error}");
                let named = text.lines().find(|line| line.contains("does not support"));
                match named {
                    Some(reason) => Outcome::Refused(reason.trim().into()),
                    None => Outcome::Wrong(text),
                }
            })?;
            Ok(u32::from_bytes(&bytes).to_vec())
        };
        let seed = case.launch.contents_seed;
        let is_ahead = self.is_alone && seed.is_multiple_of(CASES_PER_COMPILED_AHEAD);
        is_ahead.then(|| self.compile(case));
        self.launch(case).into_iter().map(read).collect()
    }

    /// Compiles what `case` needs without running it.
    fn compile(&self, case: &Case) {
        let collector = StatisticsCollector::new();
        let _mode = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        self.launch(case);
    }
}

/// Compares the contents of the buffers with the `expected` ones.
fn compared(actual: &[Vec<u32>], expected: &Memory) -> Outcome {
    for (buffer, actual) in actual.iter().enumerate() {
        let numbered = actual.iter().enumerate();
        let is_wrong = |(at, word): &(usize, &u32)| !expected.allows(buffer, *at, **word);
        let wrong: Vec<_> = numbered.filter(is_wrong).collect();
        if !wrong.is_empty() {
            let shown = wrong.iter().take(MAX_SHOWN_WORDS);
            let shown = shown.map(|(word, actual)| {
                let expected = match expected.counted.get(&(buffer, *word)) {
                    Some(ending) => format!("{ending:?}"),
                    None => expected.buffers[buffer][*word].to_string(),
                };
                format!("word {word} is {actual}, not {expected}")
            });
            return Outcome::Wrong(format!(
                "{} words of buffer {buffer}: {}",
                wrong.len(),
                shown.collect::<Vec<_>>().join("; ")
            ));
        }
    }
    match expected.is_explained {
        true => Outcome::Same,
        false => Outcome::Wrong("no order explains words of buffer none".into()),
    }
}

impl Outcome {
    /// Returns whether this is the same kind of failure as the one with the reason `other`, which
    /// is either a wrong result or an error.
    pub fn fails_like(&self, other: &str) -> bool {
        let is_result = |reason: &str| reason.contains("words of buffer");
        matches!(self, Self::Wrong(reason) if is_result(reason) == is_result(other))
    }
}

impl Runner {
    fn launch(&self, case: &Case) -> Vec<cubecl_core::server::Handle> {
        let Case { program, launch } = case;
        let contents = launch.contents();
        let handles: Vec<_> = contents
            .iter()
            .map(|words| self.client.create_from_slice(u32::as_bytes(words)))
            .collect();
        let bind = |slice: &Slice| {
            let size_words = contents[slice.buffer].len() as u64;
            let handle = handles[slice.buffer]
                .clone()
                .offset_start(u64::from(slice.start_word) * WORD_BYTES)
                .offset_end((size_words - u64::from(slice.end_word())) * WORD_BYTES);
            let scalar_count = slice.element_count * slice.lanes;
            // SAFETY: the handle covers exactly the words of the slice.
            unsafe { BufferArg::from_raw_parts(handle, scalar_count as usize) }
        };
        let [table, input, in_place, output, counters, notes] = &launch.slices;
        let [x, y, z] = launch.cube_count;
        let count = CubeCount::Static(x, y, z);
        let [x, y, z] = launch.cube_dim;
        let dim = CubeDim::new_3d(x, y, z);
        let sizes = [input, in_place, output].map(|slice| slice.lanes as usize);
        match program.is_checked {
            true => fuzz_kernel::launch(
                &self.client,
                count,
                dim,
                sizes[0],
                sizes[1],
                sizes[2],
                bind(table),
                bind(input),
                bind(in_place),
                bind(output),
                bind(counters),
                bind(notes),
                launch.scalar,
                program.clone(),
            ),
            // SAFETY: the interpreter found every index in bounds, except for elements of a
            // `StoreRow` past the end of its binding. This runtime leaves those out.
            false => unsafe {
                fuzz_kernel::launch_unchecked(
                    &self.client,
                    count,
                    dim,
                    sizes[0],
                    sizes[1],
                    sizes[2],
                    bind(table),
                    bind(input),
                    bind(in_place),
                    bind(output),
                    bind(counters),
                    bind(notes),
                    launch.scalar,
                    program.clone(),
                )
            },
        }
        handles
    }
}
