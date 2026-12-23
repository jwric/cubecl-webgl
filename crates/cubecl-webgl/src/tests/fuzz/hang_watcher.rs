//! Aborts the process when a case hangs in the driver. In a browser, the program that opened the
//! page has to do this.

#[cfg(not(target_family = "wasm"))]
use std::{
    process,
    sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    thread,
    time::Duration,
};

/// Time limit for a case. Most of the time is spent compiling its programs.
#[cfg(not(target_family = "wasm"))]
const MAX_CASE_SECONDS: u64 = 120;

/// Watches for cases that hang in the driver.
///
/// # Guarantees
///
/// - If a case exceeds the time limit, its text is written to standard error and the process
///   aborts.
#[derive(Debug)]
pub struct HangWatcher {
    /// Sends the text of each case when it starts, and `None` when it ends.
    #[cfg(not(target_family = "wasm"))]
    cases: Sender<Option<String>>,
}

#[cfg(not(target_family = "wasm"))]
impl HangWatcher {
    pub fn new() -> Self {
        let (cases, started) = channel();
        thread::spawn(move || watch_all(&started));
        Self { cases }
    }

    /// Runs `case` with a time limit. `text` describes it in the error message.
    pub fn watch<T>(&self, text: String, case: impl FnOnce() -> T) -> T {
        let is_watched = "the watching thread should outlive its watcher";
        self.cases.send(Some(text)).expect(is_watched);
        let result = case();
        self.cases.send(None).expect(is_watched);
        result
    }
}

#[cfg(target_family = "wasm")]
impl HangWatcher {
    pub fn new() -> Self {
        Self {}
    }

    /// Runs `case` without a time limit.
    pub fn watch<T>(&self, _text: String, case: impl FnOnce() -> T) -> T {
        case()
    }
}

/// Aborts the process when one of `cases` takes too long.
#[cfg(not(target_family = "wasm"))]
fn watch_all(cases: &Receiver<Option<String>>) {
    while let Ok(case) = cases.recv() {
        let Some(text) = case else { continue };
        let limit = Duration::from_secs(MAX_CASE_SECONDS);
        if let Err(RecvTimeoutError::Timeout) = cases.recv_timeout(limit) {
            eprintln!("no answer after {MAX_CASE_SECONDS} s: {text}");
            process::abort();
        }
    }
}
