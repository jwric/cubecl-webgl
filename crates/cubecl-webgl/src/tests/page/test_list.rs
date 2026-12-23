//! The list of tests, which a page runs by number.

use std::{cell::RefCell, panic};

use test::{ShouldPanic, TestDescAndFn, TestFn};
use wasm_bindgen::prelude::*;

use super::page_tests::PAGE_TESTS;

/// A test from the harness.
struct ListedTest {
    name: String,
    is_ignored: bool,
    /// Text that the panic message has to contain, or `None` if the test shouldn't panic.
    expected_panic: Option<&'static str>,
    run: fn() -> Result<(), String>,
}

thread_local! {
    /// Indexed by the number that the page uses.
    static TESTS: RefCell<Vec<ListedTest>> = RefCell::default();
}

#[wasm_bindgen]
extern "C" {
    /// Passes a panic message to the page. The trap that follows doesn't include it.
    #[wasm_bindgen(js_name = onPanic)]
    fn on_panic(message: &str);

    /// Passes a message from a test to the page.
    #[wasm_bindgen(js_name = onNote)]
    fn on_note(message: &str);
}

/// Shows `message` on the page, with the test that is running.
pub fn note(message: &str) {
    on_note(message);
}

unsafe extern "C" {
    /// Runs the constructors of all linked libraries.
    fn __wasm_call_ctors();
}

/// Stores `tests` for the page to run. Every instance of the module starts with this, instead of
/// running the tests itself.
pub fn keep_tests(tests: &[&TestDescAndFn]) {
    // SAFETY: this runs once, when the module starts, and nothing has used the constructors'
    // results before. Without this call, the linker makes every call from JavaScript run them
    // again.
    unsafe { __wasm_call_ctors() };
    panic::set_hook(Box::new(|panic| on_panic(&panic.to_string())));
    // `test_log` would install a subscriber that writes the time, which this target doesn't have.
    let silent = tracing::subscriber::set_global_default(tracing::subscriber::NoSubscriber::new());
    silent.expect("nothing should listen before the tests do");
    let listed = tests.iter().filter_map(|test| {
        let TestFn::StaticTestFn(run) = test.testfn else {
            return None;
        };
        Some(ListedTest {
            name: test.desc.name.to_string(),
            is_ignored: test.desc.ignore,
            expected_panic: match test.desc.should_panic {
                ShouldPanic::No => None,
                ShouldPanic::Yes => Some(""),
                ShouldPanic::YesWithMessage(message) => Some(message),
            },
            run,
        })
    });
    TESTS.replace(listed.collect());
}

/// Returns a line for each test, in order. The fields are separated by tabs: the name, whether the
/// test is ignored, whether it should panic, and the expected message.
#[wasm_bindgen]
pub fn test_list() -> String {
    let line = |test: &ListedTest| {
        let (is_to_panic, message) = (test.expected_panic.is_some(), test.expected_panic);
        let message = message.unwrap_or_default();
        format!(
            "{}\t{}\t{is_to_panic}\t{message}\n",
            test.name, test.is_ignored
        )
    };
    TESTS.with_borrow(|tests| tests.iter().map(line).collect())
}

/// Runs the test number `index` and returns its error, if it fails without a panic.
#[wasm_bindgen]
pub fn run_test(index: usize) -> Option<String> {
    let run = TESTS.with_borrow(|tests| tests[index].run);
    run().err()
}

/// Returns the names of the async tests, in order.
#[wasm_bindgen]
pub fn page_test_list() -> Vec<String> {
    PAGE_TESTS.iter().map(|(name, _)| (*name).into()).collect()
}

/// Runs the async test number `index`.
#[wasm_bindgen]
pub async fn run_page_test(index: usize) {
    (PAGE_TESTS[index].1)().await;
}
