//! Records long tests as tasks of the `tracking` crate, and writes them as JSON Lines to the file
//! named by `TRACKING_REPORT`. Without the variable, nothing is recorded.

use std::sync::OnceLock;

use tracking::{Task, TaskBuilder};
use tracking_jsonl::{JsonlSubscriber, WriterGuard};

static WRITER: OnceLock<Option<WriterGuard>> = OnceLock::new();

/// Flushes the report when dropped. The writer is in a static, which isn't dropped when the test
/// process exits.
struct Written;

impl Drop for Written {
    fn drop(&mut self) {
        if let Some(Some(writer)) = WRITER.get() {
            // A report that can't be written shouldn't fail the test.
            let _ = writer.flush();
        }
    }
}

/// Runs `work` as the task that `describe` creates.
pub fn in_task<T>(describe: impl FnOnce() -> TaskBuilder, work: impl FnOnce(&Task) -> T) -> T {
    WRITER.get_or_init(|| {
        let report = JsonlSubscriber::from_env().expect("the report should open");
        let (subscriber, writer) = report?;
        tracking::set_global_subscriber(subscriber).expect("nothing else should hear the tasks");
        Some(writer)
    });
    // Dropped after the task, which ends together with `work`.
    let _written = Written;
    let task = describe().entered();
    work(&task)
}
