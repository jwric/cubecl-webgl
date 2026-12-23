//! Tracks which programs a browser is still linking.

use cubecl_environment::sync::Mutex;
use glow::HasContext;

const COMPLETION_EXTENSION: &str = "KHR_parallel_shader_compile";

/// Programs that are still linking and that nothing has waited for yet.
///
/// It relies on `KHR_parallel_shader_compile`.
///
/// # Assumptions
///
/// - Every function gets the context the watcher was created for, current on this thread.
#[derive(Debug)]
pub struct LinkWatcher {
    can_tell: bool,
    linking: Mutex<Vec<glow::Program>>,
}

impl LinkWatcher {
    /// Creates a watcher for the programs of `gl`.
    pub fn new(gl: &glow::Context) -> Self {
        Self {
            can_tell: gl.supported_extensions().contains(COMPLETION_EXTENSION),
            linking: Mutex::new(Vec::new()),
        }
    }

    /// Adds `program`, whose link was just requested.
    pub fn watch(&self, program: glow::Program) {
        self.linking.lock().push(program);
    }

    /// Removes `program`, which is linked or about to be deleted.
    pub fn forget(&self, program: glow::Program) {
        self.linking.lock().retain(|linking| *linking != program);
    }

    /// Returns whether any watched program is still linking. Always `false` if the context lacks
    /// the extension.
    pub fn is_linking(&self, gl: &glow::Context) -> bool {
        let mut linking = self.linking.lock();
        // SAFETY: the context is current and created the programs, and deleted programs are removed
        // first.
        linking.retain(|program| {
            self.can_tell && unsafe { !gl.get_program_completion_status(*program) }
        });
        !linking.is_empty()
    }
}
