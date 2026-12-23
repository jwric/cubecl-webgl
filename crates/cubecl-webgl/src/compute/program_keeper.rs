//! Limits the number of programs that exist at a time.

use std::sync::Arc;

use cubecl_environment::collections::HashMap;

use super::kernel_linker::KernelLinker;
use crate::{gl::GlDevice, setting::setting};

/// Maximum number of programs per device. Mesa uses about 0.8 MB for each, and a browser drops the
/// context when its process runs out of memory.
const MAX_PROGRAM_COUNT: usize = 2048;

/// Evicts the programs of kernels that haven't been launched recently.
#[derive(Debug)]
pub struct ProgramKeeper {
    device: Arc<GlDevice>,
    max_program_count: usize,
    launch_count: u64,
    /// Last launch of each kernel that has programs, keyed by the address of its linker.
    kept: HashMap<usize, LastLaunch>,
}

/// The last launch of a kernel.
#[derive(Debug)]
struct LastLaunch {
    /// Number of launches on the device up to and including this one.
    launch_count: u64,
    kernel: Arc<KernelLinker>,
}

impl ProgramKeeper {
    /// Creates a keeper for the programs on `device`. `CUBECL_WEBGL_MAX_PROGRAMS` overrides the
    /// limit.
    pub fn new(device: Arc<GlDevice>) -> Self {
        let asked = setting("CUBECL_WEBGL_MAX_PROGRAMS").and_then(|count| count.parse().ok());
        Self {
            device,
            max_program_count: asked.unwrap_or(MAX_PROGRAM_COUNT),
            launch_count: 0,
            kept: HashMap::default(),
        }
    }

    /// Records a launch of `kernel`. If there are too many programs, this drops those of the least
    /// recently launched half of the kernels. They are linked again if needed.
    pub fn keep(&mut self, kernel: &Arc<KernelLinker>) {
        self.launch_count += 1;
        let launch = LastLaunch {
            launch_count: self.launch_count,
            kernel: kernel.clone(),
        };
        self.kept.insert(Arc::as_ptr(kernel) as usize, launch);
        if self.device.program_count() <= self.max_program_count {
            return;
        }
        let oldest_kept = median(self.kept.values().map(|last| last.launch_count).collect());
        self.kept.retain(|_, last| {
            let stays = last.launch_count >= oldest_kept;
            if !stays {
                last.kernel.release_programs();
            }
            stays
        });
    }
}

/// Returns the median of `counts`, or the higher of the two middle values. `counts` must not be
/// empty.
fn median(mut counts: Vec<u64>) -> u64 {
    let middle = counts.len() / 2;
    *counts.select_nth_unstable(middle).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_launched_of_two_stays() {
        assert_eq!(median(vec![7, 3]), 7);
    }

    #[test]
    fn a_kernel_alone_stays() {
        assert_eq!(median(vec![5]), 5);
    }
}
