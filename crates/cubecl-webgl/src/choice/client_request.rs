//! The requirements of an application.

use cubecl_environment::time::Duration;

use super::RuntimeKind;

/// What an application requires from its client.
///
/// The default accepts any working runtime and has no requirements on bindings or buffer sizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientRequest {
    /// The only runtime to try, even if it runs on the CPU. `None` tries both.
    pub runtime: Option<RuntimeKind>,
    /// The largest number of buffers bound by one of the application's kernels.
    pub binding_count: u32,
    /// The size of the application's largest buffer, in bytes.
    pub buffer_bytes: u64,
    /// Time limit for each runtime to open a device and pass its trials, including the
    /// application's own.
    pub time_limit: Duration,
}

impl ClientRequest {
    /// Leaves enough time for a browser to start its GPU process and compile a first shader,
    /// without waiting too long for one that never responds.
    const DEFAULT_TIME_LIMIT: Duration = Duration::from_secs(5);
}

impl Default for ClientRequest {
    fn default() -> Self {
        Self {
            runtime: None,
            binding_count: 0,
            buffer_bytes: 0,
            time_limit: Self::DEFAULT_TIME_LIMIT,
        }
    }
}
