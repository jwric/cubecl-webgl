//! Reasons for rejecting a runtime.

use core::fmt;

use cubecl_environment::time::Duration;
use cubecl_server::server::ServerError;
use thiserror::Error;

use super::RuntimeKind;
use crate::GlError;

/// The reason a runtime can't be used.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RuntimeRefusal {
    /// The crate was built without the cargo feature `webgpu`.
    #[error("the program was built without it")]
    NotBuilt,
    /// The browser or driver didn't provide a device.
    #[error("no device: {0}")]
    NoDevice(String),
    /// The runtime works but runs on the CPU, and the other runtime was preferred.
    #[error("it runs on the CPU ({renderer})")]
    OnCpu {
        /// The name of the software renderer.
        renderer: String,
    },
    /// The device allows fewer buffers per kernel than the request asks for.
    #[error("a kernel binds {most} buffers there at most, and {needed} are needed")]
    TooFewBindings {
        /// The device's limit.
        most: u32,
        /// The number in the request.
        needed: u32,
    },
    /// The device's largest buffer is smaller than the request asks for.
    #[error("a buffer holds {most_bytes} bytes there at most, and {needed_bytes} are needed")]
    TooSmallBuffers {
        /// The device's limit, in bytes.
        most_bytes: u64,
        /// The size in the request, in bytes.
        needed_bytes: u64,
    },
    /// The device was lost during a trial.
    #[error("the device was lost during the trial launch: {0}")]
    Lost(String),
    /// A trial launch returned an error, or the browser rejected a kernel of either trial.
    #[error("a trial launch failed: {0}")]
    TrialFailed(String),
    /// The test kernel computed a wrong result.
    #[error("the trial launch was wrong: word {index} is {found:#x}, not {expected:#x}")]
    TrialWrong {
        /// Index of the first wrong word.
        index: usize,
        /// The word that was read.
        found: u32,
        /// The correct word.
        expected: u32,
    },
    /// The trial passed to [`ChosenClient::open_tried`](crate::ChosenClient::open_tried) returned
    /// an error.
    #[error("the application's own trial failed: {0}")]
    OwnTrialFailed(String),
    /// The runtime didn't open a device and pass the trials within the time limit.
    #[error("it did not show that it works within {0:?}")]
    TimedOut(Duration),
}

impl From<ServerError> for RuntimeRefusal {
    /// Converts the error of a trial launch.
    fn from(error: ServerError) -> Self {
        let reason = in_one_line(&error);
        match error.is_device_poisoned() {
            true => Self::Lost(reason),
            false => Self::TrialFailed(reason),
        }
    }
}

impl From<GlError> for RuntimeRefusal {
    /// Converts the error of opening a WebGL2 context.
    fn from(error: GlError) -> Self {
        Self::NoDevice(in_one_line(&error))
    }
}

#[cfg(feature = "webgpu")]
impl From<cubecl_wgpu::WgpuInitError> for RuntimeRefusal {
    fn from(error: cubecl_wgpu::WgpuInitError) -> Self {
        match error {
            // The rest of wgpu's message lists its other backends, which a browser doesn't have.
            #[cfg(target_family = "wasm")]
            cubecl_wgpu::WgpuInitError::AdapterUnavailable { .. } => {
                Self::NoDevice("the browser gives no WebGPU adapter".into())
            }
            error => Self::NoDevice(in_one_line(&error)),
        }
    }
}

#[cfg(all(feature = "webgpu", target_family = "wasm"))]
impl From<cubecl_wgpu::wgpu::Error> for RuntimeRefusal {
    /// Converts an error the browser reported during a trial.
    fn from(error: cubecl_wgpu::wgpu::Error) -> Self {
        Self::TrialFailed(in_one_line(&error))
    }
}

/// Formats `error` on one line, without its backtrace.
fn in_one_line(error: &impl fmt::Display) -> String {
    let said = error.to_string();
    let lines = said.lines().take_while(|line| *line != "Backtrace:");
    lines.map(str::trim).collect::<Vec<_>>().join(" ")
}

/// The error returned when no runtime works, with the reason for each one that was tried.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub struct NoClient {
    /// The rejected runtimes, in the order they were tried.
    pub refusals: Vec<(RuntimeKind, RuntimeRefusal)>,
}

impl fmt::Display for NoClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no runtime works")?;
        for (runtime, refusal) in &self.refusals {
            write!(f, "; {runtime}: {refusal}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cubecl_environment::backtrace::BackTrace;

    use super::*;

    #[test]
    fn a_lost_context_is_a_lost_device() {
        let refusal = RuntimeRefusal::from(ServerError::from(GlError::Lost));
        assert!(matches!(refusal, RuntimeRefusal::Lost(_)), "{refusal:?}");
    }

    #[test]
    fn a_reason_is_one_line_without_the_backtrace() {
        let error = ServerError::Generic {
            reason: "it is\nbroken".into(),
            backtrace: BackTrace::capture(),
        };
        let refusal = RuntimeRefusal::from(error).to_string();
        assert!(refusal.ends_with("it is broken"), "{refusal}");
    }

    #[test]
    fn every_runtime_tried_is_named() {
        let refusals = vec![
            (RuntimeKind::WebGpu, RuntimeRefusal::NotBuilt),
            (RuntimeKind::WebGl, RuntimeRefusal::NoDevice("none".into())),
        ];
        let expected = "no runtime works; WebGPU: the program was built without it; \
                        WebGL2: no device: none";
        assert_eq!(NoClient { refusals }.to_string(), expected);
    }
}
