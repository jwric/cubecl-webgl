//! The available runtimes.

use core::fmt;

/// A runtime that [`ChosenClient`](crate::ChosenClient) can choose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    /// CubeCL's wgpu runtime: WebGPU in a browser, or the backend wgpu picks elsewhere. Requires
    /// the cargo feature `webgpu`.
    WebGpu,
    /// [`WebGlRuntime`](crate::WebGlRuntime), the runtime of this crate.
    WebGl,
}

impl RuntimeKind {
    /// Returns the other runtime, for example to switch to it after a device was lost.
    pub fn other(self) -> Self {
        match self {
            Self::WebGpu => Self::WebGl,
            Self::WebGl => Self::WebGpu,
        }
    }
}

impl fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::WebGpu => "WebGPU",
            Self::WebGl => "WebGL2",
        })
    }
}
