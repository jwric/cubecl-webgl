//! Errors of the OpenGL device.

use cubecl_environment::backtrace::BackTrace;
use cubecl_server::{
    compiler::CompilationError,
    driver::DevicePoison,
    server::{IoError, LaunchError, ServerError},
};
use thiserror::Error;

/// An error reported by the OpenGL device.
#[derive(Debug, Clone, Error)]
pub enum GlError {
    /// No OpenGL ES 3.0 or WebGL2 context could be created.
    #[error("no OpenGL ES 3.0 context: {0}")]
    NoContext(String),
    /// The browser dropped the WebGL2 context, or the driver reset the GPU.
    ///
    /// The contents of all buffers are lost, and a new device has to be opened. CubeCL treats the
    /// device as poisoned: every later call on it returns an error for which `is_device_poisoned`
    /// is true.
    #[error("the WebGL2 context was lost, and all of its memory with it")]
    Lost,
    /// The device could not allocate a texture or buffer of this size.
    #[error("the device has no room for {size_bytes} bytes")]
    OutOfMemory {
        /// The size of the allocation.
        size_bytes: u64,
    },
    /// The driver rejected a generated shader, or could not create another shader or program.
    #[error("the driver refused a shader: {log}\n{source_text}")]
    Shader {
        /// The driver's compile or link log.
        log: String,
        /// The source of the shader, with line numbers. Empty if a shader or program could not be
        /// created.
        source_text: String,
    },
    /// An OpenGL call failed.
    #[error("OpenGL error {code:#x} after {operation}")]
    Call {
        /// The value returned by `glGetError`.
        code: u32,
        /// The operation after which the error was detected.
        operation: &'static str,
    },
}

impl From<GlError> for IoError {
    fn from(error: GlError) -> Self {
        match error {
            GlError::OutOfMemory { size_bytes } => IoError::OutOfMemory {
                size: size_bytes,
                backtrace: BackTrace::capture(),
            },
            GlError::Lost => IoError::DevicePoisoned(DevicePoison::new(error.to_string())),
            other => IoError::Unknown {
                description: other.to_string(),
                backtrace: BackTrace::capture(),
            },
        }
    }
}

impl From<GlError> for ServerError {
    fn from(error: GlError) -> Self {
        match error {
            GlError::Shader { .. } => {
                ServerError::Launch(LaunchError::from(CompilationError::from(error)))
            }
            GlError::Lost => ServerError::DevicePoisoned(DevicePoison::new(error.to_string())),
            _ => ServerError::Generic {
                reason: error.to_string(),
                backtrace: BackTrace::capture(),
            },
        }
    }
}

impl From<GlError> for CompilationError {
    fn from(error: GlError) -> Self {
        match error {
            GlError::Lost => CompilationError::DevicePoisoned(DevicePoison::new(error.to_string())),
            _ => CompilationError::Generic {
                reason: error.to_string(),
                backtrace: BackTrace::capture(),
            },
        }
    }
}
