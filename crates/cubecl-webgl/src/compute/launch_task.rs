//! Tasks queued on a stream.

use std::sync::Arc;

use cubecl_common::bytes::Bytes;
use cubecl_server::server::BufferBinding;

use super::{kernel_linker::KernelLinker, linked_stage::LinkedStage, page_storage::PageSlice};
use crate::{host::LaunchShape, launch::BoundSlice};

/// Memory bound to a kernel.
#[derive(Debug, Clone, Default)]
pub struct BoundMemory {
    /// Page and position of each binding. A page is identified by the first binding that uses it.
    pub slices: Vec<BoundSlice>,
    /// Memory of each binding.
    pub resources: Vec<PageSlice>,
}

/// A launch that is ready to run.
#[derive(Debug)]
pub struct LaunchTask {
    /// Kernel to run.
    pub kernel: Arc<KernelLinker>,
    /// First stage of the launch, or `None` if the kernel was split.
    pub first_stage: Option<Arc<LinkedStage>>,
    /// Units, scalar arguments and metadata of the launch.
    pub shape: LaunchShape,
    /// Memory of the kernel's bindings.
    pub memory: BoundMemory,
    /// Contents of the uniform block. Empty if the kernel doesn't read it.
    pub info: Vec<u8>,
    /// All bound buffers. Holding them prevents their memory from being reused before the launch
    /// runs.
    pub bound: Vec<BufferBinding>,
    /// Buffers written by the launch.
    pub written: Vec<BufferBinding>,
}

impl LaunchTask {
    /// Returns whether the launch can still fail for a reason that is only known once the GPU has
    /// run part of it.
    pub fn may_be_refused(&self) -> bool {
        !matches!(self.first_stage.as_deref(), Some(LinkedStage::Run(_)))
    }
}

/// A task on a stream.
#[derive(Debug)]
pub enum GlTask {
    /// Writes data from the host to memory.
    Write {
        /// The data.
        data: Bytes,
        /// Where to write it.
        slice: PageSlice,
    },
    /// Runs a kernel.
    Launch(Box<LaunchTask>),
}
