//! Streams: their memory and the tasks they run.

use std::sync::Arc;

use cubecl_core::MemoryConfiguration;
use cubecl_ir::MemoryDeviceProperties;
use cubecl_server::{
    logging::ServerLogger,
    memory_management::{
        Cleanup, ErrorGraph, FailureId, MemoryManagement, MemoryManagementOptions,
        relocation::{RelocationReason, StreamRelocationState, StreamRelocator, StreamsSubmitted},
    },
    server::{BufferBinding, IoError, ServerError},
    stream::{Tainter, TaskEnqueuer},
    timestamp_profiler::TimestampProfiler,
};

use super::{
    launch_executor::LaunchExecutor,
    launch_task::{GlTask, LaunchTask},
    page_copier::PageCopier,
    page_recycler::PageRecycler,
    page_storage::{PageSlice, PageStorage},
    stage_linker::StageLinker,
};

/// A stream. All streams of a device share one context.
#[derive(Debug)]
pub struct GlStream {
    memory: MemoryManagement<PageStorage>,
    executor: LaunchExecutor,
    recycler: Arc<PageRecycler>,
    profiler: TimestampProfiler,
}

impl GlStream {
    /// Returns the memory that holds the stream's buffers.
    pub fn memory_mut(&mut self) -> &mut MemoryManagement<PageStorage> {
        &mut self.memory
    }

    /// Returns the profiler of the stream.
    pub fn profiler_mut(&mut self) -> &mut TimestampProfiler {
        &mut self.profiler
    }

    /// Returns the memory of `binding`.
    ///
    /// # Errors
    ///
    /// Fails if the memory was never allocated.
    pub fn resource(&mut self, binding: BufferBinding) -> Result<PageSlice, IoError> {
        self.memory
            .get_resource(binding.memory, binding.offset_start, binding.offset_end)
    }

    /// Runs `launch` immediately, ahead of any queued tasks.
    ///
    /// # Errors
    ///
    /// Fails if the launch is rejected or an OpenGL call fails.
    pub fn execute(&self, launch: &LaunchTask) -> Result<(), ServerError> {
        self.recycler.device().ensure_usable()?;
        self.executor.execute(launch)
    }

    /// Starts linking the programs of `launch` without running it.
    pub fn start(&self, launch: &LaunchTask) {
        self.executor.start(launch);
    }

    /// Frees all unused memory.
    pub fn cleanup(&mut self, failures: &mut ErrorGraph) {
        self.memory.cleanup(Cleanup::Explicit, failures);
        self.recycler.clear();
    }
}

impl GlStream {
    fn run(&mut self, task: &GlTask) -> Result<(), ServerError> {
        self.recycler.device().ensure_usable()?;
        match task {
            GlTask::Write { data, slice } => {
                let page = slice.page.page();
                let device = self.recycler.device();
                device.write_bytes(&page, slice.offset_bytes, data);
                Ok(device.check("a write")?)
            }
            GlTask::Launch(launch) => self.executor.execute(launch),
        }
    }

    /// Records `error` for the buffers that `task` would have written.
    fn fail(&mut self, task: &GlTask, error: ServerError, failures: &mut ErrorGraph) {
        log::error!("cubecl-webgl: {error}");
        self.profiler.failure(&error);
        let written: &[BufferBinding] = match task {
            GlTask::Launch(launch) => &launch.written,
            GlTask::Write { .. } => &[],
        };
        let failure = failures.insert(error);
        for binding in written {
            self.taint(binding, failure, failures);
        }
        failures.prune(failure);
    }
}

impl Tainter for GlStream {
    fn failure(&self, binding: &BufferBinding) -> Option<FailureId> {
        self.memory.failure(&binding.memory, binding.range())
    }

    fn taint(&mut self, binding: &BufferBinding, failure: FailureId, failures: &mut ErrorGraph) {
        self.memory
            .taint(&binding.memory, binding.range(), failure, failures);
    }

    fn written(&mut self, binding: &BufferBinding, failures: &mut ErrorGraph) {
        self.memory
            .written(&binding.memory, binding.range(), failures);
    }
}

impl StreamRelocator for GlStream {
    fn relocation_state(&self) -> StreamRelocationState {
        StreamRelocationState {
            need: self.memory.relocation_need(),
            allocated_bytes: self.memory.bytes_allocated(),
        }
    }

    fn relocate(
        &mut self,
        reason: RelocationReason,
        submitted: &StreamsSubmitted,
        failures: &mut ErrorGraph,
    ) {
        let mut copier = PageCopier::new(self.recycler.device().clone(), submitted);
        self.memory.relocate(&mut copier, reason, failures);
    }

    fn cleanup_memory(&mut self, failures: &mut ErrorGraph) {
        self.memory.cleanup(Cleanup::Explicit, failures);
    }
}

/// Creates streams and runs their tasks.
#[derive(Debug)]
pub struct GlTaskEnqueuer {
    recycler: Arc<PageRecycler>,
    linker: Arc<StageLinker>,
    properties: MemoryDeviceProperties,
    logger: Arc<ServerLogger>,
}

impl GlTaskEnqueuer {
    /// Creates an enqueuer whose streams take pages from `recycler` and programs from `linker`.
    pub fn new(
        recycler: Arc<PageRecycler>,
        linker: Arc<StageLinker>,
        properties: MemoryDeviceProperties,
        logger: Arc<ServerLogger>,
    ) -> Self {
        Self {
            recycler,
            linker,
            properties,
            logger,
        }
    }
}

impl TaskEnqueuer for GlTaskEnqueuer {
    type Task = GlTask;
    type Stream = GlStream;

    fn enqueue(task: GlTask, stream: &mut GlStream, failures: &mut ErrorGraph) {
        if let Err(error) = stream.run(&task) {
            stream.fail(&task, error, failures);
        }
    }

    fn flush(stream: &mut GlStream) {
        stream.recycler.device().flush();
    }

    fn create_stream(&mut self) -> GlStream {
        // A kernel can't read and write the same texture, so buffers never share a page.
        let memory = MemoryManagement::from_configuration(
            PageStorage::new(self.recycler.clone()),
            &self.properties,
            MemoryConfiguration::ExclusivePages,
            self.logger.clone(),
            MemoryManagementOptions::new("Main GPU Memory"),
        );
        GlStream {
            memory,
            executor: LaunchExecutor::new(self.recycler.clone(), self.linker.clone()),
            recycler: self.recycler.clone(),
            profiler: TimestampProfiler::default(),
        }
    }

    fn requires_isolation(_stream: &GlStream) -> bool {
        false
    }
}
