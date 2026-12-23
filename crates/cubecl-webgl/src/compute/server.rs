//! The CubeCL server of one device.

use core::iter::repeat_n;
#[cfg(not(target_family = "wasm"))]
use std::future::{Ready, ready};
use std::sync::Arc;

use cubecl_common::{
    bytes::Bytes,
    device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId},
    profile::{ProfileDuration, TimingMethod},
};
use cubecl_core::{
    ir::{
        AddressType, DeviceIdentity, DeviceProperties, ElemType, FloatKind, HardwareProperties,
        IntKind, MemoryDeviceProperties, TargetProperties, Type, UIntKind,
        features::{AtomicUsage, EnumSet, TypeUsage},
    },
    zspace::{Shape, Strides, strides},
};
use cubecl_environment::{backtrace::BackTrace, future::DynFut, stream::StreamId};
use cubecl_server::{
    allocator::ContiguousMemoryLayoutPolicy,
    compiler::{ArtifactId, DirectPreparation, KernelLoader, TargetDescriptor},
    config::{CubeClRuntimeConfig, RuntimeConfig},
    execution::LaunchMode,
    kernel::{BufferIOAttr, CubeKernel},
    logging::ServerLogger,
    memory_management::{
        ManagedMemoryHandle, MemoryAllocationMode, PageUpdate, StreamMemoryReport,
        relocation::DeviceRelocator,
    },
    server::{
        BufferBinding, CopyDescriptor, CubeCount, IoError, KernelArguments, KernelResource,
        LaunchError, MetadataBindingInfo, ProfileError, ProfilingToken, Server,
        ServerCommunication, ServerError, ServerStorage, ServerUtilities,
    },
    storage::ManagedResource,
    stream::{
        ExecuteScope, SchedulerMultiStream, SchedulerMultiStreamOptions, SchedulerStrategy,
        ScopedWriter,
    },
};

use super::{
    artifact_compiler::{GlslArtifactCompiler, GlslLoader},
    kernel_linker::{KernelLinker, OrderKey, StageKey},
    launch_task::{BoundMemory, GlTask, LaunchTask},
    linked_stage::LinkedStage,
    page_recycler::PageRecycler,
    page_storage::{PageSlice, PageStorage},
    pass_executor::log_page_size,
    program_keeper::ProgramKeeper,
    stage_linker::StageLinker,
    stream::{GlStream, GlTaskEnqueuer},
};
#[cfg(target_family = "wasm")]
use crate::gl::WebRead;
use crate::{
    compiler::{MAX_BINDING_COUNT, PhasedKernel, Refusal},
    gl::{GlDevice, GlError, PageBytes, PageSize, TEXEL_BYTES},
    host::{KeptOrder, LaunchShape},
    launch::{BoundSlice, Counted, OrderPlanner},
};

/// Number of tasks a stream queues before it runs them.
const MAX_TASK_COUNT: usize = 32;
const MAX_CUBE_COUNT: u32 = 65535;
const MAX_SHARED_BYTES: usize = 32 << 10;
const MAX_UNITS_PER_CUBE: u32 = 256;
const MAX_VECTOR_LANES: usize = 4;
/// Maximum number of rows in a page, so that word indices don't overflow in shaders.
const MAX_PAGE_ROWS: u32 = 16384;
/// Minimum number of info rows a program declares. Rounding up avoids separate programs for many
/// small sizes.
const MIN_INFO_ROWS: usize = 16;
const INFO_ROW_BYTES: usize = 16;
const WORD_BYTES: u64 = 4;
/// Number of times a kernel is recompiled to make units see their own stores before the launch
/// fails.
const MAX_ORDER_ROUNDS: usize = 16;

/// Runs kernels, reads and writes on a single OpenGL ES 3.0 context, on the thread that created it.
#[derive(Debug)]
pub struct WebGlServer {
    /// Streams that the next task has to be aligned with. Kept to reuse the allocation.
    aligned: Vec<StreamId>,
    kernels: KernelLoader<GlslLoader>,
    keeper: ProgramKeeper,
    linker: Arc<StageLinker>,
    recycler: Arc<PageRecycler>,
    scheduler: SchedulerMultiStream<GlTaskEnqueuer>,
    utilities: Arc<ServerUtilities>,
}

/// Returns the strides of a contiguous row-major tensor of `shape`.
pub fn contiguous_strides(shape: &Shape) -> Strides {
    let rank = shape.len();
    let mut strides = strides![1; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

impl DeviceService for WebGlServer {
    fn init(device_id: DeviceId) -> Self {
        // Creating a client can't fail, so every operation on the device returns the error instead.
        let device = GlDevice::open(device_id.index_id.into()).unwrap_or_else(|error| {
            log::error!("cubecl-webgl: {error}");
            GlDevice::from_refusal(error)
        });
        Self::new(Arc::new(device), device_id)
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone()
    }
}

impl WebGlServer {
    fn new(device: Arc<GlDevice>, device_id: DeviceId) -> Self {
        let logger = Arc::new(ServerLogger::default());
        let properties = device_properties(&device);
        let memory = properties.memory.clone();
        let allocator = ContiguousMemoryLayoutPolicy::new(properties.memory.alignment as usize);
        // This runtime doesn't record graphs, so it has no use for the device's captures.
        let (utilities, _captures) = ServerUtilities::init(
            ServiceId::of::<Self>(device_id),
            "webgl",
            properties,
            TargetProperties::default(),
            logger.clone(),
            allocator,
        );
        let linker = Arc::new(StageLinker::new(device.clone()));
        let keeper = ProgramKeeper::new(device.clone());
        let recycler = Arc::new(PageRecycler::new(device));
        let pages = recycler.clone();
        let enqueuer = GlTaskEnqueuer::new(pages, linker.clone(), memory, logger.clone());
        let options = SchedulerMultiStreamOptions {
            max_stream_count: CubeClRuntimeConfig::get().streaming.max_stream_count,
            max_task_count: MAX_TASK_COUNT,
            strategy: SchedulerStrategy::Interleave,
        };
        Self {
            aligned: Vec::new(),
            kernels: KernelLoader::open(
                Arc::new(GlslArtifactCompiler::new(utilities.properties.clone())),
                Arc::new(DirectPreparation::new()),
                GlslLoader,
                TargetDescriptor::unshared(),
                logger.clone(),
            ),
            keeper,
            linker,
            recycler,
            scheduler: SchedulerMultiStream::new(logger, enqueuer, options),
            utilities: Arc::new(utilities),
        }
    }

    /// Releases the browser's context.
    #[cfg(target_family = "wasm")]
    pub fn give_up(&self) {
        self.device().give_up();
    }

    fn device(&self) -> &Arc<GlDevice> {
        self.recycler.device()
    }

    /// Runs all queued work that uses `binding` and returns its memory. Fails if any of that work
    /// failed.
    fn settled(&mut self, binding: BufferBinding) -> Result<PageSlice, ServerError> {
        let streams: Vec<StreamId> = self.scheduler.streams_to_align(&binding).collect();
        self.scheduler.execute_streams(&streams);
        self.scheduler.execute_streams(&[binding.stream]);
        self.scheduler.ensure_written([&binding].into_iter())?;
        let stream = self.scheduler.get_or_insert(&binding.stream);
        Ok(stream.resource(binding)?)
    }

    /// Returns the number of cubes. If it is stored in a buffer, this blocks until it can be read.
    fn cube_count(&mut self, count: CubeCount) -> Result<[u32; 3], ServerError> {
        let binding = match count {
            CubeCount::Static(x, y, z) => return Ok([x, y, z]),
            CubeCount::Dynamic(binding) => binding,
        };
        let slice = self.settled(binding)?;
        let size_bytes = 3 * WORD_BYTES;
        let bytes = self.device().read_bytes(&PageBytes {
            page: slice.page.page(),
            offset_bytes: slice.offset_bytes,
            size_bytes,
        });
        let (words, _) = bytes.as_chunks();
        let axis = |axis: usize| words.get(axis).map_or(0, |word| u32::from_ne_bytes(*word));
        Ok([axis(0), axis(1), axis(2)])
    }

    /// Returns the memory of each binding, by position.
    fn resources(&mut self, args: &KernelArguments) -> Result<Vec<PageSlice>, IoError> {
        let bound = args
            .resources
            .iter()
            .map(|resource| buffer(resource).clone());
        let bound: Vec<BufferBinding> = bound.collect();
        bound
            .into_iter()
            .map(|binding| {
                self.scheduler
                    .get_or_insert(&binding.stream)
                    .resource(binding)
            })
            .collect()
    }

    /// Returns `kernel`, recompiled if needed so that every unit of a launch of `shape` sees its
    /// own stores. `slices` holds the memory of the bindings.
    fn ordered(
        &mut self,
        kernel: &LoadedKernel,
        shape: &LaunchShape,
        slices: &[BoundSlice],
    ) -> Result<Arc<KernelLinker>, ServerError> {
        let key = OrderKey {
            shape: kernel.linker.kernel().narrowed(shape),
            slices: slices.to_vec(),
        };
        if let Some(order) = kernel.linker.linked_order(&key) {
            return self.compiled(kernel, order);
        }
        let mut order = KeptOrder::default();
        for _ in 0..MAX_ORDER_ROUNDS {
            let linker = self.compiled(kernel, order.clone())?;
            let more = OrderPlanner::new(linker.kernel(), &order).plan(shape, slices);
            if more.is_empty() {
                kernel.linker.link_order(key, order);
                return Ok(linker);
            }
            log::debug!("cubecl-webgl: {} needs {more:?}", linker.kernel().name);
            order = order.joined(&more);
        }
        Err(Refusal::LoadAfterStore {
            round_count: MAX_ORDER_ROUNDS,
        }
        .into())
    }

    /// Returns `kernel` compiled with the changes in `order`.
    fn compiled(
        &mut self,
        kernel: &LoadedKernel,
        order: KeptOrder,
    ) -> Result<Arc<KernelLinker>, ServerError> {
        if order.is_empty() {
            return Ok(kernel.linker.clone());
        }
        let id = ArtifactId {
            kernel: kernel.source.id(),
            variant: order,
        };
        let loaded = self.kernels.load(kernel.source, &id);
        loaded.map_err(ServerError::Launch)
    }

    /// Prepares a launch of `kernel`. Returns `None` if it has no units.
    fn prepare(
        &mut self,
        kernel: &LoadedKernel,
        cube_count: [u32; 3],
        args: KernelArguments,
    ) -> Result<Option<LaunchTask>, ServerError> {
        let base = kernel.linker.kernel();
        let [x, y, z] = cube_count;
        let shape = LaunchShape {
            info_words: bytemuck::pod_collect_to_vec(&args.info.data),
            dynamic_meta_word: base.dynamic_meta_word,
            ..LaunchShape::new(base.cube_dim, (x, y, z).into())
        };
        if shape.unit_count() == 0 {
            return Ok(None);
        }
        let resources = self.resources(&args)?;
        let memory = BoundMemory {
            slices: bound_slices(&resources)?,
            resources,
        };
        let info = self.info_bytes(base, &args.info)?;
        let kernel = self.ordered(kernel, &shape, &memory.slices)?;
        self.keeper.keep(&kernel);
        let first_stage = match kernel.kernel().phases {
            None => {
                let key = StageKey {
                    piece: 0,
                    shape: kernel.kernel().pieces[0].host.narrowed(&shape),
                    slices: memory.slices.clone(),
                    counted: Counted::default(),
                    info_rows: info.len() / INFO_ROW_BYTES,
                };
                Some(self.linker.link_stage(&kernel, key)?)
            }
            Some(_) => None,
        };
        Ok(Some(LaunchTask {
            kernel,
            first_stage,
            shape,
            memory,
            info,
            written: args.buffers_written(Some(&base.io)).cloned().collect(),
            bound: args
                .resources
                .iter()
                .map(|resource| buffer(resource).clone())
                .collect(),
        }))
    }

    /// Allocates the spare pages that the first stage of `launch` renders to, so that running out
    /// of memory is reported when the launch is queued.
    fn ensure_pages(&self, launch: &LaunchTask) -> Result<(), IoError> {
        let Some(LinkedStage::Run(linked)) = launch.first_stage.as_deref() else {
            return Ok(());
        };
        let merged = linked.plan.direct.iter().filter(|pass| pass.is_merged);
        let size_of = |binding: &usize| launch.memory.slices[*binding].page_size;
        let targets = merged.flat_map(|pass| &pass.targets).map(size_of);
        let log = linked.plan.log.iter();
        let logs = log
            .clone()
            .flat_map(|pass| repeat_n(log_page_size(pass), pass.layout.texture_count()));
        let copied = log.flat_map(|pass| &pass.copied).map(size_of);
        Ok(self.recycler.ensure(targets.chain(logs).chain(copied))?)
    }

    /// Returns the contents of the uniform block from which `kernel` reads `info`.
    fn info_bytes(
        &self,
        kernel: &PhasedKernel,
        info: &MetadataBindingInfo,
    ) -> Result<Vec<u8>, ServerError> {
        if !kernel.reads_info {
            return Ok(Vec::new());
        }
        let mut bytes = bytemuck::cast_slice::<u64, u8>(&info.data).to_vec();
        let rows = bytes.len().div_ceil(INFO_ROW_BYTES).max(MIN_INFO_ROWS);
        let size_bytes = rows.next_power_of_two() * INFO_ROW_BYTES;
        if size_bytes > self.device().limits().max_uniform_block_bytes as usize {
            return Err(Refusal::LongInfo { size_bytes }.into());
        }
        bytes.resize(size_bytes, 0);
        Ok(bytes)
    }
}

/// A kernel to launch, with the linker for its default [`KeptOrder`].
struct LoadedKernel<'a> {
    source: &'a dyn CubeKernel,
    linker: Arc<KernelLinker>,
}

/// Returns the position of each of `resources` in its page.
fn bound_slices(resources: &[PageSlice]) -> Result<Vec<BoundSlice>, Refusal> {
    let slices = resources.iter().map(|slice| {
        let is_same = |other: &PageSlice| Arc::ptr_eq(&other.page, &slice.page);
        let page = resources.iter().position(is_same);
        let offset_bytes = slice.offset_bytes;
        if offset_bytes % TEXEL_BYTES != 0 {
            return Err(Refusal::Misaligned { offset_bytes });
        }
        Ok(BoundSlice {
            page: page.expect("a page should be its own"),
            page_size: slice.page.page().size,
            start_texel: (offset_bytes / TEXEL_BYTES) as u32,
            word_count: slice.size_bytes.div_ceil(WORD_BYTES) as u32,
        })
    });
    slices.collect()
}

/// Returns the buffer behind `resource`.
fn buffer(resource: &KernelResource) -> &BufferBinding {
    match resource {
        KernelResource::Buffer(binding) => binding,
        KernelResource::TensorMap(_) => panic!("a tensor map should not reach a WebGL device"),
        KernelResource::Peer(_) => {
            unreachable!("no other device should share memory with this one")
        }
    }
}

/// Returns the error for a kernel that may write to host memory.
fn forbidden_write() -> ServerError {
    IoError::HostMemoryRefused {
        reason: "the kernel may write imported host memory, which is read-only".into(),
        backtrace: BackTrace::capture(),
    }
    .into()
}

fn device_properties(device: &GlDevice) -> DeviceProperties {
    let rows = device.limits().max_texture_size_texels.min(MAX_PAGE_ROWS);
    let row_bytes = PageSize::from_bytes(u64::MAX >> 8).width_texels as u64 * TEXEL_BYTES;
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        max_unit_register_count: None,
        plane_size_min: 1,
        plane_size_max: 1,
        max_bindings: (MAX_BINDING_COUNT as u32)
            .min(device.limits().max_fragment_texture_count - 1),
        max_shared_memory_size: MAX_SHARED_BYTES,
        max_cube_count: (MAX_CUBE_COUNT, MAX_CUBE_COUNT, MAX_CUBE_COUNT),
        max_units_per_cube: MAX_UNITS_PER_CUBE,
        max_cube_dim: (MAX_UNITS_PER_CUBE, MAX_UNITS_PER_CUBE, MAX_UNITS_PER_CUBE),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: MAX_VECTOR_LANES,
        cube_mma_reserved_shared_memory: 0,
    };
    let identity = DeviceIdentity {
        name: device.renderer().into(),
        fingerprint: format!("webgl_{}", device.renderer()),
        physical: None,
    };
    let mut properties = DeviceProperties::new(
        Default::default(),
        MemoryDeviceProperties::new(u64::from(rows) * row_bytes, TEXEL_BYTES),
        hardware,
        TimingMethod::System,
        identity,
    );
    let types = [
        ElemType::Index,
        ElemType::UInt(UIntKind::U32),
        ElemType::Int(IntKind::I32),
        ElemType::Float(FloatKind::F32),
        ElemType::Float(FloatKind::Flex32),
        ElemType::Bool,
    ];
    for ty in types {
        properties.register_type_usage(ty, TypeUsage::all());
    }
    let integers = [ElemType::UInt(UIntKind::U32), ElemType::Int(IntKind::I32)];
    for ty in integers {
        register_atomic(&mut properties, ty, EnumSet::all());
    }
    let of_floats =
        AtomicUsage::LoadStore | AtomicUsage::Exchange | AtomicUsage::Add | AtomicUsage::MinMax;
    let float = ElemType::Float(FloatKind::F32);
    register_atomic(&mut properties, float, of_floats);
    properties.register_address_type(AddressType::U32);
    properties
}

/// Registers `uses` for atomics of type `ty`, in buffers and in shared memory.
fn register_atomic(properties: &mut DeviceProperties, ty: ElemType, uses: EnumSet<AtomicUsage>) {
    let ty = Type::atomic(ty);
    properties.register_atomic_type_usage(ty, uses);
    properties.register_shared_atomic_type_usage(ty, uses);
}

impl ServerCommunication for WebGlServer {}

impl ScopedWriter for WebGlServer {
    type Streams = SchedulerMultiStream<GlTaskEnqueuer>;

    fn write_streams(&mut self) -> &mut Self::Streams {
        &mut self.scheduler
    }

    fn on_failure(&mut self, stream: StreamId, error: &ServerError) {
        self.scheduler
            .get_or_insert(&stream)
            .profiler_mut()
            .failure(error);
    }
}

impl Server for WebGlServer {
    fn logger(&self) -> Arc<ServerLogger> {
        self.scheduler.logger().clone()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }

    fn staging(
        &mut self,
        _sizes: &[usize],
        _stream_id: StreamId,
    ) -> Result<Vec<Bytes>, ServerError> {
        Err(IoError::UnsupportedIoOperation {
            backtrace: BackTrace::capture(),
        }
        .into())
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.scheduler.relocating(stream_id).relocate_when_wanted();
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        let reserved = stream
            .memory_mut()
            .reserve(size, PageUpdate::Allow, failures);
        match reserved {
            Ok(reserved) => {
                stream.memory_mut().bind(reserved, memory, 0, failures);
                Ok(())
            }
            Err(error) => {
                // There is no allocation to bind, so the error is recorded for the buffer.
                let error = ServerError::from(error);
                failures.fail_unallocated(&memory.to_binding(), error.clone());
                Err(error)
            }
        }
    }

    fn read(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        let read = self
            .read_parts(descriptors, stream_id)
            .and_then(|parts| Ok(start_read(self.device(), &parts)?));
        Box::pin(async move {
            let read = read?.await?;
            Ok(read.into_iter().map(Bytes::from_bytes_vec).collect())
        })
    }

    fn write(&mut self, descriptors: Vec<(CopyDescriptor, Bytes)>, stream_id: StreamId) {
        for (descriptor, data) in descriptors {
            let mut written = self.write_set();
            written.push(descriptor.handle.clone());
            ExecuteScope::over(self, stream_id, written)
                .execute(|server| server.queue_write(descriptor, data, stream_id));
        }
    }

    fn sync(
        &mut self,
        handles: Vec<BufferBinding>,
        stream_id: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.scheduler.execute_streams(&[stream_id]);
        let written = self.scheduler.ensure_written(handles.iter());
        // An empty read finishes once all earlier work is done.
        let finished = written.and_then(|()| Ok(start_read(self.device(), &[])?));
        Box::pin(async move {
            finished?.await?;
            Ok(())
        })
    }

    fn check(
        &mut self,
        handles: Vec<BufferBinding>,
        _stream_id: StreamId,
    ) -> Result<(), ServerError> {
        self.scheduler.ensure_written(handles.iter())
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        args: KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
    ) {
        if launch_mode == LaunchMode::Queue {
            self.kernels.enqueue(kernel, KeptOrder::default());
            return;
        }
        let id = ArtifactId {
            kernel: kernel.id(),
            variant: KeptOrder::default(),
        };
        let loaded = self.kernels.load(&*kernel, &id);
        let linker = match loaded {
            Ok(linker) => linker,
            Err(error) => return self.fail_launch(&args, stream_id, launch_mode, error),
        };
        if launch_mode.discards_launch() {
            let kernel = LoadedKernel {
                source: &*kernel,
                linker,
            };
            return self
                .start_launch(&kernel, count, args, stream_id)
                .unwrap_or_else(|error| self.on_failure(stream_id, &error));
        }
        let io: Option<&[BufferIOAttr]> = Some(&linker.kernel().io);
        let mut written = self.write_set();
        written.extend(args.buffers_written(io).cloned());
        let permitted_count = written.len();
        written.extend(args.forbidden_writes(io).cloned());
        if written.len() > permitted_count {
            return self.fail_writing(stream_id, written, forbidden_write());
        }
        let count_read = match &count {
            CubeCount::Dynamic(binding) => Some(binding.clone()),
            CubeCount::Static(..) => None,
        };
        let read: Vec<BufferBinding> = args.buffers_read(io).cloned().chain(count_read).collect();
        ExecuteScope::launching(self, id.kernel, stream_id, read.iter(), written).execute(
            |server| {
                let kernel = LoadedKernel {
                    source: &*kernel,
                    linker: linker.clone(),
                };
                server.queue_launch(&kernel, count, args, stream_id)
            },
        );
    }

    fn compile_queued(&mut self) {
        self.kernels.compile_queued();
    }

    fn flush(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&[stream_id]);
        self.recycler.trim();
        self.device().flush();
        Ok(())
    }

    fn memory_report(&mut self, stream_id: StreamId) -> Option<StreamMemoryReport> {
        self.scheduler.execute_streams(&[stream_id]);
        let stream = self.scheduler.get_or_insert(&stream_id);
        Some(StreamMemoryReport {
            stream: stream_id,
            pools: stream.memory_mut().memory_report(),
            auxiliary: Vec::new(),
        })
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.scheduler.stream_ids().collect()
    }

    fn memory_cleanup(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&[stream_id]);
        self.scheduler.relocating(stream_id).reclaim()?;
        let (stream, failures) = self.scheduler.get_or_insert_and_failures(&stream_id);
        stream.cleanup(failures);
        Ok(())
    }

    fn start_profile(&mut self, stream_id: StreamId) -> Result<ProfilingToken, ServerError> {
        self.finish(stream_id)?;
        Ok(self.stream(stream_id).profiler_mut().start())
    }

    fn end_profile(
        &mut self,
        stream_id: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        if let Err(error) = self.finish(stream_id) {
            self.stream(stream_id).profiler_mut().failure(&error);
        }
        self.stream(stream_id).profiler_mut().stop(token)
    }

    fn abandon_profile(&mut self, stream_id: StreamId, token: ProfilingToken) {
        self.stream(stream_id).profiler_mut().abandon(token);
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream_id: StreamId) {
        self.scheduler.execute_streams(&[stream_id]);
        self.stream(stream_id).memory_mut().mode(mode);
    }
}

impl WebGlServer {
    fn stream(&mut self, stream_id: StreamId) -> &mut GlStream {
        self.scheduler.get_or_insert(&stream_id)
    }

    /// Runs all tasks queued on `stream_id` and blocks until the GPU has finished them.
    fn finish(&mut self, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&[stream_id]);
        self.device().finish()?;
        Ok(self.device().check("the work before a sync")?)
    }

    /// Runs all tasks that the read has to wait for, and returns the memory to read.
    fn read_parts(
        &mut self,
        descriptors: Vec<CopyDescriptor>,
        stream_id: StreamId,
    ) -> Result<Vec<PageBytes>, ServerError> {
        let handles = descriptors.iter().map(|descriptor| &descriptor.handle);
        self.scheduler.ensure_written(handles)?;
        self.scheduler.execute_streams(&[stream_id]);
        let parts = descriptors.into_iter().map(|descriptor| {
            ensure_contiguous(&descriptor)?;
            let elem_count = descriptor.shape.iter().product::<usize>();
            let size_bytes = (elem_count * descriptor.elem_size) as u64;
            let slice = self.settled(descriptor.handle)?;
            Ok(PageBytes {
                page: slice.page.page(),
                offset_bytes: slice.offset_bytes,
                size_bytes: size_bytes.min(slice.size_bytes),
            })
        });
        parts.collect()
    }

    fn queue_write(
        &mut self,
        descriptor: CopyDescriptor,
        data: Bytes,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        descriptor.handle.ensure_device_writable()?;
        ensure_contiguous(&descriptor)?;
        let handle = descriptor.handle;
        self.aligned.clear();
        self.aligned
            .extend(self.scheduler.streams_to_align(&handle));
        let slice = self.stream(handle.stream).resource(handle.clone())?;
        let task = GlTask::Write { data, slice };
        self.scheduler.register(
            stream_id,
            task,
            &self.aligned,
            core::slice::from_ref(&handle),
        );
        Ok(())
    }

    fn queue_launch(
        &mut self,
        kernel: &LoadedKernel,
        count: CubeCount,
        args: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        args.check_arguments()?;
        self.aligned.clear();
        for resource in &args.resources {
            let streams = self.scheduler.streams_to_align(buffer(resource));
            self.aligned.extend(streams);
        }
        let cube_count = self.cube_count(count)?;
        let Some(launch) = self.prepare(kernel, cube_count, args)? else {
            return Ok(());
        };
        self.ensure_pages(&launch)?;
        if launch.may_be_refused() {
            return self.run_now(&launch, stream_id);
        }
        let elsewhere = |binding: &&BufferBinding| binding.stream != stream_id;
        let written: Vec<BufferBinding> =
            launch.written.iter().filter(elsewhere).cloned().collect();
        let task = GlTask::Launch(Box::new(launch));
        self.scheduler
            .register(stream_id, task, &self.aligned, &written);
        Ok(())
    }

    /// Starts linking the programs of a launch that is discarded. Does nothing if the number of
    /// cubes is stored in a buffer, since the programs depend on it.
    fn start_launch(
        &mut self,
        kernel: &LoadedKernel,
        count: CubeCount,
        args: KernelArguments,
        stream_id: StreamId,
    ) -> Result<(), ServerError> {
        args.check_arguments()?;
        let CubeCount::Static(x, y, z) = count else {
            return Ok(());
        };
        if let Some(launch) = self.prepare(kernel, [x, y, z], args)? {
            self.stream(stream_id).start(&launch);
        }
        Ok(())
    }

    /// Runs `launch` and all the work it depends on immediately, so that later launches see an
    /// error if it fails.
    fn run_now(&mut self, launch: &LaunchTask, stream_id: StreamId) -> Result<(), ServerError> {
        self.scheduler.execute_streams(&self.aligned);
        self.scheduler.execute_streams(&[stream_id]);
        self.stream(stream_id).execute(launch)
    }

    /// Records `error` for the buffers that the launch would have written.
    fn fail_launch(
        &mut self,
        args: &KernelArguments,
        stream_id: StreamId,
        launch_mode: LaunchMode,
        error: LaunchError,
    ) {
        let error = ServerError::Launch(error);
        self.on_failure(stream_id, &error);
        if launch_mode.discards_launch() {
            return;
        }
        let mut written = self.write_set();
        written.extend(args.buffers_written(None).cloned());
        self.fail_writing(stream_id, written, error);
    }
}

/// The bytes of each part of a read.
#[cfg(not(target_family = "wasm"))]
type PartBytes = Result<Vec<Vec<u8>>, GlError>;

/// Reads each of `parts`. Blocks until earlier work is done.
#[cfg(not(target_family = "wasm"))]
fn start_read(device: &GlDevice, parts: &[PageBytes]) -> Result<Ready<PartBytes>, GlError> {
    device.finish()?;
    let read = parts.iter().map(|part| device.read_bytes(part)).collect();
    device.check("a read")?;
    Ok(ready(Ok(read)))
}

/// Starts reading each of `parts`.
#[cfg(target_family = "wasm")]
fn start_read(device: &Arc<GlDevice>, parts: &[PageBytes]) -> Result<WebRead, GlError> {
    WebRead::start(device, parts)
}

fn ensure_contiguous(descriptor: &CopyDescriptor) -> Result<(), IoError> {
    match contiguous_strides(&descriptor.shape) == descriptor.strides {
        true => Ok(()),
        false => Err(IoError::UnsupportedStrides {
            backtrace: BackTrace::capture(),
        }),
    }
}

impl ServerStorage for WebGlServer {
    type Storage = PageStorage;

    fn get_resource(
        &mut self,
        binding: BufferBinding,
        stream_id: StreamId,
    ) -> Result<ManagedResource<PageSlice>, ServerError> {
        self.scheduler.ensure_written([&binding].into_iter())?;
        self.scheduler.execute_streams(&[stream_id]);
        self.settled(binding.clone())?;
        let stream = self.stream(binding.stream);
        Ok(stream.memory_mut().managed_resource(
            binding.memory,
            binding.offset_start,
            binding.offset_end,
        )?)
    }
}
