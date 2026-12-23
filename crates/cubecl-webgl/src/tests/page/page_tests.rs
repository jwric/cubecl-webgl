//! Tests that await the browser, which the harness can't do.

use std::{
    cell::Cell,
    future::{Future, poll_fn},
    pin::{Pin, pin},
    rc::Rc,
    task::Poll,
};

use cubecl_core::{self as cubecl, prelude::*, server::Handle};
use cubecl_environment::time::{Duration, Instant};
use cubecl_server::{
    execution::{ProcessMode, ProcessModeOverride, StatisticsCollector},
    runtime::Runtime,
    throughput::{ThroughputError, ThroughputKey, ThroughputMode},
};
use cubecl_std::throughput::measure_peak_throughput;
use js_sys::{Function, Reflect};
use wasm_bindgen::{JsCast, JsValue, closure::Closure, prelude::wasm_bindgen};
use web_sys::{OffscreenCanvas, WebGl2RenderingContext};

use crate::{GlError, WebGlDevice, WebGlRuntime, gl::GlDevice};

/// An async test.
type PageTest = fn() -> Pin<Box<dyn Future<Output = ()>>>;

macro_rules! page_tests {
    ($($name:ident),* $(,)?) => {
        /// The tests in this module, with their names.
        pub const PAGE_TESTS: &[(&str, PageTest)] = &[
            $((stringify!($name), || Box::pin($name()))),*
        ];
    };
}

page_tests![
    a_read_gives_the_page_its_turn,
    a_read_of_an_idle_device_needs_no_timer,
    a_blocking_read_needs_no_turn,
    reads_at_once_each_get_their_own,
    a_dropped_read_is_forgotten,
    a_discarded_launch_links_what_the_next_one_needs,
    a_context_of_the_caller_runs_kernels,
    a_lost_context_of_the_caller_is_refused,
    calls_after_the_context_is_lost_say_so,
    a_pending_read_ends_when_the_context_is_lost,
    a_kernel_with_rounds_ends_when_the_context_is_lost,
    a_new_device_works_after_a_loss,
    dropped_devices_leave_the_others_their_context,
    a_browser_without_webgl2_gives_an_error,
    cubecl_measures_no_device_in_a_page,
    atomics_add_without_float_extensions,
    // This takes away all contexts of the page, so it has to be last.
    reads_are_right_until_the_gpu_process_ends,
];

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = setTimeout)]
    fn set_timeout(then: &Function, delay_ms: i32) -> i32;

    /// Ends the browser's GPU process, if it has one, and returns whether it did.
    #[wasm_bindgen(js_name = endGpuProcess)]
    fn end_gpu_process() -> bool;

    /// Returns how long the browser takes to report that an idle device is done, when polled on
    /// every turn of the event loop.
    #[wasm_bindgen(js_name = fenceDelay)]
    fn fence_delay_ms() -> u32;
}

#[cube(launch)]
fn add_one(input: &[u32], output: &mut [u32]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] + 1;
}

#[cube(launch)]
fn add_to_first(output: &mut [Atomic<u32>]) {
    output[0].fetch_add(ABSOLUTE_POS as u32);
}

/// Keeps the device busy, for a time that depends on `rounds`.
#[cube(launch)]
fn sine_again(output: &mut [f32], rounds: u32) {
    let mut value = ABSOLUTE_POS as f32;
    for _ in 0..rounds {
        value = value.sin() + 1.0f32;
    }
    output[ABSOLUTE_POS] = value;
}

/// Copies the input through shared memory.
#[cube(launch)]
fn reverse_twice(input: &[u32], output: &mut [u32]) {
    let mut shared = Shared::<[u32]>::new_slice(4usize);
    shared[3 - UNIT_POS as usize] = input[ABSOLUTE_POS];
    sync_cube();
    output[ABSOLUTE_POS] = shared[3 - UNIT_POS as usize];
}

/// Adds one to each of `count` numbers and returns the output, which hasn't been read yet.
fn launched(client: &Client, count: usize) -> Handle {
    let numbers: Vec<u32> = (0..count as u32).collect();
    let input = client.create_from_slice(u32::as_bytes(&numbers));
    let output = client.empty(size_of_val(numbers.as_slice()));
    add_one::launch(
        client,
        CubeCount::Static(count as u32, 1, 1),
        CubeDim::new_1d(1),
        unsafe { BufferArg::from_raw_parts(input, count) },
        unsafe { BufferArg::from_raw_parts(output.clone(), count) },
    );
    output
}

fn added(count: usize) -> Vec<u32> {
    (1..=count as u32).collect()
}

/// Opens a device on a context that the test can take away.
fn on_own_context() -> (WebGl2RenderingContext, Client) {
    let canvas = OffscreenCanvas::new(1, 1).expect("a canvas should open");
    let context = canvas.get_context("webgl2").ok().flatten();
    let context: WebGl2RenderingContext = context
        .expect("the browser should give a context")
        .unchecked_into();
    let device = WebGlDevice::from_context(context.clone()).expect("the context should be taken");
    (context, WebGlRuntime::client(&device))
}

fn lose(context: &WebGl2RenderingContext) {
    let extension = context.get_extension("WEBGL_lose_context").ok().flatten();
    let extension = extension.expect("the browser should lose contexts when asked");
    extension
        .unchecked_into::<web_sys::WebglLoseContext>()
        .lose_context();
}

/// Returns a flag that is set when the event loop has turned.
fn turn_flag() -> Rc<Cell<bool>> {
    let flag = Rc::new(Cell::new(false));
    let set = flag.clone();
    let set = Closure::once_into_js(move || set.set(true));
    set_timeout(set.unchecked_ref(), 0);
    flag
}

fn assert_lost<T, E: core::fmt::Debug>(result: Result<T, E>) {
    let error = format!("{:?}", result.err().expect("the context is lost"));
    assert!(error.contains("context was lost"), "{error}");
}

async fn a_read_gives_the_page_its_turn() {
    // A read polls with messages for up to 5 ms at a time, and WebKit handles those before any
    // timer.
    const LONG_READ: Duration = Duration::from_millis(30);
    const COUNT: usize = 1 << 18;
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let launched = |rounds| {
        let output = client.empty(COUNT * size_of::<f32>());
        sine_again::launch(
            &client,
            CubeCount::Static(COUNT as u32 / 64, 1, 1),
            CubeDim::new_1d(64),
            unsafe { BufferArg::from_raw_parts(output.clone(), COUNT) },
            rounds,
        );
        output
    };
    // The first launch blocks the page until its program is ready.
    let read = client.read_async(vec![launched(1)]).await;
    read.expect("the read should succeed");
    let mut rounds = 64;
    loop {
        let output = launched(rounds);
        let has_turned = turn_flag();
        let start = Instant::now();
        let read = client.read_async(vec![output]).await;
        read.expect("the read should succeed");
        let time = start.elapsed();
        if time > LONG_READ {
            assert!(
                has_turned.get(),
                "no timer ran while a read of {rounds} rounds took {time:?}"
            );
            return;
        }
        rounds *= 2;
    }
}

async fn a_read_of_an_idle_device_needs_no_timer() {
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let handle = client.create_from_slice(u32::as_bytes(&[7; 4]));
    let mut times = Vec::new();
    for _ in 0..21 {
        let start = Instant::now();
        let read = client.read_async(vec![handle.clone()]).await;
        times.push(start.elapsed());
        assert_eq!(
            u32::from_bytes(&read.expect("the read should succeed")[0]),
            [7; 4]
        );
    }
    times.sort();
    // Browsers clamp nested timers to 4 ms. Other load on the machine only slows down some reads.
    let limit = Duration::from_millis(u64::from(fence_delay_ms()) + 3);
    assert!(times[times.len() / 4] < limit, "{times:?}");
}

async fn a_blocking_read_needs_no_turn() {
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let output = launched(&client, 1000);
    let has_turned = turn_flag();
    let read = client.read_one(output).expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read), added(1000));
    assert!(!has_turned.get());
}

async fn reads_at_once_each_get_their_own() {
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let [small, large] = [100, 100_000].map(|count| launched(&client, count));
    let [large, small] = [large, small].map(|output| client.read_async(vec![output]));
    // The first read requested is awaited last.
    for (read, count) in [(small, 100), (large, 100_000)] {
        let read = read.await.expect("the read should succeed");
        assert_eq!(u32::from_bytes(&read[0]), added(count));
    }
}

async fn a_dropped_read_is_forgotten() {
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let output = launched(&client, 1000);
    {
        let mut read = pin!(client.read_async(vec![output.clone()]));
        poll_fn(|cx| Poll::Ready(read.as_mut().poll(cx).is_pending())).await;
    }
    let read = client.read_async(vec![output]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), added(1000));
}

async fn a_discarded_launch_links_what_the_next_one_needs() {
    let (_, client) = on_own_context();
    client.sync().await.expect("the device should finish");
    let counted = "globalThis.linkCount = (globalThis.linkCount ?? 0) + 1;
        return original.apply(this, args);";
    let _count = Replaced::new("WebGL2RenderingContext", "linkProgram", counted);
    let link_count = || {
        let count = Reflect::get(&js_sys::global(), &"linkCount".into()).ok();
        count.and_then(|count| count.as_f64()).unwrap_or(0.0)
    };
    let before = link_count();
    let input = client.create_from_slice(u32::as_bytes(&[5; 8]));
    let output = client.create_from_slice(u32::as_bytes(&[0; 8]));
    let launch = || {
        reverse_twice::launch(
            &client,
            CubeCount::Static(2, 1, 1),
            CubeDim::new_1d(4),
            unsafe { BufferArg::from_raw_parts(input.clone(), 8) },
            unsafe { BufferArg::from_raw_parts(output.clone(), 8) },
        );
    };
    {
        let collector = StatisticsCollector::new();
        let _ahead = ProcessModeOverride::new(ProcessMode::CompileAndAutotune, &collector);
        launch();
    }
    client.sync().await.expect("the programs should link");
    let ahead = link_count();
    assert!(ahead > before, "nothing was linked ahead");
    let read = client.read_async(vec![output.clone()]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), [0; 8]);
    launch();
    let read = client.read_async(vec![output.clone()]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), [5; 8]);
    assert_eq!(link_count(), ahead, "the launch had to link more");
}

async fn a_context_of_the_caller_runs_kernels() {
    let (_, client) = on_own_context();
    let read = client.read_async(vec![launched(&client, 5000)]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), added(5000));
}

async fn a_lost_context_of_the_caller_is_refused() {
    let (context, _client) = on_own_context();
    lose(&context);
    let refused = WebGlDevice::from_context(context);
    assert!(matches!(refused, Err(GlError::Lost)), "{refused:?}");
}

async fn calls_after_the_context_is_lost_say_so() {
    let (context, client) = on_own_context();
    let before = launched(&client, 1000);
    lose(&context);
    assert_lost(client.read_one(before.clone()));
    assert_lost(client.read_async(vec![before]).await);
    let after = launched(&client, 1000);
    assert_lost(client.read_async(vec![after.clone()]).await);
    assert_lost(client.read_one(after));
    assert_lost(client.sync().await);
}

async fn a_pending_read_ends_when_the_context_is_lost() {
    let (context, client) = on_own_context();
    let output = launched(&client, 1000);
    let mut read = pin!(client.read_async(vec![output]));
    let is_pending = poll_fn(|cx| Poll::Ready(read.as_mut().poll(cx).is_pending())).await;
    assert!(
        is_pending,
        "no fence passes within the task that asked for it"
    );
    lose(&context);
    assert_lost(read.await);
}

async fn a_kernel_with_rounds_ends_when_the_context_is_lost() {
    let (context, client) = on_own_context();
    let output = client.create_from_slice(u32::as_bytes(&[0; 4]));
    lose(&context);
    add_to_first::launch(
        &client,
        CubeCount::Static(100, 1, 1),
        CubeDim::new_1d(4),
        unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
    );
    assert_lost(client.read_async(vec![output]).await);
}

async fn a_new_device_works_after_a_loss() {
    let (context, lost) = on_own_context();
    lose(&context);
    assert_lost(lost.sync().await);
    let device = WebGlDevice::open().expect("the browser should give another context");
    let client = WebGlRuntime::client(&device);
    let read = client.read_async(vec![launched(&client, 1000)]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), added(1000));
}

async fn dropped_devices_leave_the_others_their_context() {
    // Together with the one held, this is as many as WebKit gives a worker. It counts dropped ones
    // too.
    const COUNT: usize = 3;
    let (context, client) = on_own_context();
    for _ in 0..COUNT {
        drop(GlDevice::open(0).expect("the browser should give another context"));
        next_task().await;
    }
    assert!(
        !context.is_context_lost(),
        "the context held was taken away"
    );
    let read = client.read_async(vec![launched(&client, 1000)]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), added(1000));
}

/// Waits until a timer has fired.
async fn next_task() {
    let turn = js_sys::Promise::new(&mut |kept, _| {
        set_timeout(&kept, 0);
    });
    let passed = wasm_bindgen_futures::JsFuture::from(turn).await;
    passed.expect("a timer should pass");
}

/// Restores a replaced method when dropped.
struct Replaced {
    prototype: JsValue,
    name: &'static str,
    original: JsValue,
}

impl Replaced {
    /// Replaces the method `name` of `class` with a function that has the given `body`. The body
    /// can call the replaced method as `original`.
    fn new(class: &str, name: &'static str, body: &str) -> Self {
        let global = |name: &str| Reflect::get(&js_sys::global(), &name.into());
        let class = global(class).expect("the browser should have the class");
        let prototype = Reflect::get(&class, &"prototype".into());
        let prototype = prototype.expect("a class should have a prototype");
        let original = Reflect::get(&prototype, &name.into()).expect("it should have the method");
        let make = Function::new_with_args(
            "original",
            &format!("return function (...args) {{ {body} }}"),
        );
        let replacement = make.call1(&JsValue::NULL, &original);
        let replacement = replacement.expect("the body should parse");
        Reflect::set(&prototype, &name.into(), &replacement).expect("it should be replaced");
        Self {
            prototype,
            name,
            original,
        }
    }
}

impl Drop for Replaced {
    fn drop(&mut self) {
        let _ = Reflect::set(&self.prototype, &self.name.into(), &self.original);
    }
}

async fn a_browser_without_webgl2_gives_an_error() {
    let _canvas = Replaced::new("OffscreenCanvas", "getContext", "return null;");
    let has_elements = Reflect::has(&js_sys::global(), &"HTMLCanvasElement".into());
    let _element = has_elements
        .unwrap_or(false)
        .then(|| Replaced::new("HTMLCanvasElement", "getContext", "return null;"));
    let refused = WebGlDevice::open();
    assert!(matches!(refused, Err(GlError::NoContext(_))), "{refused:?}");
    // An index that no device was opened for has no context either, and its client reports that.
    let client = WebGlRuntime::client(&WebGlDevice::from_index(u16::MAX));
    let error = client.read_async(vec![launched(&client, 10)]).await;
    let error = format!("{:?}", error.expect_err("there is no context"));
    assert!(error.contains("none was opened for device"), "{error}");
}

/// The probes would take seconds before a tuner's first launch, and a page has no environment
/// variable to turn them off.
async fn cubecl_measures_no_device_in_a_page() {
    let client = WebGlRuntime::client(&WebGlDevice::default());
    let key = ThroughputKey {
        mode: ThroughputMode::Launch,
    };
    let measured = measure_peak_throughput(&client, key);
    let refused = matches!(measured, Err(ThroughputError::Unsupported));
    assert!(refused, "CubeCL measured {measured:?}");
}

async fn atomics_add_without_float_extensions() {
    let missing = "if (/float/.test(args[0])) return null;
        return original.apply(this, args);";
    let _extension = Replaced::new("WebGL2RenderingContext", "getExtension", missing);
    let listed = "return original.apply(this, args).filter((name) => !/float/.test(name));";
    let _list = Replaced::new("WebGL2RenderingContext", "getSupportedExtensions", listed);
    let (_, client) = on_own_context();
    let output = client.create_from_slice(u32::as_bytes(&[0; 4]));
    add_to_first::launch(
        &client,
        CubeCount::Static(100, 1, 1),
        CubeDim::new_1d(4),
        unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
    );
    let read = client.read_async(vec![output]).await;
    let read = read.expect("the read should succeed");
    assert_eq!(u32::from_bytes(&read[0]), [399 * 400 / 2, 0, 0, 0]);
}

async fn reads_are_right_until_the_gpu_process_ends() {
    const RIGHT_ROUNDS: usize = 10;
    const MAX_ROUNDS: usize = 10_000;
    let (context, client) = on_own_context();
    for round in 0..MAX_ROUNDS {
        if round == RIGHT_ROUNDS && !end_gpu_process() {
            lose(&context);
        }
        // The page gets no turn in between, so no event has reported the loss of the context.
        let read = client.read_one(launched(&client, 1000));
        let Ok(read) = read else {
            assert_lost(read);
            assert!(round >= RIGHT_ROUNDS, "nothing took the context away yet");
            return;
        };
        assert_eq!(u32::from_bytes(&read), added(1000), "round {round}");
    }
    panic!("the context should be lost by now");
}
