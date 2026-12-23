//! Asynchronous reads that don't block the browser's event loop.

use std::{
    future::poll_fn,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker, ready},
};

use cubecl_environment::{
    future::reader::try_read_sync,
    time::{Duration, Instant},
};
use glow::HasContext;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{AddEventListenerOptions, MessageChannel};

use super::{BEACON_TEXELS, Beacon, GlDevice, GlError, PageBytes, TEXEL_BYTES};

/// How long a read polls on every turn of the event loop, apart from an occasional timer. After
/// this it only polls from timers. Browsers put at least 4 ms between consecutive timers, and
/// Chrome on a Mac 12 ms or more.
const EAGER_TIME: Duration = Duration::from_millis(50);
/// How long a read that polls on every turn may delay the page's timers. WebKit runs messages
/// before timers.
const TIMERS_WAIT: Duration = Duration::from_millis(5);
/// Maximum size of a read buffer, since `glow` takes buffer sizes and offsets as `i32`.
const MAX_BUFFER_BYTES: u64 = i32::MAX as u64;

thread_local! {
    /// The channel over which reads post messages to themselves.
    static CHANNEL: Result<MessageChannel, JsValue> = MessageChannel::new();
}

#[wasm_bindgen]
extern "C" {
    /// Available in both pages and workers.
    #[wasm_bindgen(js_name = setTimeout)]
    fn set_timeout(then: &js_sys::Function, delay_ms: i32) -> i32;
}

/// A read of byte ranges from pages, which sees all work requested before it.
///
/// # Assumptions
///
/// - It is polled and dropped on its device's thread.
///
/// # Guarantees
///
/// - Polling it doesn't wait for the GPU but yields to the event loop. The exception is a waker
///   that does nothing: such a caller won't poll again, so the read blocks.
/// - If the context is lost, it resolves to [`GlError::Lost`], even while the GPU is still busy,
///   and never returns data read after the loss.
pub struct WebRead {
    device: Arc<GlDevice>,
    buffer: glow::Buffer,
    fence: glow::Fence,
    /// The offset and length of each result in the buffer.
    places: Vec<(u64, u64)>,
    /// The marker, which follows the results in the buffer, and its position.
    beacon: Beacon,
    beacon_place: (u64, u64),
    start: Instant,
    /// When timers last had a chance to run.
    timers_at: Instant,
    /// The next turn of the event loop, while the read waits for it.
    turn: Option<JsFuture>,
}

// SAFETY: without wasm threads there is only one thread. With them, `GlDevice` panics on every
// thread other than its own.
unsafe impl Send for WebRead {}

impl WebRead {
    /// Starts reading each of `parts`.
    ///
    /// # Errors
    ///
    /// Returns [`GlError::OutOfMemory`] if the read buffer can't be allocated, and the errors of
    /// [`GlDevice::ensure_usable`].
    pub fn start(device: &Arc<GlDevice>, parts: &[PageBytes]) -> Result<Self, GlError> {
        let beacon = device.light_beacon()?;
        let gl = device.gl();
        let mut places = Vec::with_capacity(parts.len());
        let mut size_bytes = 0;
        for part in parts {
            places.push((
                size_bytes + part.offset_bytes % TEXEL_BYTES,
                part.size_bytes,
            ));
            let texels = part.texels();
            size_bytes += u64::from(texels.end - texels.start) * TEXEL_BYTES;
        }
        let beacon_place = (size_bytes, TEXEL_BYTES);
        size_bytes += TEXEL_BYTES;
        let refused = GlError::OutOfMemory { size_bytes };
        if size_bytes > MAX_BUFFER_BYTES {
            return Err(refused);
        }
        // SAFETY: `gl` is current on this thread and created every object used, and the buffer has
        // room for the texels of all parts.
        let read = unsafe {
            let buffer = gl.create_buffer().map_err(|_| refused.clone())?;
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(buffer));
            gl.buffer_data_size(
                glow::PIXEL_PACK_BUFFER,
                size_bytes as i32,
                glow::STREAM_READ,
            );
            let mut offset_bytes = 0;
            for part in parts {
                offset_bytes = device.pack_texels(&part.page, part.texels(), offset_bytes);
            }
            device.pack_texels(&beacon.page, BEACON_TEXELS, offset_bytes);
            gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None);
            let fence = gl.fence_sync(glow::SYNC_GPU_COMMANDS_COMPLETE, 0);
            gl.flush();
            let Ok(fence) = fence else {
                gl.delete_buffer(buffer);
                device.ensure_usable()?;
                return Err(refused);
            };
            Self {
                device: device.clone(),
                buffer,
                fence,
                places,
                beacon,
                beacon_place,
                start: Instant::now(),
                timers_at: Instant::now(),
                turn: None,
            }
        };
        Ok(read)
    }
}

impl WebRead {
    /// Returns whether the GPU has finished all work requested before the read. For an empty read,
    /// this includes linking the programs started so far.
    fn is_done(&self) -> bool {
        if self.places.is_empty() && self.device.links().is_linking(self.device.gl()) {
            return false;
        }
        // SAFETY: `gl` is current on this thread and created the fence.
        unsafe { self.device.gl().get_sync_status(self.fence) == glow::SIGNALED }
    }

    /// Returns the bytes of each part. Blocks if the GPU isn't done.
    fn take(&self) -> Result<Vec<Vec<u8>>, GlError> {
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created the buffer.
        unsafe { gl.bind_buffer(glow::PIXEL_PACK_BUFFER, Some(self.buffer)) };
        let read = self.places.iter().map(|place| self.take_place(*place));
        let read = read.collect();
        let seen = self.take_place(self.beacon_place);
        // SAFETY: same as above.
        unsafe { gl.bind_buffer(glow::PIXEL_PACK_BUFFER, None) };
        self.beacon.ensure_seen(&seen)?;
        self.device.check("a read")?;
        Ok(read)
    }

    /// Returns the bytes at one position of the bound buffer.
    fn take_place(&self, (start_bytes, size_bytes): (u64, u64)) -> Vec<u8> {
        let mut bytes = vec![0; size_bytes as usize];
        if bytes.is_empty() {
            return bytes;
        }
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created the buffer, which contains every
        // position.
        unsafe { gl.get_buffer_sub_data(glow::PIXEL_PACK_BUFFER, start_bytes as i32, &mut bytes) };
        bytes
    }
}

impl Future for WebRead {
    type Output = Result<Vec<Vec<u8>>, GlError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.device.ensure_usable()?;
        if is_asked_once(cx.waker()) {
            return Poll::Ready(self.take());
        }
        loop {
            if let Some(turn) = &mut self.turn {
                // This promise never rejects.
                let _ = ready!(Pin::new(turn).poll(cx));
                self.device.ensure_usable()?;
            }
            if self.is_done() {
                return Poll::Ready(self.take());
            }
            let is_eager =
                self.start.elapsed() < EAGER_TIME && self.timers_at.elapsed() < TIMERS_WAIT;
            if !is_eager {
                self.timers_at = Instant::now();
            }
            self.turn = Some(next_turn(is_eager));
        }
    }
}

impl Drop for WebRead {
    fn drop(&mut self) {
        let gl = self.device.gl();
        // SAFETY: `gl` is current on this thread and created both objects.
        unsafe {
            gl.delete_sync(self.fence);
            gl.delete_buffer(self.buffer);
        }
    }
}

/// Returns whether `waker` belongs to a caller that polls only once, as CubeCL's blocking reads do
/// on the web.
fn is_asked_once(waker: &Waker) -> bool {
    let once = try_read_sync(poll_fn(|cx| Poll::Ready(cx.waker().clone())));
    once.is_some_and(|once| once.will_wake(waker)) || Waker::noop().will_wake(waker)
}

/// Returns a future that resolves in a later task: the next one if `is_eager`, or else after a
/// timer.
fn next_turn(is_eager: bool) -> JsFuture {
    let turn = js_sys::Promise::new(&mut |kept, _| {
        if !(is_eager && post_message(&kept)) {
            set_timeout(&kept, 0);
        }
    });
    JsFuture::from(turn)
}

/// Schedules a call of `then` in the next task. Returns `false` if that isn't possible.
fn post_message(then: &js_sys::Function) -> bool {
    CHANNEL.with(|channel| {
        let Ok(channel) = channel else {
            return false;
        };
        let options = AddEventListenerOptions::new();
        options.set_once(true);
        let receiver = channel.port1();
        // A message calls every listener registered by then, so each listener runs no later than
        // for its own message.
        let is_heard = receiver.add_event_listener_with_callback_and_add_event_listener_options(
            "message", then, &options,
        );
        receiver.start();
        is_heard.is_ok() && channel.port2().post_message(&JsValue::NULL).is_ok()
    })
}
