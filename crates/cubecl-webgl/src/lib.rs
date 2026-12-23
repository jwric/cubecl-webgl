//! A CubeCL runtime for WebGL2 and OpenGL ES 3.0.
//!
//! WebGL2 has no compute shaders, storage buffers or image stores. This crate runs CubeCL kernels
//! on it as render passes, for browsers and machines where nothing better is available.
//!
//! [`WebGlRuntime`] runs kernels on a [`WebGlDevice`]. Buffers are stored in textures, and a
//! [`PageSlice`] is the part of a texture that belongs to one buffer. Each unit of a launch runs in
//! a fragment. When the host can work out which units write a texel, the fragment for that texel
//! runs those units, and the launch is a single render pass. Otherwise a first pass logs the stores
//! of each unit, and a second draws a point for each record at its address.
//!
//! Kernels with barriers or atomic operations are split into several passes. [How it works]
//! describes this in more detail.
//!
//! A kernel that uses plane operations, atomic vectors or types that are not 32 bits wide fails
//! with a compilation error that names the missing feature. A kernel whose units wait in a loop for
//! something that never happens fails at run time.
//!
//! # Choosing a runtime
//!
//! Most applications want WebGPU when it works and WebGL2 when it doesn't. [`ChosenClient`] opens
//! CubeCL's WebGPU runtime first, if the cargo feature `webgpu` is enabled, and then this one. It
//! takes the first that runs a trial kernel correctly, or the second if only that one runs on a
//! GPU, and reports why it skipped the other. A [`ClientRequest`] sets the limits the application
//! needs.
//!
//! ```no_run
//! # async fn open() -> Result<(), Box<dyn std::error::Error>> {
//! use cubecl_webgl::{ChosenClient, ClientRequest};
//!
//! let chosen = ChosenClient::open(ClientRequest::default()).await?;
//! log::info!("{chosen}");
//! let client = chosen.client();
//! # Ok(())
//! # }
//! ```
//!
//! # In a browser
//!
//! A device belongs to the page or worker that opened it. Read buffers with `read_async`, which
//! returns to the event loop while the GPU works. `read_one` blocks the thread on this runtime and
//! panics on WebGPU.
//!
//! When the browser drops the context, every pending and later request to the device returns an
//! error for which `is_device_poisoned` is true, as with a lost WebGPU device.
//! [`ChosenClient::open`] or `WebGlDevice::open` then opens a new device, if the browser allows it.
//! Browsers and drivers drop the context of a page that keeps the GPU busy for several seconds,
//! whether with one long launch or many queued ones. Long computations should await `sync` between
//! parts.
//!
//! The application has to call `__wasm_call_ctors` once, before it uses CubeCL. Without that call,
//! the linker makes every call into the module register all of CubeCL's IR again, and launches take
//! ten times as long:
//!
//! ```ignore
//! unsafe extern "C" {
//!     fn __wasm_call_ctors();
//! }
//!
//! #[wasm_bindgen(start)]
//! fn start() {
//!     // SAFETY: this runs before any other code of the module, and nothing else calls it.
//!     unsafe { __wasm_call_ctors() };
//! }
//! ```
//!
//! # Examples
//!
//! ```no_run
//! use cubecl_core::{self as cubecl, prelude::*};
//! use cubecl_server::runtime::Runtime;
//! use cubecl_webgl::{WebGlDevice, WebGlRuntime};
//!
//! #[cube(launch)]
//! fn square(input: &[f32], output: &mut [f32]) {
//!     output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * input[ABSOLUTE_POS];
//! }
//!
//! # fn main() {
//! let client = WebGlRuntime::client(&WebGlDevice::default());
//! let input = client.create_from_slice(f32::as_bytes(&[1.0, 2.0, 3.0, 4.0]));
//! let output = client.empty(16);
//! square::launch(
//!     &client,
//!     CubeCount::Static(1, 1, 1),
//!     CubeDim::new_1d(4),
//!     // SAFETY: both buffers hold four elements.
//!     unsafe { BufferArg::from_raw_parts(input, 4) },
//!     unsafe { BufferArg::from_raw_parts(output.clone(), 4) },
//! );
//! let bytes = client.read_one(output).unwrap();
//! assert_eq!(f32::from_bytes(&bytes), [1.0, 4.0, 9.0, 16.0]);
//! # }
//! ```
//!
//! [How it works]: https://github.com/jwric/cubecl-webgl/blob/main/docs/how-it-works.md

// In a browser, a page runs the tests by index, because the standard harness needs threads and a
// process.
#![cfg_attr(
    all(test, target_family = "wasm"),
    feature(custom_test_frameworks, test),
    test_runner(crate::tests::page::keep_tests)
)]

#[cfg(all(test, target_family = "wasm"))]
extern crate test;

mod choice;
mod compiler;
mod compute;
mod device;
mod gl;
mod host;
mod launch;
mod runtime;
mod setting;

pub use choice::{
    ChosenClient, ChosenDevice, ClientRequest, NoClient, RuntimeKind, RuntimeRefusal,
};
pub use compute::PageSlice;
/// Re-export of the crate that defines the WebGPU types in [`ChosenDevice`].
#[cfg(feature = "webgpu")]
pub use cubecl_wgpu;
pub use device::WebGlDevice;
pub use gl::GlError;
pub use runtime::WebGlRuntime;

#[cfg(test)]
mod tests;
