//! The CubeCL runtime.

use core::marker::PhantomData;

use cubecl_common::device::DeviceId;
use cubecl_core::{
    ir::TargetProperties,
    zspace::{Shape, Strides},
};
use cubecl_server::runtime::Runtime;

#[cfg(target_family = "wasm")]
use cubecl_common::{device::Device, device_handle::DeviceHandle};
#[cfg(target_family = "wasm")]
use cubecl_core::client::Client;

use crate::{compute::WebGlServer, device::WebGlDevice, gl::GlDevice};

/// Runs CubeCL kernels on WebGL2 and OpenGL ES 3.0, without compute shaders. The units of a kernel
/// run in the fragments of render passes, and buffers are stored in textures.
///
/// # Guarantees
///
/// - A kernel that needs an unsupported feature fails with a compilation error that names it.
///   Reading the buffers it should have written then returns an error.
/// - A launch whose units wait for each other forever returns an error instead of hanging.
/// - When several units of a launch write to the same word, the write of the last unit wins.
#[derive(Debug, Clone)]
pub struct WebGlRuntime {
    _marker: PhantomData<()>,
}

impl Runtime for WebGlRuntime {
    type Server = WebGlServer;
    type Device = WebGlDevice;

    /// Returns the client of `device`. CubeCL only starts the server by itself on targets with
    /// threads, so this starts it first.
    #[cfg(target_family = "wasm")]
    fn client(device: &WebGlDevice) -> Client {
        let server = DeviceHandle::<WebGlServer>::new(device.to_id());
        let started = server.submit_blocking(|_| ());
        started.expect("a server on the caller's thread should answer");
        Client::load::<WebGlServer>(device.to_id())
    }

    fn can_read_tensor(shape: &Shape, strides: &Strides) -> bool {
        contiguous(shape).eq(strides.iter().copied().rev())
    }

    fn target_properties() -> TargetProperties {
        TargetProperties::default()
    }

    fn enumerate_devices(type_id: u16) -> Vec<DeviceId> {
        let indices = 0..GlDevice::count() as u16;
        indices
            .map(|index_id| DeviceId { type_id, index_id })
            .collect()
    }
}

/// Returns the strides of a contiguous row-major tensor of `shape`, last axis first.
fn contiguous(shape: &Shape) -> impl Iterator<Item = usize> {
    shape.iter().rev().scan(1, |stride, extent| {
        let held = *stride;
        *stride *= extent;
        Some(held)
    })
}
