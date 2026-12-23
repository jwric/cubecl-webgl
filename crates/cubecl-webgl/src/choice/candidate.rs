//! A client whose runtime is being tried.

use cubecl_core::client::Client;

use super::{ClientRequest, RuntimeKind, RuntimeRefusal};
use crate::{WebGlDevice, gl::Renderer};

/// The device behind a [`ChosenClient`](crate::ChosenClient), for tasks that depend on the runtime.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ChosenDevice {
    /// A device of CubeCL's wgpu runtime.
    #[cfg(feature = "webgpu")]
    WebGpu {
        /// The device handle used by CubeCL and by libraries built on it.
        device: cubecl_wgpu::WgpuDevice,
        /// The underlying wgpu objects, needed for example to present to a canvas.
        setup: cubecl_wgpu::WgpuSetup,
    },
    /// A device of this crate's runtime.
    WebGl(WebGlDevice),
}

impl ChosenDevice {
    /// Returns the runtime that the device belongs to.
    pub fn runtime(&self) -> RuntimeKind {
        match self {
            #[cfg(feature = "webgpu")]
            Self::WebGpu { .. } => RuntimeKind::WebGpu,
            Self::WebGl(_) => RuntimeKind::WebGl,
        }
    }
}

/// A client whose runtime opened a device but hasn't been tested yet.
#[derive(Clone)]
pub struct Candidate {
    pub client: Client,
    pub device: ChosenDevice,
    pub renderer: Renderer,
}

impl Candidate {
    /// Checks that the device meets the limits in `request`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeRefusal::TooFewBindings`] or [`RuntimeRefusal::TooSmallBuffers`].
    pub fn ensure_room(&self, request: &ClientRequest) -> Result<(), RuntimeRefusal> {
        let properties = self.client.properties();
        let most = properties.hardware.max_bindings;
        if most < request.binding_count {
            return Err(RuntimeRefusal::TooFewBindings {
                most,
                needed: request.binding_count,
            });
        }
        let most_bytes = properties.memory.max_page_size;
        if most_bytes < request.buffer_bytes {
            return Err(RuntimeRefusal::TooSmallBuffers {
                most_bytes,
                needed_bytes: request.buffer_bytes,
            });
        }
        Ok(())
    }

    /// Releases the device. Nothing else may be using it.
    pub fn give_up(self) {
        log::debug!("cubecl-webgl: gives {} up", self.renderer.name);
        match self.device {
            #[cfg(feature = "webgpu")]
            ChosenDevice::WebGpu { setup, .. } => setup.device.destroy(),
            ChosenDevice::WebGl(device) => device.give_up(),
        }
    }
}
