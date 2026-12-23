//! The device type of the runtime.

use cubecl_common::device::{Device, DeviceId};

#[cfg(target_family = "wasm")]
use cubecl_common::device_handle::DeviceHandle;

#[cfg(target_family = "wasm")]
use crate::{
    compute::WebGlServer,
    gl::{GlError, WebDisplay},
};

/// An OpenGL ES 3.0 device, identified by its index among those the driver lists. Hardware devices
/// come first and a software rasterizer comes last.
///
/// In a browser, the default device uses a canvas of its own. Other devices use a WebGL2 context
/// that was created with `WebGlDevice::open` or passed to `WebGlDevice::from_context`.
///
/// # Assumptions
///
/// - In a browser, a device is used only by the page or worker that opened it.
///
/// # Guarantees
///
/// - If the device doesn't exist or its context is lost, every request to its client returns an
///   error that says so.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WebGlDevice {
    index: u16,
}

impl WebGlDevice {
    /// Returns the device with this index.
    pub fn from_index(index: u16) -> Self {
        Self { index }
    }
}

#[cfg(target_family = "wasm")]
impl WebGlDevice {
    /// Opens a device on a new canvas and WebGL2 context. Use this to replace a device whose
    /// context was lost, since a lost context never works again.
    ///
    /// Browsers limit the number of contexts and drop the oldest one when a page exceeds it. The
    /// device of that context then reports that it is lost. WebKit allows 4 contexts in a worker
    /// and 16 in a page, and released contexts count until they are garbage collected.
    ///
    /// # Errors
    ///
    /// [`GlError::NoContext`] if the browser doesn't provide a context.
    pub fn open() -> Result<Self, GlError> {
        Self::kept(None)
    }

    /// Opens a device on an existing context. The runtime changes the state of `context` freely, so
    /// nothing else may use it afterwards.
    ///
    /// # Errors
    ///
    /// [`GlError::Lost`] if `context` is lost.
    pub fn from_context(context: web_sys::WebGl2RenderingContext) -> Result<Self, GlError> {
        Self::kept(Some(context))
    }
}

#[cfg(target_family = "wasm")]
impl WebGlDevice {
    fn kept(context: Option<web_sys::WebGl2RenderingContext>) -> Result<Self, GlError> {
        let index = WebDisplay::keep(context)?;
        let index = index.try_into();
        let index = index.map_err(|_| GlError::NoContext("too many were opened".into()))?;
        Ok(Self::from_index(index))
    }
}

impl WebGlDevice {
    /// Releases the context, since a page can only have a few. Later requests to a client of this
    /// device return an error. Outside a browser this does nothing, and the context lives until the
    /// process ends.
    pub(crate) fn give_up(self) {
        #[cfg(target_family = "wasm")]
        {
            let server = DeviceHandle::<WebGlServer>::new(self.to_id());
            let given_up = server.submit_blocking(|server| server.give_up());
            given_up.expect("a server on the caller's thread should answer");
        }
    }
}

impl Device for WebGlDevice {
    fn from_id(device_id: DeviceId) -> Self {
        Self::from_index(device_id.index_id)
    }

    fn to_id(&self) -> DeviceId {
        DeviceId {
            type_id: 0,
            index_id: self.index,
        }
    }
}
