//! Opens this crate's runtime.

use cubecl_server::runtime::Runtime;

use super::{ChosenDevice, RuntimeRefusal, candidate::Candidate};
use crate::{WebGlDevice, WebGlRuntime, gl::Renderer};

/// Opens clients of [`WebGlRuntime`].
///
/// # Guarantees
///
/// - In a browser, every client gets its own context, so opening works again after one was lost.
pub struct WebGlOpener;

impl WebGlOpener {
    /// Opens a client.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeRefusal::NoDevice`] if the browser can't create a context.
    pub fn open(&self) -> Result<Candidate, RuntimeRefusal> {
        let device = device()?;
        let client = WebGlRuntime::client(&device);
        let renderer = Renderer::from_gl_name(&client.properties().identity.name);
        Ok(Candidate {
            client,
            device: ChosenDevice::WebGl(device),
            renderer,
        })
    }
}

#[cfg(target_family = "wasm")]
fn device() -> Result<WebGlDevice, RuntimeRefusal> {
    Ok(WebGlDevice::open()?)
}

/// Returns the machine's first device. If there is none, the client's operations return the error.
#[cfg(not(target_family = "wasm"))]
fn device() -> Result<WebGlDevice, RuntimeRefusal> {
    Ok(WebGlDevice::default())
}
