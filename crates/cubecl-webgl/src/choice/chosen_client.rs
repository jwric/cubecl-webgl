//! The client returned to the application.

use core::fmt;

use cubecl_core::client::Client;

use super::{
    ChosenDevice, ClientRequest, NoClient, RuntimeKind, RuntimeRefusal,
    client_chooser::{Choice, ClientChooser},
};

/// A client of whichever runtime works on this machine: CubeCL's wgpu runtime, which is WebGPU in a
/// browser, or [`WebGlRuntime`](crate::WebGlRuntime).
///
/// `Display` gives a one-line summary for logs: the runtime, the renderer, and why the other
/// runtime was rejected.
///
/// # Assumptions
///
/// - In a browser, the client is only used by the page or worker that opened it.
///
/// # Guarantees
///
/// - The runtime meets the limits in the request and ran a test kernel correctly. It runs on a GPU
///   if either runtime can, unless the request names a runtime.
/// - If the device is lost later, calls on the client return an error for which
///   `is_device_poisoned` is true, on either runtime. In a browser, [`open`](Self::open) can then
///   be called again to get a client of either runtime. Its memory starts out empty.
///
/// # Examples
///
/// ```no_run
/// # async fn open() -> Result<(), Box<dyn std::error::Error>> {
/// use cubecl_webgl::{ChosenClient, ClientRequest};
///
/// let chosen = ChosenClient::open(ClientRequest::default()).await?;
/// log::info!("{chosen}");
/// let sum = chosen.client().empty(4);
/// if let Err(error) = chosen.client().read_async(vec![sum]).await
///     && error.is_device_poisoned()
/// {
///     let runtime = Some(chosen.runtime().other());
///     let next = ChosenClient::open(ClientRequest { runtime, ..Default::default() }).await?;
///     log::warn!("lost {chosen}, goes on with {next}");
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ChosenClient {
    choice: Choice,
}

impl ChosenClient {
    /// Tries the runtimes allowed by `request` and returns a client of the first one that works.
    ///
    /// WebGPU is preferred over WebGL2, and a GPU over a software renderer. Outside a browser,
    /// CubeCL can only open the default wgpu device once per process, so WebGPU is rejected on
    /// later calls.
    ///
    /// # Errors
    ///
    /// Returns [`NoClient`], with the reason for each runtime, if none works.
    pub async fn open(request: ClientRequest) -> Result<Self, NoClient> {
        Self::open_tried(request, async |_| Ok(())).await
    }

    /// Like [`open`](Self::open), but a runtime must also pass `trial`, which typically launches
    /// some of the application's own kernels and checks their results.
    ///
    /// On WebGPU, browsers reject some kernels that every other runtime accepts, for example one
    /// with a barrier in a loop whose length is read from a buffer. CubeCL normally panics on such
    /// a kernel in a browser. Inside `trial`, the runtime counts as rejected instead. Kernels
    /// compiled by `trial` stay compiled in the returned client.
    ///
    /// # Errors
    ///
    /// Returns [`NoClient`], with the reason for each runtime, if none works. An error returned by
    /// `trial` is included as [`RuntimeRefusal::OwnTrialFailed`].
    pub async fn open_tried(
        request: ClientRequest,
        trial: impl AsyncFn(Client) -> Result<(), String>,
    ) -> Result<Self, NoClient> {
        let choice = ClientChooser::new(request, trial).choose().await?;
        Ok(Self { choice })
    }

    /// Returns the client. Its type is the same for every runtime.
    pub fn client(&self) -> &Client {
        &self.choice.candidate.client
    }

    /// Returns the device, for code that depends on the runtime, such as presenting images or
    /// passing the device to another library.
    pub fn device(&self) -> &ChosenDevice {
        &self.choice.candidate.device
    }

    /// Returns the runtime of the client.
    pub fn runtime(&self) -> RuntimeKind {
        self.choice.candidate.device.runtime()
    }

    /// Returns the name of the GPU or software renderer, as reported by the browser or driver.
    pub fn renderer(&self) -> &str {
        &self.choice.candidate.renderer.name
    }

    /// Returns whether the client runs on the CPU.
    pub fn is_on_cpu(&self) -> bool {
        self.choice.candidate.renderer.is_on_cpu
    }

    /// Returns why the other runtime was rejected, or `None` if it wasn't tried.
    pub fn refusal(&self) -> Option<&RuntimeRefusal> {
        self.choice.other.as_ref()
    }
}

impl fmt::Debug for ChosenClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ChosenClient({self})")
    }
}

impl fmt::Display for ChosenClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} on {}", self.runtime(), self.renderer())?;
        match self.refusal() {
            Some(refusal) => write!(f, "; {}: {refusal}", self.runtime().other()),
            None => Ok(()),
        }
    }
}
