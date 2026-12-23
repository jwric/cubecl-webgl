//! Opens a client with [`ChosenClient`] and checks four kernels on it, with code that does not
//! depend on the runtime. `browser/choose.mjs` runs it.

mod kernels;

use std::{fmt, panic, time::Duration};

use cubecl_core::{CubeElement, client::Client};
use cubecl_server::server::ServerError;
use cubecl_webgl::{ChosenClient, ClientRequest, RuntimeKind};
use wasm_bindgen::prelude::*;

use kernels::{Launched, append, blur, count_low_bits, pass_on, reverse_cubes};

#[wasm_bindgen]
extern "C" {
    /// Receives the message of a panic, which the trap that follows does not carry.
    #[wasm_bindgen(js_name = onPanic)]
    fn on_panic(message: &str);
}

unsafe extern "C" {
    /// Runs the static constructors of every linked crate.
    fn __wasm_call_ctors();
}

/// Prepare the module for the page.
#[wasm_bindgen(start)]
pub fn start() {
    // SAFETY: this runs once, before anything that relies on the constructors. Without the call,
    // the linker makes every export run them again.
    unsafe { __wasm_call_ctors() };
    panic::set_hook(Box::new(|panic| on_panic(&panic.to_string())));
}

/// What a page asks for.
#[wasm_bindgen]
pub struct Request {
    /// `WebGPU` or `WebGL2` for only that one, anything else for whichever works.
    #[wasm_bindgen(getter_with_clone)]
    pub runtime: String,
    pub binding_count: u32,
    pub buffer_bytes: f64,
    pub time_limit_ms: u32,
    /// Whether to also try a kernel that browsers refuse on WebGPU.
    pub has_own_trial: bool,
}

#[wasm_bindgen]
impl Request {
    #[wasm_bindgen(constructor)]
    #[expect(
        clippy::new_without_default,
        reason = "JavaScript has only constructors"
    )]
    pub fn new() -> Self {
        let request = ClientRequest::default();
        Self {
            runtime: String::new(),
            binding_count: request.binding_count,
            buffer_bytes: request.buffer_bytes as f64,
            time_limit_ms: request.time_limit.as_millis() as u32,
            has_own_trial: false,
        }
    }
}

/// The client the page got.
#[wasm_bindgen]
pub struct Page {
    chosen: ChosenClient,
}

#[wasm_bindgen]
impl Page {
    pub async fn open(request: Request) -> Result<Page, String> {
        let named = |kind: &RuntimeKind| kind.to_string() == request.runtime;
        let has_own_trial = request.has_own_trial;
        let request = ClientRequest {
            runtime: [RuntimeKind::WebGpu, RuntimeKind::WebGl]
                .into_iter()
                .find(named),
            binding_count: request.binding_count,
            buffer_bytes: request.buffer_bytes as u64,
            time_limit: Duration::from_millis(request.time_limit_ms.into()),
        };
        let chosen = match has_own_trial {
            true => {
                let trial = async |client| {
                    let passed_on = check(&client, pass_on(&client)).await;
                    passed_on.map_err(|wrong| wrong.to_string())
                };
                ChosenClient::open_tried(request, trial).await
            }
            false => ChosenClient::open(request).await,
        };
        let chosen = chosen.map_err(|error| error.to_string())?;
        Ok(Self { chosen })
    }

    /// What an application would log.
    pub fn log(&self) -> String {
        self.chosen.to_string()
    }

    pub fn runtime(&self) -> String {
        self.chosen.runtime().to_string()
    }

    pub fn other_runtime(&self) -> String {
        self.chosen.runtime().other().to_string()
    }

    pub fn is_on_cpu(&self) -> bool {
        self.chosen.is_on_cpu()
    }

    /// Runs the kernels and returns what is wrong with their results, if anything. It is `lost`
    /// when the device is lost.
    pub async fn check(&self) -> Option<String> {
        let client = self.chosen.client();
        let checked = check_all(client).await;
        checked.err().map(|wrong| wrong.to_string())
    }
}

/// Why a kernel has no right result.
enum Wrong {
    Lost,
    Result(String),
}

impl fmt::Display for Wrong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lost => write!(f, "lost"),
            Self::Result(what) => write!(f, "{what}"),
        }
    }
}

impl From<ServerError> for Wrong {
    fn from(error: ServerError) -> Self {
        match error.is_device_poisoned() {
            true => Self::Lost,
            false => Self::Result(error.to_string()),
        }
    }
}

async fn check_all(client: &Client) -> Result<(), Wrong> {
    let kernels = [
        blur(client),
        reverse_cubes(client),
        count_low_bits(client),
        append(client),
    ];
    for kernel in kernels {
        check(client, kernel).await?;
    }
    Ok(())
}

/// Reads the output of `kernel` and compares it with what is expected.
async fn check(client: &Client, kernel: Launched) -> Result<(), Wrong> {
    let read = client.read_async(vec![kernel.output]).await?;
    let mut found = u32::from_bytes(&read[0]).to_vec();
    if kernel.is_in_any_order {
        found.sort_unstable();
    }
    if found.len() != kernel.expected.len() {
        let words = found.len();
        return Err(Wrong::Result(format!("{}: {words} words", kernel.name)));
    }
    let wrong = found
        .iter()
        .zip(&kernel.expected)
        .position(|(found, expected)| found != expected);
    match wrong {
        Some(at) => Err(Wrong::Result(format!(
            "{}: word {at} is {:#x}, not {:#x}",
            kernel.name, found[at], kernel.expected[at]
        ))),
        None => Ok(()),
    }
}
