//! Runs one kernel, with as little else in the module as possible. `browser/size.mjs` measures it.

use std::cell::OnceCell;

use cubecl_core::{self as cubecl, prelude::*};
use wasm_bindgen::prelude::*;

const COUNT: usize = 1024;

#[cube(launch)]
fn scale(input: &[f32], output: &mut [f32]) {
    output[ABSOLUTE_POS] = input[ABSOLUTE_POS] * 3.0f32 + 1.0f32;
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
}

thread_local! {
    static CLIENT: OnceCell<Client> = const { OnceCell::new() };
}

#[cfg(feature = "choice")]
async fn opened() -> Result<Client, String> {
    use cubecl_webgl::{ChosenClient, ClientRequest};

    let chosen = ChosenClient::open(ClientRequest::default()).await;
    let chosen = chosen.map_err(|error| error.to_string())?;
    Ok(chosen.client().clone())
}

#[cfg(not(feature = "choice"))]
async fn opened() -> Result<Client, String> {
    use cubecl_server::runtime::Runtime;
    use cubecl_webgl::{WebGlDevice, WebGlRuntime};

    Ok(WebGlRuntime::client(&WebGlDevice::default()))
}

/// Run the kernel and wait for its last value.
#[wasm_bindgen]
pub async fn last_value() -> Result<f32, String> {
    let client = match CLIENT.with(|client| client.get().cloned()) {
        Some(client) => client,
        None => opened().await?,
    };
    let _ = CLIENT.with(|kept| kept.set(client.clone()));
    let input: Vec<f32> = (0..COUNT).map(|at| at as f32).collect();
    let input = client.create_from_slice(f32::as_bytes(&input));
    let output = client.empty(COUNT * size_of::<f32>());
    scale::launch(
        &client,
        CubeCount::Static(COUNT as u32 / 64, 1, 1),
        CubeDim::new_1d(64),
        // SAFETY: both buffers hold as many values.
        unsafe { BufferArg::from_raw_parts(input, COUNT) },
        unsafe { BufferArg::from_raw_parts(output.clone(), COUNT) },
    );
    let read = client.read_async(vec![output]).await;
    let read = read.map_err(|error| format!("{error}"))?;
    Ok(f32::from_bytes(&read[0])[COUNT - 1])
}
