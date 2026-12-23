//! Opens CubeCL's wgpu runtime.

use cubecl_server::runtime::Runtime;
use cubecl_wgpu::{
    AutoGraphicsApi, RuntimeOptions, WgpuDevice, WgpuRuntime, WgpuSetup, try_init_setup_async, wgpu,
};

use super::{ChosenDevice, RuntimeRefusal, candidate::Candidate};
use crate::gl::Renderer;

/// Opens clients of CubeCL's wgpu runtime on the fastest adapter.
///
/// # Guarantees
///
/// - In a browser, every client gets its own device, so opening works again after one was lost. The
///   first one is the runtime's default device, which libraries may use on their own.
/// - Elsewhere the default device is opened, which CubeCL allows once per process.
pub struct WebGpuOpener;

impl WebGpuOpener {
    /// Opens a client.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeRefusal::NoDevice`] if there is no adapter, the adapter provides no device,
    /// or CubeCL has already opened this device.
    pub async fn open(&self) -> Result<Candidate, RuntimeRefusal> {
        let device = next_device();
        let options = RuntimeOptions::try_default()?;
        let setup = try_init_setup_async::<AutoGraphicsApi>(&device, options).await?;
        Ok(Candidate {
            client: <WgpuRuntime>::client(&device),
            renderer: renderer_of(&setup),
            device: ChosenDevice::WebGpu { device, setup },
        })
    }
}

#[cfg(not(target_family = "wasm"))]
fn next_device() -> WgpuDevice {
    WgpuDevice::default()
}

/// Returns a device id that CubeCL hasn't used yet. A browser returns its fastest adapter for all
/// of them.
#[cfg(target_family = "wasm")]
fn next_device() -> WgpuDevice {
    use core::cell::Cell;

    use cubecl_wgpu::WgpuDeviceKind;

    thread_local! {
        static OPENED_COUNT: Cell<usize> = const { Cell::new(0) };
    }
    match OPENED_COUNT.replace(OPENED_COUNT.get() + 1) {
        0 => WgpuDevice::default(),
        count => WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(count)),
    }
}

fn renderer_of(setup: &WgpuSetup) -> Renderer {
    let info = setup.adapter.get_info();
    Renderer {
        name: name_of(setup, info.name),
        is_on_cpu: info.device_type == wgpu::DeviceType::Cpu,
    }
}

#[cfg(not(target_family = "wasm"))]
fn name_of(_: &WgpuSetup, described: String) -> String {
    described
}

/// Returns the browser's description of the GPU. Browsers only describe some GPUs, and wgpu doesn't
/// expose these fields.
#[cfg(target_family = "wasm")]
fn name_of(setup: &WgpuSetup, described: String) -> String {
    let property = |of: &wasm_bindgen::JsValue, name: &str| js_sys::Reflect::get(of, &name.into());
    let info = setup.device.as_webgpu();
    let info = info.and_then(|device| property(device, "adapterInfo").ok());
    let word = |name| property(info.as_ref()?, name).ok()?.as_string();
    let words = [Some(described), word("vendor"), word("architecture")];
    let words = words.into_iter().flatten().filter(|word| !word.is_empty());
    let mut words: Vec<String> = words.collect();
    // WebKit returns "apple" for every field.
    words.dedup();
    match words.is_empty() {
        true => "a GPU the browser does not name".into(),
        false => words.join(" "),
    }
}
