//! Computes the Mandelbrot set on whichever runtime works in the browser. `index.html` draws it.

use cubecl_core::{self as cubecl, prelude::*};
use cubecl_webgl::{ChosenClient, ClientRequest, RuntimeKind};
use wasm_bindgen::{Clamped, prelude::*};

const MAX_ITERATIONS: u32 = 1000;
const CUBE_SIDE: u32 = 8;

unsafe extern "C" {
    fn __wasm_call_ctors();
}

#[wasm_bindgen(start)]
pub fn start() {
    // SAFETY: this runs once, before any other code of the module.
    unsafe { __wasm_call_ctors() };
}

/// Writes the color of each pixel, packed as RGBA with 8 bits per channel.
#[cube(launch)]
fn mandelbrot(
    pixels: &mut [u32],
    width: u32,
    height: u32,
    left: f32,
    top: f32,
    pixel_size: f32,
    max_iterations: u32,
) {
    let (column, row) = (ABSOLUTE_POS_X, ABSOLUTE_POS_Y);
    if column < width && row < height {
        let x0 = left + f32::cast_from(column) * pixel_size;
        let y0 = top + f32::cast_from(row) * pixel_size;
        let mut x = 0.0f32;
        let mut y = 0.0f32;
        let mut iterations = 0u32;
        while iterations < max_iterations && x * x + y * y < 16.0f32 {
            let next_x = x * x - y * y + x0;
            y = 2.0f32 * x * y + y0;
            x = next_x;
            iterations += 1;
        }
        let mut color = 0u32;
        if iterations < max_iterations {
            let phase = f32::sqrt(f32::cast_from(iterations));
            color = channel(phase, 3.0f32)
                | (channel(phase, 3.6f32) << 8u32)
                | (channel(phase, 4.2f32) << 16u32);
        }
        pixels[(row * width + column) as usize] = color | 0xff00_0000u32;
    }
}

/// One color channel between 0 and 255.
#[cube]
fn channel(phase: f32, offset: f32) -> u32 {
    u32::cast_from(127.5f32 + 127.5f32 * f32::cos(offset + 0.35f32 * phase))
}

#[wasm_bindgen]
pub struct Renderer {
    chosen: ChosenClient,
}

#[wasm_bindgen]
impl Renderer {
    /// Opens `WebGPU` or `WebGL2` when one is named, otherwise the best runtime that works.
    pub async fn open(runtime: &str) -> Result<Renderer, String> {
        let request = ClientRequest {
            runtime: match runtime {
                "WebGPU" => Some(RuntimeKind::WebGpu),
                "WebGL2" => Some(RuntimeKind::WebGl),
                _ => None,
            },
            ..Default::default()
        };
        let chosen = ChosenClient::open(request).await;
        let chosen = chosen.map_err(|error| error.to_string())?;
        Ok(Self { chosen })
    }

    /// The runtime, its device, and why the other runtime was skipped.
    pub fn description(&self) -> String {
        self.chosen.to_string()
    }

    /// Returns the RGBA pixels of the area with its top left corner at (`left`, `top`).
    pub async fn render(
        &self,
        width: u32,
        height: u32,
        left: f32,
        top: f32,
        pixel_size: f32,
    ) -> Result<Clamped<Vec<u8>>, String> {
        let client = self.chosen.client();
        let count = width as usize * height as usize;
        let pixels = client.empty(count * size_of::<u32>());
        mandelbrot::launch(
            client,
            CubeCount::Static(width.div_ceil(CUBE_SIDE), height.div_ceil(CUBE_SIDE), 1),
            CubeDim::new_2d(CUBE_SIDE, CUBE_SIDE),
            // SAFETY: the buffer holds `count` words.
            unsafe { BufferArg::from_raw_parts(pixels.clone(), count) },
            width,
            height,
            left,
            top,
            pixel_size,
            MAX_ITERATIONS,
        );
        let read = client.read_async(vec![pixels]).await;
        let read = read.map_err(|error| error.to_string())?;
        Ok(Clamped(read[0].to_vec()))
    }
}
