//! The OpenGL ES 3.0 device: contexts, textures, programs and driver workarounds. Only calls that
//! WebGL2 also has are used.

mod driver_faults;
mod error;
mod gl_device;
mod gl_program;
mod limits;
#[cfg(target_family = "wasm")]
mod link_watcher;
#[cfg(not(target_family = "wasm"))]
mod native_display;
mod page;
mod renderer;
mod texel_rect;
#[cfg(target_family = "wasm")]
mod web_display;
#[cfg(target_family = "wasm")]
mod web_read;
mod word_range;

pub use driver_faults::DriverFaults;
pub use error::GlError;
pub use gl_device::{ALL_WORDS, BlendKind, GlDevice, WordMask};
#[cfg(target_family = "wasm")]
pub use gl_device::{BEACON_TEXELS, Beacon};
pub use gl_program::GlProgram;
pub use limits::GlLimits;
pub use page::{Page, PageBytes, PageFormat, PageSize, TEXEL_BYTES, TEXEL_WORDS};
pub use renderer::Renderer;
pub use texel_rect::{TexelRange, TexelRect};
#[cfg(target_family = "wasm")]
pub use web_display::WebDisplay;
#[cfg(target_family = "wasm")]
pub use web_read::WebRead;
pub use word_range::WordRange;
