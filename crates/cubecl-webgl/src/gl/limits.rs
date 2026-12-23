//! The limits of an OpenGL context.

use glow::HasContext;

use super::DriverFaults;
use crate::setting::setting;

/// Limits of an OpenGL ES 3.0 context, with overrides for tests.
///
/// Each override is an environment variable, or a global variable of the same name in a browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlLimits {
    /// Maximum width and height of a texture.
    pub max_texture_size_texels: u32,
    /// Maximum number of render targets of a pass. `CUBECL_WEBGL_DRAW_BUFFERS` overrides it, up to
    /// what the context supports.
    pub max_draw_buffer_count: u32,
    /// Maximum number of textures a fragment shader can sample.
    pub max_fragment_texture_count: u32,
    /// Maximum number of textures a vertex shader can sample.
    pub max_vertex_texture_count: u32,
    /// Maximum size of a uniform block.
    pub max_uniform_block_bytes: u32,
    /// Whether 32-bit float textures support blending. Setting `CUBECL_WEBGL_NO_FLOAT_BLEND` turns
    /// it off.
    pub can_blend_floats: bool,
    /// Maximum number of fragments that log stores in one batch. `CUBECL_WEBGL_LOG_FRAGMENTS`
    /// overrides it, so that small launches can be tested with several batches.
    pub log_fragment_count: u32,
    /// Overrides whether logs are packed. `None` decides from the records of each launch.
    ///
    /// `CUBECL_WEBGL_PACKED_LOGS` can be `always` or `never`. With `always`, more launches use a
    /// log, and all of them run a counting pass first.
    pub packs_logs: Option<bool>,
}

/// Upper bound on the render targets of a pass, even if the device supports more.
const MAX_TARGET_COUNT: usize = 8;

const DRAW_BUFFERS_VARIABLE: &str = "CUBECL_WEBGL_DRAW_BUFFERS";

const LOG_VARIABLE: &str = "CUBECL_WEBGL_LOG_FRAGMENTS";
const DEFAULT_LOG_FRAGMENT_COUNT: u32 = 2048 * 512;

const PACKED_VARIABLE: &str = "CUBECL_WEBGL_PACKED_LOGS";

const NO_BLEND_VARIABLE: &str = "CUBECL_WEBGL_NO_FLOAT_BLEND";
/// The extensions required by [`can_blend_floats`](GlLimits::can_blend_floats). `glow` enables
/// every extension of a WebGL2 context.
#[cfg(not(target_family = "wasm"))]
const BLEND_EXTENSIONS: [&str; 2] = ["GL_EXT_color_buffer_float", "GL_EXT_float_blend"];
#[cfg(target_family = "wasm")]
const BLEND_EXTENSIONS: [&str; 2] = ["EXT_color_buffer_float", "EXT_float_blend"];

impl GlLimits {
    /// The minimum limits of any OpenGL ES 3.0 context.
    pub const LEAST: Self = Self {
        max_texture_size_texels: 2048,
        max_draw_buffer_count: 4,
        max_fragment_texture_count: 16,
        max_vertex_texture_count: 16,
        max_uniform_block_bytes: 16384,
        can_blend_floats: false,
        log_fragment_count: DEFAULT_LOG_FRAGMENT_COUNT,
        packs_logs: None,
    };

    /// Returns the maximum number of render targets used in one pass.
    pub fn target_count(&self) -> usize {
        (self.max_draw_buffer_count as usize).min(MAX_TARGET_COUNT)
    }

    /// Queries the limits of `gl`, lowered to what the driver gets right according to `faults`.
    ///
    /// # Safety
    ///
    /// The context of `gl` must be current on this thread.
    pub unsafe fn from_context(gl: &glow::Context, faults: DriverFaults) -> Self {
        // SAFETY: the caller guarantees that the context is current.
        let limit = |name: u32| unsafe { gl.get_parameter_i32(name) }.max(0) as u32;
        let extensions = gl.supported_extensions();
        let log_fragment_count = setting(LOG_VARIABLE).and_then(|value| value.parse().ok());
        let draw_buffer_count = setting(DRAW_BUFFERS_VARIABLE).and_then(|value| value.parse().ok());
        let draw_buffer_count = draw_buffer_count.or(faults.kept_draw_buffer_count);
        Self {
            packs_logs: setting(PACKED_VARIABLE).and_then(|value| match value.as_str() {
                "always" => Some(true),
                "never" => Some(false),
                _ => None,
            }),
            log_fragment_count: log_fragment_count.unwrap_or(DEFAULT_LOG_FRAGMENT_COUNT),
            can_blend_floats: setting(NO_BLEND_VARIABLE).is_none()
                && BLEND_EXTENSIONS.iter().all(|it| extensions.contains(*it)),
            max_texture_size_texels: limit(glow::MAX_TEXTURE_SIZE),
            max_draw_buffer_count: limit(glow::MAX_DRAW_BUFFERS)
                .min(limit(glow::MAX_COLOR_ATTACHMENTS))
                .min(draw_buffer_count.unwrap_or(u32::MAX)),
            max_fragment_texture_count: limit(glow::MAX_TEXTURE_IMAGE_UNITS),
            max_vertex_texture_count: limit(glow::MAX_VERTEX_TEXTURE_IMAGE_UNITS),
            max_uniform_block_bytes: limit(glow::MAX_UNIFORM_BLOCK_SIZE),
        }
    }
}
