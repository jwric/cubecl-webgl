//! Workarounds that depend on the driver, selected by renderer name. The other known driver bugs
//! are worked around in every shader; `docs/driver-bugs.md` lists them all.

use super::TEXEL_BYTES;

/// The bugs of one renderer's driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverFaults {
    /// Whether a vertex shader may sample a texture as it was before a draw that is still running.
    /// Seen on llvmpipe, when a fragment shader has already sampled the texture and two other
    /// textures were rendered to since.
    pub races_points: bool,
    /// Limit on the number of render targets per pass, if lower than what the context reports.
    ///
    /// With eight targets, WebKit on an M1 left the output of an earlier program in some texels of
    /// a later pass's fifth target. The cause is unknown: Apple's feature tables allow eight
    /// targets on that GPU. For GPU families 4 to 6 they allow 64 bytes per pixel, and the limit
    /// used here is based on that number.
    pub kept_draw_buffer_count: Option<u32>,
}

impl DriverFaults {
    /// Returns the known bugs of the driver that reports `renderer` as its name.
    pub fn of(renderer: &str) -> Self {
        Self {
            races_points: renderer.contains("llvmpipe"),
            kept_draw_buffer_count: renderer
                .contains("Apple")
                .then_some(64 / TEXEL_BYTES as u32),
        }
    }
}
