//! The name and kind of the renderer behind a context.

/// Substrings of the names of software renderers.
const ON_CPU: [&str; 5] = [
    "llvmpipe",
    "softpipe",
    "SwiftShader",
    "swrast",
    "Microsoft Basic Render",
];

/// The GPU or software renderer of a device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Renderer {
    /// The name reported by the driver or browser.
    pub name: String,
    /// Whether it renders on the CPU. Such a renderer is only chosen if there is no GPU.
    pub is_on_cpu: bool,
}

impl Renderer {
    /// Creates a renderer from an OpenGL renderer string.
    pub fn from_gl_name(name: &str) -> Self {
        Self {
            name: name.into(),
            is_on_cpu: ON_CPU.iter().any(|on_cpu| name.contains(on_cpu)),
        }
    }
}
