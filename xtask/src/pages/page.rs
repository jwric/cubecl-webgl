use strum::Display;

/// A crate of the workspace, built to run in a browser.
pub struct Page {
    /// The directory of the page in `target/browser`.
    pub name: &'static str,
    pub package: &'static str,
    /// The binary to build, or none for the package's library.
    pub bin: Option<&'static str>,
    pub features: &'static [&'static str],
    pub profile: PageProfile,
    /// Whether the module may use the 128-bit instructions of wasm.
    pub has_simd: bool,
}

/// A profile of the workspace's `Cargo.toml`.
#[derive(Display)]
#[strum(serialize_all = "lowercase")]
pub enum PageProfile {
    Release,
    /// For the smallest module, which `wasm-opt` shrinks further.
    Small,
}

impl Page {
    /// Creates a page from a library without features or SIMD, in release mode.
    pub fn new(name: &'static str, package: &'static str) -> Self {
        Self {
            name,
            package,
            bin: None,
            features: &[],
            profile: PageProfile::Release,
            has_simd: false,
        }
    }

    pub fn with_bin(self, bin: &'static str) -> Self {
        Self {
            bin: Some(bin),
            ..self
        }
    }

    pub fn with_features(self, features: &'static [&'static str]) -> Self {
        Self { features, ..self }
    }

    pub fn with_profile(self, profile: PageProfile) -> Self {
        Self { profile, ..self }
    }

    pub fn with_simd(self) -> Self {
        Self {
            has_simd: true,
            ..self
        }
    }
}
