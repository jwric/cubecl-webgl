use std::{
    io::ErrorKind,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::Context;
use tracel_xtask::prelude::*;

use super::{Page, PageProfile, cubecl_patcher::CubeclPatcher};

const TARGET: &str = "wasm32-unknown-unknown";

/// Builds pages into `target/browser`: for each a directory with a wasm module and the JavaScript
/// that `wasm-bindgen` generates for it.
pub struct PageBuilder {
    root: PathBuf,
    output: PathBuf,
}

impl PageBuilder {
    /// Creates a builder for the workspace in `root`.
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_owned(),
            output: root.join("target/browser"),
        }
    }

    pub fn build_all(&self, pages: &[Page]) -> anyhow::Result<()> {
        pages.iter().try_for_each(|page| self.build(page))
    }

    /// Builds the tests of `cubecl-webgl`, with CubeCL's test suite among them, as the page `suite`.
    ///
    /// They need nightly, as the page brings its own test runner, and a patched CubeCL.
    pub fn build_tests(&self) -> anyhow::Result<()> {
        group!("Build page: suite");
        let config = CubeclPatcher::new(&self.root, &self.output).patch()?;
        let mut cargo = Command::new("cargo");
        cargo
            .args(["+nightly", "test", "--no-run", "--lib"])
            .args(["--package", "cubecl-webgl", "--profile", "page"])
            .arg("--config")
            .arg(config);
        let module = self.compile(&mut cargo)?;
        self.bind(&module, "suite")?;
        endgroup!();
        Ok(())
    }

    fn build(&self, page: &Page) -> anyhow::Result<()> {
        group!("Build page: {}", page.name);
        let mut cargo = Command::new("cargo");
        cargo
            .args(["build", "--locked", "--package", page.package])
            .args(["--profile", &page.profile.to_string()])
            .args(["--features", &page.features.join(",")])
            .args(page.bin.map_or(vec!["--lib"], |bin| vec!["--bin", bin]));
        if page.has_simd {
            cargo.env("RUSTFLAGS", "-Ctarget-feature=+simd128");
        }
        let module = self.compile(&mut cargo)?;
        self.bind(&module, page.name)?;
        if matches!(page.profile, PageProfile::Small) {
            self.optimize(page.name)?;
        }
        endgroup!();
        Ok(())
    }

    /// Runs `cargo` for wasm and returns the module it makes.
    fn compile(&self, cargo: &mut Command) -> anyhow::Result<PathBuf> {
        cargo
            .current_dir(&self.root)
            .args(["--target", TARGET])
            .args(["--message-format", "json-render-diagnostics"]);
        let messages = process::run_process_capture_stdout(cargo, "cargo")?;
        last_module(&messages).context("cargo made no wasm module")
    }

    fn bind(&self, module: &Path, name: &str) -> anyhow::Result<()> {
        let output = self.output.join(name);
        run_process(
            "wasm-bindgen",
            &[
                &module.to_string_lossy(),
                "--target",
                "web",
                "--no-typescript",
                "--out-name",
                "module",
                "--out-dir",
                &output.to_string_lossy(),
            ],
            None,
            None,
            "wasm-bindgen should generate the page",
        )
    }

    fn optimize(&self, name: &str) -> anyhow::Result<()> {
        let module = self.output.join(name).join("module_bg.wasm");
        let mut wasm_opt = Command::new("wasm-opt");
        wasm_opt.args(["-Os", "--all-features"]);
        wasm_opt.arg(&module).arg("-o").arg(&module);
        match wasm_opt.status() {
            Ok(status) => {
                anyhow::ensure!(status.success(), "wasm-opt failed on {name}");
                Ok(())
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                group_info!("wasm-opt is not installed: {name} is larger than it could be");
                Ok(())
            }
            Err(error) => Err(error).context("wasm-opt should start"),
        }
    }
}

/// The module in the last artifact that cargo's `messages` name. What was asked for comes after
/// its dependencies.
fn last_module(messages: &str) -> Option<PathBuf> {
    let mut messages = messages
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok());
    let artifact = messages.rfind(|message| message["reason"] == "compiler-artifact")?;
    let mut files = artifact["filenames"].as_array()?.iter();
    files
        .find_map(|file| file.as_str().filter(|file| file.ends_with(".wasm")))
        .map(PathBuf::from)
}
