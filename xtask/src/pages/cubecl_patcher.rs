use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::Context;
use tracel_xtask::prelude::*;

const REPOSITORY: &str = "https://github.com/tracel-ai/cubecl";

/// Makes a copy of the pinned CubeCL whose test suite compiles for wasm, by applying
/// `browser/cubecl-wasm.patch`.
pub struct CubeclPatcher {
    root: PathBuf,
    /// Where the copy goes, with the configuration and lock file for building with it.
    output: PathBuf,
}

/// The CubeCL that the workspace is pinned to.
struct PinnedCubecl {
    /// Cargo's checkout of the repository.
    checkout: PathBuf,
    /// The crates that the workspace depends on, each in `crates/<name>`.
    crates: Vec<String>,
}

impl CubeclPatcher {
    /// Creates a patcher for the workspace in `root`, which writes below `output`.
    pub fn new(root: &Path, output: &Path) -> Self {
        Self {
            root: root.to_owned(),
            output: output.join("patched"),
        }
    }

    /// Makes the copy, unless there is one already, and returns the cargo configuration that
    /// replaces CubeCL with it.
    pub fn patch(&self) -> anyhow::Result<PathBuf> {
        let cubecl = self.pinned()?;
        self.copy(&cubecl.checkout)?;
        // The replacement changes the lock file, so cargo gets one of its own.
        let lockfile = self.output.join("Cargo.lock");
        fs::copy(self.root.join("Cargo.lock"), &lockfile)?;
        let config = self.output.join("config.toml");
        fs::write(&config, self.config(&cubecl, &lockfile))?;
        Ok(config)
    }

    fn pinned(&self) -> anyhow::Result<PinnedCubecl> {
        let mut cargo = Command::new("cargo");
        cargo
            .current_dir(&self.root)
            .args(["metadata", "--locked", "--all-features"])
            .args(["--format-version", "1"]);
        let metadata = process::run_process_capture_stdout(&mut cargo, "cargo metadata")?;
        let metadata: serde_json::Value = serde_json::from_str(&metadata)?;
        let packages = metadata["packages"].as_array().into_iter().flatten();
        let source = format!("git+{REPOSITORY}?");
        let packages: Vec<_> = packages
            .filter(|package| {
                let found = package["source"].as_str();
                found.is_some_and(|found| found.starts_with(&source))
            })
            .collect();
        let manifest = packages
            .first()
            .and_then(|first| first["manifest_path"].as_str());
        let manifest = Path::new(manifest.context("the workspace should depend on CubeCL")?);
        let checkout = manifest.ancestors().nth(3);
        let names = packages
            .iter()
            .filter_map(|package| package["name"].as_str());
        Ok(PinnedCubecl {
            checkout: checkout
                .context("CubeCL should be in a directory")?
                .to_owned(),
            crates: names.map(str::to_owned).collect(),
        })
    }

    /// Clones `checkout` and applies the patch, unless both are those of the last copy.
    fn copy(&self, checkout: &Path) -> anyhow::Result<()> {
        let patch = self.root.join("browser/cubecl-wasm.patch");
        let stamp = self.output.join("stamp");
        let source = format!("{}\n{}", checkout.display(), fs::read_to_string(&patch)?);
        if fs::read_to_string(&stamp).is_ok_and(|last| last == source) {
            return Ok(());
        }
        let _ = fs::remove_dir_all(&self.output);
        fs::create_dir_all(&self.output)?;
        let git =
            |args: &[&str], message| run_process("git", args, None, Some(&self.output), message);
        let repository = format!("file://{}", checkout.display());
        git(
            &["clone", "--quiet", "--depth", "1", &repository, "cubecl"],
            "CubeCL should be cloned from cargo's checkout",
        )?;
        git(
            &["-C", "cubecl", "apply", &patch.to_string_lossy()],
            "browser/cubecl-wasm.patch should apply to the pinned CubeCL",
        )?;
        fs::write(stamp, source)?;
        Ok(())
    }

    fn config(&self, cubecl: &PinnedCubecl, lockfile: &Path) -> String {
        let patches = cubecl.crates.iter().map(|name| {
            let path = self.output.join("cubecl/crates").join(name);
            format!("{name} = {{ path = {path:?} }}\n")
        });
        let patches: String = patches.collect();
        // Cargo hides the lints of a git dependency but not those of a path, and one of CubeCL's
        // is an error on 32 bits.
        format!(
            "\
[resolver]
lockfile-path = {lockfile:?}

[target.wasm32-unknown-unknown]
rustflags = [\"--cap-lints=warn\", \"-Awarnings\"]

[patch.\"{REPOSITORY}\"]
{patches}"
        )
    }
}
