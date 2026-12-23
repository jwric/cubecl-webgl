use std::path::Path;

use clap::ValueEnum;
use strum::Display;
use tracel_xtask::prelude::*;

use crate::pages::{Page, PageBuilder, PageProfile};

#[derive(clap::Args)]
pub struct BrowserCmdArgs {
    #[command(subcommand)]
    task: BrowserSubCommand,
    /// Browser to open [default: chromium].
    #[arg(long, global = true)]
    browser: Option<Browser>,
    /// GPU that WebGL2 has to run on [default: nvidia, or apple on macOS].
    #[arg(long, global = true)]
    gpu: Option<Gpu>,
    /// Whether the task runs in a worker or in the page itself [default: worker, for `size` page].
    #[arg(long = "where", global = true)]
    place: Option<Place>,
    /// Use the pages of the last build.
    #[arg(long, global = true)]
    no_build: bool,
}

#[derive(clap::Subcommand, Display)]
#[strum(serialize_all = "lowercase")]
enum BrowserSubCommand {
    /// Run CubeCL's test suite and the tests of cubecl-webgl.
    Suite(ScriptArgs),
    /// Compare random programs with an interpreter.
    Fuzz(ScriptArgs),
    /// Time typical kernels against plain Rust in wasm, or against WebGPU.
    Bench(WebGpuArgs),
    /// Check which runtime `ChosenClient` opens where one is missing or broken.
    Choose(ScriptArgs),
    /// Measure the size of a small page's module and the time to its first result.
    Size(WebGpuArgs),
}

#[derive(clap::Args)]
struct ScriptArgs {
    /// Options of the task's script, which browser/README.md lists.
    #[arg(last = true)]
    args: Vec<String>,
}

#[derive(clap::Args)]
struct WebGpuArgs {
    /// GPU to give the page a WebGPU adapter on. For `bench`, this times WebGPU instead of the CPU.
    #[arg(long)]
    webgpu: Option<Gpu>,
    #[command(flatten)]
    script: ScriptArgs,
}

#[derive(Clone, Display, ValueEnum)]
#[strum(serialize_all = "lowercase")]
enum Browser {
    Chromium,
    Firefox,
    Webkit,
}

#[derive(Clone, Display, ValueEnum)]
#[strum(serialize_all = "lowercase")]
enum Gpu {
    Nvidia,
    Intel,
    Apple,
    Llvmpipe,
    Swiftshader,
}

#[derive(Clone, Display, ValueEnum)]
#[strum(serialize_all = "lowercase")]
enum Place {
    Worker,
    Page,
}

impl BrowserCmdArgs {
    /// Builds the pages of the task, then runs its script on them.
    pub fn run(self) -> anyhow::Result<()> {
        let xtask = Path::new(env!("CARGO_MANIFEST_DIR"));
        let root = xtask.parent().expect("xtask should be in the workspace");
        if !self.no_build {
            self.task.build(&PageBuilder::new(root))?;
        }

        group!("Browser: {}", self.task);
        let script = format!("browser/{}.mjs", self.task);
        let args = [vec![script], self.script_args()].concat();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        run_process("node", &args, None, Some(root), "the task failed")?;
        endgroup!();
        Ok(())
    }

    fn script_args(&self) -> Vec<String> {
        let options = [
            ("--browser", self.browser.as_ref().map(Browser::to_string)),
            ("--gpu", self.gpu.as_ref().map(Gpu::to_string)),
            ("--where", self.place.as_ref().map(Place::to_string)),
            ("--webgpu", self.task.webgpu().map(Gpu::to_string)),
        ];
        let given = options
            .into_iter()
            .filter_map(|(name, value)| Some([name.to_owned(), value?]));
        given
            .flatten()
            .chain(self.task.args().iter().cloned())
            .collect()
    }
}

impl BrowserSubCommand {
    fn build(&self, builder: &PageBuilder) -> anyhow::Result<()> {
        match self {
            Self::Suite(_) | Self::Fuzz(_) => builder.build_tests(),
            Self::Bench(args) => builder.build_all(&kernel_pages(args.webgpu.is_some())),
            Self::Choose(_) => {
                let page = Page::new("chosen-client", "chosen-client").with_features(&["webgpu"]);
                builder.build_all(&[page])
            }
            Self::Size(_) => builder.build_all(&first_result_pages()),
        }
    }

    fn webgpu(&self) -> Option<&Gpu> {
        match self {
            Self::Bench(args) | Self::Size(args) => args.webgpu.as_ref(),
            Self::Suite(_) | Self::Fuzz(_) | Self::Choose(_) => None,
        }
    }

    fn args(&self) -> &[String] {
        match self {
            Self::Suite(script) | Self::Fuzz(script) | Self::Choose(script) => &script.args,
            Self::Bench(args) | Self::Size(args) => &args.script.args,
        }
    }
}

fn kernel_pages(has_webgpu: bool) -> Vec<Page> {
    let page = |name| Page::new(name, "benchmarks").with_bin("kernels");
    match has_webgpu {
        true => vec![page("kernels-webgpu").with_features(&["webgpu"])],
        false => vec![page("kernels"), page("kernels-simd").with_simd()],
    }
}

/// The pages `size.mjs` compares, by what is compiled into them.
fn first_result_pages() -> Vec<Page> {
    let page = |name| Page::new(name, "first-result");
    vec![
        page("first-result-webgl2"),
        page("first-result-choice").with_features(&["choice"]),
        page("first-result-webgpu").with_features(&["webgpu"]),
        page("first-result-stores").with_features(&["stores"]),
        page("first-result-webgl2-small").with_profile(PageProfile::Small),
        page("first-result-choice-small")
            .with_features(&["choice"])
            .with_profile(PageProfile::Small),
        page("first-result-webgpu-small")
            .with_features(&["webgpu"])
            .with_profile(PageProfile::Small),
    ]
}
