# Browser tests and benchmarks

`cargo xtask browser <task>` builds the pages of a task and runs them in a headless browser with a
temporary profile. A run fails if the browser did not use the requested GPU.

| Task | What it does |
| --- | --- |
| `suite` | Runs CubeCL's runtime tests and the tests of `cubecl-webgl` |
| `fuzz` | Runs random programs and compares their results with an interpreter |
| `bench` | Times `benchmarks/src/bin/kernels.rs` against plain Rust in wasm, without and with SIMD. With `--webgpu <gpu>`, against CubeCL's WebGPU runtime |
| `choose` | Checks which runtime `ChosenClient` opens in browsers that have WebGPU, lack it, or break in some way |
| `size` | Prints the size of a small page's module, and the time to its first result |

```sh
cargo xtask browser suite --browser firefox
cargo xtask browser suite --gpu intel -- --filter atomic --verbose
cargo xtask browser fuzz -- --programs 100
cargo xtask browser bench --webgpu intel
```

These options go before the `--`:

- `--browser chromium|firefox|webkit`
- `--gpu nvidia|intel|apple|llvmpipe|swiftshader`: the GPU for WebGL2.
- `--where worker|page`
- `--no-build`: run the pages of the last build.
- `--webgpu nvidia|intel|apple|swiftshader`, for `bench` and `size`: the GPU for WebGPU, and the
  default for `--gpu`.

Options after it belong to the task:

- `suite`: `--filter <part of a name>`, `--verbose`, `--set NAME=value`
- `fuzz`: `--kinds plain,barriers,atomics,both`, `--programs 1000`, `--first <seed>`, `--jobs 1`,
  `--no-shrink`, `--set NAME=value`
- `bench`: `--rounds 3`, with `--webgpu`
- `choose`: `--filter <part of a name>`, `--jobs 4`. Each check names its own GPUs, so of the options
  above only `--browser` applies.
- `size`: `--runs 5`

`--set` stands in for an environment variable, which a page does not have. For example,
`--set CUBECL_WEBGL_PACKED_LOGS=always` packs every log that can be packed.

If `TRACKING_REPORT` names a file, the scripts append their progress and results to it as JSON lines.

## Requirements

- Node 22.4 or later
- the target `wasm32-unknown-unknown`, for stable and for nightly. Only the test page needs nightly.
- `wasm-bindgen` in the version that `Cargo.lock` has
- `wasm-opt`, optionally, for `size`
- Chromium in `/usr/lib/chromium/chromium` or Firefox in `/usr/bin/firefox`. On macOS, Google Chrome
  or, for WebKit, `swiftc`.

## Running pages built elsewhere

The scripts only need Node and a browser, so another machine can run the pages without a Rust
toolchain. Copy `browser/` and the page directories in `target/browser/`, and leave out
`target/browser/patched`:

```sh
node browser/suite.mjs --browser webkit --gpu apple --pages <directory>
```

The scripts take the options of both lists above, except `--no-build`.

## How the test page works

- CubeCL's tests do not compile for wasm as they are. `cubecl-wasm.patch` changes them in a copy of
  the pinned CubeCL below `target/browser/patched`. Only this page is built with it.
- The standard test harness needs threads and a process. The page brings a test runner of its own,
  which is why it needs nightly.
- A panic ends a wasm instance, so the page opens a new one after a failed test. If a test hangs for
  two minutes or takes the browser down, the script goes on with the next one in a new browser.
- `suite.mjs` lists the tests that cannot run in a page, with the reasons.

## Things to know about browsers

- Chromium has no WebGPU adapter on NVIDIA while its WebGL2 runs there as well. `bench --webgpu nvidia`
  therefore opens a separate browser for each runtime. On Intel, one browser has both.
- On Linux, Chromium has no WebGPU adapter at all without extra flags, and Firefox has none unless
  `dom.webgpu.enabled` is set. `driver/drive.mjs` takes care of both.
- Of the software renderers, Chromium has no WebGL2 on `llvmpipe`, and Firefox none on `swiftshader`.
- Firefox does not say which adapter it uses for WebGPU, so there the GPU cannot be checked.
- The shader caches of the drivers are turned off on Linux. On macOS they stay on, so there the first
  run of a new build is slower than the next.
- macOS compiles the shaders of a page without a window at the lowest priority. `driver/webkit.swift`
  shows WebKit in a window outside of the screen for that reason.
- While a long draw runs, a desktop on the same GPU does not respond.
