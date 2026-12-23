# cubecl-webgl

A [CubeCL](https://github.com/tracel-ai/cubecl) runtime for WebGL2 and OpenGL ES 3.0.

WebGL2 has no compute shaders, no storage buffers, no shared memory, no barriers and no atomics.
This runtime runs CubeCL kernels on it anyway, by turning each launch into render passes. It is
meant as a fallback for browsers and machines where WebGPU is missing or broken: the same kernels,
the same `Client`, no separate shader code.

The project is young. It passes CubeCL's runtime test suite on the types it supports, but it has
not been used in production and its API may change.

## Usage

The crate is not on crates.io, because it follows a revision of CubeCL that isn't either. Use the
same revision for your own CubeCL dependencies (see `Cargo.toml`).

```toml
[dependencies]
cubecl-webgl = { git = "https://github.com/jwric/cubecl-webgl", features = ["webgpu"] }
```

Most applications want WebGPU when it works and WebGL2 when it doesn't. `ChosenClient` opens
whichever runtime passes a small trial launch, and says why it skipped the other one:

```rust
use cubecl_webgl::{ChosenClient, ClientRequest};

let chosen = ChosenClient::open(ClientRequest::default()).await?;
log::info!("{chosen}");
let client = chosen.client();
```

To use WebGL2 directly, create a client like for any other CubeCL runtime:

```rust
use cubecl_server::runtime::Runtime;
use cubecl_webgl::{WebGlDevice, WebGlRuntime};

let client = WebGlRuntime::client(&WebGlDevice::default());
```

[examples/mandelbrot](examples/mandelbrot) is a complete web page. The
[crate documentation](crates/cubecl-webgl/src/lib.rs) explains what a page has to take care of: read
buffers with `read_async`, handle a lost context, and call `__wasm_call_ctors` once at startup.

## What works

| | |
| --- | --- |
| Types | `f32`, `i32`, `u32`, `bool`, and vectors of up to 4 |
| Atomics | all operations on `i32` and `u32`; load, store, swap, add, min and max on `f32` |
| Synchronization | barriers, shared memory, dynamic cube counts |
| Buffers | up to 15 per kernel, 512 MB each where textures can be 16384 texels high |
| Cubes | up to 256 units |
| Not supported | 8, 16 and 64-bit types, plane operations beyond a plane of one unit, atomic vectors, cooperative matrices |

A kernel that needs something unsupported fails with a compilation error that names it.

The test suite runs on these:

| | |
| --- | --- |
| Linux, native | NVIDIA, AMD (Mesa), Intel (Mesa), llvmpipe |
| Linux, browser | Chromium and Firefox |
| macOS, browser | Safari's WebKit and Chrome, on an M1 |

Windows and phones have not been tested. Native use goes through EGL, so it is limited to Linux for
now.

## Performance

A kernel where each unit writes its own element becomes a single pass. In Chrome on an M1, such a
kernel takes 1.3 to 2.3 times as long as with WebGPU when it is launched alone, and less time than with
WebGPU when several launches are queued. Scattered writes take 3.5 to 8 times as long, and up to 20
times when each unit fills a range. Atomics whose results are used can be slower still. Kernels that
do little work per element may be faster in plain Rust on the CPU.

See [docs/benchmarks.md](docs/benchmarks.md) for the numbers and
[docs/how-it-works.md](docs/how-it-works.md) for the reasons.

## Development

```sh
cargo xtask check all       # format, lint, audit, typos
cargo xtask test unit       # native tests, on the first EGL device
cargo xtask browser suite   # the same tests in a headless browser
```

[CONTRIBUTING.md](CONTRIBUTING.md) lists what you need to install.

- [How it works](docs/how-it-works.md)
- [Testing](docs/testing.md)
- [Benchmarks](docs/benchmarks.md)
- [Driver bugs](docs/driver-bugs.md)

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
