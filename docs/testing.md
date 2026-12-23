# Testing

## Native

```sh
cargo xtask test unit
```

This runs the unit tests, CubeCL's runtime test suite and the random kernels described below, on the
first EGL device. To pick a driver, name its EGL vendor file:

```sh
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json cargo test -p cubecl-webgl
```

`50_mesa.json` selects Mesa. On a machine without a GPU, Mesa falls back to llvmpipe, which is what CI
uses.

The native build only calls functions that OpenGL ES 3.0 has, so apart from the browser's own quirks
it exercises the same code as a web page.

## In a browser

```sh
cargo xtask browser suite --browser firefox
cargo xtask browser suite --browser chromium --gpu intel
```

This compiles the same tests to wasm and runs them in a headless browser. See
[browser/README.md](../browser/README.md) for what to install and for the other tasks.

## Random kernels

`src/tests/fuzz` generates kernels with nested loops, branches, barriers, shared memory and atomics,
runs them on the device, and compares the result with a small interpreter written in plain Rust.
When they differ, it reduces the kernel and prints it with its seed.

Atomics can return their results in any order, so for those the test checks that some order of the
units explains what was returned.

A normal test run covers 200 kernels of each kind. To run more, or to repeat a failure:

```sh
CUBECL_WEBGL_FUZZ_PROGRAMS=1000 CUBECL_WEBGL_FUZZ_SEED=5000 cargo test -p cubecl-webgl -- fuzz --nocapture
```

| Variable | Meaning |
| --- | --- |
| `CUBECL_WEBGL_FUZZ_PROGRAMS` | number of kernels per test |
| `CUBECL_WEBGL_FUZZ_SEED` | first seed |
| `CUBECL_WEBGL_FUZZ_REPEATS` | runs of each kernel, to catch intermittent failures |
| `CUBECL_WEBGL_FUZZ_SHRINK` | `0` skips the reduction, which can take minutes |
| `CUBECL_WEBGL_FUZZ_PROCESSES` | number of processes |

Any change to the compiler or the planner should survive a few thousand random kernels on at least two
drivers. Most bugs in this project were found that way.

## Less common code paths

Some code only runs on limited devices. These variables force it on any device, and work as global
variables in a page:

| Variable | Effect |
| --- | --- |
| `CUBECL_WEBGL_DRAW_BUFFERS=4` | at most this many render targets per pass |
| `CUBECL_WEBGL_NO_FLOAT_BLEND=1` | don't use float blending for atomics |
| `CUBECL_WEBGL_LOG_FRAGMENTS=4096` | split logs into batches of this size |
| `CUBECL_WEBGL_PACKED_LOGS=always` | pack every log that can be, or `never` |
| `CUBECL_WEBGL_SPOIL_PAGES=1` | fill recycled textures with garbage, to find reads of uninitialized memory |
| `CUBECL_WEBGL_MAX_PROGRAMS=64` | number of linked programs to keep |

`CUBECL_WEBGL_DUMP_GLSL=<directory>` writes every generated shader to a file.
