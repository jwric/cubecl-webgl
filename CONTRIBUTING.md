# Contributing

Bug reports are welcome, wrong results on a particular GPU or browser most of all. Please include the
name of the device (it is the first thing `ChosenClient` prints) and, if you can, the kernel.

## Setup

You need a stable Rust toolchain and an EGL implementation with OpenGL ES 3.0. On Debian and Ubuntu:

```sh
sudo apt install libegl1 libgles2 libgl1-mesa-dri
```

For the browser tests, see [browser/README.md](browser/README.md).

## Before opening a pull request

```sh
cargo xtask check all
cargo xtask test unit
```

Run the browser suite as well if you touched `gl`, the page harness, or anything under
`cfg(target_family = "wasm")`. If you changed the compiler or the planner, run a few thousand
[random kernels](docs/testing.md#random-kernels). For performance changes, include numbers from the
[benchmarks](docs/benchmarks.md) before and after.

## Conventions

- A kernel must never produce a wrong result silently. If something can't be supported, return an
  error that names it.
- Driver workarounds need a test in `driver_fault_tests.rs` and a row in
  [docs/driver-bugs.md](docs/driver-bugs.md).
- All CubeCL crates are pinned to one revision in the root `Cargo.toml`. Update them together, and run
  the full suite when you do.
