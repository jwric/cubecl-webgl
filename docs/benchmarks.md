# Benchmarks

`benchmarks/src/bin/kernels.rs` times 17 small kernels. Each one stands for a way of writing
memory, since that is what decides how a kernel runs on WebGL2 (see [How it works](how-it-works.md)).

The data is already on the device, and the shaders are compiled. Reading the result back is not
included.

- **One launch**: from the launch until `sync` returns.
- **Queued**: the time per launch when eight of them share one `sync`. This leaves out most of
  the cost of waiting for the GPU.

All times are in milliseconds. "4 M" is 4,194,304 elements, and so on. Every run also compares the
output with the same work in plain Rust, and fails if a value is wrong.

## Against WebGPU

Chrome on a MacBook Air with an M1. Both columns run the same kernels through CubeCL. The browser runs
them on the two runtimes in turn, five times each. A time is the median of 9 runs, and the
table has the lowest of the five.

| Kernel | WebGL2, one launch | WebGPU | Ratio | WebGL2, queued | WebGPU | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scale, 4 M | 2.04 | 1.41 | 1.4 | 0.31 | 0.72 | 0.4 |
| sine and root 32 times, 1 M | 3.56 | 2.40 | 1.5 | 0.49 | 0.98 | 0.5 |
| blur 5 x 5, 1024 x 1024 | 3.50 | 2.61 | 1.3 | 0.48 | 0.77 | 0.6 |
| blur in cubes of 8 x 8 | 3.50 | 2.69 | 1.3 | 0.49 | 0.72 | 0.7 |
| matrix product, 512 x 512 | 9.16 | 4.05 | 2.3 | 1.19 | 2.79 | 0.4 |
| scatter, 1 M | 7.91 | 2.25 | 3.5 | 10.9 | 1.54 | 7.1 |
| scatter of pixels, 1 M | 13.1 | 2.56 | 5.1 | 14.5 | 1.85 | 7.8 |
| scan of 256s, 17 barriers, 1 M | 4.23 | 1.31 | 3.2 | 2.30 | 0.52 | 4.4 |
| scan of 256s, a unit each, 1 M | 3.61 | 1.63 | 2.2 | 0.50 | 0.57 | 0.9 |
| histogram of 256, 1 M | 4.04 | 1.42 | 2.8 | 3.37 | 0.72 | 4.7 |
| sum on one word, 1 M | 2.77 | 1.02 | 2.7 | 1.51 | 0.39 | 3.9 |
| append the odd ones, 1 M | 7.70 | 3.68 | 2.1 | 11.2 | 0.99 | 11.3 |
| numbers in 256 bins, 1 M | 23.5 | 1.17 | 20.1 | 24.1 | 0.40 | 60.2 |
| fill spans, 4 each, 100 k | 5.01 | 0.73 | 6.9 | 3.07 | 0.15 | 20.5 |
| count in spans, 4 each, 100 k | 5.28 | 0.80 | 6.6 | 4.21 | 0.29 | 14.5 |
| fill spans, one long, 100 k | 5.76 | 0.88 | 6.5 | 3.23 | 0.21 | 15.4 |
| count in spans, one long, 100 k | 6.24 | 0.92 | 6.8 | 4.13 | 0.30 | 13.8 |

- The first five kernels write one element per unit, so a launch is a single pass. Alone, they take 1.3 to
  2.3 times as long as on WebGPU. Queued, they take less time than on WebGPU.
- The scan with a unit per tile stores in a loop, but at addresses the host can compute. It is also a
  single pass.
- The two scatters write to addresses loaded from a buffer. Their stores are logged and then drawn
  as points.
- The spans do the same in a loop whose length depends on the data. They also need a counting pass
  and a small readback, and the launch blocks for 1 to 2 ms until that arrives.
- `append` and `numbers in 256 bins` use what an atomic returns. `append` has a single counter and
  takes a prefix sum. The bins need the requests sorted by address, which is the slowest path here.

## Against plain Rust

Native, on Linux: an RTX 2060 with NVIDIA's driver, an RX 5600 XT with Mesa, and the machine's CPU, a
Xeon E5-2697A v4 with 32 threads. A time is the median of 9 runs. The CPU columns are the same work
written as ordinary Rust loops, on one thread and on all of them.

| Kernel | RTX 2060, one launch | Queued | RX 5600 XT, one launch | Queued | 1 thread | 32 threads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scale, 4 M | 0.17 | 0.08 | 0.21 | 0.15 | 1.50 | 0.96 |
| sine and root 32 times, 1 M | 0.12 | 0.09 | 0.26 | 0.13 | 248 | 12.5 |
| blur 5 x 5, 1024 x 1024 | 0.32 | 0.26 | 0.25 | 0.19 | 25.3 | 2.25 |
| blur in cubes of 8 x 8 | 0.29 | 0.25 | 0.27 | 0.20 | 25.3 | 2.34 |
| matrix product, 512 x 512 | 2.69 | 2.38 | 1.77 | 1.13 | 25.5 | 2.34 |
| scatter, 1 M | 0.92 | 0.88 | 1.65 | 1.43 | 2.73 | 1.05 |
| scatter of pixels, 1 M | 1.25 | 1.21 | 1.02 | 0.84 | 5.99 | 1.30 |
| scan of 256s, 17 barriers, 1 M | 0.61 | 0.45 | 0.59 | 0.40 | 0.48 | 0.85 |
| scan of 256s, a unit each, 1 M | 0.75 | 0.63 | 0.70 | 0.48 | 0.48 | 0.85 |
| histogram of 256, 1 M | 0.70 | 0.64 | 0.64 | 0.31 | 0.55 | 0.85 |
| sum on one word, 1 M | 0.50 | 0.41 | 0.70 | 0.54 | 0.13 | 0.84 |
| append the odd ones, 1 M | 1.56 | 1.37 | 1.77 | 1.41 | 1.37 | 1.23 |
| numbers in 256 bins, 1 M | 4.57 | 4.21 | 5.29 | 4.92 | 1.12 | 1.12 |
| fill spans, 4 each, 100 k | 0.53 | 0.46 | 0.98 | 0.51 | 0.40 | 0.27 |
| count in spans, 4 each, 100 k | 0.62 | 0.56 | 0.71 | 0.53 | 0.34 | 0.34 |
| fill spans, one long, 100 k | 0.80 | 0.73 | 1.02 | 0.65 | 0.23 | 0.23 |
| count in spans, one long, 100 k | 0.88 | 0.82 | 1.20 | 0.70 | 0.25 | 0.25 |

- The GPU pays off when there is work per element: the blurs are 7 to 9 times as fast as 32
  threads, and the sines 50 to 100 times.
- The matrix product is a plain triple loop on both sides. A blocked one would be faster.
- The scans, the sum, `append`, the numbers in bins and the spans do an addition or two per element. A
  single thread is about as fast, or faster. They are worth running here when the data is on the GPU
  already.

The first launch of a kernel also compiles its shaders. In two runs per GPU that took between 2 and 192 ms
per kernel. It is shorter when the driver has the shaders in its cache.

## Page size

A page that runs one kernel, built with the `small` profile and compressed with Brotli:

| Runtimes in the page | Size |
| --- | ---: |
| WebGL2 | 1.22 MB |
| WebGL2, opened through `ChosenClient` | 1.23 MB |
| WebGL2 and WebGPU | 1.37 MB |

## Running them

Run these on an idle machine. The first one uses the first EGL device; [Testing](testing.md) explains how to
pick another driver.

```sh
cargo run --release -p benchmarks --bin kernels
cargo xtask browser bench                                # against plain Rust in wasm
cargo xtask browser bench --webgpu apple -- --rounds 5   # against WebGPU
cargo xtask browser size
```

[browser/README.md](../browser/README.md) lists the browsers and GPUs these can use.
