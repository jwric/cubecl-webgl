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

