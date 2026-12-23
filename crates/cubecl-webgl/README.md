# cubecl-webgl

A [CubeCL](https://github.com/tracel-ai/cubecl) runtime for WebGL2 and OpenGL ES 3.0, for browsers
and machines without a working compute API. Kernels run as render passes, so they need no changes.

See the [repository](https://github.com/jwric/cubecl-webgl) for an overview, benchmarks and a
description of how it works.

## Features

- `std` (default): the standard library.
- `default`: also turns on CubeCL's on-disk caches, which are of no use in a browser. Pages should
  use `default-features = false, features = ["std"]` for a smaller module.
- `webgpu`: lets `ChosenClient` try CubeCL's WebGPU runtime first.
