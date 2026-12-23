# Mandelbrot

A web page that computes the Mandelbrot set in a CubeCL kernel. It uses WebGPU if that works in the
browser and WebGL2 otherwise.

With [trunk](https://trunkrs.dev) installed:

```sh
rustup target add wasm32-unknown-unknown
cd examples/mandelbrot
trunk serve
```

Add `?runtime=WebGL2` or `?runtime=WebGPU` to the address to try one of them only.
