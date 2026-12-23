# How it works

WebGL2 can do one thing that resembles compute: draw a rectangle and run a fragment shader for each
pixel. The shader can read any texel of its input textures, but it can only write to the pixel it was
started for. Everything in this crate follows from that restriction.

## Memory

A buffer lives in an `RGBA32UI` texture, 2048 texels wide. A texel holds four 32-bit words, so loading
a `vec4` is a single `texelFetch`. Integer textures are renderable without extensions and preserve
every bit pattern, including NaNs. Floats are converted with `uintBitsToFloat` when loaded.

WebGL2 forbids reading a texture while rendering to it. Two buffers therefore never share a texture,
and a kernel that updates a buffer in place renders to a spare texture. The spare then replaces the
original, or is copied back if only a small part was written.

Shapes, strides and scalar arguments go in a uniform block.

## Compilation

The compiler starts from the same IR as CubeCL's other backends and emits GLSL ES 3.00. GLSL has no
pointers, so chains of index operations are folded into the load or store that uses them. Missing
functions such as `fma` and the bit counts are written out.

Alongside the shader, the compiler records how each address is computed. At launch, the host evaluates
those expressions with the actual shapes and strides, and uses them to pick the cheapest way to run
the kernel. The plan and its programs are kept for the next launch of the same shape.

## Stores

### Direct

The best case is a kernel whose units each write their own element. If the host can work out which
unit writes a given texel, the fragment for that texel runs that unit and outputs the result. One
launch is one pass, and no slower than a compute shader would be.

The host recognizes two forms of address:

- linear ones, `slope * unit + offset`. Up to eight units may share a texel;
- mixed-radix ones, such as `y * width + x`, where every unit coordinate or loop counter has its own
  stride and no two combinations give the same address.

Conditions around the store are taken into account. A bounds check only shrinks the rectangle that is
drawn. For any other condition the old contents have to survive, so the pass renders to a spare texture.

### Logged

Any other store is done in two steps. The first pass runs every unit and writes its stores to a
texture as (address, value) records. The second draws one point per record, positioned at its
address. When several units write to the same word, the last one wins.

Adjacent one-word stores, for instance the four channels of a pixel, are merged into one record when
the host can tell that they fit in a texel.

If a kernel stores in a loop whose length isn't known on the host, a counting pass runs first. When
units have very different numbers of records, the counts are also used to pack the log, so that no
points are drawn for records that don't exist.

### Reading back a unit's own stores

A pass only writes when it ends, so a load can't see a store made earlier by the same unit. The host
compares the addresses of each such pair. If they never match, nothing needs to be done. If they
always match, or there are few of them, the shader keeps the stored value in a variable. Otherwise the
kernel is split between the store and the load.

## Barriers and shared memory

A kernel is split into several passes wherever units need to see what other units wrote. Shared memory
becomes a texture, and so do the local variables that are still needed after the split. Cheap values
are recomputed instead of saved.

Many barriers need no split. If nothing written before the barrier can be read after it, it is
dropped.

Loops that contain a split are run by the host. If it can compute the number of iterations, or
evaluate the loop condition, it simply repeats the passes. Otherwise each unit records whether it is
still in the loop, and the host checks now and then whether any are left.

## Atomics

When a kernel ignores the result of an atomic operation, as a histogram does, the operations are
logged like stores and then combined per word:

- integer additions are split in 4-bit digits and summed with float blending, followed by a pass that
  carries;
- min, max and the bitwise operations use similar tricks;
- if all operations are on the same word, the log is reduced as a tree.

When the result is used, the kernel is split there. Each unit writes down its request, and the
requests are answered as if they ran one after the other. A single counter takes a prefix sum. In
general, the requests are sorted by address first and then scanned. Compare-exchange with many
units is the worst case and takes several rounds.

## Limitations

- Units can't make progress concurrently. A unit may wait in a loop for something another unit
  writes in that loop, but not for something written after it, so spinlocks don't work. Such a kernel
  fails with an error after 65,536 passes.
- Kernels with many barriers or atomics become many passes. They are correct, but much slower
  than on a compute API.
- The first launch of a kernel compiles its shaders, which takes tens of milliseconds and sometimes
  more. A page can do this ahead of time and await `sync`, without blocking.

## In the browser

CubeCL runs its device code on the calling thread in wasm, so a device belongs to the page or worker
that opened it.

- `read_async` copies the data to a pixel buffer and polls a fence between turns of the event loop.
- Some launches need a small synchronous readback, for example to count records. This blocks the
  thread for about a millisecond.
- A browser reports a lost context late, and reads return zeros in the meantime. Each read therefore
  also checks a marker that is written after the work it waits for. If the marker is missing, the read
  returns an error for which `is_device_poisoned` is true.
- Browsers drop the context of a page that keeps the GPU busy for several seconds. Long computations
  should await `sync` from time to time.

## Choosing a runtime

Having a WebGPU adapter doesn't mean that WebGPU works. `ChosenClient` accepts a runtime once it
opened a device, meets the limits in the `ClientRequest`, and ran a small kernel with a barrier, shared
memory and an atomic, all within a time limit. It prefers WebGPU over WebGL2, and a GPU over a software
renderer.

Some kernels are only rejected by the browser's own shader validation. `ChosenClient::open_tried` takes
a function that runs your kernels as part of the trial.

## Source layout

| Module | Contents |
| --- | --- |
| `compiler` | IR to GLSL, splitting kernels, recording addresses |
| `host` | evaluating a kernel's integer expressions on the host |
| `launch` | choosing how to run a launch |
| `compute` | the CubeCL server: memory, streams, running passes |
| `gl` | contexts, textures, programs, driver workarounds |
| `choice` | `ChosenClient` |
