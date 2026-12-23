# Driver bugs

These drivers produce wrong results without reporting an error. Each workaround has a test in
[`driver_fault_tests.rs`](../crates/cubecl-webgl/src/gl/driver_fault_tests.rs) that runs the
problematic shader next to the one we generate. The test fails if our version is wrong, and prints
`STILL HERE` if the driver still has the bug. Once no driver prints it anymore, the workaround can be
removed.

| Bug | Seen on | Workaround |
| --- | --- | --- |
| A load from a local array inside a struct returns an old value | NVIDIA, RTX 2060 and 4060 | Arrays are not wrapped in structs |
| Dividing a constant just below 2^32 gives a wrong quotient | Apple M1 | The dividend is hidden from the optimizer |
| Words that were loaded as integers are compared as floats, so small ones equal zero | llvmpipe | Loaded words are combined with a zero the optimizer can't see |
| `tanh` of a large number is NaN | Apple, reported by CubeCL | Values above 10 return 1 |
| A vertex shader reads a texture as it was before a draw that is still running | llvmpipe | Wait before drawing points, on llvmpipe only |
| In a pass with more than four render targets, the fifth and later ones keep stale values | WebKit on an M1 | At most four targets on Apple GPUs |

The last one has no test. Only randomly generated kernels trigger it, and the cause is unknown.

To run the tests on a device:

```sh
cargo test -p cubecl-webgl -- fault_tests --nocapture --test-threads=1
```

## Not bugs

GLSL allows a compiler to simplify `x - x` to zero, to combine operations before rounding, and to
assume there are no NaNs. The generated code guards against this where CubeCL expects IEEE behavior.
