//! Tests that run random kernels on the GPU and compare the results with an interpreter.
//!
//! A kernel is described by a [`Program`](program::Program). [`fuzz_kernel`](kernel::fuzz_kernel)
//! expands it for the GPU, and the [`Interpreter`](interpreter::Interpreter) runs it in plain Rust,
//! one cube at a time. If the results differ, the case is shrunk and printed with its seed.
//!
//! The values that atomic operations return depend on the order of the units. The units record them
//! in a buffer, and the interpreter runs again with these values. An
//! [`OrderFinder`](order_finder::OrderFinder) then searches for an order that explains them.

mod generator;
mod hang_watcher;
mod interpreter;
mod kernel;
mod known_cases;
mod launch;
mod order_finder;
mod program;
mod random;
mod runner;
mod shrinker;

mod tests;
