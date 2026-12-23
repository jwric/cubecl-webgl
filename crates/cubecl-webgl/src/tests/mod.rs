//! Tests that run kernels on a device.

mod atomic_folds;
mod atomics;
mod barriers;
mod fuzz;
mod grouped_stores;
mod host_variables;
mod kernels;
mod packed_logs;
mod suite;

#[cfg(target_family = "wasm")]
pub mod page;

#[cfg(not(target_family = "wasm"))]
mod choice;
#[cfg(not(target_family = "wasm"))]
mod idle_device;
#[cfg(not(target_family = "wasm"))]
mod report;
