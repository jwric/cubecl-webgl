//! Runs CubeCL's own test suite on this runtime.
#![allow(unexpected_cfgs)]

pub type TestRuntime = crate::WebGlRuntime;

cubecl_core::testgen_all!(f32: [f32], i32: [i32], u32: [u32]);
cubecl_std::testgen!();
