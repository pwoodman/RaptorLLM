//! Host inference kernels operating on borrowed tensors.
//!
//! The `blood` feature enables the shared SIMD implementation of RMS
//! normalization and signed Walsh transforms. Both backends retain the
//! same accumulation order and expose the same slice-based Rust interface.

pub mod gemv;
pub mod ops;
pub mod q8;

pub use gemv::{gemm, gemv, gemv_f32, row_dot};
