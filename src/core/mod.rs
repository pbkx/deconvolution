//! Shared operators, image conversion, and diagnostics for restoration solvers.
//!
//! Buffers are row-major. A 2D image is a single slice of a 3D grid.
//! The scene is the unknown input to the operator and the frame is the observation.

pub(crate) mod channels;
pub(crate) mod conv;
pub(crate) mod convert;
pub(crate) mod diagnostics;
pub(crate) mod fft;
pub(crate) mod grid;
pub(crate) mod noise;
pub(crate) mod ops;
pub(crate) mod parallel;
pub(crate) mod penalty;
pub(crate) mod regularizer;
pub(crate) mod spectral_model;
pub(crate) mod stopping;
pub(crate) mod validate;
