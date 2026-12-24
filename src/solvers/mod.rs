//! Numerical solvers for row-major image and volume buffers.
//!
//! The shared setup lets each solver use the same iteration for a grayscale
//! image, one color channel, or a volume.

pub(crate) mod conjugate;
pub(crate) mod gradient;
pub(crate) mod mrnsd;
pub(crate) mod poisson;
pub(crate) mod proximal;
pub(crate) mod setup;
