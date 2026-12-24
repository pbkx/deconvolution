//! Point-spread function types, generators, constraints, and support helpers.
//!
//! Use [`Kernel2D`] or [`Kernel3D`] to wrap validated PSF arrays, [`basic`] for
//! common analytic kernels, and [`constraints`] for blind PSF projections.
//!
//! The zero-displacement sample is at index `len / 2` on each axis, counting
//! from zero. For example, a `6 × 7` kernel has its origin at `(3, 3)`. An even
//! axis has one more sample on the negative side, so truncating a broad PSF
//! can still move its centroid. Use odd sizes for symmetric support.

pub mod basic;
pub mod constraints;
pub mod init;
mod kernel;
pub mod microscopy;
pub mod support;

pub use constraints::PsfConstraint;
pub use kernel::{Blur2D, Blur3D, Kernel2D, Kernel3D};

/// Signed distance from the discrete convolution origin in pixels.
/// Subtract before converting so neighboring indices remain distinct near the origin.
fn offset(index: usize, length: usize) -> f64 {
    (index as isize - (length / 2) as isize) as f64
}

/// Check the shape before allocating a spatial kernel or an FFT workspace.
fn validate_dims_3d((depth, height, width): (usize, usize, usize)) -> crate::Result<()> {
    crate::core::grid::volume([depth, height, width])
        .map(|_| ())
        .map_err(|_| crate::Error::InvalidParameter)
}

/// Validate a spatial kernel with one plane.
fn validate_dims_2d((height, width): (usize, usize)) -> crate::Result<()> {
    validate_dims_3d((1, height, width))
}
