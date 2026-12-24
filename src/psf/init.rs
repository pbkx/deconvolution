//! Initial PSF guesses for blind deconvolution.
//!
//! Use these helpers to create normalized starting kernels before calling
//! [`crate::blind`] solvers.

use ndarray::Array2;

use crate::psf::basic::{box2d, gaussian2d, motion_linear};
use crate::psf::support::fit_to_dims;
use crate::{Error, Kernel2D, Result};

/// Create a normalized uniform PSF with `(height, width)` dimensions.
///
/// # Errors
///
/// Returns an error when either dimension is zero or normalization fails.
pub fn uniform(dims: (usize, usize)) -> Result<Kernel2D> {
    box2d(dims)
}

/// Create a normalized Gaussian starting PSF.
///
/// `dims` is `(height, width)` and `sigma` is measured in pixels.
///
/// # Errors
///
/// Returns an error when dimensions are empty, `sigma` is not positive and
/// finite, or generated values cannot be normalized.
pub fn gaussian_guess(dims: (usize, usize), sigma: f32) -> Result<Kernel2D> {
    gaussian2d(dims, sigma)
}

/// Create a normalized motion-blur starting PSF fitted to `dims`.
///
/// `length` is measured in pixels and `angle_deg` is measured in degrees. The
/// analytic motion kernel is centered, cropped, or zero-padded to `(height,
/// width)`.
///
/// # Errors
///
/// Returns an error when dimensions are empty, motion parameters are invalid,
/// the generated kernel is non-finite, or normalization fails.
pub fn motion_guess(dims: (usize, usize), length: f32, angle_deg: f32) -> Result<Kernel2D> {
    let base = motion_linear(length, angle_deg)?;
    let resized = fit_to_dims(base.as_array(), dims)?;
    let mut kernel = Kernel2D::new(resized)?;
    kernel.normalize()?;
    Ok(kernel)
}

/// Create a normalized uniform PSF over a boolean support mask.
///
/// `true` entries receive equal mass and `false` entries receive zero.
///
/// # Errors
///
/// Returns an error when `support` is empty, has no `true` entries, or the
/// generated kernel cannot be normalized.
pub fn from_support(support: &Array2<bool>) -> Result<Kernel2D> {
    if support.is_empty() {
        return Err(Error::InvalidParameter);
    }

    let true_count = support.iter().filter(|value| **value).count();
    if true_count == 0 {
        return Err(Error::InvalidParameter);
    }

    let mut kernel = Array2::zeros(support.dim());
    for ((y, x), value) in support.indexed_iter() {
        kernel[[y, x]] = if *value { 1.0 } else { 0.0 };
    }

    let mut kernel = Kernel2D::new(kernel)?;
    kernel.normalize()?;
    Ok(kernel)
}
