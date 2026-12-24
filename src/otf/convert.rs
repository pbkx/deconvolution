//! Conversion between spatial PSFs and frequency-domain OTFs.
//!
//! Use [`psf2otf`] and [`psf2otf_3d`] before spectral restoration when the
//! caller has a [`crate::psf::Kernel2D`] or [`crate::psf::Kernel3D`].
//!
//! The [PSF origin](crate::psf) moves to index zero before the transform.
//! No normalization is applied. The DC sample equals the sum of the PSF.
//! For an arbitrary complex transfer, the inverse returns the real part of
//! the spatial kernel. Only the conjugate-symmetric part contributes to it.

use ndarray::{Array2, Array3};

use crate::core::fft::{fft_forward_real, fft_inverse_real};
use crate::core::grid::dims3;
use crate::otf::{Transfer2D, Transfer3D};
use crate::psf::{Kernel2D, Kernel3D};
use crate::{Error, Result};

/// Convert a 2D spatial PSF into an OTF with `(height, width)` dimensions.
///
/// The PSF is zero-padded, circularly shifted by `-(psf_dims / 2)`, then
/// transformed with a forward FFT.
///
/// # Errors
///
/// Returns an error when output dimensions are empty, smaller than the PSF,
/// too large for the FFT grid, or the transfer contains non-finite values.
pub fn psf2otf(psf: &Kernel2D, out_dims: (usize, usize)) -> Result<Transfer2D> {
    let (height, width) = out_dims;
    check_shapes(psf.as_array().shape(), &[height, width])?;
    let (kh, kw) = psf.dims();
    let mut grid = Array2::zeros(out_dims);
    for ((y, x), &tap) in psf.as_array().indexed_iter() {
        grid[[lag(y, kh, height), lag(x, kw, width)]] = tap;
    }
    Transfer2D::new(fft_forward_real(&grid)?)
}

/// Convert a 3D spatial PSF into an OTF with `(depth, height, width)` dimensions.
///
/// The PSF is zero-padded, circularly shifted by `-(psf_dims / 2)`, then
/// transformed with a forward FFT.
///
/// # Errors
///
/// Returns an error when output dimensions are empty, smaller than the PSF,
/// too large for the FFT grid, or the transfer contains non-finite values.
pub fn psf2otf_3d(psf: &Kernel3D, out_dims: (usize, usize, usize)) -> Result<Transfer3D> {
    let (depth, height, width) = out_dims;
    check_shapes(psf.as_array().shape(), &[depth, height, width])?;
    let (kd, kh, kw) = psf.dims();
    let mut grid = Array3::zeros(out_dims);
    for ((z, y, x), &tap) in psf.as_array().indexed_iter() {
        grid[[lag(z, kd, depth), lag(y, kh, height), lag(x, kw, width)]] = tap;
    }
    Transfer3D::new(fft_forward_real(&grid)?)
}

/// Convert a 2D OTF back into a spatial PSF crop.
///
/// `psf_dims` is `(height, width)`. The inverse FFT result is circularly shifted
/// by `psf_dims / 2` before cropping.
///
/// # Errors
///
/// Returns an error when `psf_dims` is empty or larger than the OTF, or the
/// spatial kernel contains non-finite values.
pub fn otf2psf(otf: &Transfer2D, psf_dims: (usize, usize)) -> Result<Kernel2D> {
    let (kh, kw) = psf_dims;
    check_shapes(&[kh, kw], otf.as_array().shape())?;
    let (height, width) = otf.dims();
    let grid = fft_inverse_real(otf.as_array())?;
    Kernel2D::new(Array2::from_shape_fn(psf_dims, |(y, x)| {
        grid[[lag(y, kh, height), lag(x, kw, width)]]
    }))
}

/// Convert a 3D OTF back into a spatial PSF crop.
///
/// `psf_dims` is `(depth, height, width)`. The inverse FFT result is circularly
/// shifted by `psf_dims / 2` before cropping.
///
/// # Errors
///
/// Returns an error when `psf_dims` is empty or larger than the OTF, or the
/// spatial kernel contains non-finite values.
pub fn otf2psf_3d(otf: &Transfer3D, psf_dims: (usize, usize, usize)) -> Result<Kernel3D> {
    let (kd, kh, kw) = psf_dims;
    check_shapes(&[kd, kh, kw], otf.as_array().shape())?;
    let (depth, height, width) = otf.dims();
    let grid = fft_inverse_real(otf.as_array())?;
    Kernel3D::new(Array3::from_shape_fn(psf_dims, |(z, y, x)| {
        grid[[lag(z, kd, depth), lag(y, kh, height), lag(x, kw, width)]]
    }))
}

/// Wrap a signed displacement from the PSF origin into the FFT grid.
/// Both lengths fit in a checked grid, and the kernel fits in the grid.
fn lag(index: usize, kernel: usize, grid: usize) -> usize {
    (index + grid - kernel / 2) % grid
}

/// Check the grid size and ensure that the PSF fits without folding.
fn check_shapes(psf: &[usize], grid: &[usize]) -> Result<()> {
    dims3(grid).map_err(|_| Error::InvalidParameter)?;
    if psf.contains(&0) {
        return Err(Error::InvalidParameter);
    }
    if psf.iter().zip(grid).any(|(kernel, axis)| kernel > axis) {
        return Err(Error::DimensionMismatch);
    }
    Ok(())
}
