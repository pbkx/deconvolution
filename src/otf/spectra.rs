//! Analytic optical transfer function generators.
//!
//! Use these helpers when a frequency-domain model is known directly instead
//! of being converted from a spatial PSF.

use std::f64::consts::PI;

use ndarray::Array2;
use num_complex::Complex32;

use crate::core::grid::volume;
use crate::core::validate::{nonnegative, positive};
use crate::{Error, Result};

use super::Transfer2D;

/// Generate a circular incoherent Koehler OTF.
///
/// `dims` is `(height, width)`. `cutoff_frequency` is expressed in normalized
/// frequency units, where `1.0` reaches the Nyquist-radius edge used by this
/// generator.
///
/// # Errors
///
/// Returns an error when dimensions are empty, `cutoff_frequency` is not
/// positive and finite, index conversion overflows, or generated values are
/// non-finite.
pub fn koehler_otf(dims: (usize, usize), cutoff_frequency: f32) -> Result<Transfer2D> {
    validate_dims_2d(dims)?;
    positive(cutoff_frequency)?;

    let (height, width) = dims;
    let mut spectrum = Array2::zeros((height, width));

    for y in 0..height {
        let fy = normalized_frequency(y, height)?;
        for x in 0..width {
            let fx = normalized_frequency(x, width)?;
            let rho = (fx * fx + fy * fy).sqrt();
            let value = incoherent_circular_otf(rho, cutoff_frequency)?;
            spectrum[[y, x]] = Complex32::new(value as f32, 0.0);
        }
    }

    Transfer2D::new(spectrum)
}

/// Generate a circular incoherent OTF with empirical defocus attenuation.
///
/// `dims` is `(height, width)`. `defocus_strength` must be non-negative; larger
/// values add a stronger cosine phase term and radial attenuation. This is a
/// phenomenological model. For a spatial PSF with axial variation, see
/// [`crate::psf::microscopy::born_wolf`].
///
/// # Errors
///
/// Returns an error when dimensions are empty, `cutoff_frequency` is not
/// positive and finite, `defocus_strength` is negative or non-finite, index
/// conversion overflows, or generated values are non-finite.
pub fn defocus_otf(
    dims: (usize, usize),
    cutoff_frequency: f32,
    defocus_strength: f32,
) -> Result<Transfer2D> {
    validate_dims_2d(dims)?;
    positive(cutoff_frequency)?;
    nonnegative(defocus_strength)?;
    let defocus_strength = f64::from(defocus_strength);

    let (height, width) = dims;
    let mut spectrum = Array2::zeros((height, width));

    for y in 0..height {
        let fy = normalized_frequency(y, height)?;
        for x in 0..width {
            let fx = normalized_frequency(x, width)?;
            let rho = (fx * fx + fy * fy).sqrt();
            let base = incoherent_circular_otf(rho, cutoff_frequency)?;
            let phase = (PI * defocus_strength * rho * rho).cos();
            let attenuation = (-0.5 * defocus_strength * rho * rho).exp();
            let value = base * phase * attenuation;
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            spectrum[[y, x]] = Complex32::new(value as f32, 0.0);
        }
    }

    Transfer2D::new(spectrum)
}

/// Validate the transfer grid before allocating spectral samples.
fn validate_dims_2d(dims: (usize, usize)) -> Result<()> {
    volume([1, dims.0, dims.1])
        .map(|_| ())
        .map_err(|_| Error::InvalidParameter)
}

/// Measure a signed FFT bin in multiples of the Nyquist frequency.
fn normalized_frequency(index: usize, size: usize) -> Result<f64> {
    if size == 0 {
        return Err(Error::InvalidParameter);
    }

    let index_isize = isize::try_from(index).map_err(|_| Error::DimensionMismatch)?;
    let size_isize = isize::try_from(size).map_err(|_| Error::DimensionMismatch)?;
    let half = size / 2;
    let signed = if index <= half {
        index_isize
    } else {
        index_isize - size_isize
    };

    let denom = (size as f64 * 0.5).max(1.0);
    let value = signed as f64 / denom;
    if !value.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(value)
}

/// Compute the fractional overlap of two identical circular pupils.
fn incoherent_circular_otf(rho: f64, cutoff_frequency: f32) -> Result<f64> {
    if !rho.is_finite() || rho < 0.0 {
        return Err(Error::InvalidParameter);
    }
    let nu = rho / f64::from(cutoff_frequency);
    if nu >= 1.0 {
        return Ok(0.0);
    }

    let one_minus = (1.0 - nu) * (1.0 + nu);
    let value = (2.0 / PI) * (nu.acos() - nu * one_minus.sqrt());
    if !value.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(value.max(0.0))
}
