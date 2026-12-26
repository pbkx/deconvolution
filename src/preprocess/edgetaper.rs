//! Edge tapering for reducing convolution boundary artifacts.
//!
//! Use [`edgetaper`] with [`crate::Padding::None`] if opposite edges cause
//! ringing. The default [`crate::wiener`] already estimates the borders,
//! and tapering first can make the result worse.

use ndarray::Array2;

use super::apodize::edge_weights;
use crate::core::conv::Convolution;
use crate::core::grid::dims3;
use crate::core::ops::sum;
use crate::core::validate::{from_buffer, to_buffer};
use crate::psf::support::validate;
use crate::{Boundary, Error, Kernel2D, Result};

/// Blend image borders with a periodically blurred version of the image.
///
/// `input` uses `(height, width)` order. The taper radius is derived from the
/// PSF half-size. The blur follows the same direction as
/// [`crate::simulate::blur::blur`] and is divided by the PSF sum before blending.
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, `psf` is invalid, the
/// PSF is larger than the image, convolution fails, or the tapered output
/// contains non-finite values.
pub fn edgetaper(input: &Array2<f32>, psf: &Kernel2D) -> Result<Array2<f32>> {
    let (mut values, dims) = to_buffer(input)?;
    let (height, width) = input.dim();
    let (psf_h, psf_w) = psf.dims();
    if psf_h > height || psf_w > width {
        return Err(Error::DimensionMismatch);
    }

    // Keep the original taps. Normalizing after convolution avoids rounding
    // away faint taps and lets a finite average survive a very large sum.
    validate(psf)?;
    let taps = psf.as_array().as_slice().ok_or(Error::InvalidPsf)?;
    let gain = sum(taps);
    let operator = Convolution::new(
        taps,
        dims3(psf.as_array().shape())?,
        dims,
        Some(Boundary::Periodic),
    )?;
    let blurred = operator.apply_f64(&values);
    let wy = edge_weights(height, (psf_h / 2).max(1));
    let wx = edge_weights(width, (psf_w / 2).max(1));
    for (index, value) in values.iter_mut().enumerate() {
        let alpha = wy[index / width] * wx[index % width];
        *value = (alpha * f64::from(*value) + (1.0 - alpha) * (blurred[index] / gain)) as f32;
    }
    from_buffer(input, values)
}
