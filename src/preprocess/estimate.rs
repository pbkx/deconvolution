//! Noise estimates for a single image with an unknown blur.
//!
//! [`estimate_noise_sigma`] measures white noise in sample units.
//! [`estimate_nsr`] estimates the noise-to-signal power ratio.

use ndarray::Array2;

use crate::core::noise::additive_sigma;
use crate::core::ops::sum;
use crate::core::validate::to_buffer;
use crate::{Error, Result};

/// Estimate the standard deviation of additive white noise in an image.
///
/// The estimate uses the median absolute diagonal Haar detail over all
/// overlapping `2 × 2` blocks, scaled for Gaussian noise. When quantization
/// leaves at least a quarter of details at zero, the estimate uses the median of
/// local detail powers if there are at least nine tiles. Very sparse noise
/// can still give zero. Fine textures can raise the estimate.
///
/// The result is in sample units. A nonempty image with fewer than two rows
/// or columns returns zero.
///
/// # Examples
///
/// ```
/// use deconvolution::preprocess::estimate_noise_sigma;
/// use ndarray::array;
///
/// let flat = array![[0.5, 0.5], [0.5, 0.5]];
/// assert_eq!(estimate_noise_sigma(&flat)?, 0.0);
/// # Ok::<(), deconvolution::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::EmptyImage`] for an empty array and [`Error::NonFiniteInput`]
/// for non-finite samples or an estimate that exceeds the finite `f32` range.
/// An image too large for the working buffers returns [`Error::InvalidParameter`].
pub fn estimate_noise_sigma(input: &Array2<f32>) -> Result<f32> {
    let (values, dims) = to_buffer(input)?;
    let sigma = additive_sigma(&values, dims) as f32;
    if !sigma.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(sigma)
}

/// Estimate a scalar noise-to-signal power ratio for Wiener filtering.
///
/// Noise power is the squared estimate from [`estimate_noise_sigma`]. Signal
/// power is the variance around the image mean less the noise power, with a
/// lower bound of 10% of the observed variance. This limits the effect of
/// overestimating noise in textured images. The ratio is at least
/// [`f32::EPSILON`], which is also returned for constant images.
///
/// [`Wiener::nsr`](crate::Wiener::nsr) applies the ratio to the nonzero
/// frequencies, leaving the mean unregularized.
///
/// # Errors
///
/// Returns [`Error::EmptyImage`] for an empty array or [`Error::NonFiniteInput`]
/// for non-finite samples. An image too large for the working buffers returns
/// [`Error::InvalidParameter`].
pub fn estimate_nsr(input: &Array2<f32>) -> Result<f32> {
    let (values, dims) = to_buffer(input)?;
    // The ratio can be representable even if sigma exceeds the sample range.
    let noise = additive_sigma(&values, dims).powi(2);
    if noise == 0.0 {
        return Ok(f32::EPSILON);
    }
    let count = values.len() as f64;
    let mean = sum(&values) / count;
    let variance = values
        .iter()
        .map(|&value| (f64::from(value) - mean).powi(2))
        .sum::<f64>()
        / count;
    let signal = (variance - noise).max(0.1 * variance);
    Ok((noise / signal).max(f64::from(f32::EPSILON)) as f32)
}
