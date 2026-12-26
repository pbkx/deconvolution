//! Edge-windowing helpers for reducing boundary discontinuities.
//!
//! With [`crate::Padding::None`], use [`apodize`] or [`window_edges`] if
//! differences between opposite edges cause ringing.

use std::f64::consts::FRAC_PI_2;

use ndarray::Array2;

use crate::core::ops::Accumulator;
use crate::{Error, Result};

/// Blend image borders toward their edge mean with a squared-sine window.
///
/// `input` uses `(height, width)` order. `border` is measured in pixels on each
/// edge. Values larger than half the smallest dimension are clamped.
///
/// # Errors
///
/// Returns an error when `input` is empty or contains non-finite values.
pub fn window_edges(input: &Array2<f32>, border: usize) -> Result<Array2<f32>> {
    validate_input(input)?;

    if border == 0 {
        return Ok(input.clone());
    }

    let (height, width) = input.dim();
    let max_border = (height / 2).min(width / 2);
    if max_border == 0 {
        return Ok(input.clone());
    }

    let edge = border.min(max_border);
    let mean = edge_mean(input, edge);
    let wy = edge_weights(height, edge);
    let wx = edge_weights(width, edge);
    Ok(Array2::from_shape_fn(input.dim(), |(y, x)| {
        let weight = wy[y] * wx[x];
        (weight * f64::from(input[[y, x]]) + (1.0 - weight) * mean) as f32
    }))
}

/// Apply default edge apodization to an `(height, width)` image.
///
/// The border width is `min(height, width) / 16`, clamped to at least one pixel
/// and at most half the smallest dimension.
///
/// # Errors
///
/// Returns an error when `input` is empty or contains non-finite values.
pub fn apodize(input: &Array2<f32>) -> Result<Array2<f32>> {
    let (height, width) = input.dim();
    window_edges(input, (height.min(width) / 16).max(1))
}

/// Squared-sine blend from zero at either edge to one in the interior.
pub(super) fn edge_weights(length: usize, border: usize) -> Vec<f64> {
    (0..length)
        .map(|index| {
            let distance = index.min(length - 1 - index);
            if distance >= border {
                1.0
            } else if distance == border - distance {
                // Equal and opposite samples must cancel exactly halfway in.
                0.5
            } else {
                (FRAC_PI_2 * distance as f64 / border as f64).sin().powi(2)
            }
        })
        .collect()
}

/// Average the nonempty border, counting corners only once.
fn edge_mean(input: &Array2<f32>, border: usize) -> f64 {
    let (height, width) = input.dim();
    let mut sum = Accumulator::default();
    let mut count = 0_usize;
    for ((y, x), &value) in input.indexed_iter() {
        if y < border || y >= height - border || x < border || x >= width - border {
            sum.add(f64::from(value));
            count += 1;
        }
    }
    sum.total() / count as f64
}

/// Check even an image for which the requested window leaves all pixels intact.
fn validate_input(input: &Array2<f32>) -> Result<()> {
    if input.is_empty() {
        return Err(Error::EmptyImage);
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Ok(())
}
