//! Input checks shared by the public entry points.

use ndarray::{Array, Dimension};

use super::grid::{Dims, dims3};
use crate::{Error, Result};

/// Reject buffers that contain `NaN` or infinite samples.
pub(crate) fn finite(values: &[impl Copy + Into<f64>]) -> Result<()> {
    if values.iter().any(|&value| !value.into().is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Ok(())
}

/// Copy a non-empty finite array into row-major order.
pub(crate) fn to_buffer<D: Dimension>(input: &Array<f32, D>) -> Result<(Vec<f32>, Dims)> {
    if input.is_empty() {
        return Err(Error::EmptyImage);
    }
    let dims = dims3(input.shape())?;
    let values: Vec<f32> = input.iter().copied().collect();
    finite(&values)?;
    Ok((values, dims))
}

/// Rebuild an array shaped like `like` from a finite row-major buffer.
pub(crate) fn from_buffer<D: Dimension>(
    like: &Array<f32, D>,
    values: Vec<f32>,
) -> Result<Array<f32, D>> {
    finite(&values)?;
    Array::from_shape_vec(like.raw_dim(), values).map_err(|_| Error::DimensionMismatch)
}

/// Require a finite value greater than zero.
pub(crate) fn positive(value: f32) -> Result<f32> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidParameter);
    }
    Ok(value)
}

/// Require a finite value of zero or more.
pub(crate) fn nonnegative(value: f32) -> Result<f32> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::InvalidParameter);
    }
    Ok(value)
}
