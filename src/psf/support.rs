//! PSF normalization, centering, padding, cropping, flipping, and masks.
//!
//! Use these helpers to prepare [`crate::Kernel2D`] and [`crate::Kernel3D`]
//! values before conversion or restoration.

use ndarray::{Array, Array2, Array3, Axis, Dimension, IntoDimension, Slice};

use crate::core::grid::dims3;
use crate::solvers::setup::normalization_divisor;
use crate::{Error, Kernel2D, Kernel3D, Result};

/// Return a copy of a 2D kernel normalized to sum `1`.
///
/// # Errors
///
/// Returns an error if the samples cancel or would lose unit gain when normalized.
pub fn normalize(kernel: &Kernel2D) -> Result<Kernel2D> {
    kernel.normalized()
}

/// Return a copy of a 3D kernel normalized to sum `1`.
///
/// # Errors
///
/// Returns an error if the samples cancel or would lose unit gain when normalized.
pub fn normalize_3d(kernel: &Kernel3D) -> Result<Kernel3D> {
    kernel.normalized()
}

/// Circularly shift a 2D kernel so its largest-magnitude sample is centered.
/// An existing maximum at the origin takes precedence over other equal peaks.
///
/// # Errors
///
/// Returns an error when the kernel is invalid or index conversion overflows.
pub fn center(kernel: &Kernel2D) -> Result<Kernel2D> {
    validate(kernel)?;
    let shifted = center_array_2d(kernel.as_array())?;
    Kernel2D::new(shifted)
}

/// Circularly shift a 3D kernel so its largest-magnitude sample is centered.
/// An existing maximum at the origin takes precedence over other equal peaks.
///
/// # Errors
///
/// Returns an error when the kernel is invalid or index conversion overflows.
pub fn center_3d(kernel: &Kernel3D) -> Result<Kernel3D> {
    validate_3d(kernel)?;
    let shifted = center_array_3d(kernel.as_array())?;
    Kernel3D::new(shifted)
}

/// Center-pad a 2D kernel to `(height, width)`.
///
/// The PSF origin at `dims / 2` stays the origin of the padded kernel, so
/// padding never shifts a restored image.
///
/// # Errors
///
/// Returns an error when the target dimensions are empty, smaller than the
/// source kernel, or the source kernel is invalid.
pub fn pad_to(kernel: &Kernel2D, dims: (usize, usize)) -> Result<Kernel2D> {
    validate(kernel)?;
    let (target_h, target_w) = dims;
    if target_h == 0 || target_w == 0 {
        return Err(Error::InvalidParameter);
    }

    let (source_h, source_w) = kernel.dims();
    if source_h > target_h || source_w > target_w {
        return Err(Error::DimensionMismatch);
    }

    Kernel2D::new(fit_to_dims(kernel.as_array(), dims)?)
}

/// Center-pad a 3D kernel to `(depth, height, width)`.
///
/// The PSF origin at `dims / 2` stays the origin of the padded kernel.
///
/// # Errors
///
/// Returns an error when the target dimensions are empty, smaller than the
/// source kernel, or the source kernel is invalid.
pub fn pad_to_3d(kernel: &Kernel3D, dims: (usize, usize, usize)) -> Result<Kernel3D> {
    validate_3d(kernel)?;
    let (target_d, target_h, target_w) = dims;
    if target_d == 0 || target_h == 0 || target_w == 0 {
        return Err(Error::InvalidParameter);
    }

    let (source_d, source_h, source_w) = kernel.dims();
    if source_d > target_d || source_h > target_h || source_w > target_w {
        return Err(Error::DimensionMismatch);
    }

    Kernel3D::new(fit_to_dims(kernel.as_array(), dims)?)
}

/// Center-crop a 2D kernel to `(height, width)`.
///
/// The PSF origin at `dims / 2` stays the origin of the cropped kernel.
///
/// # Errors
///
/// Returns an error when the target dimensions are empty, larger than the
/// source kernel, or the source kernel is invalid.
pub fn crop_to(kernel: &Kernel2D, dims: (usize, usize)) -> Result<Kernel2D> {
    validate(kernel)?;
    let (target_h, target_w) = dims;
    if target_h == 0 || target_w == 0 {
        return Err(Error::InvalidParameter);
    }

    let (source_h, source_w) = kernel.dims();
    if target_h > source_h || target_w > source_w {
        return Err(Error::DimensionMismatch);
    }

    Kernel2D::new(fit_to_dims(kernel.as_array(), dims)?)
}

/// Center-crop a 3D kernel to `(depth, height, width)`.
///
/// The PSF origin at `dims / 2` stays the origin of the cropped kernel.
///
/// # Errors
///
/// Returns an error when the target dimensions are empty, larger than the
/// source kernel, or the source kernel is invalid.
pub fn crop_to_3d(kernel: &Kernel3D, dims: (usize, usize, usize)) -> Result<Kernel3D> {
    validate_3d(kernel)?;
    let (target_d, target_h, target_w) = dims;
    if target_d == 0 || target_h == 0 || target_w == 0 {
        return Err(Error::InvalidParameter);
    }

    let (source_d, source_h, source_w) = kernel.dims();
    if target_d > source_d || target_h > source_h || target_w > source_w {
        return Err(Error::DimensionMismatch);
    }

    Kernel3D::new(fit_to_dims(kernel.as_array(), dims)?)
}

/// Reverse both axes of a 2D kernel.
///
/// With periodic boundaries and odd sizes, the flipped kernel gives the
/// adjoint convolution. Reversing an even axis moves the origin by one pixel.
///
/// # Errors
///
/// Returns an error when the source kernel is invalid.
pub fn flip(kernel: &Kernel2D) -> Result<Kernel2D> {
    validate(kernel)?;
    let (height, width) = kernel.dims();
    let mut flipped = Array2::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            flipped[[height - 1 - y, width - 1 - x]] = kernel.as_array()[[y, x]];
        }
    }
    Kernel2D::new(flipped)
}

/// Reverse depth, height, and width axes of a 3D kernel.
///
/// As in [`flip`], reversing an even axis moves the origin by one pixel.
///
/// # Errors
///
/// Returns an error when the source kernel is invalid.
pub fn flip_3d(kernel: &Kernel3D) -> Result<Kernel3D> {
    validate_3d(kernel)?;
    let (depth, height, width) = kernel.dims();
    let mut flipped = Array3::zeros((depth, height, width));
    for d in 0..depth {
        for y in 0..height {
            for x in 0..width {
                flipped[[depth - 1 - d, height - 1 - y, width - 1 - x]] =
                    kernel.as_array()[[d, y, x]];
            }
        }
    }
    Kernel3D::new(flipped)
}

/// Validate that a 2D kernel is finite and has nonzero sum.
///
/// The sum is compared with the total magnitude, so the units do not matter.
///
/// # Errors
///
/// Returns an error if the samples cancel or would lose unit gain when normalized.
pub fn validate(kernel: &Kernel2D) -> Result<()> {
    normalization_divisor(kernel.as_array().as_slice().ok_or(Error::InvalidPsf)?).map(|_| ())
}

/// Validate that a 3D kernel is finite and has nonzero sum.
///
/// The sum is compared with the total magnitude, so the units do not matter.
///
/// # Errors
///
/// Returns an error if the samples cancel or would lose unit gain when normalized.
pub fn validate_3d(kernel: &Kernel3D) -> Result<()> {
    normalization_divisor(kernel.as_array().as_slice().ok_or(Error::InvalidPsf)?).map(|_| ())
}

/// Build a 2D support mask from a fraction of maximum absolute value.
///
/// A sample is included when `abs(sample) >= max_abs * threshold`.
///
/// # Errors
///
/// Returns an error when the kernel is invalid or `threshold` is negative or
/// non-finite.
pub fn support_mask(kernel: &Kernel2D, threshold: f32) -> Result<Array2<bool>> {
    validate(kernel)?;
    mask(kernel.as_array(), threshold)
}

/// Build a 3D support mask from a fraction of maximum absolute value.
///
/// A sample is included when `abs(sample) >= max_abs * threshold`.
///
/// # Errors
///
/// Returns an error when the kernel is invalid or `threshold` is negative or
/// non-finite.
pub fn support_mask_3d(kernel: &Kernel3D, threshold: f32) -> Result<Array3<bool>> {
    validate_3d(kernel)?;
    mask(kernel.as_array(), threshold)
}

/// Compare in double precision so a positive cutoff cannot round to zero.
fn mask<D: Dimension>(input: &Array<f32, D>, threshold: f32) -> Result<Array<bool, D>> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(Error::InvalidParameter);
    }
    let peak = input
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f32, f32::max);
    let cutoff = f64::from(peak) * f64::from(threshold);
    Ok(input.mapv(|value| f64::from(value.abs()) >= cutoff))
}

/// Locate the strongest pixel, preferring the origin on ties.
fn center_array_2d(input: &Array2<f32>) -> Result<Array2<f32>> {
    let (height, width) = input.dim();
    if height == 0 || width == 0 {
        return Err(Error::InvalidParameter);
    }

    let mut max_y = height / 2;
    let mut max_x = width / 2;
    let mut max_value = input[[max_y, max_x]].abs();

    for ((y, x), value) in input.indexed_iter() {
        let magnitude = value.abs();
        if magnitude > max_value {
            max_value = magnitude;
            max_y = y;
            max_x = x;
        }
    }

    let target_y = height / 2;
    let target_x = width / 2;
    let shift_y = to_isize(target_y)? - to_isize(max_y)?;
    let shift_x = to_isize(target_x)? - to_isize(max_x)?;

    circular_shift_2d(input, shift_y, shift_x)
}

/// Locate the strongest voxel, preferring the origin on ties.
fn center_array_3d(input: &Array3<f32>) -> Result<Array3<f32>> {
    let (depth, height, width) = input.dim();
    if depth == 0 || height == 0 || width == 0 {
        return Err(Error::InvalidParameter);
    }

    let mut max_d = depth / 2;
    let mut max_y = height / 2;
    let mut max_x = width / 2;
    let mut max_value = input[[max_d, max_y, max_x]].abs();

    for ((d, y, x), value) in input.indexed_iter() {
        let magnitude = value.abs();
        if magnitude > max_value {
            max_value = magnitude;
            max_d = d;
            max_y = y;
            max_x = x;
        }
    }

    let target_d = depth / 2;
    let target_y = height / 2;
    let target_x = width / 2;
    let shift_d = to_isize(target_d)? - to_isize(max_d)?;
    let shift_y = to_isize(target_y)? - to_isize(max_y)?;
    let shift_x = to_isize(target_x)? - to_isize(max_x)?;

    circular_shift_3d(input, shift_d, shift_y, shift_x)
}

/// Translate both axes, wrapping samples across the edges.
fn circular_shift_2d(input: &Array2<f32>, shift_y: isize, shift_x: isize) -> Result<Array2<f32>> {
    let (height, width) = input.dim();
    if height == 0 || width == 0 {
        return Err(Error::InvalidParameter);
    }

    let height_isize = to_isize(height)?;
    let width_isize = to_isize(width)?;
    let mut shifted = Array2::zeros((height, width));
    for y in 0..height {
        let y_isize = to_isize(y)?;
        for x in 0..width {
            let x_isize = to_isize(x)?;
            let ny = (y_isize + shift_y).rem_euclid(height_isize);
            let nx = (x_isize + shift_x).rem_euclid(width_isize);
            shifted[[to_usize(ny)?, to_usize(nx)?]] = input[[y, x]];
        }
    }
    Ok(shifted)
}

/// Translate all axes, wrapping samples across the faces of the volume.
fn circular_shift_3d(
    input: &Array3<f32>,
    shift_d: isize,
    shift_y: isize,
    shift_x: isize,
) -> Result<Array3<f32>> {
    let (depth, height, width) = input.dim();
    if depth == 0 || height == 0 || width == 0 {
        return Err(Error::InvalidParameter);
    }

    let depth_isize = to_isize(depth)?;
    let height_isize = to_isize(height)?;
    let width_isize = to_isize(width)?;
    let mut shifted = Array3::zeros((depth, height, width));
    for d in 0..depth {
        let d_isize = to_isize(d)?;
        for y in 0..height {
            let y_isize = to_isize(y)?;
            for x in 0..width {
                let x_isize = to_isize(x)?;
                let nd = (d_isize + shift_d).rem_euclid(depth_isize);
                let ny = (y_isize + shift_y).rem_euclid(height_isize);
                let nx = (x_isize + shift_x).rem_euclid(width_isize);
                shifted[[to_usize(nd)?, to_usize(ny)?, to_usize(nx)?]] = input[[d, y, x]];
            }
        }
    }
    Ok(shifted)
}

/// Check that a coordinate fits in a signed displacement.
fn to_isize(value: usize) -> Result<isize> {
    isize::try_from(value).map_err(|_| Error::DimensionMismatch)
}

/// Recover an array index after periodic wrapping.
fn to_usize(value: isize) -> Result<usize> {
    usize::try_from(value).map_err(|_| Error::DimensionMismatch)
}

/// Copy a kernel into new dimensions, cropping or padding around its origin.
pub(crate) fn fit_to_dims<D: Dimension>(
    input: &Array<f32, D>,
    dims: impl IntoDimension<Dim = D>,
) -> Result<Array<f32, D>> {
    let dims = dims.into_dimension();
    dims3(dims.slice()).map_err(|_| Error::InvalidParameter)?;
    if input.is_empty() {
        return Err(Error::InvalidParameter);
    }
    let mut output = Array::zeros(dims);
    let mut source = input.view();
    let mut target = output.view_mut();
    for axis in 0..input.ndim() {
        let from = source.shape()[axis];
        let to = target.shape()[axis];
        let count = from.min(to);
        // Subtract the two origins independently on each axis. Halving
        // the size difference would round the wrong way for odd to even.
        let start = (from / 2).saturating_sub(to / 2);
        let offset = (to / 2).saturating_sub(from / 2);
        source.slice_axis_inplace(Axis(axis), Slice::from(start..start + count));
        target.slice_axis_inplace(Axis(axis), Slice::from(offset..offset + count));
    }
    target.assign(&source);
    Ok(output)
}
