//! Basic analytic PSF generators.
//!
//! Use this module for common 2D and 3D kernels such as [`gaussian2d`],
//! [`motion_linear`], and [`disk`].
//!
//! Kernels use the [PSF origin](crate::psf) at `len / 2` on each axis.
//! Angles are measured from the `+x` axis toward the `+y` axis. Rows are numbered
//! from the top, so positive angles turn clockwise on screen.

use ndarray::{Array, Array2, Array3, Dimension};

use super::{offset, validate_dims_2d, validate_dims_3d};
use crate::core::ops::compensated_sum;
use crate::core::validate::positive;
use crate::{Error, Kernel2D, Kernel3D, Result};

/// Build a 2D impulse PSF with one sample at the center.
///
/// `dims` is `(height, width)`.
///
/// # Errors
///
/// Returns an error for empty dimensions or an unrepresentable grid size.
pub fn delta2d(dims: (usize, usize)) -> Result<Kernel2D> {
    let (height, width) = dims;
    validate_dims_2d(dims)?;

    let mut kernel = Array2::zeros((height, width));
    kernel[[height / 2, width / 2]] = 1.0;
    Kernel2D::new(kernel)
}

/// Build a 3D impulse PSF with one sample at the center.
///
/// `dims` is `(depth, height, width)`.
///
/// # Errors
///
/// Returns an error for empty dimensions or an unrepresentable grid size.
pub fn delta3d(dims: (usize, usize, usize)) -> Result<Kernel3D> {
    let (depth, height, width) = dims;
    validate_dims_3d(dims)?;

    let mut kernel = Array3::zeros((depth, height, width));
    kernel[[depth / 2, height / 2, width / 2]] = 1.0;
    Kernel3D::new(kernel)
}

/// Build a normalized 2D Gaussian PSF.
///
/// `dims` is `(height, width)` and `sigma` is in pixels.
///
/// # Errors
///
/// Returns an error for empty dimensions, non-positive or non-finite `sigma`,
/// non-finite samples, or a kernel that cannot be normalized.
pub fn gaussian2d(dims: (usize, usize), sigma: f32) -> Result<Kernel2D> {
    let (height, width) = dims;
    validate_dims_2d(dims)?;
    positive(sigma)?;

    let sigma2 = f64::from(sigma).powi(2);
    let profile = Array2::from_shape_fn(dims, |(y, x)| {
        let dx = offset(x, width);
        let dy = offset(y, height);
        (-0.5 * (dx * dx + dy * dy) / sigma2).exp()
    });
    Kernel2D::new(unit_profile(profile)?)
}

/// Build a normalized 3D Gaussian PSF.
///
/// `dims` is `(depth, height, width)` and `sigma` is in pixels.
///
/// # Errors
///
/// Returns an error for empty dimensions, non-positive or non-finite `sigma`,
/// non-finite samples, or a kernel that cannot be normalized.
pub fn gaussian3d(dims: (usize, usize, usize), sigma: f32) -> Result<Kernel3D> {
    let (depth, height, width) = dims;
    validate_dims_3d(dims)?;
    positive(sigma)?;

    let sigma2 = f64::from(sigma).powi(2);
    let profile = Array3::from_shape_fn(dims, |(z, y, x)| {
        let dx = offset(x, width);
        let dy = offset(y, height);
        let dz = offset(z, depth);
        (-0.5 * (dx * dx + dy * dy + dz * dz) / sigma2).exp()
    });
    Kernel3D::new(unit_profile(profile)?)
}

/// Build a normalized linear-motion PSF.
///
/// `length` is in pixels. `angle_deg` is measured in degrees from the `+x` axis
/// toward the `+y` axis, which is clockwise on screen.
/// The output side length is the next odd size that can contain the line.
///
/// # Errors
///
/// Returns an error for non-positive length, non-finite parameters, non-finite
/// samples, or a kernel that cannot be normalized.
pub fn motion_linear(length: f32, angle_deg: f32) -> Result<Kernel2D> {
    motion_profile(length, angle_deg, None)
}

/// Limit the natural square to the requested support before allocation.
/// A long motion blur can be fitted on a single row.
pub(crate) fn motion_profile(
    length: f32,
    angle_deg: f32,
    limit: Option<(usize, usize)>,
) -> Result<Kernel2D> {
    positive(length)?;
    if !angle_deg.is_finite() {
        return Err(Error::InvalidParameter);
    }

    let dims = bounded_support(odd_size_from_length(length)?, limit)?;
    let (dir_x, dir_y) = direction(angle_deg);
    let half = (f64::from(length) - 1.0).max(0.0) * 0.5;
    let profile = Array2::from_shape_fn(dims, |(y, x)| {
        let px = offset(x, dims.1);
        let py = offset(y, dims.0);
        // Perpendicular distance to the line, plus any distance past its ends.
        let across = px * dir_y - py * dir_x;
        let past = ((px * dir_x + py * dir_y).abs() - half).max(0.0);
        let distance = (across * across + past * past).sqrt();
        (1.0 - distance).max(0.0)
    });
    Kernel2D::new(unit_profile(profile)?)
}

/// Crop each axis about its discrete origin, leaving shorter axes for padding.
fn bounded_support(side: usize, limit: Option<(usize, usize)>) -> Result<(usize, usize)> {
    let (height, width) = limit.unwrap_or((side, side));
    let dims = (height.min(side), width.min(side));
    validate_dims_2d(dims)?;
    Ok(dims)
}

/// Build a normalized circular disk PSF.
///
/// `radius` is in pixels.
///
/// # Errors
///
/// Returns an error for non-positive or non-finite `radius`, non-finite samples,
/// or a kernel that cannot be normalized.
pub fn disk(radius: f32) -> Result<Kernel2D> {
    pillbox(radius)
}

/// Build a normalized binary pillbox PSF.
///
/// `radius` is in pixels and the output side length is odd.
///
/// # Errors
///
/// Returns an error for non-positive or non-finite `radius`, non-finite samples,
/// or a kernel that cannot be normalized.
pub fn pillbox(radius: f32) -> Result<Kernel2D> {
    let kernel = binary_disk(radius)?;
    normalize_kernel2d(kernel)
}

/// Build a normalized antialiased defocus disk PSF.
///
/// `radius` is in pixels and each output pixel is sampled on an `8 x 8` grid.
///
/// # Errors
///
/// Returns an error for non-positive or non-finite `radius`, non-finite samples,
/// or a kernel that cannot be normalized.
pub fn defocus(radius: f32) -> Result<Kernel2D> {
    defocus_profile(radius, None)
}

/// Sample only the part of an antialiased disk that will be retained.
pub(crate) fn defocus_profile(radius: f32, limit: Option<(usize, usize)>) -> Result<Kernel2D> {
    positive(radius)?;
    let (height, width) = bounded_support(odd_size_from_radius(radius)?, limit)?;
    let samples = 8_usize;
    let sample_scale = samples as f64;
    let radius2 = f64::from(radius).powi(2);
    let mut kernel = Array2::zeros((height, width));

    for y in 0..height {
        for x in 0..width {
            let mut inside = 0_usize;
            for sy in 0..samples {
                let oy = ((sy as f64) + 0.5) / sample_scale - 0.5;
                let py = offset(y, height) + oy;
                for sx in 0..samples {
                    let ox = ((sx as f64) + 0.5) / sample_scale - 0.5;
                    let px = offset(x, width) + ox;
                    if px * px + py * py <= radius2 {
                        inside += 1;
                    }
                }
            }
            kernel[[y, x]] = (inside as f32) / ((samples * samples) as f32);
        }
    }

    // A disk smaller than a subpixel can miss all grid points.
    if kernel.iter().all(|value| *value <= 0.0) {
        kernel[[height / 2, width / 2]] = 1.0;
    }

    normalize_kernel2d(kernel)
}

/// Build a normalized 2D box PSF.
///
/// On an even axis, the mean displacement is negative half a pixel.
///
/// `dims` is `(height, width)`.
///
/// # Errors
///
/// Returns an error for empty dimensions or an unrepresentable grid size.
pub fn box2d(dims: (usize, usize)) -> Result<Kernel2D> {
    let (height, width) = dims;
    validate_dims_2d(dims)?;
    let kernel = Array2::ones((height, width));
    normalize_kernel2d(kernel)
}

/// Build a normalized 3D box PSF.
///
/// On an even axis, the mean displacement is negative half a voxel.
///
/// `dims` is `(depth, height, width)`.
///
/// # Errors
///
/// Returns an error for empty dimensions or an unrepresentable grid size.
pub fn box3d(dims: (usize, usize, usize)) -> Result<Kernel3D> {
    let (depth, height, width) = dims;
    validate_dims_3d(dims)?;
    let kernel = Array3::ones((depth, height, width));
    normalize_kernel3d(kernel)
}

/// Build a normalized anisotropic Gaussian PSF.
///
/// `dims` is `(height, width)`, sigmas are in pixels, and `angle_deg` is the
/// major-axis angle in degrees, clockwise on screen.
///
/// # Errors
///
/// Returns an error for empty dimensions, non-positive or non-finite sigmas,
/// non-finite angles, non-finite samples, or a kernel that cannot be normalized.
pub fn oriented_gaussian(
    dims: (usize, usize),
    sigma_major: f32,
    sigma_minor: f32,
    angle_deg: f32,
) -> Result<Kernel2D> {
    let (height, width) = dims;
    validate_dims_2d(dims)?;
    positive(sigma_major)?;
    positive(sigma_minor)?;
    if !angle_deg.is_finite() {
        return Err(Error::InvalidParameter);
    }

    let (cos_t, sin_t) = direction(angle_deg);
    let major2 = f64::from(sigma_major).powi(2);
    let minor2 = f64::from(sigma_minor).powi(2);
    let profile = Array2::from_shape_fn(dims, |(y, x)| {
        let dx = offset(x, width);
        let dy = offset(y, height);
        let xr = cos_t * dx + sin_t * dy;
        let yr = -sin_t * dx + cos_t * dy;
        (-0.5 * (xr * xr / major2 + yr * yr / minor2)).exp()
    });
    Kernel2D::new(unit_profile(profile)?)
}

/// Normalize a nonnegative analytic profile before rounding its samples.
/// Measured PSFs can be signed and use the cancellation checks on `Kernel2D`
/// and `Kernel3D` instead.
pub(super) fn unit_profile<D: Dimension>(profile: Array<f64, D>) -> Result<Array<f32, D>> {
    if profile.iter().any(|&v| v < 0.0 || !v.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    let sum = compensated_sum(profile.iter().copied());
    if sum == 0.0 || !sum.is_finite() {
        return Err(Error::InvalidPsf);
    }
    Ok(profile.mapv(|v| (v / sum) as f32))
}

/// Normalize exact pixel counts and binary masks in two dimensions.
fn normalize_kernel2d(kernel: Array2<f32>) -> Result<Kernel2D> {
    let mut kernel = Kernel2D::new(kernel)?;
    kernel.normalize()?;
    Ok(kernel)
}

/// Normalize a uniform volume with the shared kernel checks.
fn normalize_kernel3d(kernel: Array3<f32>) -> Result<Kernel3D> {
    let mut kernel = Kernel3D::new(kernel)?;
    kernel.normalize()?;
    Ok(kernel)
}

/// Include each pixel whose center is inside the disk.
fn binary_disk(radius: f32) -> Result<Array2<f32>> {
    positive(radius)?;
    let side = odd_size_from_radius(radius)?;
    validate_dims_2d((side, side))?;
    let radius2 = f64::from(radius).powi(2);

    let mut kernel = Array2::zeros((side, side));
    for y in 0..side {
        let dy = offset(y, side);
        for x in 0..side {
            let dx = offset(x, side);
            if dx * dx + dy * dy <= radius2 {
                kernel[[y, x]] = 1.0;
            }
        }
    }

    Ok(kernel)
}

/// Round a positive motion length up to a centered support.
fn odd_size_from_length(length: f32) -> Result<usize> {
    odd_size(length.ceil() as usize)
}

/// Allow a full radius on both sides of the origin.
fn odd_size_from_radius(radius: f32) -> Result<usize> {
    let r = radius.ceil() as usize;
    let diameter = r
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .ok_or(Error::InvalidParameter)?;
    odd_size(diameter)
}

/// Round up to an odd, addressable side. Validate the full allocation
/// after any crop, since the requested support can be a single row.
fn odd_size(value: usize) -> Result<usize> {
    if value == 0 {
        return Err(Error::InvalidParameter);
    }
    let side = value
        .checked_add(1 - value % 2)
        .ok_or(Error::InvalidParameter)?;
    validate_dims_2d((1, side))?;
    Ok(side)
}

/// Unit vector along a line, with exact axes and equal diagonal components.
/// Even tiny angular errors matter when a Gaussian is much thinner than a pixel.
pub(super) fn direction(angle_deg: f32) -> (f64, f64) {
    let angle = f64::from(angle_deg) % 180.0;
    if angle.abs() == 90.0 {
        return (0.0, angle.signum());
    }
    if angle.abs() == 45.0 || angle.abs() == 135.0 {
        let d = std::f64::consts::FRAC_1_SQRT_2;
        return (if angle.abs() == 45.0 { d } else { -d }, d.copysign(angle));
    }
    let (sin, cos) = angle.to_radians().sin_cos();
    (cos, sin)
}
