//! Synthetic blur and degradation helpers.
//!
//! Use [`blur`] and [`blur_3d`] to apply spatial PSFs, or [`blur_otf`] and
//! [`blur_otf_3d`] when the transfer function is already available.
//!
//! Spatial blur uses the [PSF origin](crate::psf) and preserves the supplied
//! gain. A PSF with sum `2` doubles the mean of a periodic image. To preserve
//! mean brightness, use [`Kernel2D::normalized`] or [`Transfer2D::with_unit_dc`]
//! and their 3D counterparts.
//!
//! OTF blur is periodic. For a transfer without conjugate symmetry, the
//! output is the real part of the inverse transform of the filtered spectrum.

use ndarray::{Array, Array2, Array3, Dimension};

use crate::core::conv::Convolution;
use crate::core::fft::filter_real;
use crate::core::grid::dims3;
use crate::core::validate::{from_buffer, to_buffer};
use crate::otf::{Transfer2D, Transfer3D};
use crate::psf::support::{validate, validate_3d};
use crate::psf::{Kernel2D, Kernel3D};
use crate::simulate::noise::{add_gaussian_noise, add_poisson_noise, add_readout_noise};
use crate::{Boundary, Error, Result};

/// Blur a 2D image with a spatial PSF and periodic boundaries.
///
/// `input` uses `(height, width)` order. The image wraps around at its borders,
/// as if tiled. Use [`blur_with`] for other border models.
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, `psf` is invalid, or
/// the blurred values are non-finite.
pub fn blur(input: &Array2<f32>, psf: &Kernel2D) -> Result<Array2<f32>> {
    blur_with(input, psf, Boundary::Periodic)
}

/// Blur a 2D image and choose what lies beyond its borders.
///
/// The PSF may extend beyond the frame. The boundary rule applies on each axis.
/// For a realistic photograph, blur a larger scene and crop it afterwards.
///
/// # Examples
///
/// A tap one pixel to the right of the origin shifts the row to the right.
///
/// ```
/// use deconvolution::{Boundary, Kernel2D, simulate::blur::{blur, blur_with}};
/// use ndarray::array;
///
/// let row = array![[1., 2., 3.]];
/// let psf = Kernel2D::new(array![[0., 0., 1.]])?;
/// assert_eq!(blur(&row, &psf)?, array![[3., 1., 2.]]);
/// assert_eq!(blur_with(&row, &psf, Boundary::Zero)?, array![[0., 1., 2.]]);
/// # Ok::<(), deconvolution::Error>(())
/// ```
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, `psf` is invalid, or
/// the blurred values are non-finite.
pub fn blur_with(input: &Array2<f32>, psf: &Kernel2D, boundary: Boundary) -> Result<Array2<f32>> {
    validate(psf)?;
    convolve(input, psf.as_array(), boundary)
}

/// Blur a 2D image with a precomputed OTF.
///
/// `input.dim()` must match `otf.dims()`.
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, dimensions do not
/// match, `otf` contains non-finite values, or FFT processing fails.
pub fn blur_otf(input: &Array2<f32>, otf: &Transfer2D) -> Result<Array2<f32>> {
    filter_real(input, otf.as_array())
}

/// Blur a 3D volume with a spatial PSF and periodic boundaries.
///
/// `input` uses `(depth, height, width)` order. The volume wraps around at its
/// borders. Use [`blur_3d_with`] for other border models.
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, `psf` is invalid, or
/// the blurred values are non-finite.
pub fn blur_3d(input: &Array3<f32>, psf: &Kernel3D) -> Result<Array3<f32>> {
    blur_3d_with(input, psf, Boundary::Periodic)
}

/// Blur a 3D volume and choose what lies beyond its borders.
///
/// The PSF may extend beyond the volume. The boundary rule applies on each axis.
///
/// # Examples
///
/// ```
/// use deconvolution::{Boundary, Kernel3D, simulate::blur::blur_3d_with};
/// use ndarray::array;
///
/// let volume = array![[[1.]], [[2.]], [[3.]]];
/// let psf = Kernel3D::new(array![[[1.]], [[0.]]])?;
/// let blurred = blur_3d_with(&volume, &psf, Boundary::Replicate)?;
/// assert_eq!(blurred, array![[[2.]], [[3.]], [[3.]]]);
/// # Ok::<(), deconvolution::Error>(())
/// ```
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, `psf` is invalid, or
/// the blurred values are non-finite.
pub fn blur_3d_with(
    input: &Array3<f32>,
    psf: &Kernel3D,
    boundary: Boundary,
) -> Result<Array3<f32>> {
    validate_3d(psf)?;
    convolve(input, psf.as_array(), boundary)
}

/// Blur a 3D volume with a precomputed OTF.
///
/// `input.dim()` must match `otf.dims()` in `(depth, height, width)` order.
///
/// # Errors
///
/// Returns an error when `input` is empty or non-finite, dimensions do not
/// match, `otf` contains non-finite values, or FFT processing fails.
pub fn blur_otf_3d(input: &Array3<f32>, otf: &Transfer3D) -> Result<Array3<f32>> {
    filter_real(input, otf.as_array())
}

/// Blur an image and add optional reproducible noise sources.
///
/// Gaussian and readout `sigma` values are additive intensity standard
/// deviations. `poisson_peak` scales normalized intensity into photon counts.
/// Each enabled noise source receives a deterministic seed derived from `seed`.
///
/// # Errors
///
/// Returns an error when the blur inputs are invalid, a noise parameter is
/// invalid, or any generated degraded value is non-finite.
pub fn degrade(
    input: &Array2<f32>,
    psf: &Kernel2D,
    gaussian_sigma: Option<f32>,
    poisson_peak: Option<f32>,
    readout_sigma: Option<f32>,
    seed: u64,
) -> Result<Array2<f32>> {
    let mut degraded = blur(input, psf)?;

    if let Some(sigma) = gaussian_sigma {
        degraded = add_gaussian_noise(&degraded, sigma, derive_seed(seed, 1))?;
    }
    if let Some(peak) = poisson_peak {
        degraded = add_poisson_noise(&degraded, peak, derive_seed(seed, 2))?;
    }
    if let Some(sigma) = readout_sigma {
        degraded = add_readout_noise(&degraded, sigma, derive_seed(seed, 3))?;
    }

    Ok(degraded)
}

/// Apply a validated PSF with its original gain on a fixed frame.
fn convolve<D: Dimension>(
    input: &Array<f32, D>,
    psf: &Array<f32, D>,
    boundary: Boundary,
) -> Result<Array<f32, D>> {
    let (values, dims) = to_buffer(input)?;
    // Kernel constructors keep taps in standard layout.
    let kernel = psf.as_slice().ok_or(Error::InvalidPsf)?;
    let operator = Convolution::new(kernel, dims3(psf.shape())?, dims, Some(boundary))?;
    from_buffer(input, operator.apply(&values))
}

/// Give each noise source a separate reproducible stream.
fn derive_seed(seed: u64, lane: u64) -> u64 {
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    seed.wrapping_add(GOLDEN.wrapping_mul(lane.saturating_add(1)))
}
