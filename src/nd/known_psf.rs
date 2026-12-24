//! Known-PSF deconvolution of 2D images.
//!
//! Both arrays use `(height, width)` order. Explicit padding and custom
//! regularization kernels or transfers must be two-dimensional.
//!
//! Use an [`NdSample`] type for both inputs. Richardson-Lucy and the
//! maximum-likelihood methods require a nonnegative PSF and treat negative
//! observations as zero. [`Mrnsd`] and [`Wpl`] also require nonnegative taps.

use ndarray::Array2;

use super::convert::{NdSample, filter, restore};
use crate::algorithms;
use crate::iterative::{
    Ictm, Landweber, RichardsonLucy, RichardsonLucyTv, TikhonovMiller, VanCittert,
};
use crate::optimization::{Bvls, Cgls, Cmle, Fista, Gmle, Hybr, Ista, Mrnsd, Nnls, Qmle, Wpl};
use crate::spectral::{
    RegularizedInverseFilter, TikhonovInverseFilter, UnsupervisedWiener, Wiener,
};
use crate::{Result, SolveReport};

/// Restore a 2D array with Wiener filtering and default settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, or non-finite
/// restored values.
pub fn wiener<T: NdSample>(image: &Array2<T>, psf: &Array2<T>) -> Result<Array2<T>> {
    wiener_with(image, psf, &Wiener::new())
}

/// Restore a 2D array with Wiener filtering and explicit settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn wiener_with<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
    config: &Wiener,
) -> Result<Array2<T>> {
    filter(image, psf, |data, taps| {
        algorithms::wiener_array(data, taps, config)
    })
}

/// Estimate noise and signal spectra and restore a 2D array with Wiener filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, or non-finite
/// restored values.
pub fn unsupervised_wiener<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
) -> Result<(Array2<T>, SolveReport)> {
    unsupervised_wiener_with(image, psf, &UnsupervisedWiener::new())
}

/// Estimate noise and signal spectra and restore a 2D array with explicit settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn unsupervised_wiener_with<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
    config: &UnsupervisedWiener,
) -> Result<(Array2<T>, SolveReport)> {
    restore(image, psf, |data, taps| {
        algorithms::unsupervised_wiener_array(data, taps, config)
    })
}

/// Invert the blur with a Laplacian penalty and default settings.
///
/// See [`RegularizedInverseFilter`] for the default penalty weight and boundary handling.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, an invalid PSF, or
/// a result that cannot be converted to the requested sample type.
pub fn regularized_inverse_filter<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
) -> Result<Array2<T>> {
    regularized_inverse_filter_with(image, psf, &RegularizedInverseFilter::new())
}

/// Restore a 2D array with regularized inverse filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn regularized_inverse_filter_with<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
    config: &RegularizedInverseFilter<'_>,
) -> Result<Array2<T>> {
    filter(image, psf, |data, taps| {
        algorithms::regularized_inverse_array(data, taps, config)
    })
}

/// Invert the blur with an intensity penalty and default settings.
///
/// See [`TikhonovInverseFilter`] for the default penalty weight and boundary handling.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, an invalid PSF, or
/// a result that cannot be converted to the requested sample type.
pub fn tikhonov_inverse_filter<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
) -> Result<Array2<T>> {
    tikhonov_inverse_filter_with(image, psf, &TikhonovInverseFilter::new())
}

/// Restore a 2D array with closed-form Tikhonov inverse filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn tikhonov_inverse_filter_with<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
    config: &TikhonovInverseFilter,
) -> Result<Array2<T>> {
    regularized_inverse_filter_with(image, psf, &config.as_regularized())
}

/// Restore a 2D array with damped Richardson-Lucy updates.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid or signed PSFs,
/// failed sample conversion, or non-finite updates.
pub fn damped_richardson_lucy<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
) -> Result<(Array2<T>, SolveReport)> {
    damped_richardson_lucy_with(image, psf, &RichardsonLucy::new())
}

/// Restore a 2D array using the configured damping threshold or `0.1` if absent.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid or signed PSFs,
/// invalid settings, failed sample conversion, or non-finite updates.
pub fn damped_richardson_lucy_with<T: NdSample>(
    image: &Array2<T>,
    psf: &Array2<T>,
    config: &RichardsonLucy,
) -> Result<(Array2<T>, SolveReport)> {
    restore(image, psf, |data, taps| {
        algorithms::run_array(data, taps, &config.damped())
    })
}

iterative_solvers!(Array2, image);
