//! Known-PSF deconvolution of 3D microscopy volumes.
//!
//! Both arrays use `(depth, height, width)` order. Single-slice volumes use
//! image defaults. Explicit padding and custom regularization kernels or
//! transfers must still be three-dimensional. Richardson-Lucy weights are
//! specified per pixel and repeated on each slice.
//!
//! Use an [`NdSample`] type for both inputs. Richardson-Lucy and the
//! maximum-likelihood methods require a nonnegative PSF and treat negative
//! observations as zero. [`Mrnsd`] and [`Wpl`] also require nonnegative taps.

use ndarray::Array3;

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

/// Restore a `(depth, height, width)` volume with Wiener filtering and default settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, or non-finite
/// restored values.
pub fn wiener<T: NdSample>(volume: &Array3<T>, psf: &Array3<T>) -> Result<Array3<T>> {
    wiener_with(volume, psf, &Wiener::new())
}

/// Restore a `(depth, height, width)` volume with Wiener filtering and explicit settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn wiener_with<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
    config: &Wiener,
) -> Result<Array3<T>> {
    filter(volume, psf, |data, taps| {
        algorithms::wiener_array(data, taps, config)
    })
}

/// Estimate noise and signal spectra and restore a volume with Wiener filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, or non-finite
/// restored values.
pub fn unsupervised_wiener<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
) -> Result<(Array3<T>, SolveReport)> {
    unsupervised_wiener_with(volume, psf, &UnsupervisedWiener::new())
}

/// Estimate noise and signal spectra and restore a volume with explicit settings.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn unsupervised_wiener_with<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
    config: &UnsupervisedWiener,
) -> Result<(Array3<T>, SolveReport)> {
    restore(volume, psf, |data, taps| {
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
    volume: &Array3<T>,
    psf: &Array3<T>,
) -> Result<Array3<T>> {
    regularized_inverse_filter_with(volume, psf, &RegularizedInverseFilter::new())
}

/// Restore a `(depth, height, width)` volume with regularized inverse filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn regularized_inverse_filter_with<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
    config: &RegularizedInverseFilter<'_>,
) -> Result<Array3<T>> {
    filter(volume, psf, |data, taps| {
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
    volume: &Array3<T>,
    psf: &Array3<T>,
) -> Result<Array3<T>> {
    tikhonov_inverse_filter_with(volume, psf, &TikhonovInverseFilter::new())
}

/// Restore a `(depth, height, width)` volume with closed-form Tikhonov inverse filtering.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid PSFs, invalid
/// settings, or non-finite restored values.
pub fn tikhonov_inverse_filter_with<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
    config: &TikhonovInverseFilter,
) -> Result<Array3<T>> {
    regularized_inverse_filter_with(volume, psf, &config.as_regularized())
}

/// Restore a volume with damped Richardson-Lucy updates.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid or signed PSFs,
/// failed sample conversion, or non-finite updates.
pub fn damped_richardson_lucy<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
) -> Result<(Array3<T>, SolveReport)> {
    damped_richardson_lucy_with(volume, psf, &RichardsonLucy::new())
}

/// Restore a volume using the configured damping threshold or `0.1` if absent.
///
/// # Errors
///
/// Returns an error for empty or non-finite input, invalid or signed PSFs,
/// invalid settings, failed sample conversion, or non-finite updates.
pub fn damped_richardson_lucy_with<T: NdSample>(
    volume: &Array3<T>,
    psf: &Array3<T>,
    config: &RichardsonLucy,
) -> Result<(Array3<T>, SolveReport)> {
    restore(volume, psf, |data, taps| {
        algorithms::run_array(data, taps, &config.damped())
    })
}

iterative_solvers!(Array3, volume);
