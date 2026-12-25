//! Checked conversion at the boundary of the array solvers.

use std::borrow::Cow;

use ndarray::{Array, Dimension};

use crate::core::grid::dims3;
use crate::{Error, Result, SolveReport};

/// Dispatch on the sample type without adding array methods to `NdSample`.
mod sealed {
    use super::{Array, Cow, Dimension, Error, NdSample, Result, convert};

    /// Only the supported floating-point types may supply solver samples.
    pub trait Sealed: Copy {
        /// Select the array conversions for this sample type.
        type NdStorage: Storage<Self>;
    }

    /// Reuse single-precision arrays and convert other types in logical order.
    pub trait Storage<T: Copy> {
        /// Prepare the observation or kernel for the solver.
        fn input<D: Dimension>(input: &Array<T, D>) -> Result<Cow<'_, Array<f32, D>>>;
        /// Return the restored samples in the original type.
        fn output<D: Dimension>(input: Array<f32, D>) -> Result<Array<T, D>>
        where
            T: NdSample,
        {
            convert(&input, T::from_f32)
        }
    }

    /// The solver accepts strided observations and returns a finite, owned array.
    pub struct Single;

    impl Storage<f32> for Single {
        fn input<D: Dimension>(input: &Array<f32, D>) -> Result<Cow<'_, Array<f32, D>>> {
            if input.iter().any(|value| !value.is_finite()) {
                return Err(Error::NonFiniteInput);
            }
            Ok(Cow::Borrowed(input))
        }

        fn output<D: Dimension>(input: Array<f32, D>) -> Result<Array<f32, D>> {
            Ok(input)
        }
    }

    /// Other sample widths require checked conversion in both directions.
    pub struct Converted;

    impl Storage<f64> for Converted {
        fn input<D: Dimension>(input: &Array<f64, D>) -> Result<Cow<'_, Array<f32, D>>> {
            let mut has_normal = false;
            let mut underflow = false;
            let output = convert(input, |value| {
                let rounded = value.to_f32()?;
                has_normal |= rounded.is_normal();
                underflow |= rounded == 0.0 && value != 0.0;
                Ok(rounded)
            })?;
            // A Gaussian tail can round to zero. If even the peak is zero or
            // subnormal, losing samples can erase a significant part of the data.
            if underflow && !has_normal {
                return Err(Error::NonFiniteInput);
            }
            Ok(Cow::Owned(output))
        }
    }

    #[cfg(feature = "f16")]
    impl Storage<half::f16> for Converted {
        fn input<D: Dimension>(input: &Array<half::f16, D>) -> Result<Cow<'_, Array<f32, D>>> {
            convert(input, NdSample::to_f32).map(Cow::Owned)
        }
    }

    impl Sealed for f32 {
        type NdStorage = Single;
    }

    impl Sealed for f64 {
        type NdStorage = Converted;
    }

    #[cfg(feature = "f16")]
    impl Sealed for half::f16 {
        type NdStorage = Converted;
    }
}

use sealed::Storage;

/// Scalar type accepted by the ndarray convenience APIs.
///
/// Both `f32` and `f64` are supported. Enable the `f16` feature for `half::f16`.
/// The image and PSF are rounded to `f32` before restoration. The result has
/// the same sample type as the input, with at most `f32` precision. This trait
/// is sealed.
///
/// A nonzero `f64` may round to zero if another sample in the same array
/// rounds to a magnitude of at least [`f32::MIN_POSITIVE`]. Otherwise, losing
/// a nonzero sample returns [`Error::NonFiniteInput`].
pub trait NdSample: Copy + sealed::Sealed {
    /// Convert a sample into the crate's `f32` compute path. A tiny `f64`
    /// can round to zero. The array solvers check for this across each input.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] when the sample is `NaN`, infinite, or
    /// larger in magnitude than `f32::MAX`.
    fn to_f32(self) -> Result<f32>;

    /// Convert a finite `f32` solver output back into the sample type.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonFiniteInput`] when `value` is `NaN`, infinite, or
    /// cannot be represented as a finite sample.
    fn from_f32(value: f32) -> Result<Self>;
}

/// Reject non-finite input or an overflowing conversion.
fn finite(value: f32) -> Result<f32> {
    if !value.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(value)
}

impl NdSample for f32 {
    fn to_f32(self) -> Result<f32> {
        finite(self)
    }

    fn from_f32(value: f32) -> Result<Self> {
        finite(value)
    }
}

impl NdSample for f64 {
    fn to_f32(self) -> Result<f32> {
        if self.abs() > f64::from(f32::MAX) {
            return Err(Error::NonFiniteInput);
        }
        finite(self as f32)
    }

    fn from_f32(value: f32) -> Result<Self> {
        finite(value).map(Self::from)
    }
}

#[cfg(feature = "f16")]
impl NdSample for half::f16 {
    fn to_f32(self) -> Result<f32> {
        finite(Self::to_f32(self))
    }

    fn from_f32(value: f32) -> Result<Self> {
        let converted = Self::from_f32(finite(value)?);
        finite(converted.to_f32())?;
        Ok(converted)
    }
}

/// Convert elements in logical order, even for transposed or reversed axes.
fn convert<T: Copy, U, D: Dimension>(
    input: &Array<T, D>,
    mut sample: impl FnMut(T) -> Result<U>,
) -> Result<Array<U, D>> {
    let mut values = Vec::with_capacity(input.len());
    for &value in input {
        values.push(sample(value)?);
    }
    Array::from_shape_vec(input.raw_dim(), values).map_err(|_| Error::DimensionMismatch)
}

/// Check shape and samples before allocating solver buffers.
pub(super) fn array_to_f32<T: NdSample, D: Dimension>(
    input: &Array<T, D>,
) -> Result<Cow<'_, Array<f32, D>>> {
    dims3(input.shape())?;
    T::NdStorage::input(input)
}

/// Preserve the solver's allocation for single-precision output.
pub(super) fn array_from_f32<T: NdSample, D: Dimension>(
    input: Array<f32, D>,
) -> Result<Array<T, D>> {
    T::NdStorage::output(input)
}

/// Keep the existing volume API's distinct error for an empty kernel.
fn kernel<T: NdSample, D: Dimension>(psf: &Array<T, D>) -> Result<Cow<'_, Array<f32, D>>> {
    if psf.ndim() == 3 && psf.is_empty() {
        return Err(Error::InvalidPsf);
    }
    let kernel = array_to_f32(psf)?;
    // Spectral filters require contiguous PSF taps.
    if !kernel.is_standard_layout() {
        return Ok(Cow::Owned(kernel.as_standard_layout().into_owned()));
    }
    Ok(kernel)
}

/// Convert once per input and forward the original solver diagnostics.
pub(super) fn restore<T: NdSample, D: Dimension>(
    image: &Array<T, D>,
    psf: &Array<T, D>,
    run: impl FnOnce(&Array<f32, D>, &Array<f32, D>) -> Result<(Array<f32, D>, SolveReport)>,
) -> Result<(Array<T, D>, SolveReport)> {
    let (restored, report) = run(array_to_f32(image)?.as_ref(), kernel(psf)?.as_ref())?;
    Ok((array_from_f32(restored)?, report))
}

/// Apply a spectral filter that returns only the restored array.
pub(super) fn filter<T: NdSample, D: Dimension>(
    image: &Array<T, D>,
    psf: &Array<T, D>,
    run: impl FnOnce(&Array<f32, D>, &Array<f32, D>) -> Result<Array<f32, D>>,
) -> Result<Array<T, D>> {
    let restored = run(array_to_f32(image)?.as_ref(), kernel(psf)?.as_ref())?;
    array_from_f32(restored)
}
