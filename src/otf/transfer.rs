//! Finite transfer functions stored in natural FFT order.

use ndarray::{Array, Array2, Array3, Dimension};
use num_complex::{Complex32, Complex64};

use crate::core::fft::widen;
use crate::core::ops::{Accumulator, compensated_sum};
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
/// 2D optical transfer function stored as an `(height, width)` complex array.
///
/// Constructors copy data into standard layout and reject empty or non-finite
/// arrays. The dimensions should match the padded image used for spectral work.
pub struct Transfer2D {
    /// Natural FFT order with DC at `(0, 0)`.
    data: Array2<Complex32>,
}

impl Transfer2D {
    /// Build a 2D transfer from `(height, width)` complex samples.
    ///
    /// The data is copied into standard layout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] for empty arrays and
    /// [`Error::NonFiniteInput`] for non-finite real or imaginary parts.
    pub fn new(data: Array2<Complex32>) -> Result<Self> {
        validate_complex(&data)?;
        Ok(Self {
            data: data.as_standard_layout().to_owned(),
        })
    }

    /// Borrow the underlying `(height, width)` complex array.
    pub fn as_array(&self) -> &Array2<Complex32> {
        &self.data
    }

    /// Consume the transfer and return its owned complex array.
    pub fn into_inner(self) -> Array2<Complex32> {
        self.data
    }

    /// Return `(height, width)`.
    pub fn dims(&self) -> (usize, usize) {
        self.data.dim()
    }

    /// Sum all frequencies in double precision and round the result to `Complex32`.
    pub fn sum(&self) -> Complex32 {
        narrow(complex_sum(&self.data))
    }

    /// Return whether every real and imaginary part is finite.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Normalize in place to a complex sum within `1e-6` of `1 + 0i`.
    ///
    /// Samples already within tolerance are kept if another division would
    /// leave the error unchanged or increase it. To preserve the image mean,
    /// use [`Self::with_unit_dc`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the complex sum is non-finite or
    /// too close to zero relative to the samples, or rounding loses unit sum.
    pub fn normalize(&mut self) -> Result<()> {
        normalize_sum(&mut self.data)
    }

    /// Return a copy scaled so its response at zero frequency is `1`.
    ///
    /// Blurring with the result preserves mean brightness, like a PSF with unit
    /// sum. [`Self::normalize`] scales by the sum over all frequencies instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use deconvolution::{Kernel2D, otf::convert::psf2otf, simulate::blur::blur_otf};
    /// use ndarray::array;
    ///
    /// let psf = Kernel2D::new(array![[2.]])?;
    /// let image = array![[1., 3.]];
    /// let otf = psf2otf(&psf, image.dim())?;
    /// assert_eq!(blur_otf(&image, &otf)?, array![[2., 6.]]);
    /// assert_eq!(blur_otf(&image, &otf.with_unit_dc()?)?, image);
    /// # Ok::<(), deconvolution::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the DC sample is zero or a scaled
    /// component overflows `f32`.
    pub fn with_unit_dc(&self) -> Result<Self> {
        Ok(Self {
            data: scaled(&self.data, widen(self.data[[0, 0]]))?,
        })
    }

    /// Return a copy using the complex-sum tolerance of [`Self::normalize`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the complex sum is non-finite or
    /// too close to zero relative to the samples, or rounding loses unit sum.
    pub fn normalized(&self) -> Result<Self> {
        let mut transfer = self.clone();
        transfer.normalize()?;
        Ok(transfer)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// 3D optical transfer function stored as a `(depth, height, width)` complex array.
///
/// Constructors copy data into standard layout and reject empty or non-finite
/// arrays. The dimensions should match the padded volume used for spectral work.
pub struct Transfer3D {
    /// Natural FFT order with DC at `(0, 0, 0)`.
    data: Array3<Complex32>,
}

impl Transfer3D {
    /// Build a 3D transfer from `(depth, height, width)` complex samples.
    ///
    /// The data is copied into standard layout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] for empty arrays and
    /// [`Error::NonFiniteInput`] for non-finite real or imaginary parts.
    pub fn new(data: Array3<Complex32>) -> Result<Self> {
        validate_complex(&data)?;
        Ok(Self {
            data: data.as_standard_layout().to_owned(),
        })
    }

    /// Borrow the underlying `(depth, height, width)` complex array.
    pub fn as_array(&self) -> &Array3<Complex32> {
        &self.data
    }

    /// Consume the transfer and return its owned complex array.
    pub fn into_inner(self) -> Array3<Complex32> {
        self.data
    }

    /// Return `(depth, height, width)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        self.data.dim()
    }

    /// Sum all frequencies in double precision and round the result to `Complex32`.
    pub fn sum(&self) -> Complex32 {
        narrow(complex_sum(&self.data))
    }

    /// Return whether every real and imaginary part is finite.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Normalize in place to a complex sum within `1e-6` of `1 + 0i`.
    ///
    /// Samples already within tolerance are kept if another division would
    /// leave the error unchanged or increase it. To preserve the image mean,
    /// use [`Self::with_unit_dc`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the complex sum is non-finite or
    /// too close to zero relative to the samples, or rounding loses unit sum.
    pub fn normalize(&mut self) -> Result<()> {
        normalize_sum(&mut self.data)
    }

    /// Return a copy scaled so its response at zero frequency is `1`.
    ///
    /// Blurring with the result preserves mean brightness, like a PSF with unit
    /// sum. [`Self::normalize`] scales by the sum over all frequencies instead.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the DC sample is zero or a scaled
    /// component overflows `f32`.
    pub fn with_unit_dc(&self) -> Result<Self> {
        Ok(Self {
            data: scaled(&self.data, widen(self.data[[0, 0, 0]]))?,
        })
    }

    /// Return a copy using the complex-sum tolerance of [`Self::normalize`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidTransfer`] when the complex sum is non-finite or
    /// too close to zero relative to the samples, or rounding loses unit sum.
    pub fn normalized(&self) -> Result<Self> {
        let mut transfer = self.clone();
        transfer.normalize()?;
        Ok(transfer)
    }
}

/// A transfer must have at least a DC sample, with finite components throughout.
fn validate_complex<D: Dimension>(data: &Array<Complex32, D>) -> Result<()> {
    if data.is_empty() {
        return Err(Error::InvalidTransfer);
    }
    if data.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Ok(())
}

/// Round the final complex result to the public transfer precision.
fn narrow(value: Complex64) -> Complex32 {
    Complex32::new(value.re as f32, value.im as f32)
}

/// Accumulate both components without losing small terms to cancellation.
fn complex_sum<D: Dimension>(data: &Array<Complex32, D>) -> Complex64 {
    Complex64::new(
        compensated_sum(data.iter().map(|z| f64::from(z.re))),
        compensated_sum(data.iter().map(|z| f64::from(z.im))),
    )
}

/// Divide by a single reference value, checking the result before publishing it.
fn scaled<D: Dimension>(
    data: &Array<Complex32, D>,
    divisor: Complex64,
) -> Result<Array<Complex32, D>> {
    if divisor == Complex64::default() || !divisor.is_finite() {
        return Err(Error::InvalidTransfer);
    }
    // Squaring the magnitude of any nonzero Complex32 is safe in f64.
    let result = data.mapv(|value| narrow(widen(value) / divisor));
    if result.iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidTransfer);
    }
    Ok(result)
}

/// Sum and total magnitude of complex samples, before or after rounding.
fn totals(values: impl Iterator<Item = Complex32>) -> (Complex64, f64) {
    let (mut re, mut im) = (Accumulator::default(), Accumulator::default());
    let mut magnitude = 0.0;
    for value in values.map(widen) {
        re.add(value.re);
        im.add(value.im);
        magnitude += value.norm();
    }
    (Complex64::new(re.total(), im.total()), magnitude)
}

/// Preserve complex-sum normalization independently of the DC gain. Validate
/// both sums before mutating the array so a failed rescale leaves it intact.
fn normalize_sum<D: Dimension>(data: &mut Array<Complex32, D>) -> Result<()> {
    const TOLERANCE: f64 = 1e-6;
    let cancels =
        |sum: Complex64, magnitude: f64| sum.norm() <= f64::from(f32::EPSILON) * magnitude;
    let (sum, magnitude) = totals(data.iter().copied());
    if cancels(sum, magnitude) {
        return Err(Error::InvalidTransfer);
    }
    let current_error = (sum - 1.0).norm();
    if current_error == 0.0 {
        return Ok(());
    }
    let scale = |z| narrow(widen(z) / sum);
    let (rounded, scaled_magnitude) = totals(data.iter().copied().map(scale));
    let error = (rounded - 1.0).norm();
    let unstable = cancels(rounded, scaled_magnitude);
    if current_error <= TOLERANCE && (unstable || error >= current_error) {
        return Ok(());
    }
    if !error.is_finite() || unstable || error > TOLERANCE {
        return Err(Error::InvalidTransfer);
    }
    data.mapv_inplace(scale);
    Ok(())
}
