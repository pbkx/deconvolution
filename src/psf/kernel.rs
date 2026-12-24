//! Validated spatial samples and borrowed representations of blur operators.

use ndarray::{Array, Array2, Array3, Dimension};

use crate::core::ops::compensated_sum;
use crate::otf::{Transfer2D, Transfer3D};
use crate::solvers::setup::normalize;
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
/// 2D point-spread function stored as an `(height, width)` `f32` array.
///
/// Constructors copy data into standard layout and reject empty or non-finite
/// arrays. Use [`Kernel2D::normalized`] when the PSF should sum to `1`.
pub struct Kernel2D {
    /// Contiguous row-major samples in `(height, width)` order.
    data: Array2<f32>,
}

impl Kernel2D {
    /// Build a 2D kernel from `(height, width)` samples.
    ///
    /// The data is copied into standard layout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] for empty arrays and
    /// [`Error::NonFiniteInput`] for `NaN` or infinite samples.
    pub fn new(data: Array2<f32>) -> Result<Self> {
        validate_real(&data)?;
        Ok(Self {
            data: data.as_standard_layout().to_owned(),
        })
    }

    /// Borrow the underlying `(height, width)` array.
    pub fn as_array(&self) -> &Array2<f32> {
        &self.data
    }

    /// Consume the kernel and return its owned array.
    pub fn into_inner(self) -> Array2<f32> {
        self.data
    }

    /// Return `(height, width)`.
    pub fn dims(&self) -> (usize, usize) {
        self.data.dim()
    }

    /// Sum in double precision and round the result to `f32`.
    /// A sum that overflows `f32` can still be normalized.
    pub fn sum(&self) -> f32 {
        compensated_sum(self.data.iter().copied().map(f64::from)) as f32
    }

    /// Return whether every sample is finite.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Normalize the kernel in place to a sum within `1e-6` of `1`.
    ///
    /// If the sum is already within tolerance and another division would
    /// leave it unchanged or worsen the error, the samples are kept.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] when the samples cancel to a sum near zero
    /// relative to their magnitude, or rounding would lose unit gain.
    pub fn normalize(&mut self) -> Result<()> {
        normalize_array(&mut self.data)
    }

    /// Return a copy using the same unit-gain tolerance as [`Self::normalize`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] when the samples cancel to a sum near zero
    /// relative to their magnitude, or rounding would lose unit gain.
    pub fn normalized(&self) -> Result<Self> {
        let mut kernel = self.clone();
        kernel.normalize()?;
        Ok(kernel)
    }
}

#[derive(Debug, Clone, PartialEq)]
/// 3D point-spread function stored as a `(depth, height, width)` `f32` array.
///
/// Constructors copy data into standard layout and reject empty or non-finite
/// arrays. Use [`Kernel3D::normalized`] when the PSF should sum to `1`.
pub struct Kernel3D {
    /// Contiguous row-major samples in `(depth, height, width)` order.
    data: Array3<f32>,
}

impl Kernel3D {
    /// Build a 3D kernel from `(depth, height, width)` samples.
    ///
    /// The data is copied into standard layout.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] for empty arrays and
    /// [`Error::NonFiniteInput`] for `NaN` or infinite samples.
    pub fn new(data: Array3<f32>) -> Result<Self> {
        validate_real(&data)?;
        Ok(Self {
            data: data.as_standard_layout().to_owned(),
        })
    }

    /// Borrow the underlying `(depth, height, width)` array.
    pub fn as_array(&self) -> &Array3<f32> {
        &self.data
    }

    /// Consume the kernel and return its owned array.
    pub fn into_inner(self) -> Array3<f32> {
        self.data
    }

    /// Return `(depth, height, width)`.
    pub fn dims(&self) -> (usize, usize, usize) {
        self.data.dim()
    }

    /// Sum in double precision and round the result to `f32`.
    /// A sum that overflows `f32` can still be normalized.
    pub fn sum(&self) -> f32 {
        compensated_sum(self.data.iter().copied().map(f64::from)) as f32
    }

    /// Return whether every sample is finite.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Normalize the kernel in place to a sum within `1e-6` of `1`.
    ///
    /// If the sum is already within tolerance and another division would
    /// leave it unchanged or worsen the error, the samples are kept.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] when the samples cancel to a sum near zero
    /// relative to their magnitude, or rounding would lose unit gain.
    pub fn normalize(&mut self) -> Result<()> {
        normalize_array(&mut self.data)
    }

    /// Return a copy using the same unit-gain tolerance as [`Self::normalize`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPsf`] when the samples cancel to a sum near zero
    /// relative to their magnitude, or rounding would lose unit gain.
    pub fn normalized(&self) -> Result<Self> {
        let mut kernel = self.clone();
        kernel.normalize()?;
        Ok(kernel)
    }
}

#[derive(Debug, Clone, Copy)]
/// Borrowed 2D blur representation accepted by convolution helpers.
pub enum Blur2D<'a> {
    /// Spatial-domain point-spread function.
    Psf(&'a Kernel2D),
    /// Frequency-domain optical transfer function.
    Otf(&'a Transfer2D),
}

impl Blur2D<'_> {
    /// Return the shape of the borrowed PSF or OTF.
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Self::Psf(psf) => psf.dims(),
            Self::Otf(otf) => otf.dims(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
/// Borrowed 3D blur representation accepted by volume convolution helpers.
pub enum Blur3D<'a> {
    /// Spatial-domain point-spread function.
    Psf(&'a Kernel3D),
    /// Frequency-domain optical transfer function.
    Otf(&'a Transfer3D),
}

impl Blur3D<'_> {
    /// Return the shape of the borrowed PSF or OTF.
    pub fn dims(&self) -> (usize, usize, usize) {
        match self {
            Self::Psf(psf) => psf.dims(),
            Self::Otf(otf) => otf.dims(),
        }
    }
}

/// Allow finite spatial filters of any gain, including zero-sum filters.
fn validate_real<D: Dimension>(data: &Array<f32, D>) -> Result<()> {
    if data.is_empty() {
        return Err(Error::InvalidPsf);
    }
    if data.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Ok(())
}

/// Kernel constructors always store samples in contiguous row-major order.
fn normalize_array<D: Dimension>(data: &mut Array<f32, D>) -> Result<()> {
    normalize(data.as_slice_mut().ok_or(Error::InvalidPsf)?)
}
