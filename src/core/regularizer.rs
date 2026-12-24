//! Spatial regularizers and their power spectra for inverse filtering.

use ndarray::{Array, Array2, Array3, Dimension};
use num_complex::Complex32;

use super::conv::{Convolution, periodic_transfer};
use super::fft::{FftWorkspace, RealFft, filter_real, widen};
use super::grid::{Dims, dims3};
use super::penalty::negative_laplacian;
use super::validate::{from_buffer, to_buffer};
use crate::otf::{Transfer2D, Transfer3D};
use crate::psf::{Kernel2D, Kernel3D};
use crate::{Boundary, Error, Result};

#[derive(Debug, Clone, Copy)]
/// 2D regularization operator used by inverse filters.
///
/// Solvers penalize `||L x||^2`, where `L` is the selected operator.
pub enum RegOperator2D<'a> {
    /// Identity operator, which penalizes intensity.
    Identity,
    /// Discrete Laplacian `-(d2/dx2 + d2/dy2)`, which penalizes curvature.
    Laplacian,
    /// Isotropic gradient penalty, `||L x||^2 = sum (dx^2 + dy^2)`.
    ///
    /// The operator is the symmetric square root of [`Self::Laplacian`], so it
    /// maps an image to an image of the same shape.
    Gradient,
    /// Custom spatial kernel borrowed for the solver call.
    CustomKernel(&'a Kernel2D),
    /// Periodic transfer. Real output uses its conjugate-symmetric part.
    CustomTransfer(&'a Transfer2D),
}

impl RegOperator2D<'_> {
    /// Apply the regularization operator to an `(height, width)` image.
    ///
    /// Built-in differences repeat the edge sample, custom kernels treat
    /// samples outside the image as zero, and custom transfers are periodic.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyImage`] for empty input,
    /// [`Error::NonFiniteInput`] for non-finite input or output, and
    /// [`Error::DimensionMismatch`] when a custom transfer shape differs from
    /// `input`.
    pub fn apply(&self, input: &Array2<f32>) -> Result<Array2<f32>> {
        match self {
            Self::Identity => identity(input),
            Self::Laplacian => laplacian(input),
            Self::Gradient => root_laplacian(input),
            Self::CustomKernel(kernel) => convolve(input, kernel.as_array(), false),
            Self::CustomTransfer(transfer) => filter(input, transfer.as_array(), false),
        }
    }

    /// Apply the adjoint regularization operator to an `(height, width)` image.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::apply`].
    pub fn adjoint(&self, input: &Array2<f32>) -> Result<Array2<f32>> {
        match self {
            // The built-in operators are symmetric.
            Self::Identity | Self::Laplacian | Self::Gradient => self.apply(input),
            Self::CustomKernel(kernel) => convolve(input, kernel.as_array(), true),
            Self::CustomTransfer(transfer) => filter(input, transfer.as_array(), true),
        }
    }
}

#[derive(Debug, Clone, Copy)]
/// 3D regularization operator for volumes.
///
/// The definitions match [`RegOperator2D`] with a depth axis added.
pub enum RegOperator3D<'a> {
    /// Identity operator, which penalizes intensity.
    Identity,
    /// Discrete Laplacian `-(d2/dx2 + d2/dy2 + d2/dz2)`.
    Laplacian,
    /// Isotropic gradient penalty, `||L x||^2 = sum (dx^2 + dy^2 + dz^2)`.
    Gradient,
    /// Custom spatial kernel borrowed for the solver call.
    CustomKernel(&'a Kernel3D),
    /// Periodic transfer. Real output uses its conjugate-symmetric part.
    CustomTransfer(&'a Transfer3D),
}

impl RegOperator3D<'_> {
    /// Apply the regularization operator to a `(depth, height, width)` volume.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptyImage`] for empty input,
    /// [`Error::NonFiniteInput`] for non-finite input or output, and
    /// [`Error::DimensionMismatch`] when a custom transfer shape differs from
    /// `input`.
    pub fn apply(&self, input: &Array3<f32>) -> Result<Array3<f32>> {
        match self {
            Self::Identity => identity(input),
            Self::Laplacian => laplacian(input),
            Self::Gradient => root_laplacian(input),
            Self::CustomKernel(kernel) => convolve(input, kernel.as_array(), false),
            Self::CustomTransfer(transfer) => filter(input, transfer.as_array(), false),
        }
    }

    /// Apply the adjoint regularization operator to a `(depth, height, width)` volume.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::apply`].
    pub fn adjoint(&self, input: &Array3<f32>) -> Result<Array3<f32>> {
        match self {
            Self::Identity | Self::Laplacian | Self::Gradient => self.apply(input),
            Self::CustomKernel(kernel) => convolve(input, kernel.as_array(), true),
            Self::CustomTransfer(transfer) => filter(input, transfer.as_array(), true),
        }
    }
}

/// Regularizer for either kind of input.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RegOperator<'a> {
    /// Image operator or a built-in penalty on any grid.
    Image(RegOperator2D<'a>),
    /// Volume operator, including depth-dependent custom kernels.
    Volume(RegOperator3D<'a>),
}

impl RegOperator<'_> {
    /// Whether a supplied transfer fixes the transform dimensions.
    pub(crate) fn has_fixed_grid(&self) -> bool {
        matches!(
            self,
            Self::Image(RegOperator2D::CustomTransfer(_))
                | Self::Volume(RegOperator3D::CustomTransfer(_))
        )
    }

    /// Spatial footprint for estimating the border of a regularized inverse.
    /// Differences couple adjacent pixels on both sides of each active axis.
    pub(crate) fn support(&self) -> Dims {
        match self {
            Self::Image(RegOperator2D::Gradient | RegOperator2D::Laplacian)
            | Self::Volume(RegOperator3D::Gradient | RegOperator3D::Laplacian) => [3; 3],
            Self::Image(RegOperator2D::CustomKernel(kernel)) => {
                let (height, width) = kernel.dims();
                [1, height, width]
            }
            Self::Volume(RegOperator3D::CustomKernel(kernel)) => {
                let (depth, height, width) = kernel.dims();
                [depth, height, width]
            }
            _ => [1; 3],
        }
    }

    /// Squared magnitude of the real operator in the plan's packed order.
    pub(crate) fn power(&self, plan: &RealFft) -> Result<Vec<f64>> {
        let squared = match self {
            Self::Image(RegOperator2D::Identity) | Self::Volume(RegOperator3D::Identity) => {
                return Ok(vec![1.0; plan.spectrum_len()]);
            }
            Self::Image(RegOperator2D::Laplacian) | Self::Volume(RegOperator3D::Laplacian) => true,
            Self::Image(RegOperator2D::Gradient) | Self::Volume(RegOperator3D::Gradient) => false,
            Self::Image(RegOperator2D::CustomKernel(kernel)) => {
                return kernel_power(plan, kernel.as_array());
            }
            Self::Volume(RegOperator3D::CustomKernel(kernel)) => {
                return kernel_power(plan, kernel.as_array());
            }
            Self::Image(RegOperator2D::CustomTransfer(transfer)) => {
                return transfer_power(plan, transfer.as_array());
            }
            Self::Volume(RegOperator3D::CustomTransfer(transfer)) => {
                return transfer_power(plan, transfer.as_array());
            }
        };
        let eigenvalue = laplacian_response(plan.dims);
        Ok((0..plan.spectrum_len())
            .map(|index| {
                let value = eigenvalue(plan.frequency(index));
                if squared { value * value } else { value }
            })
            .collect())
    }
}

/// Retain the gain of a custom kernel, including a zero-sum difference stencil.
fn kernel_power<D: Dimension>(plan: &RealFft, kernel: &Array<f32, D>) -> Result<Vec<f64>> {
    let dims = dims3(kernel.shape())?;
    let taps = kernel.as_slice().ok_or(Error::InvalidPsf)?;
    let spectrum = periodic_transfer(plan, taps, dims);
    Ok(spectrum.iter().map(|v| v.norm_sqr()).collect())
}

/// Only the conjugate-symmetric part of a transfer acts on real images.
/// Project before squaring, as in the spatial operator and its adjoint.
fn transfer_power<D: Dimension>(
    plan: &RealFft,
    transfer: &Array<Complex32, D>,
) -> Result<Vec<f64>> {
    if dims3(transfer.shape())? != plan.dims {
        return Err(Error::DimensionMismatch);
    }
    let [depth, height, width] = plan.dims;
    let data = transfer.as_slice().ok_or(Error::InvalidTransfer)?;
    let sample = |z, y, x| widen(data[(z * height + y) * width + x]);
    Ok((0..plan.spectrum_len())
        .map(|index| {
            let [z, y, x] = plan.frequency(index);
            let opposite = sample(
                (depth - z) % depth,
                (height - y) % height,
                (width - x) % width,
            );
            ((sample(z, y, x) + opposite.conj()) * 0.5).norm_sqr()
        })
        .collect())
}

/// Eigenvalues of the negative second differences on a periodic grid.
/// The half-angle form avoids cancellation near zero frequency.
fn laplacian_response(dims: Dims) -> impl Fn(Dims) -> f64 {
    let axes = dims.map(|len| -> Vec<_> {
        (0..len)
            .map(|index| {
                let angle = std::f64::consts::PI * index.min(len - index) as f64 / len as f64;
                (2.0 * angle.sin()).powi(2)
            })
            .collect()
    });
    move |[z, y, x]| axes[0][z] + axes[1][y] + axes[2][x]
}

/// Return a validated copy without changing any sample.
fn identity<D: Dimension>(input: &Array<f32, D>) -> Result<Array<f32, D>> {
    let (values, _) = to_buffer(input)?;
    from_buffer(input, values)
}

/// Reflecting negative Laplacian, rounded once at the array boundary.
fn laplacian<D: Dimension>(input: &Array<f32, D>) -> Result<Array<f32, D>> {
    let (values, dims) = to_buffer(input)?;
    let output = negative_laplacian(&values, dims);
    from_buffer(
        input,
        output.into_iter().map(|value| value as f32).collect(),
    )
}

/// Symmetric square root of the reflecting-border negative Laplacian.
///
/// Mirroring the image makes the operator diagonal in the Fourier basis.
fn root_laplacian<D: Dimension>(input: &Array<f32, D>) -> Result<Array<f32, D>> {
    let (values, dims) = to_buffer(input)?;
    let mirrored: Dims = dims.map(|len| if len > 1 { 2 * len } else { 1 });
    let plan = RealFft::new(mirrored)?;
    let source = |index: usize, len: usize| index.min(2 * len - 1 - index);
    // Removing a constant keeps the zero eigenvalue exact even for bright fields.
    let offset = f64::from(values[0]);
    let mut work = FftWorkspace::default();
    work.real = Array3::from_shape_fn(mirrored, |(z, y, x)| {
        let [z, y, x] = [source(z, dims[0]), source(y, dims[1]), source(x, dims[2])];
        f64::from(values[(z * dims[1] + y) * dims[2] + x]) - offset
    })
    .into_raw_vec_and_offset()
    .0;
    let eigenvalue = laplacian_response(mirrored);
    plan.forward(&mut work);
    for (index, value) in work.spectrum.iter_mut().enumerate() {
        *value *= eigenvalue(plan.frequency(index)).sqrt();
    }
    plan.inverse(&mut work);
    let mut output = Vec::with_capacity(values.len());
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            let start = (z * mirrored[1] + y) * mirrored[2];
            output.extend(work.real[start..start + dims[2]].iter().map(|&v| v as f32));
        }
    }
    from_buffer(input, output)
}

/// Apply a zero-extended kernel or its exact spatial transpose.
fn convolve<D: Dimension>(
    input: &Array<f32, D>,
    kernel: &Array<f32, D>,
    adjoint: bool,
) -> Result<Array<f32, D>> {
    let (values, dims) = to_buffer(input)?;
    let (taps, kernel_dims) = to_buffer(kernel)?;
    let operator = Convolution::new(&taps, kernel_dims, dims, Some(Boundary::Zero))?;
    let output = if adjoint {
        operator.adjoint(&values)
    } else {
        operator.apply(&values)
    };
    from_buffer(input, output)
}

/// Apply the periodic transfer or its complex conjugate in double precision.
fn filter<D: Dimension>(
    input: &Array<f32, D>,
    transfer: &Array<Complex32, D>,
    adjoint: bool,
) -> Result<Array<f32, D>> {
    if adjoint {
        filter_real(input, &transfer.mapv(|value| value.conj()))
    } else {
        filter_real(input, transfer)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, Array3, array};

    use super::{RegOperator, RegOperator2D, RegOperator3D};
    use crate::core::fft::{RealFft, fft_forward_real};
    use crate::{Kernel2D, Transfer2D};

    fn image(dims: (usize, usize), seed: usize) -> Array2<f32> {
        Array2::from_shape_fn(dims, |(y, x)| {
            (((y * dims.1 + x) * 7919 + seed * 97) % 997) as f32 / 997.0
        })
    }

    fn inner(a: &Array2<f32>, b: &Array2<f32>) -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    }

    #[test]
    fn gradient_energy_is_isotropic() {
        // dx + dy cancels on this anti-diagonal ramp; dx^2 + dy^2 does not.
        for sign in [1.0_f32, -1.0] {
            let ramp = Array2::from_shape_fn((16, 16), |(y, x)| x as f32 + sign * y as f32);
            let applied = RegOperator2D::Gradient.apply(&ramp).unwrap();
            let expected = 480.0;
            assert!((inner(&applied, &applied) - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn gradient_energy_matches_finite_differences_in_3d() {
        let input = Array3::from_shape_fn((4, 5, 6), |(z, y, x)| {
            ((z * 31 + y * 17 + x * 7) % 11) as f32 / 11.0
        });
        let mut expected = 0.0_f64;
        for ((z, y, x), value) in input.indexed_iter() {
            for (dz, dy, dx) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                if let Some(next) = input.get((z + dz, y + dy, x + dx)) {
                    expected += f64::from(next - value).powi(2);
                }
            }
        }
        let applied = RegOperator3D::Gradient.apply(&input).unwrap();
        let energy: f64 = applied.iter().map(|v| f64::from(*v).powi(2)).sum();
        assert!((energy - expected).abs() < 1e-3 * expected);
    }

    #[test]
    fn every_operator_has_a_consistent_adjoint() {
        let dims = (6, 7);
        let kernel = Kernel2D::new(array![[0.1_f32, 0.4, 0.0], [0.2, -0.3, 0.6]]).unwrap();
        let transfer = Transfer2D::new(fft_forward_real(&image(dims, 5)).unwrap()).unwrap();
        for operator in [
            RegOperator2D::Identity,
            RegOperator2D::Laplacian,
            RegOperator2D::Gradient,
            RegOperator2D::CustomKernel(&kernel),
            RegOperator2D::CustomTransfer(&transfer),
        ] {
            let (x, y) = (image(dims, 1), image(dims, 2));
            let left = inner(&operator.apply(&x).unwrap(), &y);
            let right = inner(&x, &operator.adjoint(&y).unwrap());
            assert!((left - right).abs() < 1e-3 * left.abs().max(1.0));
        }
    }

    #[test]
    fn laplacian_response_matches_the_explicit_kernel() {
        let dims = (9, 8);
        let stencil = Kernel2D::new(array![
            [0.0_f32, -1.0, 0.0],
            [-1.0, 4.0, -1.0],
            [0.0, -1.0, 0.0]
        ])
        .unwrap();
        let plan = RealFft::new([1, dims.0, dims.1]).unwrap();
        let power = |operator| {
            let operator = RegOperator::Image(operator);
            operator.power(&plan).unwrap()
        };
        let builtin = power(RegOperator2D::Laplacian);
        let explicit = power(RegOperator2D::CustomKernel(&stencil));
        let gradient = power(RegOperator2D::Gradient);
        for ((a, b), g) in builtin.iter().zip(&explicit).zip(&gradient) {
            assert!((a - b).abs() < 1e-4);
            assert!((g * g - a).abs() < 1e-9);
        }
        assert_eq!(builtin[0], 0.0);
    }

    #[test]
    fn laplacian_is_the_square_of_gradient() {
        let quadratic = Array2::from_shape_fn((16, 16), |(y, x)| (x as f32 - y as f32).powi(2));
        let laplacian = RegOperator2D::Laplacian.apply(&quadratic).unwrap();
        let slope = RegOperator2D::Gradient.apply(&quadratic).unwrap();
        let square = RegOperator2D::Gradient.adjoint(&slope).unwrap();
        for ((y, x), &value) in laplacian.indexed_iter() {
            if (1..15).contains(&y) && (1..15).contains(&x) {
                assert_eq!(value, -4.0);
            }
            assert!((value - square[[y, x]]).abs() < 1e-5);
        }
    }

    #[test]
    fn large_fields_do_not_overflow_intermediate_spectra() {
        let bright = Array2::from_elem((5, 7), f32::MAX);
        assert!(
            RegOperator2D::Gradient
                .apply(&bright)
                .unwrap()
                .iter()
                .all(|&v| v == 0.0)
        );
        // A large DC bin can exceed f32 even when every output sample fits.
        let transfer = Transfer2D::new(Array2::from_shape_fn((5, 7), |(y, x)| {
            num_complex::Complex32::new(if x == 0 && y == 0 { 0.5 } else { 0.25 }, 0.0)
        }))
        .unwrap();
        let operator = RegOperator2D::CustomTransfer(&transfer);
        assert_eq!(operator.apply(&bright).unwrap(), bright.mapv(|v| v * 0.5));
        assert_eq!(
            operator.adjoint(&bright).unwrap(),
            operator.apply(&bright).unwrap()
        );
    }

    #[test]
    fn complex_transfer_power_matches_the_real_operator() {
        let plan = RealFft::new([1, 1, 3]).unwrap();
        let transfer = Transfer2D::new(Array2::from_elem(
            (1, 3),
            num_complex::Complex32::new(0.0, 3.0),
        ))
        .unwrap();
        let op = RegOperator2D::CustomTransfer(&transfer);
        let input = array![[1.0, -2.0, 4.0]];
        assert_eq!(op.apply(&input).unwrap(), Array2::<f32>::zeros((1, 3)));
        assert_eq!(RegOperator::Image(op).power(&plan).unwrap(), vec![0.0; 2]);
    }
}
