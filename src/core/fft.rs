//! FFT engine for row-major 1D, 2D, and 3D buffers.
//!
//! Lines are always transformed along contiguous memory. Between axes the
//! buffer is transposed, which keeps column transforms cache-friendly and lets
//! every pass run in parallel over disjoint chunks.
//!
//! Keep transforms, products and inverse normalization in double precision.
//! Even a finite single-precision average can have an unnormalized spectrum
//! outside the sample range.

use std::sync::Arc;

use ndarray::{Array, Dimension};
use num_complex::{Complex32, Complex64};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use super::grid::{Dims, dims3, volume};
use super::parallel::{for_chunk_pairs, for_chunks};
use super::validate::finite;
use crate::{Error, Result};

/// Edge length of a cache-local tile in the matrix transpose.
const TRANSPOSE_BLOCK: usize = 16;
/// Initial value for new complex scratch buffers.
const ZERO: Complex64 = Complex64::new(0.0, 0.0);

/// Real-to-half-spectrum transform for a fixed grid.
///
/// Spectra use a transposed layout that only this type needs to understand.
/// Products of spectra from the same plan are valid element by element.
pub(crate) struct RealFft {
    /// Untransformed grid dimensions.
    dims: Dims,
    /// Number of nonredundant complex samples in a transformed row.
    half: usize,
    /// Forward transform along the width.
    r2c: Arc<dyn RealToComplex<f64>>,
    /// Inverse transform along the width.
    c2r: Arc<dyn ComplexToReal<f64>>,
    /// Forward complex transforms for depth and height, respectively.
    forward: [Arc<dyn Fft<f64>>; 2],
    /// Inverse complex transforms for depth and height, respectively.
    inverse: [Arc<dyn Fft<f64>>; 2],
}

/// Reusable buffers for [`RealFft`].
#[derive(Default)]
pub(crate) struct FftWorkspace {
    /// Row-major spatial samples. A forward transform uses this as scratch.
    pub(crate) real: Vec<f64>,
    /// Packed spectrum in the axis order used by the plan.
    pub(crate) spectrum: Vec<Complex64>,
    /// Intermediate buffer for transposing the packed spectrum between passes.
    scratch: Vec<Complex64>,
}

impl RealFft {
    /// Plan both transform directions for a non-empty grid.
    pub(crate) fn new(dims: Dims) -> Result<Self> {
        volume(dims)?;
        let [depth, height, width] = dims;
        let mut real = RealFftPlanner::<f64>::new();
        let mut complex = FftPlanner::<f64>::new();
        Ok(Self {
            dims,
            half: width / 2 + 1,
            r2c: real.plan_fft_forward(width),
            c2r: real.plan_fft_inverse(width),
            forward: [
                complex.plan_fft_forward(depth),
                complex.plan_fft_forward(height),
            ],
            inverse: [
                complex.plan_fft_inverse(depth),
                complex.plan_fft_inverse(height),
            ],
        })
    }

    /// Number of complex samples in the packed spectrum.
    pub(crate) fn spectrum_len(&self) -> usize {
        self.dims[0] * self.dims[1] * self.half
    }

    /// Transform `workspace.real` into `workspace.spectrum`, destroying `real`.
    pub(crate) fn forward(&self, workspace: &mut FftWorkspace) {
        let [depth, height, width] = self.dims;
        let half = self.half;
        assert_eq!(workspace.real.len(), depth * height * width);
        workspace.scratch.resize(self.spectrum_len(), ZERO);
        workspace.spectrum.resize(self.spectrum_len(), ZERO);

        for_chunk_pairs(
            &mut workspace.real,
            width,
            &mut workspace.scratch,
            half,
            || self.r2c.make_scratch_vec(),
            |scratch, line, output| {
                self.r2c
                    .process_with_scratch(line, output, scratch)
                    .expect("forward buffers have the lengths specified by the plan");
            },
        );
        transpose(
            &workspace.scratch,
            &mut workspace.spectrum,
            depth * height,
            half,
        );
        fft_lines(&mut workspace.spectrum, self.forward[1].as_ref());

        if depth > 1 {
            transpose(
                &workspace.spectrum,
                &mut workspace.scratch,
                half * depth,
                height,
            );
            std::mem::swap(&mut workspace.spectrum, &mut workspace.scratch);
            fft_lines(&mut workspace.spectrum, self.forward[0].as_ref());
        }
    }

    /// Transform `workspace.spectrum` back into `workspace.real`, normalized.
    pub(crate) fn inverse(&self, workspace: &mut FftWorkspace) {
        let [depth, height, width] = self.dims;
        let half = self.half;
        let len = depth * height * width;
        assert_eq!(workspace.spectrum.len(), self.spectrum_len());
        workspace.scratch.resize(self.spectrum_len(), ZERO);
        workspace.real.resize(len, 0.0);

        if depth > 1 {
            fft_lines(&mut workspace.spectrum, self.inverse[0].as_ref());
            transpose(
                &workspace.spectrum,
                &mut workspace.scratch,
                height,
                half * depth,
            );
            std::mem::swap(&mut workspace.spectrum, &mut workspace.scratch);
        }
        fft_lines(&mut workspace.spectrum, self.inverse[1].as_ref());
        transpose(
            &workspace.spectrum,
            &mut workspace.scratch,
            half,
            depth * height,
        );

        let scale = 1.0 / len as f64;
        for_chunk_pairs(
            &mut workspace.real,
            width,
            &mut workspace.scratch,
            half,
            || self.c2r.make_scratch_vec(),
            |scratch, output, line| {
                // DC and, for even widths, Nyquist must be real.
                line[0].im = 0.0;
                if width.is_multiple_of(2) {
                    line[half - 1].im = 0.0;
                }
                self.c2r
                    .process_with_scratch(line, output, scratch)
                    .expect("inverse buffers match the plan and have real endpoints");
                for value in output {
                    *value *= scale;
                }
            },
        );
    }
}

/// Full complex spectrum of a real array, in natural FFT order.
pub(crate) fn fft_forward_real<D: Dimension>(input: &Array<f32, D>) -> Result<Array<Complex32, D>> {
    let dims = dims3(input.shape())?;
    let mut data: Vec<Complex64> = input
        .iter()
        .map(|value| Complex64::new(f64::from(*value), 0.0))
        .collect();
    if data.iter().any(|value| !value.re.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    fft_natural(&mut data, dims, false);
    let data: Vec<_> = data
        .into_iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    if data.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    Array::from_shape_vec(input.raw_dim(), data).map_err(|_| Error::DimensionMismatch)
}

/// Real part of the normalized inverse FFT of a full spectrum.
pub(crate) fn fft_inverse_real<D: Dimension>(input: &Array<Complex32, D>) -> Result<Array<f32, D>> {
    let dims = dims3(input.shape())?;
    let mut data: Vec<_> = input
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    if data.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    fft_natural(&mut data, dims, true);
    let scale = 1.0 / data.len() as f64;
    let real: Vec<f32> = data.iter().map(|value| (value.re * scale) as f32).collect();
    finite(&real)?;
    Array::from_shape_vec(input.raw_dim(), real).map_err(|_| Error::DimensionMismatch)
}

/// Complex transform over all axes, leaving the buffer in its input layout.
pub(super) fn fft_natural(data: &mut Vec<Complex64>, dims: Dims, inverse: bool) {
    debug_assert_eq!(data.len(), dims.iter().product::<usize>());
    let mut planner = FftPlanner::<f64>::new();
    let mut scratch = vec![ZERO; data.len()];
    // Transforming the last axis and then rotating it to the front visits every
    // axis once and ends in the original order.
    for len in dims.into_iter().rev() {
        if len == 1 {
            continue;
        }
        let plan = if inverse {
            planner.plan_fft_inverse(len)
        } else {
            planner.plan_fft_forward(len)
        };
        fft_lines(data, plan.as_ref());
        let rest = data.len() / len;
        if rest > 1 {
            transpose(data, &mut scratch, rest, len);
            std::mem::swap(data, &mut scratch);
        }
    }
}

/// Apply one complex transform to each contiguous line of the planned length.
fn fft_lines(data: &mut [Complex64], plan: &dyn Fft<f64>) {
    let len = plan.len();
    if len <= 1 {
        return;
    }
    // Several lines per task keeps the parallel overhead low for short axes.
    let lines = (2048 / len).max(1);
    for_chunks(
        data,
        len * lines,
        || vec![ZERO; plan.get_inplace_scratch_len()],
        |scratch, _, chunk| plan.process_with_scratch(chunk, scratch),
    );
}

/// Write the transpose of a `rows x cols` matrix into `output`.
fn transpose(input: &[Complex64], output: &mut [Complex64], rows: usize, cols: usize) {
    for_chunks(
        output,
        rows * TRANSPOSE_BLOCK.min(cols),
        || (),
        |(), block_index, block| {
            let first_col = block_index * TRANSPOSE_BLOCK;
            for first_row in (0..rows).step_by(TRANSPOSE_BLOCK) {
                let last_row = (first_row + TRANSPOSE_BLOCK).min(rows);
                for (offset, line) in block.chunks_mut(rows).enumerate() {
                    let col = first_col + offset;
                    for (row, value) in line[first_row..last_row].iter_mut().enumerate() {
                        *value = input[(first_row + row) * cols + col];
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, Array3, array};
    use num_complex::Complex32;

    use super::{FftWorkspace, RealFft, fft_forward_real, fft_inverse_real};

    fn pattern(index: usize) -> f32 {
        ((index * 7919 + 13) % 101) as f32 / 101.0 - 0.3
    }

    #[test]
    fn representable_spectra_and_inverses_survive_large_intermediates() {
        let big = 2.0_f32.powi(127);
        let x = array![-0.5 * big, 1.125 * big, 1.125 * big];
        let spectrum = fft_forward_real(&x).unwrap();
        assert_eq!(
            spectrum.mapv(|z| z.re),
            array![1.75 * big, -1.625 * big, -1.625 * big]
        );
        let dc = Complex32::new(big, 0.);
        assert_eq!(fft_inverse_real(&array![dc, dc]).unwrap(), array![big, 0.]);
        assert!(fft_forward_real(&array![big, big]).is_err());
    }

    #[test]
    fn full_spectrum_matches_direct_dft() {
        let input = Array3::from_shape_fn((3, 4, 5), |(z, y, x)| pattern(z * 20 + y * 5 + x));
        let spectrum = fft_forward_real(&input).unwrap();
        for ((kz, ky, kx), value) in spectrum.indexed_iter() {
            let mut expected = num_complex::Complex64::new(0.0, 0.0);
            for ((z, y, x), sample) in input.indexed_iter() {
                let phase = -2.0
                    * std::f64::consts::PI
                    * ((kz * z) as f64 / 3.0 + (ky * y) as f64 / 4.0 + (kx * x) as f64 / 5.0);
                expected += f64::from(*sample) * num_complex::Complex64::new(0.0, phase).exp();
            }
            assert!((f64::from(value.re) - expected.re).abs() < 1e-4);
            assert!((f64::from(value.im) - expected.im).abs() < 1e-4);
        }
    }

    #[test]
    fn full_spectrum_roundtrips() {
        for dims in [(1, 1), (1, 9), (8, 1), (12, 15), (31, 17)] {
            let input = Array2::from_shape_fn(dims, |(y, x)| pattern(y * dims.1 + x));
            let restored = fft_inverse_real(&fft_forward_real(&input).unwrap()).unwrap();
            for (a, b) in input.iter().zip(&restored) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn half_spectrum_roundtrips_for_even_and_odd_grids() {
        for dims in [
            [1, 1, 1],
            [1, 6, 8],
            [1, 7, 9],
            [4, 5, 6],
            [3, 1, 7],
            [48, 32, 40],
        ] {
            let len = dims[0] * dims[1] * dims[2];
            let input: Vec<f64> = (0..len).map(pattern).map(f64::from).collect();
            let plan = RealFft::new(dims).unwrap();
            let mut workspace = FftWorkspace {
                real: input.clone(),
                ..FftWorkspace::default()
            };
            plan.forward(&mut workspace);
            plan.inverse(&mut workspace);
            for (a, b) in input.iter().zip(&workspace.real) {
                assert!((a - b).abs() < 1e-12, "dims={dims:?}");
            }
        }
    }

    #[test]
    fn delta_transforms_to_constant_spectrum() {
        let input = array![[1.0_f32, 0.0], [0.0, 0.0], [0.0, 0.0]];
        for value in &fft_forward_real(&input).unwrap() {
            assert!((*value - Complex32::new(1.0, 0.0)).norm() < 1e-6);
        }
    }
}
