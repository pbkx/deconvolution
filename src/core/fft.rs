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
use super::ops::{Accumulator, compensated_sum};
use super::parallel::{for_chunk_pairs, for_chunks};
use super::validate::{finite, from_buffer};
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
    pub(crate) dims: Dims,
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

    /// Depth, height, and width index of one packed sample.
    pub(crate) fn frequency(&self, index: usize) -> Dims {
        let [depth, height, _] = self.dims;
        if depth == 1 {
            return [0, index % height, index / height];
        }
        let line = index / depth;
        [index % depth, line / self.half, line % self.half]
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

/// Promote both components before a spectral product or division.
pub(crate) fn widen(z: Complex32) -> Complex64 {
    Complex64::new(f64::from(z.re), f64::from(z.im))
}

/// Transform in double precision, retaining a small DC component even when
/// the signed input has large, canceling terms.
fn real_spectrum<D: Dimension>(input: &Array<f32, D>, dims: Dims) -> Result<Vec<Complex64>> {
    let mut data: Vec<_> = input
        .iter()
        .map(|&value| Complex64::new(f64::from(value), 0.0))
        .collect();
    if data.iter().any(|value| !value.re.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    let dc = compensated_sum(data.iter().map(|value| value.re));
    full_transform(&mut data, dims, false);
    data[0] = Complex64::new(dc, 0.0);
    Ok(data)
}

/// Full complex spectrum of a real array, in natural FFT order.
pub(crate) fn fft_forward_real<D: Dimension>(input: &Array<f32, D>) -> Result<Array<Complex32, D>> {
    let dims = dims3(input.shape())?;
    let mut data = real_spectrum(input, dims)?;
    real_pairs(&mut data, dims);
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
    let mut data: Vec<_> = input.iter().copied().map(widen).collect();
    if data.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    // The origin is the mean of the real spectral samples. Sum them
    // before pairing so a small term survives between opposite large ones.
    let origin = compensated_sum(data.iter().map(|v| v.re));
    real_pairs(&mut data, dims);
    inverse_real(data, dims, input.raw_dim(), origin)
}

/// Apply a full transfer function without narrowing the intermediate spectrum.
/// Even a constant image can have a DC sample outside the `f32` range.
pub(crate) fn filter_real<D: Dimension>(
    input: &Array<f32, D>,
    transfer: &Array<Complex32, D>,
) -> Result<Array<f32, D>> {
    let dims = dims3(input.shape())?;
    if input.shape() != transfer.shape() {
        return Err(Error::DimensionMismatch);
    }
    // Transfers are validated and stored in natural row-major order.
    let transfer = transfer.as_slice().ok_or(Error::InvalidTransfer)?;
    let dc = transfer[0];
    let first = *input.first().ok_or(Error::EmptyImage)?;
    // A uniform field has only DC. A constant transfer acts independently
    // on each sample. Neither case should mix bright and faint pixels.
    if input.iter().all(|&v| v == first) || transfer.iter().all(|&h| h == dc) {
        let gain = f64::from(dc.re);
        return from_buffer(
            input,
            input
                .iter()
                .map(|&v| (f64::from(v) * gain) as f32)
                .collect(),
        );
    }
    let mut work = FftWorkspace {
        real: input.iter().copied().map(f64::from).collect(),
        ..FftWorkspace::default()
    };
    if work.real.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    let plan = RealFft::new(dims)?;
    if work.real[1..].iter().all(|&v| v == 0.0) {
        work.spectrum
            .resize(plan.spectrum_len(), Complex64::from(f64::from(first)));
    } else {
        let sum = compensated_sum(work.real.iter().copied());
        plan.forward(&mut work);
        work.spectrum[0] = Complex64::from(sum);
    }
    let origin = plan.apply_transfer(&mut work.spectrum, transfer);
    plan.inverse(&mut work);
    work.real[0] = origin / input.len() as f64;
    from_buffer(input, work.real.into_iter().map(|v| v as f32).collect())
}

impl RealFft {
    /// Apply a natural-order transfer to the packed spectrum. The origin
    /// is accumulated before combining opposite frequencies so that small
    /// terms survive cancellation of much larger ones.
    fn apply_transfer(&self, data: &mut [Complex64], transfer: &[Complex32]) -> f64 {
        let [depth, height, width] = self.dims;
        let mut origin = Accumulator::default();
        // The last pass leaves depth contiguous for volumes and height
        // contiguous for images. Read the transfer in row-major order.
        let packed = |z, y, x| {
            if depth == 1 {
                x * height + y
            } else {
                (y * self.half + x) * depth + z
            }
        };
        for z in 0..depth {
            for y in 0..height {
                let mz = mirror(z, depth);
                let my = mirror(y, height);
                let row = (z * height + y) * width;
                let other = (mz * height + my) * width;
                for x in 0..self.half {
                    let both = x == 0 || x * 2 == width;
                    if both && row > other {
                        continue;
                    }
                    let i = row + x;
                    let j = other + mirror(x, width);
                    let k = packed(z, y, x);
                    let value = if both {
                        (data[k] + data[packed(mz, my, x)].conj()) * 0.5
                    } else {
                        data[k]
                    };
                    let left = widen(transfer[i]);
                    let right = widen(transfer[j]);
                    origin.add(value.re * left.re);
                    if i != j {
                        origin.add(value.re * right.re);
                        origin.add(value.im * right.im);
                        origin.add(-value.im * left.im);
                    }
                    data[k] = value * ((left + right.conj()) * 0.5);
                    if both && i != j {
                        data[packed(mz, my, x)] = data[k].conj();
                    }
                }
            }
        }
        origin.total()
    }
}

/// Index of the negative frequency on a periodic axis.
fn mirror(index: usize, len: usize) -> usize {
    if index == 0 { 0 } else { len - index }
}

/// Pair opposite frequencies along every axis. A real signal has conjugate
/// pairs, and only the Hermitian part of a transfer contributes to real output.
/// Remove the discarded imaginary signal before it can swamp the real part.
fn real_pairs(data: &mut [Complex64], [depth, height, width]: Dims) {
    for z in 0..depth {
        for y in 0..height {
            let row = (z * height + y) * width;
            let other = (mirror(z, depth) * height + mirror(y, height)) * width;
            if row > other {
                continue;
            }
            let end = if row == other { width / 2 + 1 } else { width };
            for x in 0..end {
                let i = row + x;
                let j = other + mirror(x, width);
                let value = (data[i] + data[j].conj()) * 0.5;
                data[i] = value;
                if i != j {
                    data[j] = value.conj();
                }
            }
        }
    }
}

/// Transform uniform arrays and impulses at index zero exactly. Otherwise
/// roundoff can introduce energy at frequencies that should be absent.
fn full_transform(data: &mut Vec<Complex64>, dims: Dims, inverse: bool) {
    let first = data[0];
    if data[1..].iter().all(|&z| z == ZERO) {
        data.fill(first);
    } else if data[1..].iter().all(|&z| z == first) {
        data[0] = first * data.len() as f64;
        data[1..].fill(ZERO);
    } else {
        fft_natural(data, dims, inverse);
    }
}

/// Scale the real output of the inverse transform before narrowing it.
fn inverse_real<D: Dimension>(
    mut data: Vec<Complex64>,
    dims: Dims,
    shape: D,
    origin: f64,
) -> Result<Array<f32, D>> {
    full_transform(&mut data, dims, true);
    data[0].re = origin;
    let len = data.len() as f64;
    let real: Vec<f32> = data
        .into_iter()
        .map(|value| (value.re / len) as f32)
        .collect();
    finite(&real)?;
    Array::from_shape_vec(shape, real).map_err(|_| Error::DimensionMismatch)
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
    fn packed_samples_know_their_frequency() {
        for dims in [
            [1, 1, 1],
            [1, 6, 8],
            [1, 7, 9],
            [4, 5, 6],
            [3, 1, 7],
            [5, 3, 1],
        ] {
            let [depth, height, width] = dims;
            let input =
                Array3::from_shape_fn(dims, |(z, y, x)| pattern((z * height + y) * width + x));
            let full = fft_forward_real(&input).unwrap();
            let plan = RealFft::new(dims).unwrap();
            let mut workspace = FftWorkspace {
                real: input.iter().copied().map(f64::from).collect(),
                ..FftWorkspace::default()
            };
            plan.forward(&mut workspace);
            assert_eq!(workspace.spectrum.len(), depth * height * (width / 2 + 1));
            for (index, value) in workspace.spectrum.iter().enumerate() {
                let expected = full[plan.frequency(index)];
                assert!((value.re - f64::from(expected.re)).abs() < 1e-5);
                assert!((value.im - f64::from(expected.im)).abs() < 1e-5);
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
