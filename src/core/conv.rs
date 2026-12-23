//! Boundary-aware convolution operator with an exact adjoint.
//!
//! The forward model is `y = V E x`: extend the image `x` by the selected
//! [`Boundary`], convolve, and keep the samples that line up with the image.
//! The adjoint is `E' V'`, so gradients, sensitivities, and Krylov recurrences
//! stay consistent at the image border for every boundary mode.
//!
//! Without a boundary, `x` itself includes the strip outside the frame that the
//! kernel can see, and `y = V x`. Solvers then estimate that strip like any other
//! part of the scene instead of assuming what it contains.

use std::cell::{OnceCell, RefCell};

use num_complex::Complex64;

use super::fft::{FftWorkspace, RealFft};
use super::grid::{Dims, is_fast_len, map_index, next_fast_len, volume};
use super::ops::Accumulator;
use super::parallel::for_chunks;
use super::validate::finite;
use crate::{Boundary, Error, Result};

/// Sentinel for an extended coordinate filled with zero.
const OUTSIDE: usize = usize::MAX;

/// Measured cost of one FFT grid sample and `log2` factor, in kernel taps.
const FFT_COST: f64 = 4.0;

/// Convolution with a fixed kernel, image size, and boundary model.
pub(crate) struct Convolution {
    /// Scene dimensions, including the unknown border for an open frame.
    input: Dims,
    /// Measured frame dimensions.
    output: Dims,
    /// Extents shared by all kernels used with this operator.
    kernel: Dims,
    /// Edge rule shared by every kernel used by the operator.
    boundary: Option<Boundary>,
    /// Number of nonzero taps above which an FFT is cheaper.
    crossover: f64,
    /// Extension and crop maps in depth, height, width order.
    axes: [Axis; 3],
    /// Prepared spatial or spectral representation of the kernel.
    backend: Backend,
    /// Reused by successive forward and transpose operations.
    workspace: RefCell<Workspace>,
}

/// Scratch buffers shared across applications of the same operator.
#[derive(Default)]
struct Workspace {
    /// The direct path also uses the real buffer for boundary extension.
    fft: FftWorkspace,
    /// Direct adjoint contributions, or coincident periodic kernel samples.
    sums: Vec<Accumulator>,
    /// Retained between calls to the kernel adjoint.
    image_spectrum: Vec<Complex64>,
}

/// How one image axis maps to its boundary-extended version.
struct Axis {
    /// Image coordinate for each extended coordinate, or [`OUTSIDE`].
    source: Vec<usize>,
    /// Border positions grouped by the coordinate they repeat.
    repeats: Vec<usize>,
    /// Extended samples in front of input coordinate zero.
    before: usize,
    /// Input coordinate of the first frame sample.
    origin: usize,
    /// Position of the first output sample in the convolved buffer.
    offset: usize,
    /// The transform itself wraps this axis, so no extension is stored.
    circular: bool,
}

/// Representation chosen from the relative costs of the two algorithms.
enum Backend {
    /// Evaluate the valid convolution in the spatial domain.
    Direct {
        /// Kernel samples reversed along every axis.
        reversed: Vec<f32>,
    },
    /// Multiply spectra on a padded or circular grid.
    Fft {
        /// Forward and inverse transforms for the working grid.
        plan: RealFft,
        /// Working dimensions, possibly rounded up to fast transform lengths.
        grid: Dims,
        /// Original samples for direct evaluation of high-contrast data.
        samples: Box<[f32]>,
        /// Nonzero tap magnitudes after zero padding and periodic folding.
        tap_range: (f64, f64),
        /// Lazily prepared spatial operator, retained until the kernel changes.
        local: OnceCell<Option<Box<Convolution>>>,
        /// Half-spectrum of the kernel in the plan's storage order.
        transfer: Vec<Complex64>,
    },
}

/// Bounds on the operator norm used to choose stable step sizes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NormBounds {
    /// Squared response between unit constant vectors, a lower bound on `||A||^2`.
    lower: f64,
    /// Product of bounds on the maximum absolute row and column sums.
    pub(crate) upper: f64,
}

impl NormBounds {
    /// Lipschitz constant that keeps plain gradient steps strictly below `2 / L`.
    ///
    /// The upper bound can be loose near mirrored borders. Dividing it by `1.9`
    /// still guarantees convergence and avoids needlessly short steps.
    pub(crate) fn gradient_lipschitz(self) -> f64 {
        self.lower.max(self.upper / 1.9)
    }
}

impl Convolution {
    /// Build the operator that produces a blurred frame of size `frame`.
    ///
    /// Without a `boundary`, the input is larger than the frame. See
    /// [`Self::input_dims`].
    pub(crate) fn new(
        kernel: &[f32],
        kernel_dims: Dims,
        frame: Dims,
        boundary: Option<Boundary>,
    ) -> Result<Self> {
        Self::with_backend(kernel, kernel_dims, frame, boundary, None)
    }

    /// Plan the operation, optionally forcing a backend for comparison tests.
    fn with_backend(
        kernel: &[f32],
        kernel_dims: Dims,
        frame: Dims,
        boundary: Option<Boundary>,
        force_fft: Option<bool>,
    ) -> Result<Self> {
        let frame_len = volume(frame)?;
        validate_kernel(kernel, kernel_dims)?;
        let mut extended = [0; 3];
        let mut grid = [0; 3];
        for axis in 0..3 {
            extended[axis] = frame[axis]
                .checked_add(kernel_dims[axis] - 1)
                .ok_or(Error::InvalidParameter)?;
            grid[axis] = if is_circular(frame[axis], boundary) {
                frame[axis]
            } else {
                next_fast_len(extended[axis])
            };
        }
        let grid_len = volume(grid)? as f64;
        let taps = kernel.iter().filter(|value| **value != 0.0).count();
        let fft_cost = FFT_COST * grid_len * grid_len.log2().max(1.0);
        let crossover = fft_cost / frame_len as f64;
        let use_fft = force_fft.unwrap_or(taps as f64 > crossover);
        if !use_fft {
            // The direct backend explicitly extends even periodic axes.
            volume(extended)?;
        }

        let axes =
            [0, 1, 2].map(|axis| Axis::new(frame[axis], kernel_dims[axis], boundary, use_fft));
        let backend = if use_fft {
            Backend::Fft {
                plan: RealFft::new(grid)?,
                grid,
                samples: vec![0.0; kernel.len()].into_boxed_slice(),
                tap_range: (0.0, 0.0),
                local: OnceCell::new(),
                transfer: Vec::new(),
            }
        } else {
            Backend::Direct {
                reversed: Vec::new(),
            }
        };
        let mut operator = Self {
            input: [0, 1, 2].map(|axis| match boundary {
                Some(_) => frame[axis],
                None => axes[axis].source.len(),
            }),
            output: frame,
            kernel: kernel_dims,
            boundary,
            crossover,
            axes,
            backend,
            workspace: RefCell::default(),
        };
        operator.load_kernel(kernel);
        Ok(operator)
    }

    /// Reuse the plan and index maps unless the new kernel changes the preferred backend.
    /// An invalid replacement leaves the current kernel intact.
    pub(crate) fn set_kernel(&mut self, kernel: &[f32]) -> Result<()> {
        validate_kernel(kernel, self.kernel)?;
        let taps = kernel.iter().filter(|&&v| v != 0.0).count();
        if (taps as f64 > self.crossover) != matches!(self.backend, Backend::Fft { .. }) {
            *self = Self::new(kernel, self.kernel, self.output, self.boundary)?;
        } else {
            self.load_kernel(kernel);
        }
        Ok(())
    }

    /// Prepare a validated kernel in the chosen backend's storage order.
    fn load_kernel(&mut self, kernel: &[f32]) {
        match &mut self.backend {
            Backend::Direct { reversed } => {
                reversed.clear();
                reversed.extend(kernel.iter().rev().copied());
            }
            Backend::Fft {
                plan,
                grid,
                samples,
                tap_range,
                local,
                transfer,
            } => {
                local.take();
                samples.copy_from_slice(kernel);
                let Workspace { fft, sums, .. } = self.workspace.get_mut();
                let len = grid.iter().product();
                let position = |i| lag_position(i, self.kernel, *grid, &self.axes);
                fft.real.clear();
                if self.kernel.iter().zip(grid.iter()).any(|(k, n)| k > n) {
                    // Multiple taps can wrap onto one grid point on circular axes.
                    sums.clear();
                    sums.resize(len, Accumulator::default());
                    for (index, &value) in kernel.iter().enumerate() {
                        sums[position(index)].add(f64::from(value));
                    }
                    fft.real.extend(sums.iter().map(|sum| sum.total()));
                } else {
                    fft.real.resize(len, 0.0);
                    for (index, &value) in kernel.iter().enumerate() {
                        // With zero padding, off-frame taps cannot contribute.
                        // Including them can swamp the entire visible response.
                        if visible(index, self.kernel, self.output, self.boundary) {
                            fft.real[position(index)] = f64::from(value);
                        }
                    }
                }
                *tap_range = magnitudes(&fft.real);
                plan.forward(fft);
                std::mem::swap(transfer, &mut fft.spectrum);
            }
        }
    }

    /// The FFT mixes distant samples. Use local sums if the contrast consumes
    /// the extra precision, or rounding a subnormal product could change a tie.
    fn local_fallback(&self, input: &[f32], weights: Option<&[f32]>) -> Option<&Self> {
        let Backend::Fft {
            samples,
            tap_range,
            local,
            ..
        } = &self.backend
        else {
            return None;
        };
        let (min, max) = magnitudes(input);
        // For the kernel adjoint the second operand is the residual plane.
        let (other_min, other_max) = weights.map_or(*tap_range, magnitudes);
        let tiny = max * other_max < f64::from(f32::MIN_POSITIVE);
        if max == 0.0
            || other_max == 0.0
            || !(tiny || wide_range(min, max) || wide_range(other_min, other_max))
        {
            return None;
        }
        // A circular axis can save enough space that explicit extension would
        // exceed the allocation limit. In that case keep the wider FFT.
        local
            .get_or_init(|| {
                Self::with_backend(
                    samples,
                    self.kernel,
                    self.output,
                    self.boundary,
                    Some(false),
                )
                .ok()
                .map(Box::new)
            })
            .as_deref()
    }

    /// Size of the scene that solvers estimate.
    pub(crate) fn input_dims(&self) -> Dims {
        self.input
    }

    /// Dimensions of the observed frame.
    pub(crate) fn output_dims(&self) -> Dims {
        self.output
    }

    /// Number of samples in the estimated scene.
    pub(crate) fn input_len(&self) -> usize {
        self.input.iter().product()
    }

    /// Number of samples in the observed frame.
    pub(crate) fn output_len(&self) -> usize {
        self.output.iter().product()
    }

    /// Position of the frame inside the estimated scene.
    fn frame_rows(&self) -> impl Iterator<Item = (usize, std::ops::Range<usize>)> + use<> {
        let [_, height, width] = self.input;
        let [fd, fh, fw] = self.output;
        let origin = [0, 1, 2].map(|axis| self.axes[axis].origin);
        (0..fd * fh).map(move |row| {
            let (z, y) = (row / fh + origin[0], row % fh + origin[1]);
            let start = (z * height + y) * width + origin[2];
            (row * fw, start..start + fw)
        })
    }

    /// Cut the frame out of an estimated scene.
    pub(crate) fn frame(&self, scene: Vec<f32>) -> Vec<f32> {
        debug_assert_eq!(scene.len(), self.input_len());
        if self.input == self.output {
            return scene;
        }
        let mut output = Vec::with_capacity(self.output_len());
        for (_, range) in self.frame_rows() {
            output.extend_from_slice(&scene[range]);
        }
        output
    }

    /// Write frame samples into `scene` and leave the rest unchanged.
    pub(crate) fn insert_frame(&self, frame: &[f32], scene: &mut [f32]) {
        debug_assert_eq!(frame.len(), self.output_len());
        debug_assert_eq!(scene.len(), self.input_len());
        for (start, range) in self.frame_rows() {
            let width = range.len();
            scene[range].copy_from_slice(&frame[start..start + width]);
        }
    }

    /// Spatial dimensions after extension and before FFT padding.
    fn extended(&self) -> Dims {
        [0, 1, 2].map(|axis| self.axes[axis].source.len())
    }

    /// Blur `input`.
    pub(crate) fn apply(&self, input: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.input_len());
        if let Some(local) = self.local_fallback(input, None) {
            return local.apply(input);
        }
        let workspace = &mut self.workspace.borrow_mut().fft;
        let mut output = vec![0.0; self.output_len()];
        match &self.backend {
            Backend::Direct { reversed } => {
                let extended = self.extended();
                self.extend(input, &mut workspace.real, extended);
                self.gather(&workspace.real, extended, reversed, &mut output);
            }
            Backend::Fft {
                plan,
                grid,
                transfer,
                ..
            } => {
                self.extend(input, &mut workspace.real, *grid);
                plan.forward(workspace);
                for (value, h) in workspace.spectrum.iter_mut().zip(transfer) {
                    *value *= h;
                }
                plan.inverse(workspace);
                self.crop(&workspace.real, *grid, &mut output);
            }
        }
        output
    }

    /// Apply the exact transpose of [`Self::apply`].
    pub(crate) fn adjoint(&self, input: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.output_len());
        if let Some(local) = self.local_fallback(input, None) {
            return local.adjoint(input);
        }
        let mut work = self.workspace.borrow_mut();
        let Workspace {
            fft: workspace,
            sums,
            ..
        } = &mut *work;
        let mut output = vec![0.0; self.input_len()];
        match &self.backend {
            Backend::Direct { reversed } => {
                let extended = self.extended();
                self.scatter(input, reversed, sums, extended);
                self.fold(sums, extended, &mut output, |v| v as f32);
            }
            Backend::Fft {
                plan,
                grid,
                transfer,
                ..
            } => {
                self.embed(input, &mut workspace.real, *grid);
                plan.forward(workspace);
                for (value, h) in workspace.spectrum.iter_mut().zip(transfer) {
                    *value *= h.conj();
                }
                plan.inverse(workspace);
                self.fold(&workspace.real, *grid, &mut output, |v| v as f32);
            }
        }
        output
    }

    /// Derivative of `<weights, A(kernel) image>` with respect to each kernel sample.
    ///
    /// This is the adjoint with the roles of image and kernel exchanged, which
    /// blind solvers need for their PSF updates.
    pub(crate) fn kernel_adjoint(&self, image: &[f32], weights: &[f32]) -> Vec<f32> {
        debug_assert_eq!(image.len(), self.input_len());
        debug_assert_eq!(weights.len(), self.output_len());
        if let Some(local) = self.local_fallback(image, Some(weights)) {
            return local.kernel_adjoint(image, weights);
        }
        let kernel_len = self.kernel[0] * self.kernel[1] * self.kernel[2];
        let mut output = vec![0.0; kernel_len];
        let mut work = self.workspace.borrow_mut();
        let Workspace {
            fft: workspace,
            image_spectrum,
            ..
        } = &mut *work;
        match &self.backend {
            Backend::Direct { .. } => {
                let extended = self.extended();
                self.extend(image, &mut workspace.real, extended);
                let source = &workspace.real;
                let kernel = self.kernel;
                let [depth, height, width] = self.output;
                for_chunks(
                    &mut output,
                    1,
                    || (),
                    |(), index, value| {
                        let lag = unravel(kernel_len - 1 - index, kernel);
                        let mut sum = Accumulator::default();
                        for z in 0..depth {
                            for y in 0..height {
                                let row = (z * height + y) * width;
                                let start = ((z + lag[0]) * extended[1] + y + lag[1]) * extended[2]
                                    + lag[2];
                                for (&w, &x) in weights[row..row + width]
                                    .iter()
                                    .zip(&source[start..start + width])
                                {
                                    sum.add(f64::from(w) * x);
                                }
                            }
                        }
                        value[0] = sum.total() as f32;
                    },
                );
            }
            Backend::Fft { plan, grid, .. } => {
                self.extend(image, &mut workspace.real, *grid);
                plan.forward(workspace);
                std::mem::swap(&mut workspace.spectrum, image_spectrum);
                self.embed(weights, &mut workspace.real, *grid);
                plan.forward(workspace);
                for (value, x) in workspace.spectrum.iter_mut().zip(image_spectrum.iter()) {
                    *value *= x.conj();
                }
                plan.inverse(workspace);
                for (index, value) in output.iter_mut().enumerate() {
                    if visible(index, self.kernel, self.output, self.boundary) {
                        let position = lag_position(index, self.kernel, *grid, &self.axes);
                        *value = workspace.real[position] as f32;
                    }
                }
            }
        }
        output
    }

    /// Bound the squared operator norm independently of FFT roundoff.
    ///
    /// The absolute tap mass bounds every row sum. It also bounds each column
    /// sum unless the extension repeats samples unevenly. In that case compute
    /// the column sums by folding the absolute kernel convolved with a box.
    pub(crate) fn norm_bounds(
        &self,
        kernel: &[f32],
        boundary: Option<Boundary>,
    ) -> Result<NormBounds> {
        let matches = match &self.backend {
            Backend::Direct { reversed } => reversed.iter().rev().eq(kernel),
            Backend::Fft { samples, .. } => samples.as_ref() == kernel,
        };
        if boundary != self.boundary || !matches {
            return Err(Error::InvalidParameter);
        }

        // A constant test vector gives a lower bound even with zero padding,
        // where the response is not constant. Count the visible sites per tap.
        let mut mass = Accumulator::default();
        let mut response = Accumulator::default();
        for (i, &tap) in kernel.iter().enumerate() {
            let mut count = self.output_len();
            if boundary == Some(Boundary::Zero) {
                let coord = unravel(i, self.kernel);
                count = (0..3)
                    .map(|a| self.output[a].saturating_sub(coord[a].abs_diff(self.kernel[a] / 2)))
                    .product();
                if count == 0 {
                    continue;
                }
            }
            mass.add(f64::from(tap.abs()));
            response.add(f64::from(tap) * count as f64);
        }
        let rows = mass.total();
        let columns = match boundary {
            Some(Boundary::Reflect | Boundary::Symmetric | Boundary::Replicate) => {
                self.max_column_sum(kernel)
            }
            _ => rows,
        };
        let lower = response.total().powi(2) / (self.input_len() as f64 * self.output_len() as f64);
        // Allow for rounding in the box sums and in single-precision outputs.
        let upper = rows * columns * 1.0001;
        if !upper.is_finite() || upper <= 0.0 {
            return Err(Error::InvalidPsf);
        }
        Ok(NormBounds { lower, upper })
    }

    /// Sum contributions to each input sample in linear time. Each tap adds a
    /// constant over a translated frame. Form these box sums one axis at a
    /// time by differencing prefix sums, then transpose the extension.
    fn max_column_sum(&self, kernel: &[f32]) -> f64 {
        let dims = self.extended();
        let mut work = self.workspace.borrow_mut();
        let data = &mut work.fft.real;
        data.clear();
        data.resize(dims.iter().product(), 0.0);
        for (i, &tap) in kernel.iter().rev().enumerate() {
            let [z, y, x] = unravel(i, self.kernel);
            data[(z * dims[1] + y) * dims[2] + x] = f64::from(tap.abs());
        }
        let mut stride = 1;
        for axis in (0..3).rev() {
            let block = dims[axis] * stride;
            let window = self.output[axis] * stride;
            if window > stride {
                for line in data.chunks_exact_mut(block) {
                    for i in stride..block {
                        line[i] += line[i - stride];
                    }
                    for i in (window..block).rev() {
                        line[i] -= line[i - window];
                    }
                }
            }
            stride = block;
        }
        let mut columns = vec![0.; self.input_len()];
        self.fold(data, dims, &mut columns, |v| v);
        columns.into_iter().fold(0.0, f64::max)
    }

    /// Fill `target` with the boundary-extended image and zeros elsewhere.
    fn extend(&self, input: &[f32], target: &mut Vec<f64>, dims: Dims) {
        target.resize(dims[0] * dims[1] * dims[2], 0.0);
        let [_, height, width] = self.input;
        let [za, ya, xa] = &self.axes;
        for_chunks(
            target,
            dims[2],
            || (),
            |(), index, row| {
                let (z, y) = (index / dims[1], index % dims[1]);
                let source_z = za.source.get(z).copied().unwrap_or(OUTSIDE);
                let source_y = ya.source.get(y).copied().unwrap_or(OUTSIDE);
                if source_z == OUTSIDE || source_y == OUTSIDE {
                    row.fill(0.0);
                    return;
                }
                let line = &input[(source_z * height + source_y) * width..][..width];
                for (dest, &sample) in row[xa.before..xa.before + width].iter_mut().zip(line) {
                    *dest = f64::from(sample);
                }
                for x in xa.border(width) {
                    row[x] = match xa.source[x] {
                        OUTSIDE => 0.0,
                        source => f64::from(line[source]),
                    };
                }
                row[xa.source.len()..].fill(0.0);
            },
        );
    }

    /// Transpose of [`Self::extend`].
    fn fold<T: Copy + Into<Accumulator> + Sync, U: Send>(
        &self,
        source: &[T],
        dims: Dims,
        output: &mut [U],
        cast: impl Fn(f64) -> U + Sync + Send,
    ) {
        let [_, height, width] = self.input;
        let [za, ya, xa] = &self.axes;
        // Each worker owns a complete destination row, including all of its
        // repeated border samples. Round only after folding all three axes.
        for_chunks(
            output,
            width,
            || vec![Accumulator::default(); width],
            |sums, index, line| {
                sums.fill(Accumulator::default());
                for z in za.positions(index / height) {
                    for y in ya.positions(index % height) {
                        let row = &source[(z * dims[1] + y) * dims[2]..][..dims[2]];
                        for (sum, &sample) in sums.iter_mut().zip(&row[xa.before..]) {
                            sum.merge(sample.into());
                        }
                        for &x in &xa.repeats {
                            sums[xa.source[x]].merge(row[x].into());
                        }
                    }
                }
                for (value, &sum) in line.iter_mut().zip(sums.iter()) {
                    *value = cast(sum.total());
                }
            },
        );
    }

    /// Copy the output window of a convolved grid.
    fn crop(&self, source: &[f64], dims: Dims, output: &mut [f32]) {
        let [_, height, width] = self.output;
        let [oz, oy, ox] = [0, 1, 2].map(|axis| self.axes[axis].offset);
        for (index, line) in output.chunks_mut(width).enumerate() {
            let (z, y) = (index / height, index % height);
            let start = ((z + oz) * dims[1] + y + oy) * dims[2] + ox;
            for (value, &sample) in line.iter_mut().zip(&source[start..start + width]) {
                *value = sample as f32;
            }
        }
    }

    /// Transpose of [`Self::crop`].
    fn embed(&self, input: &[f32], target: &mut Vec<f64>, dims: Dims) {
        target.clear();
        target.resize(dims[0] * dims[1] * dims[2], 0.0);
        let [_, height, width] = self.output;
        let [oz, oy, ox] = [0, 1, 2].map(|axis| self.axes[axis].offset);
        for (index, line) in input.chunks(width).enumerate() {
            let (z, y) = (index / height, index % height);
            let start = ((z + oz) * dims[1] + y + oy) * dims[2] + ox;
            for (value, &sample) in target[start..start + width].iter_mut().zip(line) {
                *value = f64::from(sample);
            }
        }
    }

    /// Direct valid-region convolution of an extended image.
    fn gather(&self, extended: &[f64], dims: Dims, reversed: &[f32], output: &mut [f32]) {
        let [_, height, width] = self.output;
        let [kd, kh, kw] = self.kernel;
        for_chunks(
            output,
            width,
            || vec![Accumulator::default(); width],
            |sums, index, row| {
                sums.fill(Accumulator::default());
                let (z, y) = (index / height, index % height);
                for kz in 0..kd {
                    for ky in 0..kh {
                        let start = ((z + kz) * dims[1] + y + ky) * dims[2];
                        let taps = &reversed[(kz * kh + ky) * kw..][..kw];
                        let source = &extended[start..start + width + kw - 1];
                        add_filtered(sums, source, taps);
                    }
                }
                for (value, &sum) in row.iter_mut().zip(sums.iter()) {
                    *value = sum.total() as f32;
                }
            },
        );
    }

    /// Transpose of [`Self::gather`].
    fn scatter(&self, input: &[f32], reversed: &[f32], target: &mut Vec<Accumulator>, dims: Dims) {
        target.resize(dims[0] * dims[1] * dims[2], Accumulator::default());
        let [depth, height, width] = self.output;
        let [kd, kh, kw] = self.kernel;
        for_chunks(
            target,
            dims[2],
            || (),
            |(), index, row| {
                row.fill(Accumulator::default());
                let (z, y) = (index / dims[1], index % dims[1]);
                for kz in z.saturating_sub(depth - 1)..kd.min(z + 1) {
                    for ky in y.saturating_sub(height - 1)..kh.min(y + 1) {
                        let start = ((z - kz) * height + y - ky) * width;
                        let line = &input[start..start + width];
                        for (kx, tap) in reversed[(kz * kh + ky) * kw..][..kw].iter().enumerate() {
                            if *tap != 0.0 {
                                for (value, sample) in row[kx..kx + width].iter_mut().zip(line) {
                                    value.add(f64::from(*tap) * f64::from(*sample));
                                }
                            }
                        }
                    }
                }
            },
        );
    }
}

impl Axis {
    /// Prepare the index maps once so all iterations use the same alignment.
    fn new(frame: usize, kernel: usize, boundary: Option<Boundary>, use_fft: bool) -> Self {
        if use_fft && is_circular(frame, boundary) {
            return Self {
                source: (0..frame).collect(),
                repeats: Vec::new(),
                before: 0,
                origin: 0,
                offset: 0,
                circular: true,
            };
        }
        // Output `i` reads samples `i + center - (kernel - 1) ..= i + center`.
        let margin = kernel - 1 - kernel / 2;
        let extended = 0..frame + kernel - 1;
        let (source, before, origin) = match boundary {
            Some(boundary) => {
                let source = extended.map(|index| {
                    map_index(index as i64 - margin as i64, frame, boundary).unwrap_or(OUTSIDE)
                });
                (source.collect(), margin, 0)
            }
            None => (extended.collect(), 0, margin),
        };
        let mut axis = Self {
            source,
            repeats: Vec::new(),
            before,
            origin,
            offset: kernel - 1,
            circular: false,
        };
        if boundary.is_some_and(|rule| rule != Boundary::Zero) {
            // Index only repeated coordinates. This keeps the transpose from
            // scanning the entire border for every row of a tall image.
            axis.repeats = axis.border(frame).collect();
            axis.repeats.sort_by_key(|&i| axis.source[i]);
        }
        axis
    }

    /// Extended coordinates that lie outside the image.
    fn border(&self, image: usize) -> impl Iterator<Item = usize> {
        (0..self.before).chain(self.before + image..self.source.len())
    }

    /// All extended coordinates that contribute to one input coordinate.
    fn positions(&self, index: usize) -> impl Iterator<Item = usize> {
        let start = self.repeats.partition_point(|&i| self.source[i] < index);
        let copies = self.repeats[start..]
            .iter()
            .copied()
            .take_while(move |&i| self.source[i] == index);
        std::iter::once(self.before + index).chain(copies)
    }
}

/// Check the sample count and values before allocating plans or replacing a kernel.
fn validate_kernel(kernel: &[f32], dims: Dims) -> Result<()> {
    if kernel.len() != volume(dims)? {
        return Err(Error::DimensionMismatch);
    }
    finite(kernel)
}

/// Whether an FFT grid can use the image length itself as the period.
fn is_circular(frame: usize, boundary: Option<Boundary>) -> bool {
    boundary == Some(Boundary::Periodic) && is_fast_len(frame)
}

/// Accumulate a valid-mode 1D correlation without rounding between taps.
fn add_filtered(output: &mut [Accumulator], source: &[f64], taps: &[f32]) {
    for (shift, &tap) in taps.iter().enumerate() {
        if tap != 0.0 {
            for (sum, &x) in output.iter_mut().zip(&source[shift..]) {
                sum.add(f64::from(tap) * x);
            }
        }
    }
}

/// Whether any output can see this tap. A zero-padded frame of length n
/// admits displacements from -(n-1) through n-1 on that axis.
fn visible(index: usize, kernel: Dims, frame: Dims, boundary: Option<Boundary>) -> bool {
    if boundary != Some(Boundary::Zero) {
        return true;
    }
    let p = unravel(index, kernel);
    (0..3).all(|a| p[a].abs_diff(kernel[a] / 2) < frame[a])
}

/// Magnitude range of nonzero samples, with a zero maximum for a blank plane.
fn magnitudes(data: &[impl Copy + Into<f64>]) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut max = 0.0_f64;
    for v in data.iter().map(|&x| x.into().abs()).filter(|&x| x != 0.0) {
        min = min.min(v);
        max = max.max(v);
    }
    (min, max)
}

/// The transform has 29 more significant bits than one output sample.
fn wide_range(min: f64, max: f64) -> bool {
    max * f64::EPSILON > min * f64::from(f32::EPSILON)
}

/// Convert a row-major index into depth, row, and column coordinates.
fn unravel(index: usize, dims: Dims) -> Dims {
    [
        index / (dims[1] * dims[2]),
        index / dims[2] % dims[1],
        index % dims[2],
    ]
}

/// Grid position that stores kernel sample `index`.
fn lag_position(index: usize, kernel: Dims, grid: Dims, axes: &[Axis; 3]) -> usize {
    let coordinate = unravel(index, kernel);
    let mut position = 0;
    for axis in 0..3 {
        let lag = if axes[axis].circular {
            let shifted = coordinate[axis] as i64 - (kernel[axis] / 2) as i64;
            shifted.rem_euclid(grid[axis] as i64) as usize
        } else {
            coordinate[axis]
        };
        position = position * grid[axis] + lag;
    }
    position
}

#[cfg(test)]
mod tests {
    use super::{Backend, Convolution};
    use crate::core::grid::{Dims, map_index};
    use crate::core::ops::dot;
    use crate::{Boundary, Error};

    const BOUNDARIES: [Option<Boundary>; 6] = [
        Some(Boundary::Zero),
        Some(Boundary::Replicate),
        Some(Boundary::Reflect),
        Some(Boundary::Symmetric),
        Some(Boundary::Periodic),
        None,
    ];

    /// `(image, kernel)` pairs covering odd, even, singleton, and oversized kernels.
    const SHAPES: [(Dims, Dims); 9] = [
        ([1, 8, 9], [1, 3, 5]),
        ([1, 7, 10], [1, 4, 2]),
        ([1, 1, 12], [1, 1, 5]),
        ([4, 6, 5], [3, 3, 2]),
        ([5, 4, 8], [2, 5, 3]),
        ([1, 4, 5], [1, 9, 7]),
        ([1, 6, 6], [1, 1, 1]),
        ([2, 3, 1], [4, 5, 2]),
        ([3, 7, 4], [2, 2, 5]),
    ];

    fn samples(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|index| ((index * 7919 + seed * 104_729) % 997) as f32 / 997.0)
            .collect()
    }

    fn len(dims: Dims) -> usize {
        dims.iter().product()
    }

    /// Independent definition: `y[i] = sum_j k[j] x[i + center - j]`.
    fn reference(x: &[f32], image: Dims, k: &[f32], kernel: Dims, boundary: Boundary) -> Vec<f32> {
        let mut output = Vec::new();
        for z in 0..image[0] {
            for y in 0..image[1] {
                for x_out in 0..image[2] {
                    let at = [z, y, x_out];
                    let mut sum = 0.0_f64;
                    for (j, tap) in k.iter().enumerate() {
                        let lag = super::unravel(j, kernel);
                        let source: Option<Vec<usize>> = (0..3)
                            .map(|axis| {
                                let index = (at[axis] + kernel[axis] / 2) as i64 - lag[axis] as i64;
                                map_index(index, image[axis], boundary)
                            })
                            .collect();
                        if let Some(s) = source {
                            let index = (s[0] * image[1] + s[1]) * image[2] + s[2];
                            sum += f64::from(*tap) * f64::from(x[index]);
                        }
                    }
                    output.push(sum as f32);
                }
            }
        }
        output
    }

    fn for_each_operator(check: impl Fn(&Convolution, &[f32], Dims, Dims, Option<Boundary>)) {
        for (image, kernel) in SHAPES {
            let taps = samples(len(kernel), 3);
            for boundary in BOUNDARIES {
                for use_fft in [false, true] {
                    let op =
                        Convolution::with_backend(&taps, kernel, image, boundary, Some(use_fft))
                            .unwrap();
                    check(&op, &taps, image, kernel, boundary);
                }
            }
        }
    }

    #[test]
    fn both_backends_match_the_definition_for_every_boundary() {
        for_each_operator(|op, taps, image, kernel, boundary| {
            let Some(boundary) = boundary else {
                return;
            };
            let x = samples(len(image), 1);
            let expected = reference(&x, image, taps, kernel, boundary);
            for (a, b) in op.apply(&x).iter().zip(&expected) {
                assert!((a - b).abs() < 2e-5, "{image:?} {kernel:?} {boundary:?}");
            }
        });
    }

    #[test]
    fn an_open_border_sees_the_scene_around_the_frame() {
        // Blurring a large scene and cutting out the middle is what a camera does.
        for (frame, kernel) in SHAPES {
            let taps = samples(len(kernel), 3);
            for use_fft in [false, true] {
                let op =
                    Convolution::with_backend(&taps, kernel, frame, None, Some(use_fft)).unwrap();
                let scene = samples(op.input_len(), 1);
                let dims = op.input_dims();
                let blurred = reference(&scene, dims, &taps, kernel, Boundary::Zero);
                let expected = op.frame(blurred);
                for (a, b) in op.apply(&scene).iter().zip(&expected) {
                    assert!((a - b).abs() < 2e-5, "{frame:?} {kernel:?}");
                }
                let mut copy = vec![0.0; scene.len()];
                op.insert_frame(&expected, &mut copy);
                assert_eq!(op.frame(copy), expected);
            }
        }
    }

    #[test]
    fn even_kernel_places_the_extra_sample_after_the_frame() {
        for use_fft in [false, true] {
            let op = Convolution::with_backend(
                &[1.0, 2.0, 3.0, 4.0],
                [1, 1, 4],
                [1, 1, 3],
                None,
                Some(use_fft),
            )
            .unwrap();
            assert_eq!(op.input_dims(), [1, 1, 6]);
            let mut scene = vec![10.0, 0.0, 0.0, 0.0, 50.0, 60.0];
            op.insert_frame(&[20.0, 30.0, 40.0], &mut scene);
            assert_eq!(scene, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
            for (actual, expected) in op.apply(&scene).iter().zip([200.0, 300.0, 400.0]) {
                assert!((actual - expected).abs() < 1e-4);
            }
            assert_eq!(op.frame(scene), [20.0, 30.0, 40.0]);
        }
    }

    #[test]
    fn signed_forward_and_both_adjoints_agree_across_backends() {
        let signed = |size, seed| {
            samples(size, seed)
                .into_iter()
                .map(|v| v - 0.5)
                .collect::<Vec<_>>()
        };
        for (image, kernel) in SHAPES {
            let taps = signed(len(kernel), 3);
            for boundary in BOUNDARIES {
                let build = |fft| {
                    Convolution::with_backend(&taps, kernel, image, boundary, Some(fft)).unwrap()
                };
                let (direct, fft) = (build(false), build(true));
                let compare = |a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len());
                    for (left, right) in a.iter().zip(b) {
                        assert!(
                            (left - right).abs() < 1e-5,
                            "{image:?} {kernel:?} {boundary:?}: {left} vs {right}"
                        );
                    }
                };
                for seed in [1, 2] {
                    let x = signed(direct.input_len(), seed);
                    let y = signed(direct.output_len(), seed + 1);
                    compare(&direct.apply(&x), &fft.apply(&x));
                    compare(&direct.adjoint(&y), &fft.adjoint(&y));
                    compare(&direct.kernel_adjoint(&x, &y), &fft.kernel_adjoint(&x, &y));
                }
            }
        }
    }

    #[test]
    fn repeated_taps_and_direct_products_accumulate_in_double_precision() {
        let big = 2.0_f32.powi(60);
        let values = [big, 1.0, -big];
        for use_fft in [false, true] {
            let op = Convolution::with_backend(
                &values,
                [1, 1, 3],
                [1, 1, 1],
                Some(Boundary::Periodic),
                Some(use_fft),
            )
            .unwrap();
            assert_eq!(op.apply(&[1.0]), [1.0]);
            assert_eq!(op.adjoint(&[1.0]), [1.0]);
        }
        let op = Convolution::new(&[1.0], [1, 1, 1], [1, 1, 3], None).unwrap();
        assert_eq!(op.kernel_adjoint(&values, &[1.0; 3]), [1.0]);
        let blur = Convolution::new(
            &[0.25, 0.5, 0.25],
            [1, 1, 3],
            [1, 1, 3],
            Some(Boundary::Zero),
        )
        .unwrap();
        assert_eq!(blur.apply(&values)[1], 0.5);
        assert_eq!(blur.adjoint(&values)[1], 0.5);
    }

    #[test]
    fn unreachable_taps_do_not_affect_the_response_or_step_size() {
        // Only the lag (7,63) reaches this frame. The exact matrix consists
        // of one nonzero entry mapping the first pixel to the last.
        let mut k = vec![0.; 25 * 193];
        let weight = 2.0_f32.powi(-23);
        k[0] = 1. - weight - 2.0_f32.powi(-24);
        k[19 * 193 + 159] = weight;
        for (_, tap) in k
            .iter_mut()
            .enumerate()
            .skip(1)
            .filter(|(i, _)| (i / 193).abs_diff(12) >= 8 || (i % 193).abs_diff(96) >= 64)
            .take(2048)
        {
            *tap = 2.0_f32.powi(-35);
        }
        let boundary = Some(Boundary::Zero);
        let op = Convolution::new(&k, [1, 25, 193], [1, 8, 64], boundary).unwrap();
        let bounds = op.norm_bounds(&k, boundary).unwrap();
        let norm = f64::from(weight).powi(2);
        assert!(bounds.upper >= norm && bounds.upper < norm * 1.001);
        assert!(2. * bounds.gradient_lipschitz() > norm);
        let ones = [1.; 512];
        assert_eq!(op.apply(&ones)[511], weight);
        assert_eq!(op.adjoint(&ones)[0], weight);
        assert_eq!(op.kernel_adjoint(&ones, &ones)[0], 0.);
        k[19 * 193 + 159] = 0.;
        let zero = Convolution::new(&k, [1, 25, 193], [1, 8, 64], boundary).unwrap();
        assert_eq!(zero.apply(&ones), [0.; 512]);
        assert_eq!(zero.adjoint(&ones), [0.; 512]);
        assert!(matches!(
            zero.norm_bounds(&k, boundary),
            Err(Error::InvalidPsf)
        ));
    }

    #[test]
    fn box_sums_match_explicit_column_sums_for_repeated_borders() {
        for_each_operator(|op, taps, _, _, boundary| {
            if matches!(
                boundary,
                Some(Boundary::Replicate | Boundary::Symmetric | Boundary::Reflect)
            ) {
                let cols = op.adjoint(&vec![1.; op.output_len()]);
                let expected = cols.into_iter().fold(0., f32::max);
                let computed = op.max_column_sum(taps) as f32;
                assert!((computed - expected).abs() <= 2. * f32::EPSILON * expected);
            }
        });
    }

    #[test]
    fn fft_products_remain_finite_until_normalization() {
        let frame = [1, 64, 64];
        let op =
            Convolution::new(&[1. / 64.; 64], [1, 8, 8], frame, Some(Boundary::Periodic)).unwrap();
        assert!(matches!(op.backend, Backend::Fft { .. }));
        let constant = [2.0_f32.powi(116); 4096];
        assert_eq!(op.apply(&constant), constant);
        assert_eq!(op.adjoint(&constant), constant);
        let x = [2.0_f32.powi(52); 4096];
        assert_eq!(op.kernel_adjoint(&x, &x), [constant[0]; 64]);
        assert_eq!(op.kernel_adjoint(&constant, &[0.; 4096]), [0.; 64]);
        let mut impulse = [0.; 4096];
        impulse[0] = 2.0_f32.powi(124);
        let y = op.apply(&impulse);
        assert!(y.iter().all(|v| v.is_finite()));
        assert_eq!(y.iter().filter(|&&v| v == 2.0_f32.powi(118)).count(), 64);
    }

    #[test]
    fn subnormal_border_terms_are_folded_before_rounding() {
        let op = Convolution::new(
            &[2.0_f32.powi(-80); 256],
            [1, 16, 16],
            [1, 64, 64],
            Some(Boundary::Replicate),
        )
        .unwrap();
        let mut y = [0.; 4096];
        y[0] = 2.0_f32.powi(-71);
        // Sixty-four equal terms of 2^-151 fold into the top left corner.
        assert_eq!(op.adjoint(&y)[0], f32::from_bits(16));
    }

    #[test]
    fn sparse_replacement_and_high_contrast_preserve_dim_pixels() {
        let dense = [1. / 64.; 64];
        let mut op =
            Convolution::new(&dense, [1, 8, 8], [1, 64, 64], Some(Boundary::Periodic)).unwrap();
        let mut image = [2.0_f32.powi(-20); 4096];
        image[0] = 65536.;
        assert_eq!(
            op.apply(&image).iter().filter(|&&v| v == image[1]).count(),
            4032
        );
        let mut identity = [0.; 64];
        identity[36] = 1.;
        op.set_kernel(&identity).unwrap();
        assert!(matches!(op.backend, Backend::Direct { .. }));
        assert_eq!(op.apply(&image), image);
        op.set_kernel(&dense).unwrap();
        assert!(matches!(op.backend, Backend::Fft { .. }));
        assert_eq!(op.apply(&image)[2048], image[1]);
        op.set_kernel(&[2. / 64.; 64]).unwrap();
        assert_eq!(op.apply(&image)[2048], 2. * image[1]);
    }

    #[test]
    fn signed_kernel_retains_small_unbalanced_terms() {
        let tiny = 2.0_f32.powi(-60);
        let mut taps = [1. / 32.; 64];
        taps[32..].fill(-1. / 32.);
        // All other taps cancel on a constant frame.
        taps[3] = tiny;
        taps[35] = tiny;
        let op = Convolution::new(&taps, [1, 8, 8], [1, 64, 64], Some(Boundary::Periodic)).unwrap();
        let ones = [1.; 4096];
        assert_eq!(op.apply(&ones)[0], 2. * tiny);
        assert_eq!(op.adjoint(&ones)[0], 2. * tiny);
    }

    #[test]
    fn fft_preserves_integer_halfway_rounding() {
        let op = Convolution::new(
            &[1. / 64.; 64],
            [1, 8, 8],
            [1, 64, 64],
            Some(Boundary::Periodic),
        )
        .unwrap();
        for level in [32., 96., 65504.] {
            let mut image = [0.; 4096];
            image[0] = level;
            let result = op.apply(&image);
            assert_eq!(
                result
                    .iter()
                    .filter(|&&v| v.round() == (level / 64.).round())
                    .count(),
                64
            );
        }
    }

    #[test]
    fn backend_choice_accounts_for_sparsity() {
        let grid = [1, 64, 64];
        let kernel = [1, 13, 13];
        let build =
            |taps: &[f32]| Convolution::new(taps, kernel, grid, Some(Boundary::Zero)).unwrap();
        let mut taps = vec![1.0; len(kernel)];
        assert!(matches!(build(&taps).backend, Backend::Fft { .. }));
        taps[1..].fill(0.0);
        assert!(matches!(build(&taps).backend, Backend::Direct { .. }));
    }

    #[test]
    fn invalid_shapes_and_kernels_are_rejected_before_use() {
        let unit = [1, 1, 1];
        let build = |kernel: &[f32], frame| Convolution::new(kernel, unit, frame, None).err();
        assert_eq!(build(&[1.0], [1, 0, 1]), Some(Error::EmptyImage));
        assert_eq!(
            build(&[1.0], [1, 1, usize::MAX]),
            Some(Error::InvalidParameter)
        );
        assert_eq!(build(&[], unit), Some(Error::DimensionMismatch));
        assert_eq!(build(&[f32::NAN], unit), Some(Error::NonFiniteInput));
        for use_fft in [false, true] {
            let mut op =
                Convolution::with_backend(&[2.0], unit, unit, None, Some(use_fft)).unwrap();
            assert_eq!(op.set_kernel(&[]), Err(Error::DimensionMismatch));
            assert_eq!(op.set_kernel(&[f32::INFINITY]), Err(Error::NonFiniteInput));
            assert_eq!(op.apply(&[3.0]), [6.0]);
        }
    }

    #[test]
    fn transfer_can_exceed_single_precision_when_the_output_fits() {
        let mut op = Convolution::with_backend(
            &[1.0, 0.0],
            [1, 1, 2],
            [1, 1, 2],
            Some(Boundary::Periodic),
            Some(true),
        )
        .unwrap();
        let huge = [f32::MAX; 2];
        op.load_kernel(&huge);
        assert_eq!(op.apply(&[0.25, 0.25]), [f32::MAX / 2.0; 2]);
        assert!(
            op.norm_bounds(&huge, Some(Boundary::Periodic))
                .unwrap()
                .upper
                .is_finite()
        );
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn number_of_workers_does_not_change_results() {
        let run = |threads, use_fft| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                // Both real and complex buffers exceed the parallel threshold.
                let frame = [4, 128, 128];
                let kernel = [2, 3, 4];
                let op = Convolution::with_backend(
                    &samples(len(kernel), 3),
                    kernel,
                    frame,
                    Some(Boundary::Reflect),
                    Some(use_fft),
                )
                .unwrap();
                let x = samples(op.input_len(), 1);
                let y = samples(op.output_len(), 2);
                (op.apply(&x), op.adjoint(&y), op.kernel_adjoint(&x, &y))
            })
        };
        for use_fft in [false, true] {
            assert_eq!(run(1, use_fft), run(4, use_fft));
        }
    }

    #[test]
    fn adjoint_is_exact_for_every_boundary() {
        for_each_operator(|op, _, image, kernel, boundary| {
            let x = samples(op.input_len(), 1);
            let y = samples(len(image), 2);
            let left = dot(&op.apply(&x), &y);
            let right = dot(&x, &op.adjoint(&y));
            assert!(
                (left - right).abs() <= 1e-5 * left.abs().max(1.0),
                "{image:?} {kernel:?} {boundary:?}: {left} vs {right}"
            );
        });
    }

    #[test]
    fn kernel_adjoint_is_exact_for_every_boundary() {
        for_each_operator(|op, taps, image, kernel, boundary| {
            let x = samples(op.input_len(), 1);
            let y = samples(len(image), 2);
            let left = dot(&op.apply(&x), &y);
            let right = dot(taps, &op.kernel_adjoint(&x, &y));
            assert!(
                (left - right).abs() <= 1e-5 * left.abs().max(1.0),
                "{image:?} {kernel:?} {boundary:?}: {left} vs {right}"
            );
        });
    }

    #[test]
    fn norm_bound_holds_for_power_iteration() {
        for_each_operator(|op, taps, _, _, boundary| {
            let bounds = op.norm_bounds(taps, boundary).unwrap();
            let mut vector = samples(op.input_len(), 5);
            let mut norm = 0.0;
            for _ in 0..60 {
                let next = op.adjoint(&op.apply(&vector));
                norm = dot(&next, &next).sqrt() / dot(&vector, &vector).sqrt();
                let scale = 1.0 / dot(&next, &next).sqrt() as f32;
                vector = next.iter().map(|value| value * scale).collect();
            }
            assert!(norm <= bounds.upper * 1.0001, "{norm} > {bounds:?}");
            assert!(norm < 2.0 * bounds.gradient_lipschitz());
        });
    }

    #[test]
    fn replacing_the_kernel_matches_a_fresh_operator() {
        let image = [1, 64, 64];
        let x = samples(len(image), 1);
        for (kernel, use_fft) in [([1, 3, 4], false), ([1, 13, 13], true)] {
            let build = |taps: &[f32]| {
                Convolution::new(taps, kernel, image, Some(Boundary::Reflect)).unwrap()
            };
            let mut op = build(&samples(len(kernel), 3));
            assert_eq!(matches!(op.backend, Backend::Fft { .. }), use_fft);
            let taps = samples(len(kernel), 9);
            op.set_kernel(&taps).unwrap();
            let fresh = build(&taps);
            assert_eq!(op.apply(&x), fresh.apply(&x));
            assert_eq!(op.adjoint(&x), fresh.adjoint(&x));
        }
    }
}
