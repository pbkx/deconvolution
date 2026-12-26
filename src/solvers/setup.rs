//! PSF validation and starting estimates shared by the solvers.

use ndarray::{Array, ArrayView3, Axis, Dimension, Slice};

use crate::core::channels::Channel;
use crate::core::conv::Convolution;
use crate::core::grid::{Dims, dims3};
use crate::core::ops::{Accumulator, peak, sum};
use crate::core::spectral_model::ObservedSpectrum;
use crate::core::validate::{finite, nonnegative};
use crate::{Boundary, Error, Result};

/// Fraction of the back-projection used where the observation is zero.
const SUPPORT_FRACTION: f32 = 0.1;
/// Pixels seen with less total weight than this start from the observation, or
/// from the mean outside the frame.
const MIN_EXPOSURE: f64 = 1e-2;
/// Fraction of peak exposure below which division can amplify FFT roundoff.
pub(crate) const EXPOSURE_FRACTION: f64 = 1e-7;

/// Extra noise assumed for 8-bit images, in gray levels.
///
/// Cameras and web images are usually compressed or denoised. That hides noise at
/// high frequencies, where it is measured, but not the errors it leaves elsewhere.
const HIDDEN_NOISE_U8: f64 = 2.0;

/// Noise level at which iterations end.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) enum NoiseStop {
    /// Measure the level, because the caller set neither it nor the iterations.
    #[default]
    Measured,
    /// Stop at the supplied standard deviation, in image sample units.
    Known(f32),
    /// Run without a noise-based stopping rule.
    Disabled,
}

impl NoiseStop {
    /// Interpret an explicit noise level, with `None` disabling the test.
    pub(crate) fn from_setting(value: Option<f32>) -> Self {
        value.map_or(Self::Disabled, Self::Known)
    }

    /// A fixed iteration count disables automatic noise measurement only.
    pub(crate) fn with_fixed_iterations(self) -> Self {
        match self {
            Self::Measured => Self::Disabled,
            other => other,
        }
    }

    /// Reject a negative or non-finite supplied standard deviation.
    pub(crate) fn validate(self) -> Result<()> {
        if let Self::Known(sigma) = self {
            nonnegative(sigma)?;
        }
        Ok(())
    }

    /// RMS residual, in sample units, at which iterations should end.
    pub(crate) fn residual(self, channel: Channel<'_>, psf: &UnitPsf) -> Result<Option<f64>> {
        self.level(channel, psf, |levels| levels.best_residual)
    }

    /// Noise standard deviation in sample units.
    pub(crate) fn sigma(self, channel: Channel<'_>, psf: &UnitPsf) -> Result<Option<f64>> {
        self.level(channel, psf, |levels| levels.variance)
    }

    /// Resolve the requested threshold without measuring explicitly configured levels.
    fn level(
        self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        variance: impl FnOnce(NoiseLevels) -> f64,
    ) -> Result<Option<f64>> {
        match self {
            Self::Disabled => Ok(None),
            Self::Known(sigma) => nonnegative(sigma).map(f64::from).map(Some),
            // An RMS over many samples can be smaller than one f32 subnormal.
            Self::Measured => NoiseLevels::measure(channel, psf)?
                .map(|levels| {
                    let rms = variance(levels).sqrt();
                    rms.is_finite().then_some(rms).ok_or(Error::NonFiniteInput)
                })
                .transpose(),
        }
    }
}

/// Noise measured from an image spectrum, in squared sample units.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseLevels {
    /// Estimated white-noise variance including the allowance for 8-bit data.
    pub(crate) variance: f64,
    /// Mean squared residual left by the best restoration, a little below
    /// `variance`.
    pub(crate) best_residual: f64,
}

impl NoiseLevels {
    /// Return `None` for images without usable structure.
    pub(crate) fn measure(channel: Channel<'_>, psf: &UnitPsf) -> Result<Option<Self>> {
        let Some(spectrum) = ObservedSpectrum::new(&[channel.values], channel.dims)? else {
            return Ok(None);
        };
        let transfer = spectrum.transfer_power(&psf.values, psf.dims)?;
        let fit = spectrum.fit(&transfer, None);
        let variance = spectrum.noise_variance(&transfer, &fit)
            + hidden_variance(channel.values, channel.sample_max);
        Ok(Some(Self {
            variance,
            best_residual: spectrum.optimal_residual(&transfer, &fit, variance),
        }))
    }
}

/// Noise variance that a measurement on this image misses.
///
/// For floating-point data, infer a byte grid from the observed levels.
/// This is a heuristic. Other quantized data can share the same spacing.
pub(crate) fn hidden_variance(values: &[f32], sample_max: Option<f32>) -> f64 {
    let step = match sample_max {
        Some(white) if white == f32::from(u8::MAX) => Some(1.0),
        Some(_) => None,
        None => gray_level_step(values),
    };
    step.map_or(0.0, |step| (HIDDEN_NOISE_U8 * step).powi(2))
}

/// Infer the spacing of a byte grid, allowing missing levels and float roundoff.
fn gray_level_step(values: &[f32]) -> Option<f64> {
    /// Avoid inferring bit depth from binary masks and small palettes.
    const MIN_LEVELS: usize = 16;
    /// Maximum distance from the nearest code, in quantization steps.
    const TOLERANCE: f64 = 0.02;

    let mut levels = Vec::with_capacity(256);
    for &value in values {
        let position = levels.partition_point(|&level| level < value);
        if levels.get(position) == Some(&value) {
            continue;
        }
        if levels.len() == 256 || !value.is_finite() {
            return None;
        }
        levels.insert(position, value);
    }
    if levels.len() < MIN_LEVELS {
        return None;
    }
    let fits = |low: f64, step: f64| {
        let mut previous = -1.0;
        levels.iter().all(|&level| {
            let code = (f64::from(level) - low) / step;
            let rounded = code.round();
            let valid =
                rounded > previous && rounded <= 255.0 && (code - rounded).abs() < TOLERANCE;
            previous = rounded;
            valid
        })
    };
    // Prefer conventional photo units, even when only every other code occurs.
    for step in [1.0, 1.0 / 255.0] {
        if fits(0.0, step) {
            return Some(step);
        }
    }
    // A short run of regularly spaced values is also typical of photon
    // counts. In unknown units require evidence for at least eight bits.
    let low = f64::from(levels[0]);
    let span = f64::from(levels[levels.len() - 1]) - low;
    for intervals in levels.len() - 1..=255 {
        let step = span / intervals as f64;
        if fits(low, step) {
            if intervals < 128 {
                return None;
            }
            return Some(step);
        }
    }
    None
}

/// Smallest centered view that contains every nonzero tap at its original lag.
/// Padding added for storage must not change the estimated scene or FFT grid.
pub(crate) fn psf_support(values: &[f32], dims: Dims) -> Result<ArrayView3<'_, f32>> {
    let mut view = ArrayView3::from_shape(dims, values).map_err(|_| Error::DimensionMismatch)?;
    for axis in [Axis(0), Axis(1), Axis(2)] {
        let size = view.len_of(axis);
        let center = size / 2;
        let nonzero = |plane: ndarray::ArrayView2<'_, f32>| plane.iter().any(|&v| v != 0.0);
        let first = view
            .axis_iter(axis)
            .position(nonzero)
            .ok_or(Error::InvalidPsf)?;
        let last = view
            .axis_iter(axis)
            .rposition(nonzero)
            .ok_or(Error::InvalidPsf)?;
        // A lag of -k needs at least 2k samples, +k needs 2k + 1.
        let len = (2 * center.saturating_sub(first)).max(2 * last.saturating_sub(center) + 1);
        let start = center - len / 2;
        view.slice_axis_inplace(axis, Slice::from(start..start + len));
    }
    Ok(view)
}

/// Row-major PSF samples normalized to unit sum.
#[derive(Debug, Clone)]
pub(crate) struct UnitPsf {
    /// Kernel samples in row-major order with unit DC gain.
    pub(crate) values: Vec<f32>,
    /// Kernel dimensions in depth, height, width order.
    pub(crate) dims: Dims,
}

impl UnitPsf {
    /// Normalize a finite PSF, permitting signed kernels for linear models.
    pub(crate) fn new<D: Dimension>(psf: &Array<f32, D>) -> Result<Self> {
        if psf.is_empty() {
            return Err(Error::InvalidPsf);
        }
        let dims = dims3(psf.shape())?;
        let mut values: Vec<f32> = psf.iter().copied().collect();
        normalize(&mut values)?;
        Ok(Self { values, dims })
    }

    /// Reject negative taps before normalization can erase them or reverse their sign.
    pub(crate) fn nonnegative<D: Dimension>(psf: &Array<f32, D>) -> Result<Self> {
        if psf.iter().any(|&value| value < 0.0) {
            return Err(Error::InvalidPsf);
        }
        Self::new(psf)
    }

    /// Discard outer zero planes before allocating an estimated scene. Keep
    /// the displacement of every nonzero tap relative to the discrete origin.
    pub(crate) fn trim_padding(&mut self) -> Result<()> {
        let view = psf_support(&self.values, self.dims)?;
        if view.len() != self.values.len() {
            self.dims.copy_from_slice(view.shape());
            self.values = view.iter().copied().collect();
        }
        Ok(())
    }

    /// Build the convolution operator for a frame and boundary rule.
    pub(crate) fn operator(&self, image: Dims, boundary: Option<Boundary>) -> Result<Convolution> {
        Convolution::new(&self.values, self.dims, image, boundary)
    }
}

/// Scale samples to unit sum.
///
/// The zero test is relative to the total magnitude, so PSFs in small physical
/// units are accepted and kernels that cancel to nothing are rejected.
/// Signed taps must retain unit gain after rounding to the stored precision.
pub(crate) fn normalize(values: &mut [f32]) -> Result<()> {
    let divisor = normalization_divisor(values)?;
    if divisor != 1.0 {
        for value in values {
            *value = (f64::from(*value) / divisor) as f32;
        }
    }
    Ok(())
}

/// Return the divisor only if the stored taps can represent unit gain.
/// Validation uses the same checks without copying or modifying the kernel.
pub(crate) fn normalization_divisor(values: &[f32]) -> Result<f64> {
    const TOLERANCE: f64 = 1e-6;
    finite(values)?;
    let total = sum(values);
    let magnitude: f64 = values.iter().map(|value| f64::from(value.abs())).sum();
    if total.abs() <= TOLERANCE * magnitude {
        return Err(Error::InvalidPsf);
    }
    let current_error = (total - 1.0).abs();
    if current_error == 0.0 {
        return Ok(total);
    }

    // Validate the stored taps as well as the input. A second division can
    // amplify rounding in signed kernels that already have unit gain.
    let mut gain = Accumulator::default();
    let mut scaled_magnitude = 0.0;
    for &value in values {
        let rounded = f64::from((f64::from(value) / total) as f32);
        gain.add(rounded);
        scaled_magnitude += rounded.abs();
    }
    let gain = gain.total();
    let error = (gain - 1.0).abs();
    let cancels = gain.abs() <= TOLERANCE * scaled_magnitude;
    if current_error <= TOLERANCE && (cancels || error >= current_error) {
        return Ok(1.0);
    }
    if !gain.is_finite() || cancels || error > TOLERANCE {
        return Err(Error::InvalidPsf);
    }
    Ok(total)
}

/// Exclude weakly exposed scene samples before dividing by sensitivity.
///
/// Use the peak of the visible column sums so that a uniformly weak signal
/// still receives an update. Smaller divisors would amplify FFT roundoff.
pub(crate) fn mask_weak_exposure(sensitivity: &mut [f64]) {
    let peak = sensitivity.iter().copied().fold(0.0, f64::max);
    let cutoff = EXPOSURE_FRACTION * peak;
    for weight in sensitivity {
        if *weight < cutoff {
            *weight = 0.0;
        }
    }
}

/// Limit the cost of the initial backprojection for multiplicative solvers.
///
/// A zero estimate cannot recover, even if a blind PSF later widens. Seed
/// weak but reachable samples with the signal mean and leave unseen ones dark.
pub(crate) fn multiplicative_start(
    signal: &[f32],
    operator: &Convolution,
    sensitivity: &mut [f64],
    start: impl FnOnce(&[f32], &Convolution, &[f64]) -> Vec<f32>,
) -> Vec<f32> {
    if !operator.costly_backprojection(sensitivity, signal) {
        return start(signal, operator, sensitivity);
    }
    let reachable: Vec<_> = sensitivity.iter().map(|&weight| weight > 0.0).collect();
    mask_weak_exposure(sensitivity);
    let mut scene = start(signal, operator, sensitivity);
    let mean = sum(signal) / signal.len() as f64;
    if mean > 0.0 {
        let level = (mean as f32).max(f32::from_bits(1));
        for ((value, seen), &weight) in scene.iter_mut().zip(reachable).zip(sensitivity.iter()) {
            if seen && weight == 0.0 {
                *value = level;
            }
        }
    }
    scene
}

/// Observation correlated with the PSF and corrected for border exposure.
pub(crate) fn backprojection(
    signal: &[f32],
    operator: &Convolution,
    sensitivity: &[impl Copy + Into<f64>],
) -> Vec<f32> {
    debug_assert_eq!(sensitivity.len(), operator.input_len());
    // With a nonnegative PSF this quotient is a weighted mean of the
    // observations. Bound roundoff before narrowing the quotient.
    let maximum = f64::from(peak(signal));
    operator
        .backproject(signal, sensitivity)
        .into_iter()
        .zip(sensitivity)
        .map(|(back, &weight)| {
            let weight = weight.into();
            if weight > 0.0 && back > 0.0 {
                ((back / weight).min(maximum) as f32).max(f32::from_bits(1))
            } else {
                0.0
            }
        })
        .collect()
}

/// Smooth starting point for least-squares solvers.
///
/// Starting from the observation itself would keep all noise at frequencies the
/// blur removed, where no iteration can correct it.
pub(crate) fn smooth_start(observed: &[f32], operator: &Convolution) -> Vec<f32> {
    let sensitivity = operator.adjoint_f64(&vec![1.0; observed.len()]);
    let mean = (sum(observed) / observed.len() as f64) as f32;
    let mut start = vec![mean; operator.input_len()];
    operator.insert_frame(observed, &mut start);
    for ((value, back), weight) in start
        .iter_mut()
        .zip(operator.adjoint_f64(observed))
        .zip(sensitivity)
    {
        if weight.abs() > MIN_EXPOSURE {
            // A signed kernel can amplify the estimate beyond the sample range.
            let estimate = (back / weight) as f32;
            if estimate.is_finite() {
                *value = estimate;
            }
        }
    }
    start
}

/// Nonnegative starting point that cannot lock out part of the solution.
///
/// Multiplicative updates never revive a zero. Pixels where the observation is
/// zero therefore start from a fraction of the back-projection. Unobserved
/// scene pixels stay zero, including those inside the measured frame.
pub(crate) fn positive_start(
    signal: &[f32],
    operator: &Convolution,
    sensitivity: &[impl Copy + Into<f64>],
) -> Vec<f32> {
    let back = backprojection(signal, operator, sensitivity);
    let mut start = back.clone();
    operator.insert_frame(signal, &mut start);
    for ((value, projected), &weight) in start.iter_mut().zip(back).zip(sensitivity) {
        if weight.into() <= 0.0 {
            *value = 0.0;
            continue;
        }
        let support = if projected > 0.0 {
            (SUPPORT_FRACTION * projected).max(f32::from_bits(1))
        } else {
            0.0
        };
        *value = value.max(support);
    }
    start
}

#[cfg(test)]
mod tests {
    use ndarray::{Array2, array};

    use super::{
        NoiseStop, UnitPsf, backprojection, hidden_variance, mask_weak_exposure,
        multiplicative_start, normalize, positive_start, smooth_start,
    };
    use crate::core::channels::Channel;
    use crate::psf::basic::disk;
    use crate::{Boundary, Error};

    #[test]
    fn fixed_iterations_override_only_the_automatic_noise_stop() {
        let unit = UnitPsf::new(&array![[1.]]).unwrap();
        let flat = Channel {
            values: &[2.; 16],
            dims: [1, 4, 4],
            sample_max: None,
        };
        assert_eq!(
            NoiseStop::default().with_fixed_iterations(),
            NoiseStop::Disabled
        );
        assert_eq!(NoiseStop::from_setting(None), NoiseStop::Disabled);
        assert_eq!(NoiseStop::Measured.sigma(flat, &unit).unwrap(), None);
        assert_eq!(NoiseStop::Disabled.residual(flat, &unit).unwrap(), None);
        for sigma in [0., 2.5] {
            let stop = NoiseStop::from_setting(Some(sigma)).with_fixed_iterations();
            assert_eq!(stop.sigma(flat, &unit).unwrap(), Some(f64::from(sigma)));
            assert_eq!(stop.residual(flat, &unit).unwrap(), Some(f64::from(sigma)));
        }
        for invalid in [-1., f32::NAN, f32::INFINITY] {
            let stop = NoiseStop::Known(invalid);
            assert!(stop.validate().is_err());
            assert!(stop.sigma(flat, &unit).is_err());
            assert!(stop.residual(flat, &unit).is_err());
        }
    }

    #[test]
    fn short_photon_counts_are_not_assumed_to_be_byte_images() {
        let counts: Vec<_> = (0..80).map(|code| code as f32 / 300.).collect();
        assert_eq!(hidden_variance(&counts, None), 0.);
        let normalized: Vec<_> = (0..80).map(|code| code as f32 / 255.).collect();
        assert!((hidden_variance(&normalized, None) * 255.0_f64.powi(2) - 4.).abs() < 1e-10);
        let scaled: Vec<_> = (0..200).map(|code| 0.5 + code as f32 / 512.).collect();
        assert_eq!(hidden_variance(&scaled, None), (2.0_f64 / 512.).powi(2));
        let even: Vec<_> = (0..80).map(|code| (code * 2) as f32).collect();
        assert_eq!(hidden_variance(&even, None), 4.);
    }

    #[test]
    fn eight_bit_grid_handles_missing_codes_and_rejects_larger_spans() {
        let mut levels: Vec<_> = (0..=255)
            .filter(|code| code % 5 == 0 || code % 5 == 2)
            .map(|code| code as f32 / 255.)
            .collect();
        levels.push(-0.);
        assert!((hidden_variance(&levels, None) * 255.0_f64.powi(2) - 4.0).abs() < 1e-10);
        let mut wide: Vec<_> = (0..32).map(|i| i as f32).collect();
        wide.push(1000.);
        assert_eq!(hidden_variance(&wide, None), 0.0);
        let mut irregular: Vec<_> = (0..32).map(|i| i as f32).collect();
        irregular.push(254.5);
        assert_eq!(hidden_variance(&irregular, None), 0.0);
    }

    #[test]
    fn measured_thresholds_include_hidden_noise_for_byte_images() {
        let unit = UnitPsf::new(&array![[1.]]).unwrap();
        let values: Vec<_> = (0..256).map(|i| (i % 2) as f32).collect();
        let mut channel = Channel {
            values: &values,
            dims: [1, 16, 16],
            sample_max: Some(65535.),
        };
        let stop = NoiseStop::Measured;
        let base = stop.sigma(channel, &unit).unwrap().unwrap();
        channel.sample_max = Some(255.);
        let sigma = stop.sigma(channel, &unit).unwrap().unwrap();
        let residual = stop.residual(channel, &unit).unwrap().unwrap();
        assert!((sigma - base.hypot(2.)).abs() < 1e-5);
        assert!(residual > 0. && residual <= sigma);
    }

    #[test]
    fn measured_thresholds_can_be_smaller_than_one_sample_step() {
        let psf = UnitPsf::new(&array![[0.25, 0.5, 0.25]]).unwrap();
        let step = f32::from_bits(1);
        let values: Vec<_> = (0..256)
            .map(|i| if i % 7 < 2 { step } else { 0. })
            .collect();
        let channel = Channel {
            values: &values,
            dims: [1, 16, 16],
            sample_max: None,
        };
        let sigma = NoiseStop::Measured.sigma(channel, &psf).unwrap().unwrap();
        let residual = NoiseStop::Measured
            .residual(channel, &psf)
            .unwrap()
            .unwrap();
        assert!(0. < residual && residual <= sigma && sigma < f64::from(step));
    }

    #[test]
    fn starting_estimates_divide_by_exposure_before_narrowing() {
        let psf = UnitPsf::nonnegative(&array![[0.5, 0.25, 0.25]]).unwrap();
        let operator = psf.operator([1, 1, 4], Some(Boundary::Replicate)).unwrap();
        let sensitivity = operator.adjoint_f64(&[1.; 4]);
        for value in [f32::from_bits(1), 2.0, f32::MAX] {
            let observed = [value; 4];
            assert_eq!(smooth_start(&observed, &operator), observed);
            assert_eq!(backprojection(&observed, &operator, &sensitivity), observed);
            assert_eq!(positive_start(&observed, &operator, &sensitivity), observed);
        }
    }

    #[test]
    fn starting_estimates_respect_open_frames_and_dark_pixels() {
        let psf = UnitPsf::nonnegative(&array![[0., 0.5, 0.5]]).unwrap();
        let operator = psf.operator([1, 1, 3], None).unwrap();
        let exposure = operator.adjoint(&[1.; 3]);
        let data = [0., 3., 0.];
        assert_eq!(exposure, [0.5, 1., 1., 0.5, 0.]);
        assert_eq!(
            backprojection(&data, &operator, &exposure),
            [0., 1.5, 1.5, 0., 0.]
        );
        assert_eq!(smooth_start(&data, &operator), [0., 1.5, 1.5, 0., 1.]);
        assert_eq!(
            positive_start(&data, &operator, &exposure),
            [0., 0.15, 3., 0., 0.]
        );
        let smallest = [0., f32::from_bits(1), 0.];
        assert!(positive_start(&smallest, &operator, &exposure)[1] > 0.);
    }

    #[test]
    fn unreachable_pixels_stay_dark_with_fft_blurs() {
        let blur = disk(7.).unwrap();
        let psf = UnitPsf::nonnegative(blur.as_array()).unwrap();
        let op = psf.operator([1, 64, 64], None).unwrap();
        let ones = vec![1.; op.output_len()];
        let weights = op.adjoint(&ones);
        let back = backprojection(&ones, &op, &weights);
        let start = positive_start(&ones, &op, &weights);
        let [_, height, width] = op.input_dims();
        let mut unseen = 0;
        for (i, &weight) in weights.iter().enumerate() {
            let y = i / width;
            let x = i % width;
            let dy = 7_usize.saturating_sub(y.min(height - 1 - y));
            let dx = 7_usize.saturating_sub(x.min(width - 1 - x));
            if dy * dy + dx * dx > 49 {
                unseen += 1;
                assert_eq!((weight, back[i], start[i]), (0., 0., 0.));
            } else {
                assert!(weight > 0. && (back[i] - 1.).abs() <= f32::EPSILON);
            }
        }
        assert_eq!(unseen, 76);

        // A one-sided blur can also leave pixels inside the frame unseen.
        let taps = Array2::from_shape_fn((15, 15), |(y, x)| f32::from(y > 7 && x > 0));
        let psf = UnitPsf::nonnegative(&taps).unwrap();
        let op = psf.operator([1, 64, 64], Some(Boundary::Zero)).unwrap();
        let weights = op.adjoint(&ones);
        let start = positive_start(&ones, &op, &weights);
        assert!(start[..63 * 64].iter().all(|&v| v == 1.));
        assert!(start[63 * 64..].iter().all(|&v| v == 0.));
    }

    #[test]
    fn exposure_cutoff_is_relative_and_keeps_the_threshold() {
        for peak in [1e-25_f64, 1.0, 8.0] {
            let limit = peak * 1e-7;
            let mut exposure = [0.0, limit.next_down(), limit, peak];
            mask_weak_exposure(&mut exposure);
            assert_eq!(exposure, [0.0, 0.0, limit, peak]);
        }
    }

    #[test]
    fn wide_psfs_preserve_weak_support_without_refining_every_column() {
        let mut taps = Array2::from_elem((15, 15), 1e-20);
        taps[[7, 7]] = 1.0;
        taps[[14, 14]] = 0.0;
        let psf = UnitPsf::nonnegative(&taps).unwrap();
        let op = psf.operator([1, 19, 20], None).unwrap();
        let weights = op.adjoint_f64(&vec![1.; op.output_len()]);
        let signal: Vec<_> = (0..op.output_len()).map(|i| (i % 2) as f32).collect();
        assert!(op.costly_backprojection(&weights, &signal));
        let mut exposure = weights.clone();
        let scene = multiplicative_start(&signal, &op, &mut exposure, positive_start);
        assert_eq!(scene[0], 0.0);
        assert!(weights[1] > 0.0);
        assert_eq!(scene[1], 0.5);
        assert_eq!(exposure[1], 0.0);
        assert!(!op.costly_backprojection(&exposure, &signal));
        // A single point at the frame corner admits exact, inexpensive updates.
        let mut point = vec![0.0; op.output_len()];
        point[0] = 1.0;
        assert!(!op.costly_backprojection(&weights, &point));
        assert_eq!(op.backproject(&point, &weights)[1], weights[1]);
    }

    #[test]
    fn a_faint_corner_tap_still_recovers_the_visible_sample() {
        let mut taps = Array2::ones((15, 15));
        taps[[0, 0]] = 2.0_f32.powi(-80);
        let psf = UnitPsf::nonnegative(&taps).unwrap();
        let op = psf.operator([1, 64, 64], None).unwrap();
        let mut signal = vec![1.; op.output_len()];
        let weights = op.adjoint(&signal);
        assert_eq!(weights.last(), psf.values.first());
        *signal.last_mut().unwrap() = 0.25;
        let back = backprojection(&signal, &op, &weights);
        assert_eq!(back.last(), Some(&0.25));
    }

    #[test]
    fn eight_bit_data_is_recognized_in_any_scale() {
        let gray: Vec<f32> = (0..4096).map(|i| ((i * 37) % 200) as f32).collect();
        let unit: Vec<f32> = gray.iter().map(|value| value / 255.0).collect();
        let smooth: Vec<f32> = (0..4096).map(|i| (i as f32).sin()).collect();
        let binary: Vec<f32> = (0..4096).map(|i| (i % 2) as f32).collect();
        assert_eq!(hidden_variance(&gray, Some(255.0)), 4.0);
        assert!((hidden_variance(&gray, None) - 4.0).abs() < 1e-6);
        assert!((hidden_variance(&unit, None) * 255.0 * 255.0 - 4.0).abs() < 0.01);
        assert_eq!(hidden_variance(&smooth, None), 0.0);
        assert_eq!(hidden_variance(&binary, None), 0.0);
        assert_eq!(hidden_variance(&gray, Some(65535.0)), 0.0);
    }

    #[test]
    fn normalization_is_independent_of_units() {
        let mut tiny = [1.0e-12_f32, 3.0e-12];
        normalize(&mut tiny).unwrap();
        assert_eq!(tiny, [0.25, 0.75]);

        let mut cancelling = [1.0_f32, -1.0];
        assert_eq!(normalize(&mut cancelling).unwrap_err(), Error::InvalidPsf);
    }

    #[test]
    fn rounded_signed_taps_must_preserve_unit_gain() {
        let eps = f32::EPSILON;
        let original = [1., -1. + 24. * eps, eps];
        let mut values = original;
        assert_eq!(normalize(&mut values), Err(Error::InvalidPsf));
        assert_eq!(values, original);
        let unit = UnitPsf::new(&array![[-1., 4., -1.]]).unwrap();
        assert_eq!(unit.values, [-0.5, 2., -0.5]);
    }

    #[test]
    fn nonnegative_psfs_reject_negative_taps_before_normalization() {
        assert_eq!(
            UnitPsf::nonnegative(&array![[-0.5_f32, -0.5]]).unwrap_err(),
            Error::InvalidPsf
        );
        assert_eq!(
            UnitPsf::nonnegative(&array![[f32::NAN]]).unwrap_err(),
            Error::NonFiniteInput
        );
        assert_eq!(
            UnitPsf::new(&array![[0., 0.]]).unwrap_err(),
            Error::InvalidPsf
        );
        assert_eq!(
            UnitPsf::nonnegative(&array![[0.5_f32, -1.0e-7, 0.5]]).unwrap_err(),
            Error::InvalidPsf
        );
        assert_eq!(
            UnitPsf::nonnegative(&array![[f32::MAX, -f32::from_bits(1)]]).unwrap_err(),
            Error::InvalidPsf
        );
        assert_eq!(
            UnitPsf::nonnegative(&array![[-0.5_f32, 2.0, -0.5]]).unwrap_err(),
            Error::InvalidPsf
        );
    }
}
