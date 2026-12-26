//! Statistical model of a blurred image spectrum.
//!
//! Natural images have a power spectrum close to `a / f^p`. After blurring and
//! adding white noise of variance `n`, the expected power at frequency `f` is
//! `|H(f)|² a / f^p + n`. Fitting `a`, `p`, and `n` by maximum marginal
//! likelihood yields a noise estimate and a score for comparing candidate
//! blurs. The fit integrates over the unknown sharp image.

use std::f64::consts::PI;

use num_complex::Complex64;

use super::fft::fft_natural;
use super::grid::{Dims, volume};
use super::ops::{Accumulator, compensated_sum};
use super::validate::finite;
use crate::{Error, Result};

/// Target number of frequencies per fit before adjusting the sampling stride.
const MAX_SAMPLES: usize = 16_384;
/// Minimum number of non-DC bins used to fit three parameters.
const MIN_SAMPLES: usize = 8;
/// Fraction of each axis covered by the taper on either side.
const TAPER_FRACTION: f64 = 0.125;
/// Plausible range of the exponent of a natural image spectrum.
const EXPONENT_RANGE: (f64, f64) = (0.4, 4.0);
/// Search range for `log10(n / a)`.
const RATIO_RANGE: (f64, f64) = (-9.0, 5.0);
/// Search range for `log10(nsr)`.
const NSR_RANGE: (f64, f64) = (-9.0, 3.0);

/// Tapered periodogram of an observation.
pub(crate) struct ObservedSpectrum {
    /// Dimensions of the full transform, before subsampling.
    dims: Dims,
    /// Non-DC frequencies retained for likelihood calculations.
    samples: Vec<Sample>,
}

/// One frequency in the observed spectrum.
#[derive(Debug, Clone, Copy)]
struct Sample {
    /// Row-major position in a full complex transform.
    index: usize,
    /// Mean squared magnitude, scaled so white noise has power equal to its variance.
    power: f64,
    /// Natural logarithm of the frequency in cycles per sample.
    log_frequency: f64,
}

/// Fitted model parameters for one candidate PSF.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpectrumFit {
    /// Mean negative log marginal likelihood per frequency, up to a constant.
    pub(crate) score: f64,
    /// Power-law exponent of the sharp image.
    exponent: f64,
    /// Signal power at one cycle per sample.
    amplitude: f64,
    /// Base-ten logarithm of noise power divided by amplitude.
    log_ratio: f64,
}

impl SpectrumFit {
    /// Fitted white-noise variance in squared sample units.
    pub(crate) fn noise_variance(&self) -> f64 {
        self.amplitude * 10.0_f64.powf(self.log_ratio)
    }

    /// The same signal with additional white noise.
    pub(crate) fn with_extra_noise(self, variance: f64) -> Self {
        let noise = self.noise_variance() + variance;
        Self {
            log_ratio: (noise / self.amplitude).log10(),
            ..self
        }
    }

    /// The same signal with at least this much white noise.
    pub(crate) fn with_noise_floor(self, variance: f64) -> Self {
        self.with_extra_noise((variance - self.noise_variance()).max(0.0))
    }

    /// Modeled signal power before blurring.
    fn signal(&self, sample: &Sample) -> f64 {
        self.amplitude * (-self.exponent * sample.log_frequency).exp()
    }

    /// Evaluate the fitted noise-to-signal ratio at a row-major frequency.
    ///
    /// Compute only the bins requested by the packed transform. The mean has
    /// no prior variance limit, so its ratio is zero.
    pub(crate) fn noise_to_signal(&self, dims: Dims) -> impl Fn(usize) -> f64 {
        let scale = 10.0_f64.powf(self.log_ratio);
        move |index| scale * squared_frequency(index, dims).powf(0.5 * self.exponent)
    }
}

impl ObservedSpectrum {
    /// Average the periodograms of equally sized planes.
    ///
    /// Returns `None` when the planes are constant or too small to analyze.
    pub(crate) fn new(planes: &[&[f32]], dims: Dims) -> Result<Option<Self>> {
        let len = volume(dims)?;
        if planes.is_empty() {
            return Err(Error::EmptyImage);
        }
        for &plane in planes {
            if plane.len() != len {
                return Err(Error::DimensionMismatch);
            }
            finite(plane)?;
        }
        if len <= MIN_SAMPLES || planes.iter().all(|plane| constant(plane)) {
            return Ok(None);
        }

        let stride = sampling_stride(len, MAX_SAMPLES, dims);
        let mut samples: Vec<_> = (stride..len)
            .step_by(stride)
            .map(|index| Sample {
                index,
                power: 0.0,
                log_frequency: 0.5 * squared_frequency(index, dims).ln(),
            })
            .collect();
        let tapers = dims.map(taper);
        let window = |index: usize| {
            tapers[0][index / (dims[1] * dims[2])]
                * tapers[1][index / dims[2] % dims[1]]
                * tapers[2][index % dims[2]]
        };
        let total: f64 = tapers.iter().map(|axis| axis.iter().sum::<f64>()).product();
        let energy: f64 = tapers
            .iter()
            .map(|axis| axis.iter().map(|v| v * v).sum::<f64>())
            .product();
        let scale = 1.0 / (energy * planes.len() as f64);
        let mut data = Vec::with_capacity(len);
        for &plane in planes {
            if constant(plane) {
                continue;
            }
            // Center before tapering. Subtract a reference level first so
            // large offsets do not swamp the variation in a nearly flat image.
            let level = f64::from(plane[0]);
            let centered = |i: usize| f64::from(plane[i]) - level;
            let mean = compensated_sum((0..len).map(|i| window(i) * centered(i))) / total;
            data.clear();
            data.extend((0..len).map(|i| Complex64::new(window(i) * (centered(i) - mean), 0.0)));
            // Squaring a single-precision spectrum can overflow even when
            // the noise standard deviation is comfortably representable.
            fft_natural(&mut data, dims, false);
            for sample in &mut samples {
                sample.power += data[sample.index].norm_sqr() * scale;
            }
        }
        Ok(samples
            .iter()
            .any(|s| s.power > 0.0)
            .then_some(Self { dims, samples }))
    }

    /// Copy with about `limit` evenly spread frequencies for coarse comparisons.
    pub(crate) fn thinned(&self, limit: usize) -> Self {
        let stride = sampling_stride(self.samples.len(), limit.max(MIN_SAMPLES), self.dims);
        let samples: Vec<_> = self.samples.iter().step_by(stride).copied().collect();
        // A periodic pattern may put all the energy between selected bins.
        let samples = if samples.len() >= MIN_SAMPLES && samples.iter().any(|s| s.power > 0.0) {
            samples
        } else {
            self.samples.clone()
        };
        Self {
            dims: self.dims,
            samples,
        }
    }

    /// Add a constant noise floor to a copy of the sampled periodogram.
    /// A fraction of mean power keeps the search independent of image units.
    pub(crate) fn softened(&self, share: f64) -> Self {
        let mut samples = self.samples.clone();
        let total = compensated_sum(samples.iter().map(|s| s.power));
        let extra = share * total / samples.len() as f64;
        for sample in &mut samples {
            sample.power += extra;
        }
        Self {
            dims: self.dims,
            samples,
        }
    }

    /// Squared transfer magnitude for a potentially sparse line or disk.
    /// Compute only the sampled bins when the direct sum visits at most
    /// as many taps as there are grid cells. Otherwise use the FFT.
    pub(crate) fn sparse_transfer_power(&self, kernel: &[f32], dims: Dims) -> Result<Vec<f64>> {
        let ([1, height, width], [1, kh, kw]) = (self.dims, dims) else {
            return self.transfer_power(kernel, dims);
        };
        if volume(dims)? != kernel.len() {
            return Err(Error::DimensionMismatch);
        }
        // Only multiply frequency and tap indices if they fit in usize.
        let budget = height * width / self.samples.len();
        if kh > height
            || kw > width
            || height.checked_mul(kh).is_none()
            || width.checked_mul(kw).is_none()
            || kernel.iter().filter(|&&v| v != 0.0).nth(budget).is_some()
        {
            return self.transfer_power(kernel, dims);
        }
        finite(kernel)?;
        let taps: Vec<_> = kernel
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v != 0.0)
            .map(|(i, &v)| (i / kw, i % kw, f64::from(v)))
            .collect();
        // Reduce phases modulo each dimension before looking up the roots of
        // unity. As in the FFT path, a change of origin affects only phase.
        let roots = |n| {
            (0..n)
                .map(|i| Complex64::from_polar(1.0, -2.0 * PI * i as f64 / n as f64))
                .collect::<Vec<_>>()
        };
        let rows = roots(height);
        let cols = roots(width);
        Ok(self
            .samples
            .iter()
            .map(|sample| {
                let (y, x) = (sample.index / width, sample.index % width);
                let mut value = Complex64::default();
                for &(dy, dx, tap) in &taps {
                    value += rows[y * dy % height] * cols[x * dx % width] * tap;
                }
                value.norm_sqr()
            })
            .collect())
    }

    /// Squared transfer magnitude of a kernel at the analyzed frequencies.
    pub(crate) fn transfer_power(&self, kernel: &[f32], kernel_dims: Dims) -> Result<Vec<f64>> {
        if volume(kernel_dims)? != kernel.len() {
            return Err(Error::DimensionMismatch);
        }
        finite(kernel)?;
        let [depth, height, width] = self.dims;
        let position = |index: usize| {
            let z = index / (kernel_dims[1] * kernel_dims[2]) % depth;
            let y = index / kernel_dims[2] % kernel_dims[1] % height;
            let x = index % kernel_dims[2] % width;
            (z * height + y) * width + x
        };
        // A shift changes only phase. Oversized kernels can wrap multiple
        // taps onto a bin, so accumulate those taps before transforming.
        let len = depth * height * width;
        let mut data = if kernel_dims.iter().zip(self.dims).any(|(&k, n)| k > n) {
            let mut folded = vec![Accumulator::default(); len];
            for (i, &value) in kernel.iter().enumerate() {
                folded[position(i)].add(f64::from(value));
            }
            folded
                .into_iter()
                .map(|v| Complex64::new(v.total(), 0.0))
                .collect()
        } else {
            let mut padded = vec![Complex64::default(); len];
            for (i, &value) in kernel.iter().enumerate() {
                padded[position(i)].re = f64::from(value);
            }
            padded
        };
        fft_natural(&mut data, self.dims, false);
        Ok(self
            .samples
            .iter()
            .map(|s| data[s.index].norm_sqr())
            .collect())
    }

    /// Fit all parameters, optionally starting near an earlier fit.
    pub(crate) fn fit(&self, transfer: &[f64], start: Option<&SpectrumFit>) -> SpectrumFit {
        let mut search = ExponentSearch::new(self, transfer, start);
        while !search.finished() {
            search.advance(self, transfer);
        }
        search.best
    }

    /// Profile the likelihood over amplitude and noise for a fixed exponent.
    fn fit_exponent(&self, transfer: &[f64], exponent: f64, hint: Option<f64>) -> SpectrumFit {
        debug_assert_eq!(transfer.len(), self.samples.len());
        let count = self.samples.len() as f64;
        let signal: Vec<f64> = self
            .samples
            .iter()
            .zip(transfer)
            .map(|(sample, h)| h * (-exponent * sample.log_frequency).exp())
            .collect();
        let amplitude = |ratio: f64| {
            self.samples
                .iter()
                .zip(&signal)
                .map(|(sample, s)| sample.power / (s + ratio))
                .sum::<f64>()
                / count
        };
        let score = |log_ratio: f64| {
            let ratio = 10.0_f64.powf(log_ratio);
            let log_variance = compensated_sum(signal.iter().map(|s| (s + ratio).ln()));
            amplitude(ratio).ln() + log_variance / count
        };
        let range = hint.map_or(RATIO_RANGE, |center| {
            let center = center.clamp(RATIO_RANGE.0, RATIO_RANGE.1);
            (
                (center - 1.5).max(RATIO_RANGE.0),
                (center + 1.5).min(RATIO_RANGE.1),
            )
        });
        let (log_ratio, score) = minimize(score, range);
        SpectrumFit {
            score,
            exponent,
            amplitude: amplitude(10.0_f64.powf(log_ratio)),
            log_ratio,
        }
    }

    /// Noise variance without the influence of isolated spectral lines.
    ///
    /// Repeating patterns put their energy into a few frequencies that no smooth
    /// spectrum explains, and a likelihood fit counts part of it as noise. This
    /// refines the fit on frequencies where noise dominates and skips values that
    /// noise practically never reaches.
    pub(crate) fn noise_variance(&self, transfer: &[f64], fit: &SpectrumFit) -> f64 {
        /// Limit the number of passes that reject spectral lines.
        const ROUNDS: usize = 5;
        /// Noise power is exponentially distributed, so it exceeds this multiple
        /// of its mean once in 160,000 samples.
        const LINE: f64 = 12.0;

        debug_assert_eq!(transfer.len(), self.samples.len());
        let mut noise = fit.noise_variance();
        for _ in 0..ROUNDS {
            let (mut total, mut count) = (Accumulator::default(), 0_usize);
            for (sample, h) in self.samples.iter().zip(transfer) {
                let signal = h * fit.signal(sample);
                if signal < 0.5 * noise && sample.power < LINE * noise {
                    total.add(sample.power - signal);
                    count += 1;
                }
            }
            let total = total.total();
            if count < MIN_SAMPLES.max(self.samples.len() / 20) || total <= 0.0 {
                break;
            }
            noise = total / count as f64;
        }
        noise.min(fit.noise_variance())
    }

    /// Mean squared residual left by the best linear restoration.
    ///
    /// This is slightly below `noise`, because even the best restoration explains
    /// some noise at frequencies that carry signal. Iterations that reach it have
    /// extracted what the data supports.
    pub(crate) fn optimal_residual(&self, transfer: &[f64], fit: &SpectrumFit, noise: f64) -> f64 {
        debug_assert_eq!(transfer.len(), self.samples.len());
        if noise == 0.0 {
            return 0.0;
        }
        let total: f64 = self
            .samples
            .iter()
            .zip(transfer)
            .map(|(sample, h)| noise / (h * fit.signal(sample) + noise))
            .sum();
        noise * (total / self.samples.len() as f64)
    }

    /// Scalar NSR that minimizes the expected Wiener restoration error.
    pub(crate) fn optimal_nsr(&self, transfer: &[f64], fit: &SpectrumFit) -> f64 {
        debug_assert_eq!(transfer.len(), self.samples.len());
        let noise = fit.noise_variance();
        let signal: Vec<_> = self
            .samples
            .iter()
            .map(|sample| fit.signal(sample))
            .collect();
        let risk = |log_nsr: f64| -> f64 {
            let nsr = 10.0_f64.powf(log_nsr);
            signal
                .iter()
                .zip(transfer)
                .map(|(signal, h)| (signal * nsr * nsr + noise * h) / (h + nsr).powi(2))
                .sum()
        };
        10.0_f64.powf(minimize(risk, NSR_RANGE).0)
    }
}

/// Pattern search over the spectral exponent.
pub(crate) struct ExponentSearch {
    /// Lowest score reached so far and its fitted parameters.
    pub(crate) best: SpectrumFit,
    /// Distance to the next candidate on either side of the best exponent.
    step: f64,
}

impl ExponentSearch {
    /// Start with an earlier fit or a power spectrum proportional to 1/f².
    pub(crate) fn new(
        spectrum: &ObservedSpectrum,
        transfer: &[f64],
        start: Option<&SpectrumFit>,
    ) -> Self {
        Self {
            best: spectrum.fit_exponent(
                transfer,
                start.map_or(2.0, |fit| fit.exponent),
                start.map(|fit| fit.log_ratio),
            ),
            step: if start.is_some() { 0.2 } else { 0.8 },
        }
    }

    /// Whether the remaining step is below the search resolution.
    pub(crate) fn finished(&self) -> bool {
        self.step < 0.1
    }

    /// Try both neighbors, then move to the better one or halve the step.
    pub(crate) fn advance(&mut self, spectrum: &ObservedSpectrum, transfer: &[f64]) {
        let center = self.best;
        let trial = |offset: f64| {
            let exponent = (center.exponent + offset).clamp(EXPONENT_RANGE.0, EXPONENT_RANGE.1);
            if exponent == center.exponent {
                center
            } else {
                spectrum.fit_exponent(transfer, exponent, Some(center.log_ratio))
            }
        };
        // The likelihood searches are independent. Keep the comparison order
        // fixed so that enabling parallel execution cannot change a tie.
        #[cfg(feature = "rayon")]
        let (low, high) = if transfer.len() >= 1024 {
            rayon::join(|| trial(-self.step), || trial(self.step))
        } else {
            (trial(-self.step), trial(self.step))
        };
        #[cfg(not(feature = "rayon"))]
        let (low, high) = (trial(-self.step), trial(self.step));
        for candidate in [low, high] {
            if candidate.score < self.best.score {
                self.best = candidate;
            }
        }
        if self.best.exponent == center.exponent {
            self.step *= 0.5;
        }
    }
}

/// Coarse scan followed by a golden-section search.
fn minimize(function: impl Fn(f64) -> f64, range: (f64, f64)) -> (f64, f64) {
    /// Intervals in the initial uniform search.
    const SCAN: usize = 8;
    /// Golden-section refinements around the best interval.
    const REFINE: usize = 11;
    let golden = (5.0_f64.sqrt() - 1.0) / 2.0;

    let width = (range.1 - range.0) / SCAN as f64;
    let mut best = (range.0, f64::INFINITY);
    for index in 0..=SCAN {
        let x = range.0 + width * index as f64;
        let value = function(x);
        if value < best.1 {
            best = (x, value);
        }
    }

    let (mut low, mut high) = ((best.0 - width).max(range.0), (best.0 + width).min(range.1));
    let mut left = high - golden * (high - low);
    let mut right = low + golden * (high - low);
    let (mut at_left, mut at_right) = (function(left), function(right));
    for _ in 0..REFINE {
        if at_left < at_right {
            (high, right, at_right) = (right, left, at_left);
            left = high - golden * (high - low);
            at_left = function(left);
        } else {
            (low, left, at_left) = (left, right, at_right);
            right = low + golden * (high - low);
            at_right = function(right);
        }
    }
    for candidate in [(left, at_left), (right, at_right)] {
        if candidate.1 < best.1 {
            best = candidate;
        }
    }
    best
}

/// Whether all samples of a validated, nonempty plane are identical.
fn constant(plane: &[f32]) -> bool {
    plane.iter().all(|&v| v == plane[0])
}

/// An odd stride coprime with every axis spreads the samples across rows and slices.
fn sampling_stride(len: usize, target: usize, dims: Dims) -> usize {
    let mut stride = (len / target).max(1) | 1;
    while dims.iter().any(|&axis| gcd(axis, stride) > 1) {
        stride += 2;
    }
    stride
}

/// Flat window with sine shoulders, giving a squared-sine taper in power.
fn taper(len: usize) -> Vec<f64> {
    if len < 4 {
        return vec![1.0; len];
    }
    let shoulder = (len as f64 * TAPER_FRACTION).max(1.0);
    (0..len)
        .map(|index| {
            let distance = index.min(len - 1 - index) as f64 + 0.5;
            (0.5 * PI * (distance / shoulder).min(1.0)).sin()
        })
        .collect()
}

/// Squared radial frequency with the negative frequencies folded about Nyquist.
fn squared_frequency(index: usize, dims: Dims) -> f64 {
    [
        (index / (dims[1] * dims[2]), dims[0]),
        (index / dims[2] % dims[1], dims[1]),
        (index % dims[2], dims[2]),
    ]
    .into_iter()
    .map(|(k, n)| (k.min(n - k) as f64 / n as f64).powi(2))
    .sum()
}

/// Greatest common divisor of two positive lengths.
fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    use super::{ObservedSpectrum, Sample, SpectrumFit};
    use crate::Error;
    use crate::psf::basic::{defocus, gaussian2d};

    /// White noise low-passed into a `1/f^2` image, blurred, plus sensor noise.
    fn observation(sigma_blur: f32, sigma_noise: f64) -> (Vec<f32>, [usize; 3]) {
        use crate::simulate::blur::{blur, blur_otf};
        use ndarray::Array2;
        use num_complex::Complex32;

        let dims = (160, 160);
        let mut rng = StdRng::seed_from_u64(11);
        let normal = Normal::new(0.0_f64, 1.0).unwrap();
        let white = Array2::from_shape_fn(dims, |_| normal.sample(&mut rng) as f32);
        let shaping = Array2::from_shape_fn(dims, |(y, x)| {
            let fy = y.min(160 - y) as f32 / 160.0;
            let fx = x.min(160 - x) as f32 / 160.0;
            let f = (fy * fy + fx * fx).sqrt().max(1.0 / 160.0);
            Complex32::new(0.05 / f, 0.0)
        });
        let sharp = blur_otf(&white, &crate::Transfer2D::new(shaping).unwrap()).unwrap();
        let blurred = blur(&sharp, &gaussian2d((17, 17), sigma_blur).unwrap()).unwrap();
        let noisy = blurred
            .iter()
            .map(|value| value + (sigma_noise * normal.sample(&mut rng)) as f32)
            .collect();
        (noisy, [1, 160, 160])
    }

    #[test]
    fn invalid_or_uninformative_inputs_do_not_reach_the_fit() {
        let dims = [1, 3, 4];
        assert!(matches!(
            ObservedSpectrum::new(&[], dims),
            Err(Error::EmptyImage)
        ));
        assert!(matches!(
            ObservedSpectrum::new(&[&[1.; 11]], dims),
            Err(Error::DimensionMismatch)
        ));
        assert!(matches!(
            ObservedSpectrum::new(&[&[f32::NAN; 12]], dims),
            Err(Error::NonFiniteInput)
        ));
        assert!(
            ObservedSpectrum::new(&[&[1., 2., 3.]], [1, 1, 3])
                .unwrap()
                .is_none()
        );
        assert!(
            ObservedSpectrum::new(&[&[1.; 12], &[2.; 12]], dims)
                .unwrap()
                .is_none()
        );
        let image: Vec<_> = (0..12).map(|i| i as f32).collect();
        let spectrum = ObservedSpectrum::new(&[&image], dims).unwrap().unwrap();
        assert_eq!(
            spectrum.transfer_power(&[1.], [1, 1, 2]),
            Err(Error::DimensionMismatch)
        );
        assert_eq!(
            spectrum.transfer_power(&[f32::NAN], [1, 1, 1]),
            Err(Error::NonFiniteInput)
        );
    }

    #[test]
    fn sparse_transfer_power_matches_the_fft_at_sampled_frequencies() {
        let dims = [1, 47, 64];
        let image: Vec<_> = (0..47 * 64).map(|i| (i % 11) as f32).collect();
        let spectrum = ObservedSpectrum::new(&[&image], dims).unwrap().unwrap();
        let coarse = spectrum.thinned(64);
        // An asymmetric, off-center mask and an even width exercise the phase
        // in both directions. The full sample set exceeds the direct budget.
        let mut kernel = [0.0; 7 * 8];
        kernel[0] = 0.125;
        kernel[17] = 0.375;
        kernel[55] = 0.5;
        let disk = defocus(3.0).unwrap();
        let disk = disk.as_array().as_slice().unwrap();
        for bins in [&coarse, &spectrum] {
            for (taps, dims) in [(disk, [1, 7, 7]), (&kernel[..], [1, 7, 8])] {
                let actual = bins.sparse_transfer_power(taps, dims).unwrap();
                let expected = bins.transfer_power(taps, dims).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
                }
            }
        }
        assert_eq!(
            coarse.sparse_transfer_power(&[1.], [1, 1, 2]),
            Err(Error::DimensionMismatch)
        );
        assert_eq!(
            coarse.sparse_transfer_power(&[f32::NAN], [1, 1, 1]),
            Err(Error::NonFiniteInput)
        );
    }

    #[test]
    fn fitted_noise_scales_even_outside_single_precision_power_range() {
        let dims = [2, 7, 9];
        let pattern: Vec<_> = (0..126)
            .map(|i| ((i * 17 + i * i) % 31) as f32 / 32.)
            .collect();
        let measure = |scale: f32| {
            let values: Vec<_> = pattern.iter().map(|v| v * scale).collect();
            let spectrum = ObservedSpectrum::new(&[&values], dims).unwrap().unwrap();
            let h = spectrum
                .transfer_power(&[0.25, 0.5, 0.25], [1, 1, 3])
                .unwrap();
            let fit = spectrum.fit(&h, None);
            let variance = spectrum.noise_variance(&h, &fit);
            let residual = spectrum.optimal_residual(&h, &fit, variance);
            assert!(fit.score.is_finite() && variance.is_finite() && variance > 0.);
            assert!(residual > 0. && residual <= variance);
            let nsr = spectrum.optimal_nsr(&h, &fit);
            let ratios: Vec<_> = (0..values.len()).map(fit.noise_to_signal(dims)).collect();
            assert_eq!(ratios.len(), values.len());
            assert_eq!(ratios[0], 0.);
            assert!(ratios[1..].iter().all(|&r| r.is_finite() && r > 0.));
            [
                variance.sqrt() / f64::from(scale),
                residual.sqrt() / f64::from(scale),
                nsr,
            ]
        };
        let reference = measure(1.);
        for exponent in [-120, -70, 90, 127] {
            for (actual, expected) in measure(2.0_f32.powi(exponent)).into_iter().zip(reference) {
                assert!((actual / expected - 1.).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn repeated_taps_fold_before_computing_transfer_power() {
        let image: Vec<_> = (0..12).map(|i| i as f32).collect();
        let spectrum = ObservedSpectrum::new(&[&image], [1, 3, 4])
            .unwrap()
            .unwrap();
        let large = 2.0_f32.powi(100);
        let values = [large, 0., 0., 0., 1., 0., 0., 0., -large];
        let power = spectrum.transfer_power(&values, [1, 1, 9]).unwrap();
        assert!(power.iter().all(|v| (v - 1.).abs() < 1e-12));
        let power = spectrum.transfer_power(&[large], [1, 1, 1]).unwrap();
        assert!(
            power
                .iter()
                .all(|v| (v / f64::from(large).powi(2) - 1.).abs() < 1e-12)
        );
    }

    #[test]
    fn refinement_ignores_spectral_lines_and_subtracts_signal_power() {
        let mut samples = vec![
            Sample {
                index: 1,
                power: 1.25,
                log_frequency: 0.5_f64.ln()
            };
            100
        ];
        samples[10].power = 1000.;
        let observed = ObservedSpectrum {
            dims: [1, 1, 101],
            samples,
        };
        let fit = SpectrumFit {
            score: 0.,
            amplitude: 1.,
            exponent: 2.,
            log_ratio: 2.0_f64.log10(),
        };
        let transfer = [0.0625; 100];
        let noise = observed.noise_variance(&transfer, &fit);
        assert!((noise - 1.).abs() < 1e-12);
        assert!((observed.optimal_residual(&transfer, &fit, noise) - 0.8).abs() < 1e-12);
        assert_eq!(observed.optimal_residual(&transfer, &fit, 0.), 0.);
        let higher = fit.with_extra_noise(3.).with_noise_floor(4.);
        assert!((higher.noise_variance() - 5.).abs() < 1e-12);
        assert!((higher.with_noise_floor(7.).noise_variance() - 7.).abs() < 1e-12);
    }

    #[test]
    fn averaging_planes_preserves_contrast_and_frequency_alignment() {
        let dims = [1, 12, 16];
        let base: Vec<_> = (0..192).map(|i| (i % 7) as f32).collect();
        let brighter: Vec<_> = base.iter().map(|x| 8_388_608. + x).collect();
        let first = ObservedSpectrum::new(&[&base], dims).unwrap().unwrap();
        let second = ObservedSpectrum::new(&[&base, &brighter], dims)
            .unwrap()
            .unwrap();
        for (a, b) in first.samples.iter().zip(&second.samples) {
            assert_eq!(a.index, b.index);
            assert_eq!(a.power, b.power);
        }
        let coarse = second.thinned(32);
        assert!(coarse.samples.len() < second.samples.len());
        let h = coarse.transfer_power(&[1.], [1, 1, 1]).unwrap();
        let start = coarse.fit(&h, None);
        let h = second.transfer_power(&[1.], [1, 1, 1]).unwrap();
        assert!(second.fit(&h, Some(&start)).score.is_finite());
    }

    #[test]
    fn noise_level_is_recovered() {
        for sigma in [0.01, 0.05] {
            let (image, dims) = observation(1.8, sigma);
            let spectrum = ObservedSpectrum::new(&[&image], dims).unwrap().unwrap();
            let psf = gaussian2d((17, 17), 1.8).unwrap();
            let kernel: Vec<f32> = psf.as_array().iter().copied().collect();
            let transfer = spectrum.transfer_power(&kernel, [1, 17, 17]).unwrap();
            let estimate = spectrum.fit(&transfer, None).noise_variance().sqrt();
            assert!(
                (estimate / sigma - 1.0).abs() < 0.05,
                "{estimate} vs {sigma}"
            );
        }
    }

    #[test]
    fn score_prefers_the_true_blur_over_no_blur() {
        let (image, dims) = observation(2.0, 0.02);
        let spectrum = ObservedSpectrum::new(&[&image], dims).unwrap().unwrap();
        let score = |sigma: f32| {
            let psf = gaussian2d((17, 17), sigma).unwrap();
            let kernel: Vec<f32> = psf.as_array().iter().copied().collect();
            let transfer = spectrum.transfer_power(&kernel, [1, 17, 17]).unwrap();
            spectrum.fit(&transfer, None).score
        };
        let truth = score(2.0);
        for wrong in [0.3, 1.0, 1.5, 2.6, 4.0] {
            assert!(truth < score(wrong), "sigma={wrong}");
        }
    }

    #[test]
    fn constant_images_are_reported_as_unusable() {
        let flat = vec![0.7_f32; 400];
        assert!(
            ObservedSpectrum::new(&[&flat], [1, 20, 20])
                .unwrap()
                .is_none()
        );
    }
}
