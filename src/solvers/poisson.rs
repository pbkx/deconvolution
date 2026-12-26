//! Expectation maximization for blurred images with Poisson noise.

use std::borrow::Cow;

use ndarray::Array2;

use super::setup::{
    EXPOSURE_FRACTION, UnitPsf, backprojection, mask_weak_exposure, positive_start,
};
use crate::core::conv::Convolution;
use crate::core::diagnostics::SolveReport;
use crate::core::ops::{Accumulator, compensated_sum, dot, peak, relative_change, subtract, sum};
use crate::core::penalty::{
    PenaltyGrid, roughness, roughness_bound, square_root, total_variation, total_variation_bound,
};
use crate::core::stopping::Limits;
use crate::core::validate::{finite, nonnegative, positive};
use crate::traits::InitialEstimate;
use crate::{Boundary, Error, Result, StopReason};

/// Exponent in White's damping function.
const DAMPING_ORDER: i32 = 10;
/// An extrapolated pixel keeps at least this fraction of its last value.
const MIN_EXTRAPOLATION: f64 = 0.05;

/// Clip negative observations before estimating noise or adding readout variance.
pub(crate) fn counts(observed: &[f32]) -> Cow<'_, [f32]> {
    if observed.iter().any(|&v| v < 0.0) {
        Cow::Owned(observed.iter().map(|v| v.max(0.0)).collect())
    } else {
        Cow::Borrowed(observed)
    }
}

/// Image prior added to the Poisson likelihood.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Prior {
    /// Unregularized expectation maximization.
    None,
    /// Smoothed isotropic total variation.
    TotalVariation {
        /// Strength relative to the likelihood.
        weight: f32,
        /// Smoothing relative to the brightest signal.
        epsilon: f32,
    },
    /// Good's roughness in square-root coordinates.
    Roughness {
        /// Strength adjusted for photon noise.
        weight: f64,
    },
}

/// Settings for one channel of a nonnegative Poisson model.
pub(crate) struct PoissonEm<'a> {
    /// Iteration count, convergence test and diagnostics.
    pub(crate) limits: Limits,
    /// Denominator floor relative to the local observation.
    pub(crate) epsilon: f32,
    /// Relative misfit below which White's damping attenuates the update.
    pub(crate) damping: Option<f32>,
    /// Fraction of the proposed change to accept at each frame pixel.
    pub(crate) weights: Option<&'a Array2<f32>>,
    /// Known background included in the observation.
    pub(crate) background: f32,
    /// Shift added to both sides of the likelihood in sample units.
    pub(crate) readout_variance: f64,
    /// Initial estimate of the scene.
    pub(crate) initial: InitialEstimate,
    /// Try Biggs-Andrews extrapolation between updates.
    pub(crate) accelerate: bool,
    /// Optional regularization over samples visible to the blur operator.
    pub(crate) prior: Prior,
    /// Mean squared residual at which iterations stop.
    pub(crate) noise_variance: Option<f64>,
}

/// Fixed data and operator for one observed channel.
struct Problem<'a> {
    /// Observations after clipping negative samples.
    observed: &'a [f32],
    /// Convolution using the stored single-precision PSF.
    operator: &'a Convolution,
    /// Actual sum of the rounded taps, used to enforce unit DC gain.
    mass: f64,
    /// Peaks set the scale for the smoothed TV penalty.
    brightest: f32,
    /// Measured scene samples and their exposure.
    grid: PenaltyGrid<'a>,
    /// Frame positions with no usable exposure for the ratio update.
    unreachable: Vec<usize>,
}

/// Forward model and diagnostics evaluated at the same scene.
struct Prediction {
    /// Expected signal in the frame, before background and readout noise.
    signal: Vec<f64>,
    /// Generalized Kullback-Leibler divergence plus the image penalty.
    objective: f64,
    /// Whether the unshifted residual is within the noise budget.
    at_noise_level: bool,
}

impl PoissonEm<'_> {
    /// Validate Richardson-Lucy settings before constructing the operator.
    pub(crate) fn validate(&self) -> Result<()> {
        self.limits.validate()?;
        positive(self.epsilon)?;
        nonnegative(self.damping.unwrap_or(0.0))?;
        nonnegative(self.background)?;
        if !self.readout_variance.is_finite() || self.readout_variance < 0.0 {
            return Err(Error::InvalidParameter);
        }
        if let Prior::TotalVariation { weight, epsilon } = self.prior {
            nonnegative(weight)?;
            positive(epsilon)?;
        }
        if let Some(weights) = self.weights
            && weights.iter().any(|value| !(0.0..=1.0).contains(value))
        {
            return Err(Error::InvalidParameter);
        }
        Ok(())
    }

    /// Repeat the frame weights on every slice, leaving the estimated exterior free.
    fn weights_for(&self, operator: &Convolution) -> Result<Option<Vec<f32>>> {
        let Some(weights) = self.weights else {
            return Ok(None);
        };
        let [depth, height, width] = operator.output_dims();
        if weights.dim() != (height, width) {
            return Err(Error::DimensionMismatch);
        }
        let plane: Vec<f32> = weights.iter().copied().collect();
        let frame = if depth == 1 {
            plane
        } else {
            plane.repeat(depth)
        };
        if operator.input_dims() == operator.output_dims() {
            return Ok(Some(frame));
        }
        let mut scene = vec![1.0; operator.input_len()];
        operator.insert_frame(&frame, &mut scene);
        Ok(Some(scene))
    }

    /// Minimum usable row sum as a fraction of the peak under zero extension.
    /// Keep every positive row if the floor or offset already bounds the ratio
    /// by the reciprocal of that fraction, as in most shifted Poisson models.
    fn row_cutoff(&self, observed: &[f32], boundary: Option<Boundary>) -> f64 {
        if boundary != Some(Boundary::Zero) || f64::from(self.epsilon) >= EXPOSURE_FRACTION {
            return 0.0;
        }
        let offset = f64::from(self.background) + self.readout_variance;
        if offset > 0.0 {
            let max_count = f64::from(peak(observed)) + self.readout_variance;
            if offset >= EXPOSURE_FRACTION * max_count {
                return 0.0;
            }
        }
        EXPOSURE_FRACTION
    }

    /// Minimize the penalized likelihood, retaining the last accepted scene.
    ///
    /// Measure the reported objective, the noise target and the relative change
    /// at the completed update. An extrapolation is used only if it improves
    /// the current objective. History collection never changes the update.
    pub(crate) fn solve(
        &self,
        observed: &[f32],
        operator: &Convolution,
        psf: &UnitPsf,
    ) -> Result<(Vec<f32>, SolveReport)> {
        let weights = self.weights_for(operator)?;
        let mut monitor = self.limits.monitor();
        let mut signal: Vec<_> = observed
            .iter()
            .map(|&v| (v - self.background).max(0.0))
            .collect();
        let cutoff = self.row_cutoff(observed, operator.boundary());
        let (mut sensitivity, unreachable) = operator.ratio_exposure(cutoff);
        mask_weak_exposure(&mut sensitivity);
        let grid = PenaltyGrid {
            dims: operator.input_dims(),
            sensitivity: &sensitivity,
        };
        // Exclude these observations from the initial estimate as well.
        for &i in &unreachable {
            signal[i] = 0.0;
        }
        let problem = Problem {
            observed,
            operator,
            grid,
            unreachable,
            mass: sum(&psf.values),
            brightest: peak(&signal),
        };
        let mut estimate = match self.initial {
            InitialEstimate::Observed => positive_start(&signal, operator, &sensitivity),
            InitialEstimate::Backprojection => backprojection(&signal, operator, &sensitivity),
            InitialEstimate::Flat => {
                let mean = sum(&signal) / signal.len() as f64;
                // A positive subnormal mean can round to zero. A multiplicative
                // update would then be unable to recover any signal.
                let level = if mean > 0.0 {
                    (mean as f32).max(f32::from_bits(1))
                } else {
                    0.0
                };
                vec![level; operator.input_len()]
            }
        };
        if let Some(weights) = &weights {
            for &i in &problem.unreachable {
                signal[i] = (observed[i] - self.background).max(0.0);
            }
            let mut originals = vec![0.0; estimate.len()];
            operator.insert_frame(&signal, &mut originals);
            for ((value, &weight), original) in estimate.iter_mut().zip(weights).zip(originals) {
                if weight == 0.0 {
                    *value = original;
                }
            }
        }
        drop(signal);

        let mut momentum = Momentum::default();
        let mut model = self.predict(&estimate, &problem)?;
        if model.at_noise_level {
            return Ok((estimate, monitor.finish(StopReason::NoiseLevel)));
        }
        let stop_reason = loop {
            let trial = momentum.extrapolate(&estimate);
            let mut point = estimate.as_slice();
            let mut predicted = model.signal;
            if let Some(scene) = trial.as_deref() {
                let test = self.predict(scene, &problem)?;
                if test.objective < model.objective {
                    // The extrapolation itself can reach the noise target.
                    if test.at_noise_level {
                        monitor.record(test.objective, relative_change(scene, &estimate)?)?;
                        estimate.copy_from_slice(scene);
                        break StopReason::NoiseLevel;
                    }
                    point = scene;
                    predicted = test.signal;
                } else {
                    momentum.step.clear();
                }
            }
            // Reuse the prediction buffer for y / (Ax + b). The shift for
            // readout noise belongs on both sides of this ratio.
            for (value, &data) in predicted.iter_mut().zip(observed) {
                let count = f64::from(data) + self.readout_variance;
                let mean = *value + f64::from(self.background) + self.readout_variance;
                *value = self.ratio(count, mean);
            }
            for &i in &problem.unreachable {
                predicted[i] = 0.0;
            }
            let correction = operator.adjoint_f64(&predicted);
            let next = self.maximize(point, &correction, &problem, weights.as_deref());
            let update = relative_change(&next, &estimate)?;
            if self.accelerate {
                momentum.update(&next, point, &estimate);
            }
            estimate = next;
            model = self.predict(&estimate, &problem)?;
            let stop = monitor.record(model.objective, update)?;
            if model.at_noise_level {
                break StopReason::NoiseLevel;
            }
            if let Some(reason) = stop {
                break reason;
            }
        };

        Ok((estimate, monitor.finish(stop_reason)))
    }

    /// Evaluate the forward model in working precision. Subtract unshifted
    /// observations so a large readout variance cannot mask the residual.
    fn predict(&self, scene: &[f32], problem: &Problem<'_>) -> Result<Prediction> {
        let observed = problem.observed;
        let mut signal = problem.operator.apply_f64(scene);
        for &i in &problem.unreachable {
            signal[i] = 0.0;
        }
        let mut objective = Accumulator::default();
        let mut residual = 0.0;
        let report = self.limits.collect_history || self.accelerate;
        for (value, &data) in signal.iter_mut().zip(observed) {
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            // Only transform roundoff can make a nonnegative blur negative.
            // Dividing by the actual mass also keeps constant fields at
            // f32::MAX representable when rounded taps sum to slightly less than one.
            *value = value.max(0.0) / problem.mass;
            let mean = *value + f64::from(self.background);
            let difference = *value + (f64::from(self.background) - f64::from(data));
            residual += difference * difference;
            if report {
                let count = f64::from(data) + self.readout_variance;
                let shifted = mean + self.readout_variance;
                // A positive observation can be unreachable under a fixed
                // zero boundary. Use the configured floor at that singularity.
                let term = if shifted == 0.0 && count > 0.0 {
                    let floor = self.floor(count);
                    kl(count, floor, floor - count)
                } else {
                    kl(count, shifted, difference)
                };
                objective.add(term);
            }
        }
        if report {
            objective.add(match self.prior {
                Prior::None => 0.0,
                Prior::TotalVariation { weight, epsilon } if weight > 0.0 => {
                    f64::from(weight)
                        * total_variation(
                            scene,
                            problem.grid,
                            smoothing(epsilon, problem.brightest),
                        )
                }
                Prior::Roughness { weight } if weight > 0.0 => {
                    weight * roughness(scene, problem.grid)
                }
                _ => 0.0,
            });
        }
        Ok(Prediction {
            signal,
            objective: objective.total(),
            at_noise_level: self
                .noise_variance
                .is_some_and(|v| residual <= v * observed.len() as f64),
        })
    }

    /// A local floor protects faint observations beside very bright ones.
    fn floor(&self, count: f64) -> f64 {
        f64::from(self.epsilon.min(1.0)) * count
    }

    /// White's damping attenuates small deviations using their relative deviance.
    fn ratio(&self, count: f64, mean: f64) -> f64 {
        // No positive scene sample contributes to a zero prediction. A
        // count divided by the local floor here can swamp the entire FFT.
        if mean == 0.0 {
            return 0.0;
        }
        let mean = mean.max(self.floor(count));
        let ratio = count / mean;
        let Some(threshold) = self.damping.filter(|&v| v > 0.0) else {
            return ratio;
        };
        let deviance = 2.0 * kl(count, mean, mean - count) / mean;
        let significance = (deviance / f64::from(threshold).powi(2)).clamp(0.0, 1.0);
        let order = f64::from(DAMPING_ORDER);
        let gain = significance.powi(DAMPING_ORDER - 1) * (order - (order - 1.0) * significance);
        gain * ratio + (1.0 - gain)
    }

    /// Minimize `s x - e ln x + penalty bound` at each pixel, where
    /// `s = A'1` is exposure and `e = x_old * A'(y / prediction)`.
    fn maximize(
        &self,
        point: &[f32],
        correction: &[f64],
        problem: &Problem<'_>,
        weights: Option<&[f32]>,
    ) -> Vec<f32> {
        let grid = problem.grid;
        let brightest = problem.brightest;
        let bound = match self.prior {
            Prior::TotalVariation { weight, epsilon } if weight > 0.0 => {
                total_variation_bound(point, grid, smoothing(epsilon, brightest))
            }
            Prior::Roughness { weight } if weight > 0.0 => {
                roughness_bound(&square_root(point), grid)
            }
            _ => Vec::new(),
        };
        point
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let s = grid.sensitivity[i] / problem.mass;
                let fraction = weights.map_or(1.0, |w| f64::from(w[i]));
                if s == 0.0 || fraction == 0.0 {
                    return value;
                }
                let x = f64::from(value);
                let expected = x * correction[i].max(0.0) / problem.mass;
                let next = match self.prior {
                    Prior::TotalVariation { weight, .. } if weight > 0.0 => {
                        let w = f64::from(weight);
                        let a = 2.0 * w * bound[i].curvature;
                        let b = s - w * bound[i].pull;
                        positive_root(a, b, expected)
                    }
                    Prior::Roughness { weight } if weight > 0.0 => {
                        // The quadratic is in u = sqrt(x).
                        let a = s + weight * bound[i].curvature;
                        let b = -0.5 * weight * bound[i].pull;
                        positive_root(a, b, expected).powi(2)
                    }
                    _ => expected / s,
                };
                ((1.0 - fraction) * x + fraction * next) as f32
            })
            .collect()
    }
}

/// Gradient below which total variation is quadratic, relative to the image.
fn smoothing(epsilon: f32, brightest: f32) -> f64 {
    f64::from(epsilon) * f64::from(brightest.max(f32::from_bits(1)))
}

/// Nonnegative root of `a x^2 + b x - e = 0` for `a >= 0` and `e >= 0`.
fn positive_root(a: f64, b: f64, e: f64) -> f64 {
    let root = (b * b + 4.0 * a * e).sqrt();
    // Pick the form that does not subtract nearly equal numbers.
    if b >= 0.0 {
        let denominator = b + root;
        if denominator > 0.0 {
            2.0 * e / denominator
        } else {
            0.0
        }
    } else {
        (root - b) / (2.0 * a)
    }
}

/// One generalized Kullback-Leibler term. Near a perfect fit, expand
/// `d - ln(1 + d)` to avoid losing the entire quadratic term to cancellation.
fn kl(count: f64, mean: f64, difference: f64) -> f64 {
    if count == 0.0 {
        return mean;
    }
    let d = difference / count;
    if d.abs() < 1e-4 {
        count * d * d * (0.5 - d * (1.0 / 3.0 - d * 0.25))
    } else {
        difference + count * (count / mean).ln()
    }
}

/// Generalized Kullback-Leibler divergence for positive predictions.
pub(crate) fn divergence(counts: &[f32], predicted: &[f64]) -> f64 {
    debug_assert_eq!(counts.len(), predicted.len());
    compensated_sum(counts.iter().zip(predicted).map(|(&count, &value)| {
        let count = f64::from(count);
        kl(count, value, value - count)
    }))
}

/// Biggs-Andrews vector extrapolation for one channel.
#[derive(Default)]
struct Momentum {
    /// Difference between successive estimates.
    direction: Vec<f32>,
    /// Last EM update relative to its extrapolated starting point.
    step: Vec<f32>,
    /// Fraction of the direction to extrapolate.
    alpha: f64,
}

impl Momentum {
    /// Form a nonnegative trial scene. Skip an unrepresentable extrapolation.
    fn extrapolate(&self, estimate: &[f32]) -> Option<Vec<f32>> {
        if self.alpha == 0.0 {
            return None;
        }
        let trial: Vec<_> = estimate
            .iter()
            .zip(&self.direction)
            .map(|(&value, &change)| {
                let value = f64::from(value);
                self.alpha
                    .mul_add(f64::from(change), value)
                    .max(MIN_EXTRAPOLATION * value) as f32
            })
            .collect();
        finite(&trial).is_ok().then_some(trial)
    }

    /// Learn the next extrapolation length from two consecutive EM steps.
    fn update(&mut self, next: &[f32], point: &[f32], estimate: &[f32]) {
        let step = subtract(next, point);
        self.alpha = 0.0;
        if !self.step.is_empty() {
            let scale = dot(&self.step, &self.step);
            if scale > 0.0 {
                self.alpha = (dot(&step, &self.step) / scale).clamp(0.0, 1.0);
            }
        }
        self.direction = subtract(next, estimate);
        self.step = step;
    }
}
