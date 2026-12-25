//! Projected gradient iterations and the shared least-squares observation model.

use std::borrow::Cow;

use super::setup::{UnitPsf, mask_weak_exposure, smooth_start};
use crate::core::conv::Convolution;
use crate::core::diagnostics::SolveReport;
use crate::core::ops::{relative_change, sum, sum_squares};
use crate::core::penalty::negative_laplacian;
use crate::core::stopping::{Limits, Monitor};
use crate::{Boundary, Result, StopReason};

/// Growth over the best objective that triggers a rollback.
const DIVERGENCE_FACTOR: f64 = 10.0;

/// The same normalized forward operator, transpose and noise test for all
/// least-squares methods. Iterate in double precision between input and output.
pub(crate) struct LeastSquares<'a> {
    /// Measured samples in native units.
    pub(crate) observed: Cow<'a, [f32]>,
    /// Rows with no contributing taps under zero extension.
    empty: Vec<usize>,
    /// Constant part of the squared residual on those rows.
    irreducible: f64,
    /// Blur and boundary extension shared by all image channels.
    pub(crate) operator: &'a Convolution,
    /// Stored taps, used to bound the operator norm.
    psf: &'a UnitPsf,
    /// Sum of the taps after rounding them to the kernel storage precision.
    mass: f64,
    /// Maximum squared residual norm for a noise stop, if enabled.
    target: Option<f64>,
}

impl<'a> LeastSquares<'a> {
    /// Convert the RMS target once. A disabled test must stay distinct from
    /// an explicit target of zero, even on a perfect initial fit.
    pub(crate) fn new(
        observed: &'a [f32],
        psf: &'a UnitPsf,
        operator: &'a Convolution,
        sigma: Option<f64>,
    ) -> Self {
        // Keep impossible observations out of FFTs, norms used in line searches
        // and the starting estimate. They still count toward the discrepancy.
        let empty = operator.empty_rows(&psf.values);
        let mut observed = Cow::Borrowed(observed);
        let mut irreducible = 0.0;
        for &i in &empty {
            irreducible += f64::from(observed[i]).powi(2);
            observed.to_mut()[i] = 0.0;
        }
        Self {
            empty,
            irreducible,
            operator,
            psf,
            mass: sum(&psf.values),
            target: sigma.map(|s| s.powi(2) * observed.len() as f64),
            observed,
        }
    }

    /// Upper bound on the squared norm of the unit-gain blur.
    pub(crate) fn upper(&self) -> Result<f64> {
        let bounds = self
            .operator
            .norm_bounds(&self.psf.values, self.operator.boundary())?;
        Ok(bounds.upper / self.mass.powi(2))
    }

    /// Choose a step strictly below twice the inverse squared operator norm.
    pub(crate) fn gradient_step(&self, configured: Option<f32>) -> Result<f64> {
        if let Some(step) = configured {
            return Ok(f64::from(step));
        }
        let bounds = self
            .operator
            .norm_bounds(&self.psf.values, self.operator.boundary())?;
        Ok(self.mass.powi(2) / bounds.gradient_lipschitz())
    }

    /// Exposure-corrected start, including an estimate of the exterior.
    pub(crate) fn start(&self) -> Vec<f64> {
        smooth_start(&self.observed, self.operator)
            .into_iter()
            .map(f64::from)
            .collect()
    }

    /// Blur a scene or search direction with unit DC gain.
    pub(crate) fn apply(&self, scene: &[f64]) -> Vec<f64> {
        // A unit-gain blur preserves a constant scene exactly unless the
        // exterior is black. FFT roundoff here can look like divergence
        // when comparing two residuals that should both be zero.
        if self.operator.boundary() != Some(Boundary::Zero) && scene.iter().all(|&v| v == scene[0])
        {
            return vec![scene[0]; self.observed.len()];
        }
        let mut result = self.operator.apply_f64(scene);
        for &i in &self.empty {
            result[i] = 0.0;
        }
        for value in &mut result {
            *value /= self.mass;
        }
        result
    }

    /// Apply the transpose with the same normalization as the forward operator.
    pub(crate) fn adjoint(&self, frame: &[f64]) -> Vec<f64> {
        let mut result = self.operator.adjoint_f64(frame);
        // With zero extension a reversed empty row is an empty column.
        for &i in &self.empty {
            result[frame.len() - 1 - i] = 0.0;
        }
        for value in &mut result {
            *value /= self.mass;
        }
        result
    }

    /// WPL divides by the row sums of A'A. A zero inverse freezes columns
    /// with too little exposure for a reliable update.
    pub(crate) fn preconditioned(&self, epsilon: f32) -> Direction {
        let mut inverse = self.operator.adjoint_f64(&vec![1.0; self.observed.len()]);
        mask_weak_exposure(&mut inverse);
        // Except under zero extension, A preserves a constant scene and
        // the column sums above already give the diagonal majorizer.
        let diagonal = (self.operator.boundary() == Some(Boundary::Zero)).then(|| {
            let response = self.apply(&vec![1.0; self.operator.input_len()]);
            self.operator.adjoint_f64(&response)
        });
        // The raw transpose contains the kernel mass in both the numerator
        // and denominator. Scale the additive floor to the same units.
        let floor = self.mass * f64::from(epsilon);
        for (i, value) in inverse.iter_mut().enumerate() {
            if *value > 0.0 {
                let sum = diagonal.as_ref().map_or(*value, |sums| sums[i]);
                *value = (sum.max(0.0) + floor).recip();
            }
        }
        Direction::Preconditioned { inverse }
    }

    /// Compute the true residual at the accepted scene, including after projection.
    pub(crate) fn residual(&self, scene: &[f64]) -> Vec<f64> {
        let mut residual = self.apply(scene);
        for (value, &data) in residual.iter_mut().zip(self.observed.iter()) {
            *value = f64::from(data) - *value;
        }
        residual
    }

    /// Squared error at the precision of a forward transform. Use this
    /// allowance only for detecting divergence. Noise targets and reported
    /// objectives always use the actual residual.
    pub(crate) fn roundoff(&self) -> f64 {
        (64.0 * f64::EPSILON).powi(2) * sum_squares(&self.observed)
    }

    /// Test a squared residual norm before the first step and after each update.
    pub(crate) fn at_noise_level(&self, misfit: f64) -> bool {
        self.target
            .is_some_and(|target| misfit + self.irreducible <= target)
    }

    /// Record a completed update and check noise even on the final allowed step.
    pub(crate) fn record(
        &self,
        monitor: &mut Monitor,
        misfit: f64,
        objective: f64,
        update: f64,
    ) -> Result<Option<StopReason>> {
        let stop = monitor.record(objective + 0.5 * self.irreducible, update)?;
        Ok(if self.at_noise_level(misfit) {
            Some(StopReason::NoiseLevel)
        } else {
            stop
        })
    }

    /// Complete fixed-point updates without repeating a zero search direction.
    /// An explicit relative tolerance can still stop on the first zero update.
    pub(crate) fn stationary(&self, monitor: &mut Monitor, objective: f64) -> Result<StopReason> {
        loop {
            if let Some(reason) = monitor.record(objective + 0.5 * self.irreducible, 0.0)? {
                return Ok(reason);
            }
        }
    }
}

/// Direction taken from the residual `r = y - A x`.
pub(crate) enum Direction {
    /// `A' r`, the negative gradient of the least-squares objective.
    Adjoint,
    /// `A' r` scaled by the inverse diagonal majorizer of the normal matrix.
    Preconditioned {
        /// Reciprocal row sums including the configured floor.
        inverse: Vec<f64>,
    },
    /// `r` itself, as in Van Cittert's method.
    Residual,
}

/// Fixed-step descent with optional preconditioning and box constraints.
pub(crate) struct ProjectedGradient {
    /// Iteration cap, tolerance and history collection.
    pub(crate) limits: Limits,
    /// How to form the direction from the data residual.
    pub(crate) direction: Direction,
    /// Length of each step along the chosen direction.
    pub(crate) step: f64,
    /// Weight of the squared Laplacian penalty.
    pub(crate) smoothing: f32,
    /// Inclusive lower and upper limits on the scene.
    pub(crate) bounds: (f32, f32),
}

impl ProjectedGradient {
    /// Keep the residual and penalty at the same iterate as the reported objective.
    pub(crate) fn solve(&self, problem: &LeastSquares<'_>) -> Result<(Vec<f32>, SolveReport)> {
        let dims = problem.operator.input_dims();
        let mut monitor = self.limits.monitor();
        let mut estimate = match self.direction {
            Direction::Adjoint | Direction::Preconditioned { .. } => problem.start(),
            Direction::Residual => problem.observed.iter().copied().map(f64::from).collect(),
        };
        clamp(&mut estimate, self.bounds);
        let curvature = |scene: &[f64]| {
            if self.smoothing > 0.0 {
                negative_laplacian(scene, dims)
            } else {
                Vec::new()
            }
        };
        let weight = f64::from(self.smoothing);
        let mut residual = problem.residual(&estimate);
        let mut laplacian = curvature(&estimate);
        let mut misfit = sum_squares(&residual);
        let roundoff = problem.roundoff();
        let mut lowest = 0.5 * (misfit + weight * sum_squares(&laplacian));
        let mut best = estimate.clone();
        let mut best_iteration = 0;
        let mut iteration = 0;

        if problem.at_noise_level(misfit) {
            return Ok((samples(estimate), monitor.finish(StopReason::NoiseLevel)));
        }
        let stop_reason = loop {
            let mut direction = match &self.direction {
                Direction::Adjoint => problem.adjoint(&residual),
                Direction::Preconditioned { inverse } => {
                    let mut back = problem.operator.adjoint_f64(&residual);
                    for (value, scale) in back.iter_mut().zip(inverse) {
                        *value *= scale;
                    }
                    back
                }
                Direction::Residual => residual,
            };
            if self.smoothing > 0.0 {
                for (value, slope) in direction
                    .iter_mut()
                    .zip(negative_laplacian(&laplacian, dims))
                {
                    *value -= weight * slope;
                }
            }
            let mut next = direction;
            for (value, previous) in next.iter_mut().zip(&estimate) {
                *value = self.step.mul_add(*value, *previous);
            }
            clamp(&mut next, self.bounds);
            let update = relative_change(&next, &estimate)?;
            residual = problem.residual(&next);
            misfit = sum_squares(&residual);
            laplacian = curvature(&next);
            let objective = 0.5 * (misfit + weight * sum_squares(&laplacian));
            if !objective.is_finite() || objective > DIVERGENCE_FACTOR * lowest + roundoff {
                estimate = best;
                break StopReason::Divergence;
            }
            iteration += 1;
            if objective < lowest {
                best_iteration = iteration;
                lowest = objective;
                best.clone_from(&next);
            }
            estimate = next;
            if let Some(reason) = problem.record(&mut monitor, misfit, objective, update)? {
                break reason;
            }
        };
        let mut report = monitor.finish(stop_reason);
        if stop_reason == StopReason::Divergence {
            // Only updates leading to the returned scene belong in the report.
            report.iterations = best_iteration;
            report.objective_history.truncate(best_iteration);
            report.residual_history.truncate(best_iteration);
        }
        Ok((samples(estimate), report))
    }
}

/// Apply both inclusive sample bounds before converting to output precision.
pub(crate) fn clamp(values: &mut [f64], bounds: (f32, f32)) {
    let (low, high) = (f64::from(bounds.0), f64::from(bounds.1));
    for value in values {
        *value = value.clamp(low, high);
    }
}

/// Round the final scene once. The shared output path validates the cropped frame.
pub(crate) fn samples(scene: Vec<f64>) -> Vec<f32> {
    scene.into_iter().map(|value| value as f32).collect()
}
