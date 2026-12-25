//! Conjugate gradients for regularized, optionally bounded least squares.

use super::gradient::{LeastSquares, samples};
use crate::core::diagnostics::SolveReport;
use crate::core::grid::Dims;
use crate::core::ops::{dot, relative_change, sum_squares};
use crate::core::penalty::negative_laplacian;
use crate::core::stopping::Limits;
use crate::{Result, StopReason};

/// Quadratic penalty added to the squared residual.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Smoothing {
    /// Solve the unregularized normal equations.
    None,
    /// Penalize deviations from the observed mean.
    Identity {
        /// Weight of squared deviations.
        weight: f32,
        /// Mean in sample units.
        mean: f64,
    },
    /// Penalize the squared Laplacian with this weight.
    Laplacian(f32),
}

impl Smoothing {
    /// Evaluate the penalty at a scene, or its quadratic part along a direction.
    fn energy(self, values: &[f64], dims: Dims, direction: bool) -> f64 {
        match self {
            Self::None | Self::Laplacian(0.0) => 0.0,
            Self::Identity { weight, mean } => {
                let center = if direction { 0.0 } else { mean };
                f64::from(weight) * values.iter().map(|v| (v - center).powi(2)).sum::<f64>()
            }
            Self::Laplacian(weight) => {
                f64::from(weight) * sum_squares(&negative_laplacian(values, dims))
            }
        }
    }

    /// Subtract the gradient of half the penalty from the data direction.
    fn subtract_gradient(self, target: &mut [f64], values: &[f64], dims: Dims) {
        match self {
            Self::None | Self::Laplacian(0.0) => {}
            Self::Identity { weight, mean } => {
                for (value, &x) in target.iter_mut().zip(values) {
                    *value -= f64::from(weight) * (x - mean);
                }
            }
            Self::Laplacian(weight) => {
                let curvature = negative_laplacian(values, dims);
                for (value, slope) in target.iter_mut().zip(negative_laplacian(&curvature, dims)) {
                    *value -= f64::from(weight) * slope;
                }
            }
        }
    }
}

/// Projected conjugate gradients with a safeguarded line search.
pub(crate) struct ConjugateGradient {
    /// Update limit, tolerance and optional diagnostics.
    pub(crate) limits: Limits,
    /// Multiplier on the exact line-search step.
    pub(crate) relaxation: f32,
    /// Quadratic penalty included in the gradient and line search.
    pub(crate) smoothing: Smoothing,
    /// Whether to project each iterate onto the nonnegative orthant.
    pub(crate) positivity: bool,
    /// Upper bound on the gradient Lipschitz constant for a fallback step.
    pub(crate) lipschitz: f64,
}

impl ConjugateGradient {
    /// Minimize the objective, checking the actual projected scene for descent.
    pub(crate) fn solve(&self, problem: &LeastSquares<'_>) -> Result<(Vec<f32>, SolveReport)> {
        let dims = problem.operator.input_dims();
        let mut monitor = self.limits.monitor();
        let mut estimate = problem.start();
        self.project(&mut estimate);
        let evaluate = |scene: &[f64]| {
            let residual = problem.residual(scene);
            let misfit = sum_squares(&residual);
            let objective = 0.5 * (misfit + self.smoothing.energy(scene, dims, false));
            (residual, misfit, objective)
        };
        let (mut residual, mut misfit, mut objective) = evaluate(&estimate);
        let mut direction = Vec::new();
        let mut previous = Vec::new();
        let mut restart = true;

        if problem.at_noise_level(misfit) {
            return Ok((samples(estimate), monitor.finish(StopReason::NoiseLevel)));
        }
        let stop_reason = loop {
            let mut gradient = problem.adjoint(&residual);
            self.smoothing
                .subtract_gradient(&mut gradient, &estimate, dims);
            let mut free = gradient.clone();
            self.restrict(&mut free, &estimate);
            let scale = sum_squares(&previous);
            if restart || scale == 0.0 {
                direction.clone_from(&free);
            } else {
                // Polak-Ribiere with a restart whenever conjugacy loses descent.
                let beta = ((sum_squares(&free) - dot(&free, &previous)) / scale).max(0.0);
                for (value, slope) in direction.iter_mut().zip(&free) {
                    *value = beta.mul_add(*value, *slope);
                }
                self.restrict(&mut direction, &estimate);
                if dot(&gradient, &direction) <= 0.0 {
                    direction.clone_from(&free);
                }
            }
            previous = free;
            let response = problem.apply(&direction);
            let curvature = sum_squares(&response) + self.smoothing.energy(&direction, dims, true);
            let slope = dot(&gradient, &direction);
            if curvature <= 0.0 || slope <= 0.0 {
                // A stationary iterate is still a completed fixed-point update.
                break problem.stationary(&mut monitor, objective)?;
            }

            let step = f64::from(self.relaxation) * slope / curvature;
            let mut next = advance(&estimate, &direction, step);
            restart = self.project(&mut next);
            let mut trial = evaluate(&next);
            if !trial.2.is_finite() || trial.2 > objective {
                // Projection can spoil the line search. Retry from the same scene
                // with the conservative gradient step, then check roundoff too.
                next = advance(&estimate, &gradient, self.lipschitz.recip());
                self.project(&mut next);
                trial = evaluate(&next);
                restart = true;
                if !trial.2.is_finite() || trial.2 > objective {
                    // With momentum reset the same gradient step may be the only
                    // representable update. Try a fresh line search first.
                    if let Some(reason) = problem.record(&mut monitor, misfit, objective, 0.0)? {
                        break reason;
                    }
                    continue;
                }
            }
            let update = relative_change(&next, &estimate)?;
            estimate = next;
            (residual, misfit, objective) = trial;
            if let Some(reason) = problem.record(&mut monitor, misfit, objective, update)? {
                break reason;
            }
        };
        Ok((samples(estimate), monitor.finish(stop_reason)))
    }

    /// Drop components directed out of the feasible set at active bounds.
    fn restrict(&self, direction: &mut [f64], estimate: &[f64]) {
        if self.positivity {
            for (d, &x) in direction.iter_mut().zip(estimate) {
                if x == 0.0 && *d < 0.0 {
                    *d = 0.0;
                }
            }
        }
    }

    /// Enforce positivity if requested and report whether projection changed the step.
    fn project(&self, values: &mut [f64]) -> bool {
        let mut changed = false;
        if self.positivity {
            for value in values {
                if *value < 0.0 {
                    *value = 0.0;
                    changed = true;
                }
            }
        }
        changed
    }
}

/// Trial scene along a search direction.
fn advance(estimate: &[f64], direction: &[f64], step: f64) -> Vec<f64> {
    estimate
        .iter()
        .zip(direction)
        .map(|(&x, &d)| step.mul_add(d, x))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::advance;

    #[test]
    fn scaled_updates_round_only_the_result() {
        let big = f64::MAX;
        assert_eq!(advance(&[-big], &[big], 2.0), [big]);

        let eps = f64::EPSILON;
        assert_eq!(advance(&[-1.0], &[1.0 - eps], 1.0 + eps), [-eps.powi(2)]);

        // The exact result is halfway between the first two positive subnormals.
        let tiny = f64::from_bits(1);
        assert_eq!(advance(&[tiny], &[tiny], 0.5), [f64::from_bits(2)]);
    }
}
