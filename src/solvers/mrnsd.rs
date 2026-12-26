//! Modified residual norm steepest descent (Nagy and Strakos, 2000).

use super::gradient::{LeastSquares, samples};
use super::setup::{backprojection, multiplicative_start};
use crate::core::diagnostics::SolveReport;
use crate::core::ops::{dot, relative_change, sum_squares};
use crate::core::stopping::Limits;
use crate::{Result, StopReason};

/// Stop short of the positivity boundary. A pixel that reaches zero cannot
/// recover because its subsequent search directions are also zero.
const BOUNDARY_FRACTION: f64 = 0.99;

/// Nonnegative least squares with a diagonal scaling by the current scene.
pub(crate) struct Mrnsd {
    /// Update limit, tolerance and optional diagnostics.
    pub(crate) limits: Limits,
    /// Multiplier on the exact line-search step.
    pub(crate) relaxation: f32,
}

impl Mrnsd {
    /// Scale the direction by the brightest sample before taking the line search.
    pub(crate) fn solve(&self, problem: &LeastSquares<'_>) -> Result<(Vec<f32>, SolveReport)> {
        let mut monitor = self.limits.monitor();
        let operator = problem.operator;
        let signal: Vec<_> = problem.observed.iter().map(|v| v.max(0.0)).collect();
        let mut sensitivity = operator.adjoint_f64(&vec![1.0; signal.len()]);
        let mut estimate: Vec<f64> =
            multiplicative_start(&signal, operator, &mut sensitivity, backprojection)
                .into_iter()
                .map(f64::from)
                .collect();
        let mut residual = problem.residual(&estimate);
        let mut misfit = sum_squares(&residual);

        if problem.at_noise_level(misfit) {
            return Ok((samples(estimate), monitor.finish(StopReason::NoiseLevel)));
        }
        let stop_reason = loop {
            let brightest = estimate.iter().copied().fold(0.0, f64::max);
            if brightest == 0.0 {
                break problem.stationary(&mut monitor, 0.5 * misfit)?;
            }
            let gradient = problem.adjoint(&residual);
            let mut steepest = 0.0_f64;
            let direction: Vec<_> = estimate
                .iter()
                .zip(&gradient)
                .map(|(&x, &g)| {
                    if x > 0.0 {
                        steepest = steepest.min(g);
                    }
                    x / brightest * g
                })
                .collect();
            let response = problem.apply(&direction);
            let curvature = sum_squares(&response);
            let slope = dot(&gradient, &direction);
            if curvature <= 0.0 || slope <= 0.0 {
                break problem.stationary(&mut monitor, 0.5 * misfit)?;
            }
            // The most negative gradient determines the positivity limit.
            let limit = if steepest < 0.0 {
                BOUNDARY_FRACTION * brightest / -steepest
            } else {
                f64::INFINITY
            };
            let step = (f64::from(self.relaxation) * slope / curvature).min(limit);
            let mut next: Vec<_> = estimate
                .iter()
                .zip(direction)
                .map(|(&x, d)| step.mul_add(d, x).max(0.0))
                .collect();
            let mut trial = problem.residual(&next);
            let mut next_misfit = sum_squares(&trial);
            if next_misfit > misfit && self.relaxation > 1.0 {
                // An excessive relaxation can overshoot. Retry the exact line search.
                let step = (slope / curvature).min(limit);
                for ((value, &x), &g) in next.iter_mut().zip(&estimate).zip(&gradient) {
                    *value = step.mul_add(x / brightest * g, x).max(0.0);
                }
                trial = problem.residual(&next);
                next_misfit = sum_squares(&trial);
            }
            if next_misfit > misfit {
                break problem.stationary(&mut monitor, 0.5 * misfit)?;
            }
            let update = relative_change(&next, &estimate)?;
            estimate = next;
            residual = trial;
            misfit = next_misfit;
            if let Some(reason) = problem.record(&mut monitor, misfit, 0.5 * misfit, update)? {
                break reason;
            }
        };
        Ok((samples(estimate), monitor.finish(stop_reason)))
    }
}
