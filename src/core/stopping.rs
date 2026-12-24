//! Iteration limits, convergence tests, and optional solver history.

use super::diagnostics::{SolveReport, history_value};
use super::validate::nonnegative;
use crate::{Error, Result};

/// Reason an iterative solver stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The configured maximum iteration count was reached.
    MaxIterations,
    /// The relative update norm reached the configured tolerance.
    RelativeUpdate,
    /// The objective value changed less than the configured plateau tolerance.
    ObjectivePlateau,
    /// The objective increased enough to trigger divergence detection.
    Divergence,
    /// The mean squared residual reached the noise target. The starting
    /// estimate can already satisfy this condition.
    NoiseLevel,
}

/// Iteration limits shared by the solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Limits {
    /// Maximum number of completed updates.
    pub(crate) iterations: usize,
    /// Stop when the relative update falls at or below this value.
    pub(crate) tolerance: Option<f32>,
    /// Record objective and update values for each iteration.
    pub(crate) collect_history: bool,
}

impl Limits {
    /// Require a positive iteration count and a finite, nonnegative tolerance.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.iterations == 0 {
            return Err(Error::InvalidParameter);
        }
        if let Some(tolerance) = self.tolerance {
            nonnegative(tolerance)?;
        }
        Ok(())
    }

    /// Begin a fresh history for one solve.
    pub(crate) fn monitor(self) -> Monitor {
        Monitor {
            limits: self,
            iterations: 0,
            objective: Vec::new(),
            residual: Vec::new(),
        }
    }
}

/// Counts iterations, records history, and applies the shared stopping rules.
#[derive(Debug)]
pub(crate) struct Monitor {
    /// Stopping rules and history settings for this solve.
    limits: Limits,
    /// Number of completed updates, including those without saved history.
    iterations: usize,
    /// Recorded objective values in iteration order.
    objective: Vec<f32>,
    /// Relative update norms at the same iterations.
    residual: Vec<f32>,
}

impl Monitor {
    /// Record one finished iteration and return a stop reason when due.
    pub(crate) fn record(&mut self, objective: f64, update: f64) -> Result<Option<StopReason>> {
        if !objective.is_finite() || !update.is_finite() {
            return Err(Error::NonFiniteInput);
        }
        if self.limits.collect_history {
            // Reporting must not change the outcome of a finite solve. Keep
            // exact zeros distinct from values below the smallest subnormal.
            self.objective.push(history_value(objective));
            self.residual.push(history_value(update));
        }
        self.iterations += 1;
        if self
            .limits
            .tolerance
            .is_some_and(|tolerance| update <= f64::from(tolerance))
        {
            return Ok(Some(StopReason::RelativeUpdate));
        }
        Ok((self.iterations >= self.limits.iterations).then_some(StopReason::MaxIterations))
    }

    /// Return the recorded history and the reason the solver stopped.
    pub(crate) fn finish(self, stop_reason: StopReason) -> SolveReport {
        SolveReport {
            iterations: self.iterations,
            stop_reason,
            objective_history: self.objective,
            residual_history: self.residual,
            estimated_nsr: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Limits, StopReason};

    fn limits(iterations: usize, tolerance: Option<f32>, collect_history: bool) -> Limits {
        Limits {
            iterations,
            tolerance,
            collect_history,
        }
    }

    #[test]
    fn stops_at_the_iteration_limit() {
        let mut monitor = limits(2, None, true).monitor();
        assert_eq!(monitor.record(3.0, 0.5).unwrap(), None);
        assert_eq!(
            monitor.record(2.0, 0.4).unwrap(),
            Some(StopReason::MaxIterations)
        );
        let report = monitor.finish(StopReason::MaxIterations);
        assert_eq!(report.iterations, 2);
        assert_eq!(report.objective_history, [3.0, 2.0]);
        assert_eq!(report.residual_history, [0.5, 0.4]);
    }

    #[test]
    fn stops_on_a_small_update() {
        let mut monitor = limits(9, Some(1e-3), true).monitor();
        assert_eq!(
            monitor.record(1.0, 1e-4).unwrap(),
            Some(StopReason::RelativeUpdate)
        );
    }

    #[test]
    fn iterations_are_counted_without_history() {
        let mut monitor = limits(5, None, false).monitor();
        monitor.record(1.0, 1.0).unwrap();
        let report = monitor.finish(StopReason::RelativeUpdate);
        assert_eq!(report.iterations, 1);
        assert!(report.objective_history.is_empty());
    }

    #[test]
    fn invalid_limits_and_non_finite_values_are_rejected() {
        assert!(limits(0, None, true).validate().is_err());
        assert!(limits(1, Some(-1.0), true).validate().is_err());
        assert!(
            limits(3, None, true)
                .monitor()
                .record(f64::NAN, 0.0)
                .is_err()
        );
    }

    #[test]
    fn history_range_does_not_change_stopping() {
        for record in [true, false] {
            let mut monitor = limits(3, Some(0.0), record).monitor();
            assert_eq!(monitor.record(-f64::MAX, f64::MIN_POSITIVE).unwrap(), None);
            assert!(monitor.record(f64::INFINITY, 1.0).is_err());
            assert_eq!(
                monitor.record(f64::MAX, 0.0).unwrap(),
                Some(StopReason::RelativeUpdate)
            );
            let report = monitor.finish(StopReason::RelativeUpdate);
            assert_eq!(report.iterations, 2);
            if record {
                assert_eq!(report.objective_history, [-f32::MAX, f32::MAX]);
                assert_eq!(report.residual_history, [f32::from_bits(1), 0.0]);
            }
        }
    }
}
