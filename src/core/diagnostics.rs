//! Iteration reports and aggregation across color channels.

use super::ops::compensated_sum;
use super::stopping::StopReason;

/// Iteration diagnostics returned by iterative solvers.
#[derive(Debug, Clone, PartialEq)]
pub struct SolveReport {
    /// Number of iterations completed.
    pub iterations: usize,
    /// Condition that stopped the solver.
    pub stop_reason: StopReason,
    /// Objective values recorded per iteration, empty when history collection is disabled.
    /// When recording higher-precision values, finite nonzero magnitudes outside
    /// the range of `f32` are limited to its smallest or largest nonzero finite value.
    pub objective_history: Vec<f32>,
    /// Relative update norms recorded per iteration, empty when history collection is disabled.
    /// The same magnitude limits apply as for [`Self::objective_history`].
    pub residual_history: Vec<f32>,
    /// Estimated noise-to-signal ratio when an algorithm infers one.
    pub estimated_nsr: Option<f32>,
}

/// Narrow a finite diagnostic for display, preserving its sign and zero status.
pub(crate) fn history_value(value: f64) -> f32 {
    if value == 0.0 || !value.is_finite() {
        return value as f32;
    }
    let rounded = value as f32;
    rounded
        .abs()
        .clamp(f32::from_bits(1), f32::MAX)
        .copysign(rounded)
}

/// Combine per-channel reports into one report for the whole image.
///
/// Histories are channel averages. A channel that stopped early keeps
/// contributing its final value, so the merged curve has no artificial jumps.
pub(crate) fn merge_reports(reports: &[SolveReport]) -> SolveReport {
    let average = |history: fn(&SolveReport) -> &[f32]| -> Vec<f32> {
        let filled: Vec<_> = reports
            .iter()
            .map(history)
            .filter(|values| !values.is_empty())
            .collect();
        let len = filled.iter().map(|values| values.len()).max().unwrap_or(0);
        (0..len)
            .map(|index| {
                let total = compensated_sum(
                    filled
                        .iter()
                        .map(|values| f64::from(values[index.min(values.len() - 1)])),
                );
                history_value(total / filled.len() as f64)
            })
            .collect()
    };
    let (total, count) = reports
        .iter()
        .filter_map(|report| report.estimated_nsr)
        .fold((0.0, 0), |(sum, n), value| (sum + f64::from(value), n + 1));

    // The image as a whole has only converged once every channel has.
    let stop_reason = [
        StopReason::Divergence,
        StopReason::MaxIterations,
        StopReason::ObjectivePlateau,
        StopReason::NoiseLevel,
    ]
    .into_iter()
    .find(|reason| reports.iter().any(|report| report.stop_reason == *reason))
    .unwrap_or(StopReason::RelativeUpdate);

    SolveReport {
        iterations: reports
            .iter()
            .map(|report| report.iterations)
            .max()
            .unwrap_or(0),
        stop_reason,
        objective_history: average(|report| &report.objective_history),
        residual_history: average(|report| &report.residual_history),
        estimated_nsr: (count > 0).then(|| (total / f64::from(count)) as f32),
    }
}

#[cfg(test)]
mod tests {
    use super::{SolveReport, merge_reports};
    use crate::StopReason;

    fn report(history: &[f32], stop_reason: StopReason) -> SolveReport {
        SolveReport {
            iterations: history.len(),
            stop_reason,
            objective_history: history.to_vec(),
            residual_history: history.to_vec(),
            estimated_nsr: None,
        }
    }

    #[test]
    fn finished_channels_hold_their_last_value() {
        let merged = merge_reports(&[
            report(&[10.0, 2.0], StopReason::RelativeUpdate),
            report(&[20.0, 10.0, 8.0], StopReason::MaxIterations),
        ]);
        assert_eq!(merged.iterations, 3);
        assert_eq!(merged.objective_history, [15.0, 6.0, 5.0]);
        assert_eq!(merged.stop_reason, StopReason::MaxIterations);
    }

    #[test]
    fn divergence_in_any_channel_is_reported() {
        let merged = merge_reports(&[
            report(&[1.0], StopReason::RelativeUpdate),
            report(&[1.0], StopReason::Divergence),
        ]);
        assert_eq!(merged.stop_reason, StopReason::Divergence);
    }

    #[test]
    fn opposite_objectives_do_not_erase_a_smaller_channel() {
        let large = 2.0_f32.powi(60);
        let channels = [large, 1., -large].map(|v| report(&[v], StopReason::MaxIterations));
        assert_eq!(merge_reports(&channels).objective_history, [1. / 3.]);
    }

    #[test]
    fn averaging_channels_preserves_nonzero_history() {
        let tiny = f32::from_bits(1);
        let channels = [tiny, 0., 0.].map(|v| report(&[v], StopReason::MaxIterations));
        let merged = merge_reports(&channels);
        assert_eq!(merged.residual_history, [tiny]);
        assert_eq!(merged.objective_history, [tiny]);
    }

    #[test]
    fn missing_estimates_are_ignored_and_finite_averages_do_not_overflow() {
        let mut channel = report(&[], StopReason::RelativeUpdate);
        channel.estimated_nsr = Some(f32::MAX);
        let merged = merge_reports(&[
            channel.clone(),
            channel,
            report(&[3.0], StopReason::ObjectivePlateau),
        ]);
        assert_eq!(merged.estimated_nsr, Some(f32::MAX));
        assert_eq!(merged.objective_history, [3.0]);
        assert_eq!(merged.stop_reason, StopReason::ObjectivePlateau);
    }
}
