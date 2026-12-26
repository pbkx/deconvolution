//! Results and convergence histories for blind restoration.

use crate::core::diagnostics::history_value;
use crate::{Kernel2D, StopReason};

#[derive(Debug, Clone, PartialEq)]
/// Output from a blind deconvolution run.
pub struct BlindOutput<I> {
    /// Restored image or array.
    pub image: I,
    /// Estimated 2D point-spread function.
    pub psf: Kernel2D,
    /// Diagnostics for the blind search. A final fixed-PSF restoration is excluded.
    pub report: BlindReport,
}

#[derive(Debug, Clone, PartialEq)]
/// Iteration diagnostics returned by blind solvers.
pub struct BlindReport {
    /// Number of alternating updates or iterations in the winning parametric
    /// refinement. Excludes preliminary scans and final restoration. A black
    /// frame or an uninformative spectrum can require no iterations.
    pub iterations: usize,
    /// Condition that stopped the outer loop. [`StopReason::RelativeUpdate`]
    /// also covers a stationary start without usable signal or a parametric
    /// search that reached its minimum step size.
    pub stop_reason: StopReason,
    /// Generalized Kullback-Leibler divergence for free-form updates, or
    /// negative log marginal likelihood per frequency for parametric fits.
    ///
    /// All histories are empty when collection is disabled. Finite nonzero
    /// magnitudes outside the `f32` range are limited to its smallest or
    /// largest nonzero finite value.
    pub objective_history: Vec<f32>,
    /// Relative image-update norms recorded per iteration. These are zero
    /// for a parametric search, which restores the image only after fitting.
    pub image_update_history: Vec<f32>,
    /// Relative PSF-update norms recorded per iteration.
    pub psf_update_history: Vec<f32>,
}

impl Default for BlindReport {
    fn default() -> Self {
        Self {
            iterations: 0,
            stop_reason: StopReason::MaxIterations,
            objective_history: Vec::new(),
            image_update_history: Vec::new(),
            psf_update_history: Vec::new(),
        }
    }
}

impl BlindReport {
    /// Create an empty blind-solver report.
    pub fn new() -> Self {
        Self::default()
    }

    /// Store diagnostics for the same accepted image and kernel.
    pub(super) fn record(&mut self, objective: f64, image_update: f64, psf_update: f64) {
        self.objective_history.push(history_value(objective));
        self.image_update_history.push(history_value(image_update));
        self.psf_update_history.push(history_value(psf_update));
    }
}
