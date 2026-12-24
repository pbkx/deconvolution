//! Maximum likelihood uses the same alternating Poisson updates as blind RL.

use image::DynamicImage;
use ndarray::Array2;

use crate::psf::{Kernel2D, PsfConstraint};
use crate::{Boundary, Result};

use super::{BlindOutput, BlindRichardsonLucy, rl};

#[derive(Debug, Clone, PartialEq, Default)]
/// Configuration for blind maximum-likelihood deconvolution.
///
/// This shares the same Poisson EM restoration core as
/// [`super::BlindRichardsonLucy`], including its sensitivity to the initial PSF.
pub struct BlindMaximumLikelihood {
    /// Settings shared with blind Richardson-Lucy.
    inner: BlindRichardsonLucy,
}

impl BlindMaximumLikelihood {
    /// Create a blind ML config with nonnegative normalized PSF constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum number of alternating updates. Defaults to 10.
    pub fn iterations(mut self, value: usize) -> Self {
        self.inner = self.inner.iterations(value);
        self
    }

    /// Stop when both relative update norms are at most this tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.inner = self.inner.relative_update_tolerance(value);
        self
    }

    /// Set the minimum prediction as a fraction of each observed count.
    ///
    /// Defaults to `1e-6`. Fractions above one use the count itself.
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.inner = self.inner.filter_epsilon(value);
        self
    }

    /// Replace the PSF constraints. Support masks apply to the starting
    /// kernel and excluded taps stay zero throughout the updates.
    ///
    /// The initial PSF is normalized. Include [`PsfConstraint::NormalizeSum`]
    /// to keep unit gain throughout the run. Otherwise image and PSF
    /// brightness are determined only jointly.
    pub fn psf_constraints(mut self, value: Vec<PsfConstraint>) -> Self {
        self.inner = self.inner.psf_constraints(value);
        self
    }

    /// Add a 2D support mask before normalization.
    ///
    /// The mask shape must match the PSF shape used by the solver.
    pub fn support_mask(mut self, mask: Array2<bool>) -> Self {
        self.inner = self.inner.support_mask(mask);
        self
    }

    /// Assume what surrounds the frame.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.inner = self.inner.boundary(value);
        self
    }

    /// Enable or disable objective and update histories in [`super::BlindReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.inner = self.inner.collect_history(value);
        self
    }
}

/// Estimate both a restored image and PSF with blind maximum likelihood.
///
/// # Errors
///
/// Returns an error for invalid image data, invalid initial PSFs, invalid
/// constraints or support masks, invalid solver parameters, or non-finite updates.
pub fn maximum_likelihood(
    image: &DynamicImage,
    initial_psf: &Kernel2D,
) -> Result<BlindOutput<DynamicImage>> {
    maximum_likelihood_with(image, initial_psf, &BlindMaximumLikelihood::new())
}

/// Estimate both a restored image and PSF with explicit blind ML settings.
///
/// # Errors
///
/// Returns an error for invalid image data, invalid initial PSFs, invalid
/// constraints or support masks, invalid solver parameters, or non-finite updates.
pub fn maximum_likelihood_with(
    image: &DynamicImage,
    initial_psf: &Kernel2D,
    config: &BlindMaximumLikelihood,
) -> Result<BlindOutput<DynamicImage>> {
    rl::richardson_lucy_with(image, initial_psf, &config.inner)
}

/// Restore an ndarray through the shared alternating solver.
pub(crate) fn maximum_likelihood_array2_with(
    image: &Array2<f32>,
    initial_psf: &Kernel2D,
    config: &BlindMaximumLikelihood,
) -> Result<BlindOutput<Array2<f32>>> {
    rl::richardson_lucy_array2_with(image, initial_psf, &config.inner)
}
