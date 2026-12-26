//! Richardson-Lucy restoration with optional damping and total variation.

use image::DynamicImage;
use ndarray::Array2;

use super::known_psf::{KnownPsf, is_volume, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::grid::Dims;
use crate::core::stopping::Limits;
use crate::psf::Kernel2D;
use crate::solvers::poisson::{PoissonEm, Prior, counts};
use crate::solvers::setup::{NoiseLevels, UnitPsf};
use crate::traits::InitialEstimate;
use crate::{Boundary, ChannelMode, RangePolicy, Result, SolveReport};

/// Damping used by [`damped_richardson_lucy`] when none is configured.
const DEFAULT_DAMPING: f32 = 0.1;

#[derive(Debug, Clone, PartialEq)]
/// Configuration for Richardson-Lucy deconvolution with a known PSF.
///
/// The solver maximizes the likelihood of `y ~ Poisson(A x + background)`,
/// where `A` blurs `x` with the PSF and extends it past the image border
/// according to [`Self::boundary`]. Updates are normalized by the sensitivity
/// `A' 1` over the observations used. Scene samples below `1e-7` of the peak
/// sensitivity are treated as unobserved.
///
/// With [`Boundary::Zero`], a PSF far off center can leave some observations
/// exposed only through its faint tails. To keep large update ratios from
/// spreading roundoff, FFT updates exclude observations at or below `1e-7`
/// of peak frame exposure (the response to a unit scene). They retain every
/// positive exposure if the background, readout variance or denominator
/// floor already limits all ratios to `1e7`. Excluded observations still
/// contribute to the diagnostics with zero predicted scene light.
///
/// By default the solver stops at the measured noise level, after at most 100
/// iterations, and estimates the light around the frame. It keeps history.
/// Negative observations count as zero. PSF samples must be nonnegative
/// and have a positive sum. The solver normalizes the PSF to unit sum.
///
/// The objective history contains the generalized Kullback-Leibler divergence
/// after each update. The initial estimate can already meet the noise target,
/// in which case the report has zero iterations and empty histories.
/// When a positive count has exactly zero predicted light, it contributes
/// no update. The diagnostic uses [`Self::filter_epsilon`] to report a finite
/// value. This can occur under [`Boundary::Zero`] or through FFT roundoff.
///
/// # Examples
///
/// Match the known black surround of a simulated image and run 20 updates.
///
/// ```
/// use deconvolution::{Boundary, RichardsonLucy, nd::known_psf, psf::basic::box2d};
/// use deconvolution::simulate::blur::blur_with;
/// use ndarray::Array2;
///
/// let psf = box2d((3, 3))?;
/// let image = Array2::ones((12, 12));
/// let blurred = blur_with(&image, &psf, Boundary::Zero)?;
/// let config = RichardsonLucy::new().boundary(Boundary::Zero).iterations(20);
/// let (_, report) = known_psf::richardson_lucy_with(&blurred, psf.as_array(), &config)?;
/// assert_eq!(report.iterations, 20);
/// # Ok::<(), deconvolution::Error>(())
/// ```
pub struct RichardsonLucy {
    /// Explicit update limit, disabling automatic noise estimation for stopping.
    iterations: Option<usize>,
    /// Optional relative change required for convergence.
    relative_update_tolerance: Option<f32>,
    /// Minimum prediction as a fraction of the local count.
    filter_epsilon: f32,
    /// Relative threshold in White's damping function.
    damping: Option<f32>,
    /// Fraction of each update to retain across the observed frame.
    weights: Option<Array2<f32>>,
    /// Variance added to both observation and prediction.
    readout_noise: f32,
    /// Known additive background removed from the result.
    background: f32,
    /// Starting point for expectation maximization.
    initial_estimate: InitialEstimate,
    /// Try Biggs-Andrews extrapolation.
    accelerate: bool,
    /// Clamp negative colors after luminance recombination.
    positivity: bool,
    /// Known extension rule, or an estimated exterior when absent.
    boundary: Option<Boundary>,
    /// How to process the colors of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before output conversion.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for RichardsonLucy {
    fn default() -> Self {
        Self {
            iterations: None,
            relative_update_tolerance: None,
            filter_epsilon: f32::from_bits(1),
            damping: None,
            weights: None,
            readout_noise: 0.0,
            background: 0.0,
            initial_estimate: InitialEstimate::Backprojection,
            accelerate: false,
            positivity: true,
            boundary: None,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl RichardsonLucy {
    /// Preserve an explicit threshold or supply the damped solver's default.
    pub(crate) fn damped(&self) -> Self {
        let mut config = self.clone();
        config.damping.get_or_insert(DEFAULT_DAMPING);
        config
    }

    /// Create a Richardson-Lucy config with default Poisson EM settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of iterations.
    ///
    /// This disables automatic noise stopping. An explicit relative update
    /// tolerance can still stop the run early.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = Some(value);
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set the positive denominator floor as a fraction of the local count.
    ///
    /// The default is the smallest positive `f32`, which preserves faint
    /// observations. A larger floor limits the update ratio and can prevent
    /// the objective from decreasing. Fractions above one use the count itself.
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.filter_epsilon = value;
        self
    }

    /// Set the damping threshold as a relative deviation, for example `0.1`.
    ///
    /// Differences between the data and the prediction below this fraction of
    /// the prediction are treated as noise and stop driving the updates (White,
    /// 1994). Flat regions then stay smooth while edges keep sharpening. `None`
    /// disables damping.
    pub fn damping(mut self, value: Option<f32>) -> Self {
        self.damping = value;
        self
    }

    /// Set per-pixel update weights in `(height, width)` order.
    ///
    /// Values must be finite and in `[0, 1]`. Zero keeps the clipped,
    /// background-subtracted sample. A volume uses the same mask on each slice.
    pub fn weights(mut self, value: Array2<f32>) -> Self {
        self.weights = Some(value);
        self
    }

    /// Remove per-pixel update weights.
    pub fn clear_weights(mut self) -> Self {
        self.weights = None;
        self
    }

    /// Set the nonnegative readout variance for the shifted Poisson model.
    ///
    /// The variance is added to both the data and the prediction (the
    /// shifted-Poisson approximation), so it does not bias the intensity. Use
    /// [`Self::background`] for a constant offset that should be removed.
    pub fn readout_noise(mut self, value: f32) -> Self {
        self.readout_noise = value;
        self
    }

    /// Set a known constant background included in the observation.
    ///
    /// The model becomes `y ~ Poisson(A x + background)`, and the restored
    /// image does not contain the background.
    pub fn background(mut self, value: f32) -> Self {
        self.background = value;
        self
    }

    /// Set the starting estimate.
    ///
    /// The default is [`InitialEstimate::Backprojection`].
    pub fn initial_estimate(mut self, value: InitialEstimate) -> Self {
        self.initial_estimate = value;
        self
    }

    /// Enable Biggs-Andrews acceleration.
    ///
    /// Trial predictions can speed up convergence at the cost of extra
    /// convolutions. Noise may also build up sooner.
    pub fn accelerate(mut self, value: bool) -> Self {
        self.accelerate = value;
        self
    }

    /// Keep reconstructed colors nonnegative after luminance recombination.
    ///
    /// The Poisson estimate itself is nonnegative with either setting.
    pub fn positivity(mut self, value: bool) -> Self {
        self.positivity = value;
        self
    }

    /// Assume what surrounds the frame.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Set how `image::DynamicImage` channels are restored.
    pub fn channel_mode(mut self, value: ChannelMode) -> Self {
        self.channel_mode = value;
        self
    }

    /// Set output range handling after restoration.
    pub fn range_policy(mut self, value: RangePolicy) -> Self {
        self.range_policy = value;
        self
    }

    /// Enable or disable objective and residual history in [`SolveReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Richardson-Lucy configuration with total-variation regularization.
///
/// Total variation suppresses noise while preserving edges. Updates minimize a
/// quadratic bound of the penalty, so they are stable for any weight. All base
/// Richardson-Lucy options remain available. The objective history includes the
/// TV penalty. The penalty connects neighbors only when both can contribute
/// to the frame, so padding the PSF with zeros leaves the edges unchanged.
/// As in [`RichardsonLucy`], negative samples count as zero.
pub struct RichardsonLucyTv {
    /// Shared update and output settings.
    base: RichardsonLucy,
    /// Penalty strength, inferred from the dimensionality when absent.
    tv_weight: Option<f32>,
    /// Smoothing as a fraction of the peak signal.
    tv_epsilon: f32,
}

impl Default for RichardsonLucyTv {
    fn default() -> Self {
        Self {
            base: RichardsonLucy::default(),
            tv_weight: None,
            tv_epsilon: 1e-3,
        }
    }
}

impl RichardsonLucyTv {
    /// Create an RL-TV config with default Poisson EM and TV settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the iteration count and disable automatic noise stopping.
    ///
    /// An explicit relative update tolerance can still stop the run early.
    pub fn iterations(mut self, value: usize) -> Self {
        self.base = self.base.iterations(value);
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.base = self.base.relative_update_tolerance(value);
        self
    }

    /// Set the positive denominator floor as a fraction of the local count.
    ///
    /// The default is the smallest positive `f32`, which preserves faint
    /// observations. A larger floor limits the update ratio and can prevent
    /// the objective from decreasing. Fractions above one use the count itself.
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.base = self.base.filter_epsilon(value);
        self
    }

    /// Set the damping threshold as a relative deviation, for example `0.1`.
    ///
    /// Differences between the data and the prediction below this fraction of
    /// the prediction are treated as noise and stop driving the updates (White,
    /// 1994). Flat regions then stay smooth while edges keep sharpening. `None`
    /// disables damping.
    pub fn damping(mut self, value: Option<f32>) -> Self {
        self.base = self.base.damping(value);
        self
    }

    /// Set per-pixel update weights in `(height, width)` order.
    ///
    /// Values must be finite and in `[0, 1]`. Zero keeps the clipped,
    /// background-subtracted sample. A volume uses the same mask on each slice.
    pub fn weights(mut self, value: Array2<f32>) -> Self {
        self.base = self.base.weights(value);
        self
    }

    /// Remove per-pixel update weights.
    pub fn clear_weights(mut self) -> Self {
        self.base = self.base.clear_weights();
        self
    }

    /// Set the nonnegative readout variance for the shifted Poisson model.
    ///
    /// The variance is added to both the data and the prediction (the
    /// shifted-Poisson approximation), so it does not bias the intensity. Use
    /// [`Self::background`] for a constant offset that should be removed.
    pub fn readout_noise(mut self, value: f32) -> Self {
        self.base = self.base.readout_noise(value);
        self
    }

    /// Set a known constant background included in the observation.
    ///
    /// The model becomes `y ~ Poisson(A x + background)`, and the restored
    /// image does not contain the background.
    pub fn background(mut self, value: f32) -> Self {
        self.base = self.base.background(value);
        self
    }

    /// Set the starting estimate.
    ///
    /// The default is [`InitialEstimate::Backprojection`].
    pub fn initial_estimate(mut self, value: InitialEstimate) -> Self {
        self.base = self.base.initial_estimate(value);
        self
    }

    /// Enable Biggs-Andrews acceleration.
    ///
    /// Trial predictions can speed up convergence at the cost of extra
    /// convolutions. Noise may also build up sooner.
    pub fn accelerate(mut self, value: bool) -> Self {
        self.base = self.base.accelerate(value);
        self
    }

    /// Assume what surrounds the frame.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.base = self.base.boundary(value);
        self
    }

    /// Keep reconstructed colors nonnegative after luminance recombination.
    ///
    /// The Poisson estimate itself is nonnegative with either setting.
    pub fn positivity(mut self, value: bool) -> Self {
        self.base = self.base.positivity(value);
        self
    }

    /// Set how `image::DynamicImage` channels are restored.
    pub fn channel_mode(mut self, value: ChannelMode) -> Self {
        self.base = self.base.channel_mode(value);
        self
    }

    /// Set output range handling after restoration.
    pub fn range_policy(mut self, value: RangePolicy) -> Self {
        self.base = self.base.range_policy(value);
        self
    }

    /// Enable or disable objective and residual history in [`SolveReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.base = self.base.collect_history(value);
        self
    }

    /// Set the nonnegative total-variation weight.
    ///
    /// The weight is relative to the Poisson likelihood and does not depend on
    /// the sample scale. Useful values lie roughly between `0.001` and `0.05` for
    /// images. Volumes need less, so the default is `0.01` for images and `0.0003`
    /// for volumes.
    pub fn tv_weight(mut self, value: f32) -> Self {
        self.tv_weight = Some(value);
        self
    }

    /// Set the positive smoothing of the TV gradient magnitude.
    ///
    /// The value is a fraction of the brightest background-subtracted sample.
    pub fn tv_epsilon(mut self, value: f32) -> Self {
        self.tv_epsilon = value;
        self
    }
}

/// Restore an image with Richardson-Lucy deconvolution.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn richardson_lucy(
    image: &DynamicImage,
    psf: &Kernel2D,
) -> Result<(DynamicImage, SolveReport)> {
    richardson_lucy_with(image, psf, &RichardsonLucy::new())
}

/// Restore an image with Richardson-Lucy deconvolution and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn richardson_lucy_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &RichardsonLucy,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with damped Richardson-Lucy updates.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn damped_richardson_lucy(
    image: &DynamicImage,
    psf: &Kernel2D,
) -> Result<(DynamicImage, SolveReport)> {
    damped_richardson_lucy_with(image, psf, &RichardsonLucy::new())
}

/// Restore an image with damped Richardson-Lucy updates and explicit settings.
///
/// A config without damping uses `0.1`.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn damped_richardson_lucy_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &RichardsonLucy,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, &config.damped())
}

/// Restore an image with Richardson-Lucy and total variation regularization.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn richardson_lucy_tv(
    image: &DynamicImage,
    psf: &Kernel2D,
) -> Result<(DynamicImage, SolveReport)> {
    richardson_lucy_tv_with(image, psf, &RichardsonLucyTv::new())
}

/// Restore an image with Richardson-Lucy and total variation regularization and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite images,
/// invalid settings or weights, or non-finite updates.
pub fn richardson_lucy_tv_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &RichardsonLucyTv,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

impl RichardsonLucy {
    /// Resolve the limits and borrow the mask without copying it for each color.
    fn solver(&self, prior: Prior) -> PoissonEm<'_> {
        PoissonEm {
            limits: Limits {
                iterations: self.iterations.unwrap_or(100),
                tolerance: self.relative_update_tolerance,
                collect_history: self.collect_history,
            },
            epsilon: self.filter_epsilon,
            damping: self.damping,
            weights: self.weights.as_ref(),
            background: self.background,
            readout_variance: f64::from(self.readout_noise),
            initial: self.initial_estimate,
            accelerate: self.accelerate,
            prior,
            noise_variance: None,
        }
    }
}

impl RichardsonLucyTv {
    /// Volumes have structure along an extra axis and use a weaker penalty.
    fn prior(&self, dims: Dims) -> Prior {
        let default = if is_volume(dims) { 3e-4 } else { 1e-2 };
        Prior::TotalVariation {
            weight: self.tv_weight.unwrap_or(default),
            epsilon: self.tv_epsilon,
        }
    }
}

impl RichardsonLucy {
    /// Estimate noise only when the caller left the stopping count open.
    fn restore(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
        prior: Prior,
    ) -> Result<(Vec<f32>, SolveReport)> {
        let data = counts(channel.values);
        let mut solver = self.solver(prior);
        if self.iterations.is_none() {
            let clipped = Channel {
                values: &data,
                ..channel
            };
            solver.noise_variance = NoiseLevels::measure(clipped, psf)?.map(|n| n.best_residual);
        }
        solver.solve(&data, operator, psf)
    }
}

impl KnownPsf for RichardsonLucy {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.solver(Prior::None).validate()
    }

    fn boundary(&self) -> Option<Boundary> {
        self.boundary
    }

    fn output(&self) -> Output {
        Output::new(self.channel_mode, self.range_policy).nonnegative(self.positivity)
    }

    fn solve(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
    ) -> Result<(Vec<f32>, SolveReport)> {
        self.restore(channel, psf, operator, Prior::None)
    }
}

impl KnownPsf for RichardsonLucyTv {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.base.solver(self.prior([1; 3])).validate()
    }

    fn boundary(&self) -> Option<Boundary> {
        self.base.boundary
    }

    fn output(&self) -> Output {
        self.base.output()
    }

    fn solve(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
    ) -> Result<(Vec<f32>, SolveReport)> {
        self.base
            .restore(channel, psf, operator, self.prior(channel.dims))
    }
}
