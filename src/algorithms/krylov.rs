//! Krylov and scaled gradient methods for known blur.

use image::DynamicImage;

use super::known_psf::{KnownPsf, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::ops::sum;
use crate::core::spectral_model::ObservedSpectrum;
use crate::core::stopping::Limits;
use crate::core::validate::{nonnegative, positive};
use crate::psf::Kernel2D;
use crate::solvers::conjugate::{ConjugateGradient, Smoothing};
use crate::solvers::gradient::{LeastSquares, ProjectedGradient};
use crate::solvers::setup::{NoiseStop, UnitPsf, hidden_variance};
use crate::{Boundary, ChannelMode, RangePolicy, Result, SolveReport};

/// Tikhonov weight for images without usable structure, such as flat fields.
const FALLBACK_LAMBDA: f32 = 1e-3;
/// Share of the best closed-form Tikhonov weight that HyBR uses.
///
/// Early stopping already regularizes. The full weight on top of it would bias
/// the bright low frequencies before the stop rule can apply.
const HYBRID_SHARE: f64 = 0.1;

#[derive(Debug, Clone, PartialEq)]
/// Configuration for modified residual norm steepest descent.
///
/// Each direction scales the negative gradient by the current scene.
/// The step stops short of the positivity boundary so positive samples
/// can recover. The PSF must have nonnegative taps and a positive sum.
/// When correcting faint columns individually would cost more than the FFT,
/// reachable samples below `1e-7` of peak sensitivity start at the mean of
/// the nonnegative signal. Unobserved samples stay zero.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Mrnsd {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Multiplier on the method’s step length.
    step_size: Option<f32>,
    /// Extension rule for the measured frame.
    boundary: Option<Boundary>,
    /// Automatic, supplied or disabled noise threshold.
    noise: NoiseStop,
    /// How to process the color channels of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before converting the output.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for Mrnsd {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Mrnsd {
    /// Create an MRNSD config with default iteration and output settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of updates, disabling automatic noise stopping.
    ///
    /// An explicit [`Self::noise_sigma`] or [`Self::relative_update_tolerance`]
    /// can still end the run early, regardless of the order of these calls.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self.noise = self.noise.with_fixed_iterations();
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set a positive multiplier on the line-search step.
    ///
    /// `None` uses `1.0`. The step is limited to maintain positivity.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the boundary condition used by the blur model.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Stop when the root mean squared residual reaches the given level
    /// in sample units. The value must be finite and nonnegative.
    ///
    /// `None` disables noise stopping. A starting point that meets the
    /// target returns [`crate::StopReason::NoiseLevel`] with zero updates.
    pub fn noise_sigma(mut self, value: Option<f32>) -> Self {
        self.noise = NoiseStop::from_setting(value);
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
/// Configuration for conjugate-gradient least-squares deconvolution.
///
/// The default solves unconstrained least squares. Enable [`Self::positivity`]
/// to project each update and restart the search when a bound is crossed.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Cgls {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Multiplier on the method’s step length.
    step_size: Option<f32>,
    /// Project the estimate onto nonnegative samples.
    positivity: bool,
    /// Extension rule for the measured frame.
    boundary: Option<Boundary>,
    /// Automatic, supplied or disabled noise threshold.
    noise: NoiseStop,
    /// How to process the color channels of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before converting the output.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for Cgls {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            positivity: false,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Cgls {
    /// Create a CGLS config with default iteration and output settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of updates, disabling automatic noise stopping.
    ///
    /// An explicit [`Self::noise_sigma`] or [`Self::relative_update_tolerance`]
    /// can still end the run early, regardless of the order of these calls.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self.noise = self.noise.with_fixed_iterations();
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set a multiplier on the computed step length.
    ///
    /// `None` uses `1.0`.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Enable or disable nonnegative projection after each update.
    pub fn positivity(mut self, value: bool) -> Self {
        self.positivity = value;
        self
    }

    /// Set the boundary condition used by the blur model.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Stop when the root mean squared residual reaches the given level
    /// in sample units. The value must be finite and nonnegative.
    ///
    /// `None` disables noise stopping. A starting point that meets the
    /// target returns [`crate::StopReason::NoiseLevel`] with zero updates.
    pub fn noise_sigma(mut self, value: Option<f32>) -> Self {
        self.noise = NoiseStop::from_setting(value);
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
/// Configuration for weighted preconditioned Landweber deconvolution.
///
/// Each update divides the least-squares gradient by the row sums of `A'A`,
/// which equalizes convergence between the border and the interior. The data
/// term is unweighted least squares.
///
/// The PSF must be nonnegative and have a positive sum. The default
/// preconditioner adds 0.001 to each diagonal entry before division.
/// Scene samples with less than `1e-7` of the peak exposure (`A' 1`) retain
/// their starting values to avoid amplifying roundoff at the border.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Wpl {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Multiplier on the method’s step length.
    step_size: Option<f32>,
    /// Positive floor added to the diagonal preconditioner.
    precondition_epsilon: f32,
    /// Project the estimate onto nonnegative samples.
    positivity: bool,
    /// Extension rule for the measured frame.
    boundary: Option<Boundary>,
    /// Automatic, supplied or disabled noise threshold.
    noise: NoiseStop,
    /// How to process the color channels of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before converting the output.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for Wpl {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            precondition_epsilon: 1e-3,
            positivity: true,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Wpl {
    /// Create a WPL config with default preconditioning settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of updates, disabling automatic noise stopping.
    ///
    /// An explicit [`Self::noise_sigma`] or [`Self::relative_update_tolerance`]
    /// can still end the run early, regardless of the order of these calls.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self.noise = self.noise.with_fixed_iterations();
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set a multiplier on the computed step length.
    ///
    /// `None` uses `1.0`.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the positive floor added to the WPL preconditioner.
    pub fn precondition_epsilon(mut self, value: f32) -> Self {
        self.precondition_epsilon = value;
        self
    }

    /// Enable or disable nonnegative projection after each update.
    pub fn positivity(mut self, value: bool) -> Self {
        self.positivity = value;
        self
    }

    /// Set the boundary condition used by the blur model.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Stop when the root mean squared residual reaches the given level
    /// in sample units. The value must be finite and nonnegative.
    ///
    /// `None` disables noise stopping. A starting point that meets the
    /// target returns [`crate::StopReason::NoiseLevel`] with zero updates.
    pub fn noise_sigma(mut self, value: Option<f32>) -> Self {
        self.noise = NoiseStop::from_setting(value);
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
/// Configuration for hybrid Krylov regularization with an
/// automatically chosen Tikhonov weight.
///
/// The solver minimizes `||y - A x||^2 + lambda ||x - m||^2`, where `m` is the
/// mean intensity. By default `lambda` comes from a marginal-likelihood fit of
/// the image spectrum, so no noise level has to be supplied. The chosen value is
/// returned in [`SolveReport::estimated_nsr`].
///
/// The default weight is one tenth of the fitted noise-to-signal ratio
/// that minimizes the expected linear restoration error. Early stopping
/// provides additional regularization. Flat images use a fallback of 0.001.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Hybr {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Multiplier on the method’s step length.
    step_size: Option<f32>,
    /// Tikhonov weight, estimated from the spectrum when absent.
    lambda: Option<f32>,
    /// Project the estimate onto nonnegative samples.
    positivity: bool,
    /// Extension rule for the measured frame.
    boundary: Option<Boundary>,
    /// Automatic, supplied or disabled noise threshold.
    noise: NoiseStop,
    /// How to process the color channels of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before converting the output.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for Hybr {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            lambda: None,
            positivity: false,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Hybr {
    /// Create a HyBR config that estimates its Tikhonov weight.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of updates, disabling automatic noise stopping.
    ///
    /// An explicit [`Self::noise_sigma`] or [`Self::relative_update_tolerance`]
    /// can still end the run early, regardless of the order of these calls.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self.noise = self.noise.with_fixed_iterations();
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set a multiplier on the computed step length.
    ///
    /// `None` uses `1.0`.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set a fixed nonnegative Tikhonov weight instead of estimating it.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = Some(value);
        self
    }

    /// Estimate the Tikhonov weight from the data, which is the default.
    pub fn automatic_lambda(mut self) -> Self {
        self.lambda = None;
        self
    }

    /// Enable or disable nonnegative projection after each update.
    pub fn positivity(mut self, value: bool) -> Self {
        self.positivity = value;
        self
    }

    /// Set the boundary condition used by the blur model.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Stop when the root mean squared residual reaches the given level
    /// in sample units. The value must be finite and nonnegative.
    ///
    /// `None` disables noise stopping. A starting point that meets the
    /// target returns [`crate::StopReason::NoiseLevel`] with zero updates.
    pub fn noise_sigma(mut self, value: Option<f32>) -> Self {
        self.noise = NoiseStop::from_setting(value);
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

/// Restore an image with modified residual norm steepest descent.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn mrnsd(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    mrnsd_with(image, psf, &Mrnsd::new())
}

/// Restore an image with modified residual norm steepest descent and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn mrnsd_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Mrnsd,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with conjugate-gradient least squares.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn cgls(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    cgls_with(image, psf, &Cgls::new())
}

/// Restore an image with conjugate-gradient least squares and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn cgls_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Cgls,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with weighted preconditioned Landweber iteration.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn wpl(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    wpl_with(image, psf, &Wpl::new())
}

/// Restore an image with weighted preconditioned Landweber iteration and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn wpl_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Wpl,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with hybrid Krylov-Tikhonov regularization.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn hybr(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    hybr_with(image, psf, &Hybr::new())
}

/// Restore an image with hybrid Krylov-Tikhonov regularization and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn hybr_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Hybr,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

impl Mrnsd {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Mrnsd {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        self.noise.validate()?;
        Ok(())
    }

    fn boundary(&self) -> Option<Boundary> {
        self.boundary
    }

    fn output(&self) -> Output {
        Output::new(self.channel_mode, self.range_policy).nonnegative(true)
    }

    fn solve(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
    ) -> Result<(Vec<f32>, SolveReport)> {
        let problem = LeastSquares::new(
            channel.values,
            psf,
            operator,
            self.noise.residual(channel, psf)?,
        );
        crate::solvers::mrnsd::Mrnsd {
            limits: self.limits(),
            relaxation: self.step_size.unwrap_or(1.0),
        }
        .solve(&problem)
    }
}

impl Cgls {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Cgls {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        self.noise.validate()?;
        Ok(())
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
        let problem = LeastSquares::new(
            channel.values,
            psf,
            operator,
            self.noise.residual(channel, psf)?,
        );
        ConjugateGradient {
            limits: self.limits(),
            relaxation: self.step_size.unwrap_or(1.0),
            smoothing: Smoothing::None,
            positivity: self.positivity,
            lipschitz: problem.upper()?,
        }
        .solve(&problem)
    }
}

impl Wpl {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Wpl {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        self.noise.validate()?;
        positive(self.precondition_epsilon)?;
        Ok(())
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
        let problem = LeastSquares::new(
            channel.values,
            psf,
            operator,
            self.noise.residual(channel, psf)?,
        );
        let low = if self.positivity {
            0.0
        } else {
            f32::NEG_INFINITY
        };
        ProjectedGradient {
            limits: self.limits(),
            direction: problem.preconditioned(self.precondition_epsilon),
            step: f64::from(self.step_size.unwrap_or(1.0)),
            smoothing: 0.0,
            bounds: (low, f32::INFINITY),
        }
        .solve(&problem)
    }
}

impl Hybr {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Hybr {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        nonnegative(self.lambda.unwrap_or(0.0))?;
        self.noise.validate()?;
        Ok(())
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
        let problem = LeastSquares::new(
            channel.values,
            psf,
            operator,
            self.noise.residual(channel, psf)?,
        );
        let lambda = match self.lambda {
            Some(lambda) => lambda,
            None => estimate_lambda(channel, psf)?,
        };
        // Center only the penalty. Subtracting the mean from the data can
        // erase faint samples when a single bright pixel dominates the mean.
        let mean = sum(channel.values) / channel.values.len() as f64;
        let (scene, mut report) = ConjugateGradient {
            limits: self.limits(),
            relaxation: self.step_size.unwrap_or(1.0),
            smoothing: Smoothing::Identity {
                weight: lambda,
                mean,
            },
            positivity: self.positivity,
            lipschitz: problem.upper()? + f64::from(lambda),
        }
        .solve(&problem)?;
        report.estimated_nsr = Some(lambda);
        Ok((scene, report))
    }
}

/// Tikhonov weight under the fitted spectrum.
fn estimate_lambda(channel: Channel<'_>, psf: &UnitPsf) -> Result<f32> {
    let Some(spectrum) = ObservedSpectrum::new(&[channel.values], channel.dims)? else {
        return Ok(FALLBACK_LAMBDA);
    };
    let transfer = spectrum.transfer_power(&psf.values, psf.dims)?;
    let fit = spectrum
        .fit(&transfer, None)
        .with_extra_noise(hidden_variance(channel.values, channel.sample_max));
    Ok((HYBRID_SHARE * spectrum.optimal_nsr(&transfer, &fit)) as f32)
}
