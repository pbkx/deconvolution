//! Nonnegative and bounded least-squares configurations.

use image::DynamicImage;

use super::known_psf::{KnownPsf, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::stopping::Limits;
use crate::core::validate::positive;
use crate::psf::Kernel2D;
use crate::solvers::gradient::{Direction, LeastSquares, ProjectedGradient};
use crate::solvers::setup::{NoiseStop, UnitPsf};
use crate::{Boundary, ChannelMode, Error, RangePolicy, Result, SolveReport};

#[derive(Debug, Clone, PartialEq)]
/// Configuration for non-negative least-squares deconvolution.
///
/// Projected Landweber updates enforce nonnegative samples throughout
/// the estimated scene, including any fitted exterior.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 100 updates. [`Self::iterations`] selects a fixed count.
pub struct Nnls {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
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

impl Default for Nnls {
    fn default() -> Self {
        Self {
            iterations: 100,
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

impl Nnls {
    /// Create an NNLS config with default iteration and output settings.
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

    /// Set the projected-gradient step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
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
/// Configuration for bounded-variable least-squares deconvolution.
///
/// Default bounds are `[0, 255]` for `u8`, `[0, 65535]` for `u16`, and
/// `[0, ∞)` for floating-point data, which has no nominal white level.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 100 updates. [`Self::iterations`] selects a fixed count.
pub struct Bvls {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
    step_size: Option<f32>,
    /// Smallest allowed sample in native units.
    lower_bound: f32,
    /// Largest allowed sample, defaulting to the image white level.
    upper_bound: Option<f32>,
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

impl Default for Bvls {
    fn default() -> Self {
        Self {
            iterations: 100,
            relative_update_tolerance: None,
            step_size: None,
            lower_bound: 0.0,
            upper_bound: None,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Bvls {
    /// Create a BVLS config whose bounds follow the input sample type.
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

    /// Set the projected-gradient step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the inclusive lower bound for restored samples, in sample units.
    pub fn lower_bound(mut self, value: f32) -> Self {
        self.lower_bound = value;
        self
    }

    /// Set the inclusive upper bound for restored samples, in sample units.
    pub fn upper_bound(mut self, value: f32) -> Self {
        self.upper_bound = Some(value);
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

/// Restore an image with non-negative least squares.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn nnls(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    nnls_with(image, psf, &Nnls::new())
}

/// Restore an image with non-negative least squares and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn nnls_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Nnls,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with bounded-variable least squares.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn bvls(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    bvls_with(image, psf, &Bvls::new())
}

/// Restore an image with bounded-variable least squares and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn bvls_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Bvls,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

impl Nnls {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Nnls {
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
        ProjectedGradient {
            limits: self.limits(),
            direction: Direction::Adjoint,
            step: problem.gradient_step(self.step_size)?,
            smoothing: 0.0,
            bounds: (0.0, f32::INFINITY),
        }
        .solve(&problem)
    }
}

impl Bvls {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Bvls {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        self.noise.validate()?;
        let upper = self.upper_bound.unwrap_or(f32::MAX);
        if !self.lower_bound.is_finite() || !upper.is_finite() || self.lower_bound > upper {
            return Err(Error::InvalidParameter);
        }
        Ok(())
    }

    fn boundary(&self) -> Option<Boundary> {
        self.boundary
    }

    fn output(&self) -> Output {
        let mut output = Output::new(self.channel_mode, self.range_policy);
        output.bounds = (self.lower_bound, self.upper_bound.unwrap_or(f32::INFINITY));
        output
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
        let upper = self
            .upper_bound
            .or(channel.sample_max)
            .unwrap_or(f32::INFINITY);
        ProjectedGradient {
            limits: self.limits(),
            direction: Direction::Adjoint,
            step: problem.gradient_step(self.step_size)?,
            smoothing: 0.0,
            bounds: (self.lower_bound, upper),
        }
        .solve(&problem)
    }
}
