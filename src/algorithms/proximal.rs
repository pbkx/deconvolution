//! Sparse restoration in the pixel and Haar bases.

use image::DynamicImage;

use super::known_psf::{KnownPsf, intensity_scale, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::stopping::Limits;
use crate::core::validate::{nonnegative, positive};
use crate::psf::Kernel2D;
use crate::solvers::gradient::LeastSquares;
use crate::solvers::proximal::ProximalGradient;
use crate::solvers::setup::{NoiseStop, UnitPsf};
use crate::{Boundary, ChannelMode, RangePolicy, Result, SolveReport};

/// Default sparsity weight as a fraction of full scale.
const DEFAULT_SPARSITY: f64 = 0.1 / 255.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Sparse representation used by proximal solvers.
pub enum SparseBasis {
    /// Penalize samples in image space in proportion to their exposure.
    Pixel,
    /// Penalize single-level Haar details. Unpaired samples on an odd
    /// axis remain averages along that axis.
    Haar,
}

#[derive(Debug, Clone, PartialEq)]
/// Configuration for iterative shrinkage-thresholding deconvolution.
///
/// Each step applies a sparsity penalty after a least-squares gradient step.
/// The default uses exposure-weighted pixel sparsity and nonnegative samples.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Ista {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
    step_size: Option<f32>,
    /// Sparsity weight, scaled to the input when absent.
    lambda: Option<f32>,
    /// Representation in which to penalize sparse coefficients.
    basis: SparseBasis,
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

impl Default for Ista {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            lambda: None,
            basis: SparseBasis::Pixel,
            positivity: true,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Ista {
    /// Create an ISTA config with pixel sparsity defaults.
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

    /// Set the fixed gradient step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
    /// If a fixed step increases the objective beyond rounding error
    /// even without momentum, the solver returns the last accepted scene
    /// with [`crate::StopReason::Divergence`].
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the nonnegative sparsity weight, in sample units.
    ///
    /// The threshold is `step_size * lambda`, scaled by exposure in the
    /// pixel basis. The default weight is
    /// `0.1 / 255` of full scale, which is `0.1` for `u8` images. Full scale
    /// is the white level of integer images and the peak of floating-point data.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = Some(value);
        self
    }

    /// Set the sparse representation used by the proximal penalty.
    pub fn basis(mut self, value: SparseBasis) -> Self {
        self.basis = value;
        self
    }

    /// Enforce nonnegative samples during shrinkage. With [`SparseBasis::Haar`],
    /// the constraint and threshold are applied jointly within each block.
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
/// Configuration for accelerated iterative shrinkage-thresholding deconvolution.
///
/// This accelerates [`Ista`] by extrapolating successive estimates.
/// An extrapolation that increases the objective is retried without momentum.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Fista {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
    step_size: Option<f32>,
    /// Sparsity weight, scaled to the input when absent.
    lambda: Option<f32>,
    /// Representation in which to penalize sparse coefficients.
    basis: SparseBasis,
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

impl Default for Fista {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            lambda: None,
            basis: SparseBasis::Pixel,
            positivity: true,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Fista {
    /// Create a FISTA config with pixel sparsity defaults.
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

    /// Set the fixed gradient step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
    /// If a fixed step increases the objective beyond rounding error
    /// even without momentum, the solver returns the last accepted scene
    /// with [`crate::StopReason::Divergence`].
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the nonnegative sparsity weight, in sample units.
    ///
    /// The threshold is `step_size * lambda`, scaled by exposure in the
    /// pixel basis. The default weight is
    /// `0.1 / 255` of full scale, which is `0.1` for `u8` images. Full scale
    /// is the white level of integer images and the peak of floating-point data.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = Some(value);
        self
    }

    /// Set the sparse representation used by the proximal penalty.
    pub fn basis(mut self, value: SparseBasis) -> Self {
        self.basis = value;
        self
    }

    /// Enforce nonnegative samples during shrinkage. With [`SparseBasis::Haar`],
    /// the constraint and threshold are applied jointly within each block.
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

/// Restore an image with iterative shrinkage-thresholding.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn ista(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    ista_with(image, psf, &Ista::new())
}

/// Restore an image with iterative shrinkage-thresholding and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn ista_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Ista,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with accelerated shrinkage-thresholding.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn fista(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    fista_with(image, psf, &Fista::new())
}

/// Restore an image with accelerated shrinkage-thresholding and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn fista_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Fista,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

impl Ista {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Ista {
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
        let step = match self.step_size {
            Some(step) => f64::from(step),
            None => problem.upper()?.recip(),
        };
        ProximalGradient {
            limits: self.limits(),
            step,
            lambda: self
                .lambda
                .map(f64::from)
                .unwrap_or_else(|| DEFAULT_SPARSITY * f64::from(intensity_scale(channel))),
            basis: self.basis,
            positivity: self.positivity,
            accelerate: false,
        }
        .solve(&problem)
    }
}

impl Fista {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Fista {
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
        let step = match self.step_size {
            Some(step) => f64::from(step),
            None => problem.upper()?.recip(),
        };
        ProximalGradient {
            limits: self.limits(),
            step,
            lambda: self
                .lambda
                .map(f64::from)
                .unwrap_or_else(|| DEFAULT_SPARSITY * f64::from(intensity_scale(channel))),
            basis: self.basis,
            positivity: self.positivity,
            accelerate: true,
        }
        .solve(&problem)
    }
}
