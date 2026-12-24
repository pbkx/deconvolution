//! Landweber, Van Cittert and Laplacian-regularized least squares.

use image::DynamicImage;

use super::known_psf::{KnownPsf, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::penalty::laplacian_norm;
use crate::core::stopping::Limits;
use crate::core::validate::{nonnegative, positive};
use crate::psf::Kernel2D;
use crate::solvers::conjugate::{ConjugateGradient, Smoothing};
use crate::solvers::gradient::{Direction, LeastSquares, ProjectedGradient};
use crate::solvers::setup::{NoiseStop, UnitPsf};
use crate::{Boundary, ChannelMode, RangePolicy, Result, SolveReport};

#[derive(Debug, Clone, PartialEq)]
/// Configuration for Landweber iterative least-squares deconvolution.
///
/// Each step follows the transpose of the blur applied to the residual.
/// The default uses a step bounded by the operator norm and enforces
/// nonnegative samples. A known boundary can be supplied with [`Self::boundary`].
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 100 updates. [`Self::iterations`] selects a fixed count.
///
/// # Examples
///
/// Match the periodic boundary of a simulated image and run 35 updates.
///
/// ```
/// use deconvolution::{Boundary, iterative::Landweber, nd::known_psf, psf::basic::box2d};
/// use deconvolution::simulate::blur::blur;
/// use ndarray::Array2;
///
/// let psf = box2d((3, 3))?;
/// let scene = Array2::from_shape_fn((12, 12), |(y, x)| (x + y) as f32);
/// let blurred = blur(&scene, &psf)?;
/// let config = Landweber::new().iterations(35).boundary(Boundary::Periodic);
/// let (_, report) = known_psf::landweber_with(&blurred, psf.as_array(), &config)?;
/// assert_eq!(report.iterations, 35);
/// # Ok::<(), deconvolution::Error>(())
/// ```
pub struct Landweber {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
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

impl Default for Landweber {
    fn default() -> Self {
        Self {
            iterations: 100,
            relative_update_tolerance: None,
            step_size: None,
            positivity: true,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Landweber {
    /// Create a Landweber config with default iteration and output settings.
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

    /// Set the fixed step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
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
/// Configuration for Van Cittert fixed-point deconvolution.
///
/// Every iteration adds about one more copy of the image noise at frequencies
/// the blur removed. Keep the iteration count low, or set
/// [`Self::noise_sigma`]. [`Landweber`] is more tolerant of noise.
///
/// By default, stop at the measured noise level or after 10 updates. The
/// residual is added directly to the image using replicated borders.
/// If the objective grows to more than ten times its best value, the
/// solver returns the best scene and its history with
/// [`crate::StopReason::Divergence`].
pub struct VanCittert {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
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

impl Default for VanCittert {
    fn default() -> Self {
        Self {
            iterations: 10,
            relative_update_tolerance: None,
            step_size: None,
            positivity: true,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl VanCittert {
    /// Create a Van Cittert config with default iteration and output settings.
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

    /// Set the fixed step size.
    ///
    /// `None` chooses a step from bounds on the convolution operator norm.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Enable or disable nonnegative projection after each update.
    pub fn positivity(mut self, value: bool) -> Self {
        self.positivity = value;
        self
    }

    /// Set what the blur model assumes outside the frame.
    ///
    /// The default is [`Boundary::Replicate`]. Unlike other solvers, this method
    /// cannot estimate the surroundings.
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
/// Configuration for Tikhonov-Miller iterative deconvolution.
///
/// The default conjugate-gradient solver minimizes
/// `(||y - A x||² + lambda ||L x||²) / 2`, where `L` is the grid Laplacian
/// with reflecting edges. The default weight is 0.01. Use [`Self::positivity`]
/// to constrain the estimate to nonnegative samples.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct TikhonovMiller {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
    step_size: Option<f32>,
    /// Weight of the squared Laplacian penalty.
    lambda: f32,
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

impl Default for TikhonovMiller {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            lambda: 1e-2,
            positivity: false,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl TikhonovMiller {
    /// Create a Tikhonov-Miller config with default damping.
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

    /// Set the fixed step size.
    ///
    /// `None` selects conjugate gradients with a line search. A fixed
    /// positive step switches to gradient descent and must account for
    /// both the blur and the squared Laplacian penalty.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the nonnegative Tikhonov weight.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = value;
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
/// Configuration for iterative constrained Tikhonov-Miller deconvolution.
///
/// This is [`TikhonovMiller`] with nonnegative projection. It uses the
/// same squared Laplacian penalty with a default weight of 0.01. A step
/// that crosses a bound restarts the conjugate direction.
///
/// By default, stop at the estimated residual of the best linear restoration
/// or after 40 updates. [`Self::iterations`] selects a fixed count.
pub struct Ictm {
    /// Maximum number of completed updates.
    iterations: usize,
    /// Optional stopping threshold for the relative change in the scene.
    relative_update_tolerance: Option<f32>,
    /// Fixed step size or an automatic choice when absent.
    step_size: Option<f32>,
    /// Weight of the squared Laplacian penalty.
    lambda: f32,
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

impl Default for Ictm {
    fn default() -> Self {
        Self {
            iterations: 40,
            relative_update_tolerance: None,
            step_size: None,
            lambda: 1e-2,
            boundary: None,
            noise: NoiseStop::Measured,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Ictm {
    /// Create an ICTM config with default constrained Tikhonov settings.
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

    /// Set the fixed step size.
    ///
    /// `None` selects conjugate gradients with a line search. A fixed
    /// positive step switches to gradient descent and must account for
    /// both the blur and the squared Laplacian penalty.
    pub fn step_size(mut self, value: Option<f32>) -> Self {
        self.step_size = value;
        self
    }

    /// Set the nonnegative Tikhonov weight.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = value;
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

/// Restore an image with Landweber iteration.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn landweber(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    landweber_with(image, psf, &Landweber::new())
}

/// Restore an image with Landweber iteration and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn landweber_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Landweber,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with Van Cittert iteration.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn van_cittert(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    van_cittert_with(image, psf, &VanCittert::new())
}

/// Restore an image with Van Cittert iteration and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn van_cittert_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &VanCittert,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with Tikhonov-Miller regularization.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn tikhonov_miller(
    image: &DynamicImage,
    psf: &Kernel2D,
) -> Result<(DynamicImage, SolveReport)> {
    tikhonov_miller_with(image, psf, &TikhonovMiller::new())
}

/// Restore an image with Tikhonov-Miller regularization and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn tikhonov_miller_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &TikhonovMiller,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with iterative constrained Tikhonov-Miller deconvolution.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn ictm(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    ictm_with(image, psf, &Ictm::new())
}

/// Restore an image with iterative constrained Tikhonov-Miller deconvolution and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn ictm_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Ictm,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

impl Landweber {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Landweber {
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
        ProjectedGradient {
            limits: self.limits(),
            direction: Direction::Adjoint,
            step: problem.gradient_step(self.step_size)?,
            smoothing: 0.0,
            bounds: lower_bound(self.positivity),
        }
        .solve(&problem)
    }
}

impl VanCittert {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for VanCittert {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        self.noise.validate()?;
        Ok(())
    }

    fn boundary(&self) -> Option<Boundary> {
        // The update adds the residual itself, which only exists inside the frame.
        Some(self.boundary.unwrap_or(Boundary::Replicate))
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
            self.noise.sigma(channel, psf)?,
        );
        // The residual is in frame units, so take the square root of the gradient step.
        let step = match self.step_size {
            Some(value) => f64::from(value),
            None => problem.gradient_step(None)?.sqrt(),
        };
        ProjectedGradient {
            limits: self.limits(),
            direction: Direction::Residual,
            step,
            smoothing: 0.0,
            bounds: lower_bound(self.positivity),
        }
        .solve(&problem)
    }
}

impl TikhonovMiller {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for TikhonovMiller {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        nonnegative(self.lambda)?;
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
        solve_tikhonov(
            &problem,
            self.limits(),
            self.lambda,
            self.step_size,
            self.positivity,
        )
    }
}

impl Ictm {
    /// Common stopping and reporting settings for one channel.
    fn limits(&self) -> Limits {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }
}

impl KnownPsf for Ictm {
    fn validate(&self) -> Result<()> {
        self.limits().validate()?;
        positive(self.step_size.unwrap_or(1.0))?;
        nonnegative(self.lambda)?;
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
        solve_tikhonov(&problem, self.limits(), self.lambda, self.step_size, true)
    }
}

/// Minimize `||y - A x||^2 + lambda ||Laplacian x||^2`.
///
/// The Laplacian penalty makes the problem stiff, so the automatic path uses
/// conjugate gradients. A fixed step size selects plain gradient descent.
fn solve_tikhonov(
    problem: &LeastSquares<'_>,
    limits: Limits,
    lambda: f32,
    step_size: Option<f32>,
    positivity: bool,
) -> Result<(Vec<f32>, SolveReport)> {
    if let Some(step) = step_size {
        return ProjectedGradient {
            limits,
            direction: Direction::Adjoint,
            step: f64::from(step),
            smoothing: lambda,
            bounds: lower_bound(positivity),
        }
        .solve(problem);
    }
    let penalty = f64::from(lambda) * laplacian_norm(problem.operator.input_dims()).powi(2);
    ConjugateGradient {
        limits,
        relaxation: 1.0,
        smoothing: Smoothing::Laplacian(lambda),
        positivity,
        lipschitz: problem.upper()? + penalty,
    }
    .solve(problem)
}

/// Unbounded interval with an optional nonnegative lower limit.
fn lower_bound(positivity: bool) -> (f32, f32) {
    let low = if positivity { 0.0 } else { f32::NEG_INFINITY };
    (low, f32::INFINITY)
}
