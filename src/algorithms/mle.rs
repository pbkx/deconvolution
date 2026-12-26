//! Classical, Good's roughness and quick Poisson maximum-likelihood estimation.

use image::DynamicImage;

use super::known_psf::{KnownPsf, is_volume, run_image};
use crate::core::channels::{Channel, Output};
use crate::core::conv::Convolution;
use crate::core::grid::Dims;
use crate::core::ops::{peak, sum};
use crate::core::stopping::Limits;
use crate::core::validate::{nonnegative, positive};
use crate::psf::Kernel2D;
use crate::solvers::poisson::{PoissonEm, Prior, counts};
use crate::solvers::setup::{NoiseLevels, UnitPsf};
use crate::traits::InitialEstimate;
use crate::{Boundary, ChannelMode, RangePolicy, Result, SolveReport};

/// Roughness weight at unit strength and unit signal-to-noise ratio.
const ROUGHNESS_SCALE: f64 = 0.5;

#[derive(Debug, Clone, PartialEq)]
/// Configuration for classical maximum-likelihood estimation (CMLE).
///
/// CMLE runs Poisson expectation maximization until the difference between data
/// and prediction is no larger than the measured noise, or the noise implied by
/// [`Self::snr`]. The default limit is 100 iterations. Negative samples
/// count as zero in all three likelihood solvers. If the initial estimate
/// meets the target, the report contains zero iterations and empty histories.
/// All three solvers treat scene samples with less than `1e-7` of the peak
/// sensitivity as unobserved to avoid amplifying roundoff at the border.
/// Under [`Boundary::Zero`] they use the same FFT exposure cutoff as
/// [`RichardsonLucy`](crate::RichardsonLucy) when the photon shift and
/// denominator floor leave update ratios above `1e7` possible.
pub struct Cmle {
    /// Explicit update limit, disabling automatic noise estimation for stopping.
    iterations: Option<usize>,
    /// Optional relative change required for convergence.
    relative_update_tolerance: Option<f32>,
    /// Minimum prediction as a fraction of the local count.
    filter_epsilon: f32,
    /// Supplied peak signal-to-noise ratio, measured if absent.
    snr: Option<f32>,
    /// Positive multiplier for the effective signal-to-noise ratio.
    acuity: f32,
    /// Known extension rule, or an estimated exterior when absent.
    boundary: Option<Boundary>,
    /// How to process the colors of an image.
    channel_mode: ChannelMode,
    /// Requested clipping before output conversion.
    range_policy: RangePolicy,
    /// Record objectives and relative changes.
    collect_history: bool,
}

impl Default for Cmle {
    fn default() -> Self {
        Self {
            iterations: None,
            relative_update_tolerance: None,
            filter_epsilon: f32::from_bits(1),
            snr: None,
            acuity: 1.0,
            boundary: None,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: true,
        }
    }
}

impl Cmle {
    /// Create a CMLE configuration that estimates the noise level.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of iterations.
    ///
    /// This disables automatic noise stopping. An explicit relative update
    /// tolerance can still stop the run early.
    /// Setting [`Self::snr`] as well turns the count into an upper limit.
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

    /// Set the positive signal-to-noise ratio of the brightest pixels.
    ///
    /// For shot noise this is the square root of the peak photon count, so 100
    /// photons give an SNR of `10`. By default the solver measures the noise from
    /// the image. Results do not depend on how the image is scaled.
    pub fn snr(mut self, value: f32) -> Self {
        self.snr = Some(value);
        self
    }

    /// Set the positive acuity factor, which trades noise for sharpness.
    ///
    /// The solver works with an effective SNR of `snr * acuity`. Values below
    /// `1.0` give a softer result and values above `1.0` a sharper, noisier one.
    pub fn acuity(mut self, value: f32) -> Self {
        self.acuity = value;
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

#[derive(Debug, Clone, PartialEq, Default)]
/// Configuration for Good's roughness maximum-likelihood estimation (GMLE).
///
/// GMLE adds the roughness penalty `sum |grad x|^2 / x` to the Poisson
/// objective. It suppresses noise most strongly in dim regions. Negative
/// samples count as zero. Only neighbors that can both contribute light to
/// the observed frame enter the penalty.
pub struct Gmle {
    /// Shared update and output settings.
    base: Cmle,
    /// Relative strength of Good's penalty, chosen by dimensionality when absent.
    roughness: Option<f32>,
}

impl Gmle {
    /// Create a GMLE config with default noise and roughness settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum EM iteration count.
    ///
    /// The penalty keeps noise in check, so GMLE does not stop at the noise level.
    /// The default is `20` for images and `100` for volumes.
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

    /// Set the positive signal-to-noise ratio of the brightest pixels.
    ///
    /// For shot noise this is the square root of the peak photon count, so 100
    /// photons give an SNR of `10`. By default the solver measures the noise from
    /// the image. Results do not depend on how the image is scaled.
    pub fn snr(mut self, value: f32) -> Self {
        self.base = self.base.snr(value);
        self
    }

    /// Set the positive acuity factor, which trades noise for sharpness.
    ///
    /// The solver works with an effective SNR of `snr * acuity`. Values below
    /// `1.0` give a softer result and values above `1.0` a sharper, noisier one.
    pub fn acuity(mut self, value: f32) -> Self {
        self.base = self.base.acuity(value);
        self
    }

    /// Set the nonnegative strength of the roughness penalty.
    ///
    /// The penalty adapts to the SNR, so one value suits any noise level. The
    /// default is `1.0` for images and `0.1` for volumes. Larger values smooth more
    /// and `0.0` disables the penalty.
    pub fn roughness(mut self, value: f32) -> Self {
        self.roughness = Some(value);
        self
    }

    /// Retained for compatibility. Good's roughness has no TV smoothing parameter.
    #[deprecated(note = "GMLE uses Good's roughness. Set its strength with roughness()")]
    pub fn tv_epsilon(self, _value: f32) -> Self {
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
}

#[derive(Debug, Clone, PartialEq, Default)]
/// Configuration for quick maximum-likelihood estimation (QMLE).
///
/// QMLE maximizes the same likelihood as [`Cmle`] and stops at the same noise
/// level. It extrapolates between iterations (Biggs and Andrews, 1997) and
/// defaults to ten iterations. As in [`Cmle`], negative samples count as
/// zero and the starting estimate can already satisfy the noise target.
pub struct Qmle {
    /// Shared update and output settings.
    base: Cmle,
}

impl Qmle {
    /// Create a QMLE configuration that estimates the noise level.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of iterations.
    ///
    /// This disables automatic noise stopping. An explicit relative update
    /// tolerance can still stop the run early.
    /// Setting [`Self::snr`] as well turns the count into an upper limit.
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

    /// Set the positive signal-to-noise ratio of the brightest pixels.
    ///
    /// For shot noise this is the square root of the peak photon count, so 100
    /// photons give an SNR of `10`. By default the solver measures the noise from
    /// the image. Results do not depend on how the image is scaled.
    pub fn snr(mut self, value: f32) -> Self {
        self.base = self.base.snr(value);
        self
    }

    /// Set the positive acuity factor, which trades noise for sharpness.
    ///
    /// The solver works with an effective SNR of `snr * acuity`. Values below
    /// `1.0` give a softer result and values above `1.0` a sharper, noisier one.
    pub fn acuity(mut self, value: f32) -> Self {
        self.base = self.base.acuity(value);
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
}

/// Restore an image with classical maximum-likelihood estimation.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn cmle(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    cmle_with(image, psf, &Cmle::new())
}

/// Restore an image with classical maximum-likelihood estimation and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn cmle_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Cmle,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with Good's roughness maximum-likelihood estimation.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn gmle(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    gmle_with(image, psf, &Gmle::new())
}

/// Restore an image with Good's roughness maximum-likelihood estimation and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn gmle_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Gmle,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Restore an image with quick maximum-likelihood estimation.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn qmle(image: &DynamicImage, psf: &Kernel2D) -> Result<(DynamicImage, SolveReport)> {
    qmle_with(image, psf, &Qmle::new())
}

/// Restore an image with quick maximum-likelihood estimation and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid or signed PSFs, empty or non-finite data, invalid
/// solver parameters, or non-finite iterative updates.
pub fn qmle_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &Qmle,
) -> Result<(DynamicImage, SolveReport)> {
    run_image(image, psf, config)
}

/// Poisson update and stopping policy for each likelihood solver.
#[derive(Clone, Copy)]
enum Method {
    /// Classical expectation maximization.
    Classical,
    /// Good's roughness with the requested relative strength.
    Good(f32),
    /// Biggs-Andrews vector extrapolation.
    Quick,
}

impl Cmle {
    /// Respect an explicit count or choose the limit for this method and grid.
    fn limits(&self, method: Method, dims: Dims) -> Limits {
        let default = match method {
            Method::Quick => 10,
            Method::Good(_) if !is_volume(dims) => 20,
            _ => 100,
        };
        Limits {
            iterations: self.iterations.unwrap_or(default),
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
    }

    /// Use the same photon model for all three likelihood solvers.
    fn restore(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
        method: Method,
    ) -> Result<(Vec<f32>, SolveReport)> {
        let data = counts(channel.values);
        let clipped = Channel {
            values: &data,
            ..channel
        };
        let noise = PhotonNoise::new(clipped, psf, self.snr, self.acuity)?;
        let prior = match method {
            Method::Good(strength) => Prior::Roughness {
                weight: ROUGHNESS_SCALE * f64::from(strength) / noise.snr,
            },
            _ => Prior::None,
        };
        let stop_at_noise =
            !matches!(method, Method::Good(_)) && (self.snr.is_some() || self.iterations.is_none());
        PoissonEm {
            limits: self.limits(method, channel.dims),
            epsilon: self.filter_epsilon,
            damping: None,
            weights: None,
            background: 0.0,
            readout_variance: noise.photon,
            initial: InitialEstimate::Backprojection,
            accelerate: matches!(method, Method::Quick),
            prior,
            noise_variance: stop_at_noise.then_some(noise.variance),
        }
        .solve(&data, operator, psf)
    }
}

impl KnownPsf for Cmle {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.limits(Method::Classical, [1; 3]).validate()?;
        positive(self.filter_epsilon)?;
        positive(self.snr.unwrap_or(1.0))?;
        positive(self.acuity)?;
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
        self.restore(channel, psf, operator, Method::Classical)
    }
}

impl KnownPsf for Gmle {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.base.validate()?;
        nonnegative(self.roughness.unwrap_or(0.0))?;
        Ok(())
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
        let default = if is_volume(channel.dims) { 0.1 } else { 1.0 };
        let method = Method::Good(self.roughness.unwrap_or(default));
        self.base.restore(channel, psf, operator, method)
    }
}

impl KnownPsf for Qmle {
    const NONNEGATIVE_PSF: bool = true;

    fn validate(&self) -> Result<()> {
        self.base.validate()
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
        self.base.restore(channel, psf, operator, Method::Quick)
    }
}

/// Range for measured SNRs, from almost pure noise to almost noise-free.
const MEASURED_SNR: (f64, f64) = (1.0, 300.0);

/// Photon noise of one nonnegative channel.
struct PhotonNoise {
    /// Peak signal-to-noise ratio adjusted for acuity.
    snr: f64,
    /// Sample value of one photon.
    photon: f64,
    /// Target mean squared residual in the observed frame.
    variance: f64,
}

impl PhotonNoise {
    /// Estimate the photon scale from the variance-to-mean ratio. Keep the
    /// products and quotients in double precision even for extreme sample units.
    fn new(
        channel: Channel<'_>,
        psf: &UnitPsf,
        configured: Option<f32>,
        acuity: f32,
    ) -> Result<Self> {
        let brightest = f64::from(peak(channel.values));
        let mean = sum(channel.values) / channel.values.len() as f64;
        let acuity = f64::from(acuity);
        let measured = if configured.is_none() && mean > 0.0 {
            NoiseLevels::measure(channel, psf)?
        } else {
            None
        };
        let snr = match (configured, measured) {
            (Some(snr), _) => f64::from(snr),
            (None, Some(levels)) if levels.variance > 0.0 => (brightest * mean / levels.variance)
                .sqrt()
                .clamp(MEASURED_SNR.0, MEASURED_SNR.1),
            _ => MEASURED_SNR.1,
        } * acuity;
        let photon = brightest / (snr * snr);
        let variance = match measured {
            Some(levels) => levels.best_residual / (acuity * acuity),
            None => photon * mean,
        };
        Ok(Self {
            snr,
            photon,
            variance,
        })
    }
}
