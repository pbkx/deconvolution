//! Wiener filtering with fixed, supplied or fitted noise spectra.

use image::DynamicImage;
use ndarray::{Array, Dimension};
use num_complex::{Complex32, Complex64};

use super::spectral_grid::{SpectralFilter, SpectralGrid, SpectralPsf, closed_form_report};
use crate::core::channels::{Output, analysis_planes, restore_array, restore_planar};
use crate::core::convert::{Planar, read_planar};
use crate::core::grid::{Dims, dims3};
use crate::core::ops::{compensated_sum, sum};
use crate::core::spectral_model::{ExponentSearch, ObservedSpectrum, SpectrumFit};
use crate::core::validate::{nonnegative, positive};
use crate::otf::Transfer2D;
use crate::psf::Kernel2D;
use crate::solvers::setup::hidden_variance;
use crate::{Boundary, ChannelMode, Error, Padding, RangePolicy, Result, SolveReport, StopReason};

/// Smallest denominator, which keeps `nsr = 0` finite at transfer zeros.
const MIN_DENOMINATOR: f64 = 1e-8;
/// Smallest noise variance an estimate may assume, relative to the image variance.
///
/// Small model errors, such as those at the frame border, act like noise. A filter
/// for perfectly clean data would amplify them without limit.
const MIN_NOISE_SHARE: f64 = 1e-4;
/// Default of [`UnsupervisedWiener::min_nsr`].
///
/// A blur can remove some frequencies almost completely. In a widefield volume,
/// that includes slow brightness changes between slices, where images are usually
/// strong. The fitted model then asks for a huge gain, and light from outside the
/// frame gets amplified with the signal. This value caps the gain at about 30.
const MIN_NSR: f32 = 3e-4;

#[derive(Debug, Clone, PartialEq)]
/// Configuration for Wiener deconvolution with a known PSF.
///
/// Without [`Self::nsr`], the filter measures signal and noise like
/// [`unsupervised_wiener`]. Set a ratio for full control, or to treat a series of
/// images exactly alike.
///
/// The PSF is normalized to unit sum, so the NSR has the same meaning for every
/// kernel.
pub struct Wiener {
    /// Fixed noise-to-signal ratio, or a fit when no correlations are supplied.
    nsr: Option<f32>,
    /// Noise power on the image FFT grid.
    noise_autocorr: Option<Transfer2D>,
    /// Signal power on the same grid as the noise.
    image_autocorr: Option<Transfer2D>,
    /// Extension rule, or an estimate of the missing surroundings.
    boundary: Option<Boundary>,
    /// Requested spectral grid size or padding policy.
    padding: Option<Padding>,
    /// How to restore the color channels of an image.
    channel_mode: ChannelMode,
    /// Clipping applied after restoration.
    range_policy: RangePolicy,
    /// Compatibility setting for the shared builder interface.
    collect_history: bool,
}

impl Default for Wiener {
    fn default() -> Self {
        Self {
            nsr: None,
            noise_autocorr: None,
            image_autocorr: None,
            boundary: None,
            padding: None,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: false,
        }
    }
}

impl Wiener {
    /// Create a Wiener config that measures the noise-to-signal ratio.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a finite, nonnegative noise-to-signal ratio for deviations from the mean.
    ///
    /// This bypasses estimation, including its gain limit. At zero, a denominator
    /// floor of `1e-8` stabilizes inversion near transfer zeros. A supplied pair of
    /// 2D autocorrelation transfers takes precedence over this scalar.
    pub fn nsr(mut self, value: f32) -> Self {
        self.nsr = Some(value);
        self
    }

    /// Set the noise autocorrelation transfer for a 2D image.
    ///
    /// Its dimensions must match the padded grid, which is the image size unless
    /// [`Self::padding`] is set.
    ///
    /// When this is set, [`Self::image_autocorr`] must also be set with the same
    /// dimensions.
    pub fn noise_autocorr(mut self, value: Transfer2D) -> Self {
        self.noise_autocorr = Some(value);
        self
    }

    /// Set the image autocorrelation transfer for a 2D image.
    ///
    /// Its dimensions must match the padded grid, which is the image size unless
    /// [`Self::padding`] is set.
    ///
    /// When this is set, [`Self::noise_autocorr`] must also be set with the same
    /// dimensions.
    pub fn image_autocorr(mut self, value: Transfer2D) -> Self {
        self.image_autocorr = Some(value);
        self
    }

    /// Assume what surrounds the frame.
    ///
    /// By default the filter estimates the light around the frame in a few extra
    /// passes, which avoids ringing at the borders. Any boundary set here is taken
    /// as given and needs a single pass. It has no effect with [`Padding::None`],
    /// where the FFT wraps around.
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Set the FFT padding policy.
    ///
    /// The default is [`Padding::NextFastLen`] for estimated surroundings,
    /// [`Padding::None`] for [`Boundary::Periodic`], and [`Padding::Same`] for
    /// other explicit boundaries. Autocorrelation transfers fix the grid size,
    /// so they also default to [`Padding::None`].
    pub fn padding(mut self, value: Padding) -> Self {
        self.padding = Some(value);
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

    /// Kept for compatibility. Wiener filtering is not iterative and reports no
    /// history.
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Configuration for Wiener restoration with an estimated noise-to-signal ratio.
///
/// The estimator fits a power-law image spectrum plus white noise to the
/// observation by maximum marginal likelihood. The restoration is the Wiener
/// filter for that model, so its noise-to-signal ratio grows with frequency.
///
/// [`SolveReport::estimated_nsr`] holds the best single ratio under the same
/// model, which can be passed to [`Wiener::nsr`].
pub struct UnsupervisedWiener {
    /// Fallback ratio for observations without a measurable spectrum.
    initial_nsr: f32,
    /// Lower bound on each fitted ratio, limiting the filter gain.
    min_nsr: f32,
    /// Maximum number of exponent refinements.
    max_iterations: usize,
    /// Refinements required before testing for convergence.
    min_iterations: usize,
    /// Stopping threshold for relative changes in the scalar ratio.
    tolerance: f32,
    /// Extension rule, or an estimate of the missing surroundings.
    boundary: Option<Boundary>,
    /// Requested spectral grid size or padding policy.
    padding: Option<Padding>,
    /// How to restore the color channels of an image.
    channel_mode: ChannelMode,
    /// Clipping applied after restoration.
    range_policy: RangePolicy,
    /// Whether to retain per-iteration diagnostics.
    collect_history: bool,
}

impl Default for UnsupervisedWiener {
    fn default() -> Self {
        Self {
            initial_nsr: 1e-2,
            min_nsr: MIN_NSR,
            max_iterations: 30,
            min_iterations: 3,
            tolerance: 1e-3,
            boundary: None,
            padding: None,
            channel_mode: ChannelMode::Independent,
            range_policy: RangePolicy::PreserveInput,
            collect_history: false,
        }
    }
}

impl UnsupervisedWiener {
    /// Create an unsupervised Wiener config with default NSR search settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the NSR used when the image has too little structure for an estimate.
    ///
    /// Flat images are the typical case. They use this ratio, limited by
    /// [`Self::min_nsr`], with zero fit iterations and empty histories.
    pub fn initial_nsr(mut self, value: f32) -> Self {
        self.initial_nsr = value;
        self
    }

    /// Set the minimum positive noise-to-signal ratio at any frequency.
    ///
    /// It limits the gain to `0.5 / sqrt(value)`. The default is `3e-4`. Lower
    /// values restore more detail in nearly noise-free data.
    pub fn min_nsr(mut self, value: f32) -> Self {
        self.min_nsr = value;
        self
    }

    /// Set the maximum number of refinements of the spectral fit.
    pub fn max_iterations(mut self, value: usize) -> Self {
        self.max_iterations = value;
        self
    }

    /// Set the minimum refinements before the tolerance can stop the fit.
    pub fn min_iterations(mut self, value: usize) -> Self {
        self.min_iterations = value;
        self
    }

    /// Set the relative NSR change that ends the fit.
    pub fn tolerance(mut self, value: f32) -> Self {
        self.tolerance = value;
        self
    }

    /// Assume what surrounds the frame.
    ///
    /// By default the filter estimates the light around the frame in a few extra
    /// passes, which avoids ringing at the borders. Any boundary set here is taken
    /// as given and needs a single pass. It has no effect with [`Padding::None`],
    /// where the FFT wraps around.
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Set the FFT padding policy.
    ///
    /// The default is [`Padding::NextFastLen`] for estimated surroundings,
    /// [`Padding::None`] for [`Boundary::Periodic`], and [`Padding::Same`] for
    /// other explicit boundaries.
    pub fn padding(mut self, value: Padding) -> Self {
        self.padding = Some(value);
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

    /// Enable or disable fit history in [`SolveReport`].
    ///
    /// The objective is the negative log marginal likelihood per frequency, and
    /// the residual is the relative NSR change.
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }
}

/// Restore an image with a Wiener filter that measures the noise.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// NSR or correlation transfers, invalid padding, or non-finite restored values.
pub fn wiener(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    wiener_with(image, psf, &Wiener::new())
}

/// Restore an image with Wiener filtering and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// NSR or correlation transfers, invalid padding, or non-finite restored values.
pub fn wiener_with(image: &DynamicImage, psf: &Kernel2D, config: &Wiener) -> Result<DynamicImage> {
    if config.is_unsupervised() {
        let (restored, _) = unsupervised_wiener_with(image, psf, &config.estimator())?;
        return Ok(restored);
    }
    filter_image(
        image,
        &read_planar(image)?,
        &SpectralPsf::new(psf.as_array())?,
        config,
        None,
    )
}

/// Design a single filter for all channels of an image.
fn filter_image(
    image: &DynamicImage,
    planar: &Planar,
    psf: &SpectralPsf<'_>,
    config: &Wiener,
    model: Option<&SpectrumFit>,
) -> Result<DynamicImage> {
    let (grid, filter) = config.build(psf, [1, planar.height, planar.width], false, model)?;
    let output = Output::new(config.channel_mode, config.range_policy);
    let (restored, _) = restore_planar(image, planar, output, |channel| {
        Ok((grid.filter(channel.values, &filter)?, closed_form_report()))
    })?;
    Ok(restored)
}

/// Restore a 2D image or 3D volume with Wiener filtering.
pub(crate) fn wiener_array<D: Dimension>(
    image: &Array<f32, D>,
    psf: &Array<f32, D>,
    config: &Wiener,
) -> Result<Array<f32, D>> {
    if config.is_unsupervised() {
        let (restored, _) = unsupervised_wiener_array(image, psf, &config.estimator())?;
        return Ok(restored);
    }
    let psf = SpectralPsf::new(psf)?;
    let volume = image.ndim() == 3;
    let (grid, filter) = config.build(&psf, dims3(image.shape())?, volume, None)?;
    let output = Output::new(config.channel_mode, config.range_policy);
    let (restored, _) = restore_array(image, output, |channel| {
        Ok((grid.filter(channel.values, &filter)?, closed_form_report()))
    })?;
    Ok(restored)
}

/// Estimate the NSR and restore an image with Wiener filtering.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// NSR search settings, invalid padding, or non-finite restored values.
pub fn unsupervised_wiener(
    image: &DynamicImage,
    psf: &Kernel2D,
) -> Result<(DynamicImage, SolveReport)> {
    unsupervised_wiener_with(image, psf, &UnsupervisedWiener::new())
}

/// Estimate the NSR and restore an image with explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// NSR search settings, invalid padding, or non-finite restored values.
pub fn unsupervised_wiener_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &UnsupervisedWiener,
) -> Result<(DynamicImage, SolveReport)> {
    config.validate()?;
    let planar = read_planar(image)?;
    let inputs = analysis_planes(&planar, config.channel_mode);
    let planes: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
    let unit = SpectralPsf::new(psf.as_array())?;
    let (report, fit) = config.estimate(
        &planes,
        [1, planar.height, planar.width],
        &unit,
        planes
            .iter()
            .map(|plane| hidden_variance(plane, planar.sample_max))
            .sum::<f64>()
            / planes.len() as f64,
    )?;
    drop(inputs);
    let restored = filter_image(
        image,
        &planar,
        &unit,
        &config.resolved(fit.as_ref()),
        fit.as_ref(),
    )?;
    Ok((restored, report))
}

/// Fit and filter a scalar image or volume, retaining diagnostics.
pub(crate) fn unsupervised_wiener_array<D: Dimension>(
    image: &Array<f32, D>,
    psf: &Array<f32, D>,
    config: &UnsupervisedWiener,
) -> Result<(Array<f32, D>, SolveReport)> {
    config.validate()?;
    let psf = SpectralPsf::new(psf)?;
    let output = Output::new(config.channel_mode, config.range_policy);
    restore_array(image, output, |channel| {
        let (report, fit) = config.estimate(
            &[channel.values],
            channel.dims,
            &psf,
            hidden_variance(channel.values, None),
        )?;
        let resolved = config.resolved(fit.as_ref());
        let (grid, filter) = resolved.build(&psf, channel.dims, image.ndim() == 3, fit.as_ref())?;
        Ok((grid.filter(channel.values, &filter)?, report))
    })
}

impl Wiener {
    /// Estimate the spectrum only if no scalar or power spectra were supplied.
    fn is_unsupervised(&self) -> bool {
        self.nsr.is_none() && self.noise_autocorr.is_none() && self.image_autocorr.is_none()
    }

    /// Carry the requested output and boundary policies into the default fit.
    fn estimator(&self) -> UnsupervisedWiener {
        UnsupervisedWiener {
            boundary: self.boundary,
            padding: self.padding,
            channel_mode: self.channel_mode,
            range_policy: self.range_policy,
            ..UnsupervisedWiener::default()
        }
    }

    /// Resolve the grid and evaluate one gain for each stored frequency.
    fn build(
        &self,
        psf: &SpectralPsf<'_>,
        image: Dims,
        volume: bool,
        model: Option<&SpectrumFit>,
    ) -> Result<(SpectralGrid, SpectralFilter)> {
        let nsr = self.nsr.unwrap_or(0.0);
        nonnegative(nsr)?;
        let correlation = match (&self.noise_autocorr, &self.image_autocorr) {
            (None, None) => None,
            (Some(noise), Some(signal)) if !volume => Some((noise, signal)),
            _ => return Err(Error::InvalidParameter),
        };
        // Padding a periodic observation to a different period changes its
        // Fourier basis and breaks the inverse of a circular convolution.
        let padding = self.padding.unwrap_or(
            if correlation.is_some() || self.boundary == Some(Boundary::Periodic) {
                Padding::None
            } else if self.boundary.is_none() {
                // Estimated surroundings blend into each other without a seam.
                Padding::NextFastLen
            } else {
                Padding::Same
            },
        );
        match padding {
            Padding::Explicit2(..) if volume => return Err(Error::InvalidParameter),
            Padding::Explicit3(..) if !volume => return Err(Error::InvalidParameter),
            _ => {}
        }

        let support = if self.padding.is_none() && padding != Padding::None {
            // The fitted spectrum smooths across every active axis.
            let penalty = if model.is_some() { [3; 3] } else { [1; 3] };
            psf.support(image, penalty)
        } else {
            psf.dims
        };
        let grid = SpectralGrid::new(image, support, padding, self.boundary)?;
        let [_, height, width] = grid.dims;
        let nsr = f64::from(nsr);
        let filter = if let Some((noise, signal)) = correlation {
            if noise.dims() != (height, width) || signal.dims() != (height, width) {
                return Err(Error::DimensionMismatch);
            }
            let magnitude = |value: &Complex32| f64::from(value.re).hypot(f64::from(value.im));
            // A real output uses both members of each conjugate pair. Average
            // their gains, even for user-supplied asymmetric power spectra.
            let gain = |y, x, transfer| {
                let n = magnitude(&noise.as_array()[[y, x]]);
                let s = magnitude(&signal.as_array()[[y, x]]);
                if n == 0.0 {
                    wiener_response(transfer, 0.0)
                } else if s == 0.0 {
                    Complex64::default()
                } else {
                    wiener_response(transfer, n / s)
                }
            };
            grid.design(psf, |index, transfer| {
                let [_, y, x] = grid.plan.frequency(index);
                let other = gain((height - y) % height, (width - x) % width, transfer);
                Ok(0.5 * (gain(y, x, transfer) + other))
            })?
        } else if let Some(model) = model {
            // The configured ratio acts as a floor below the fitted model.
            let ratio = model.noise_to_signal(grid.dims);
            grid.design(psf, |index, transfer| {
                let [z, y, x] = grid.plan.frequency(index);
                let nsr = ratio((z * height + y) * width + x).max(nsr);
                Ok(wiener_response(transfer, nsr))
            })?
        } else if psf.active == [1; 3] {
            SpectralFilter::identity_blur(nsr)
        } else {
            grid.design(psf, |_, transfer| Ok(wiener_response(transfer, nsr)))?
        };
        Ok((grid, filter))
    }
}

/// Variance around the mean, averaged over all planes.
fn variance(planes: &[&[f32]]) -> f64 {
    let total: f64 = planes
        .iter()
        .map(|plane| {
            let count = plane.len() as f64;
            let mean = sum(plane) / count;
            let squares = plane.iter().map(|value| (f64::from(*value) - mean).powi(2));
            compensated_sum(squares) / count
        })
        .sum();
    total / planes.len() as f64
}

/// Wiener gain for a normalized blur and one noise-to-signal ratio.
fn wiener_response(transfer: Complex64, nsr: f64) -> Complex64 {
    let power = transfer.norm_sqr();
    let denominator = if nsr == 0.0 {
        power.max(MIN_DENOMINATOR)
    } else {
        power + nsr
    };
    transfer.conj() / denominator
}

impl UnsupervisedWiener {
    /// Check the search bounds and all supplied noise ratios.
    fn validate(&self) -> Result<()> {
        nonnegative(self.initial_nsr)?;
        positive(self.min_nsr)?;
        nonnegative(self.tolerance)?;
        if self.min_iterations == 0 || self.min_iterations > self.max_iterations {
            return Err(Error::InvalidParameter);
        }
        Ok(())
    }

    /// Fit the average spectrum of all planes.
    ///
    /// The fit is missing for images without usable structure. `hidden_noise` is
    /// the variance that the measurement is known to miss.
    fn estimate(
        &self,
        planes: &[&[f32]],
        dims: Dims,
        psf: &SpectralPsf<'_>,
        hidden_noise: f64,
    ) -> Result<(SolveReport, Option<SpectrumFit>)> {
        let mut report = closed_form_report();
        report.estimated_nsr = Some(self.initial_nsr.max(self.min_nsr));
        let Some(spectrum) = ObservedSpectrum::new(planes, dims)? else {
            report.iterations = 0;
            return Ok((report, None));
        };
        let mut transfer = spectrum.transfer_power(psf.values, psf.dims)?;
        for power in &mut transfer {
            *power /= psf.gain * psf.gain;
        }
        let mut search = ExponentSearch::new(&spectrum, &transfer, None);
        let mut nsr = None;

        report.iterations = 0;
        report.stop_reason = StopReason::MaxIterations;
        for iteration in 1..=self.max_iterations {
            let previous = search.best;
            search.advance(&spectrum, &transfer);
            report.iterations = iteration;
            // Optimizing the equivalent scalar ratio is another search over
            // the spectrum. It cannot affect the fit and is only needed for
            // history or a convergence test after the exponent step narrows.
            let check = iteration >= self.min_iterations && search.finished();
            if !check && !self.collect_history {
                continue;
            }
            let change = if search.best.score < previous.score {
                let before = nsr.unwrap_or_else(|| spectrum.optimal_nsr(&transfer, &previous));
                let after = spectrum.optimal_nsr(&transfer, &search.best);
                nsr = Some(after);
                (after - before).abs() / before
            } else {
                0.0
            };
            if self.collect_history {
                report.objective_history.push(search.best.score as f32);
                report.residual_history.push(change as f32);
            }
            if check && change <= f64::from(self.tolerance) {
                report.stop_reason = StopReason::RelativeUpdate;
                break;
            }
        }
        let fit = search
            .best
            .with_extra_noise(hidden_noise)
            .with_noise_floor(MIN_NOISE_SHARE * variance(planes));
        let nsr = spectrum.optimal_nsr(&transfer, &fit) as f32;
        report.estimated_nsr = Some(nsr.max(self.min_nsr));
        Ok((report, Some(fit)))
    }

    /// Plain Wiener config with the smallest ratio this estimate may use.
    fn resolved(&self, fit: Option<&SpectrumFit>) -> Wiener {
        Wiener {
            nsr: Some(if fit.is_some() {
                self.min_nsr
            } else {
                self.initial_nsr.max(self.min_nsr)
            }),
            noise_autocorr: None,
            image_autocorr: None,
            boundary: self.boundary,
            padding: self.padding,
            channel_mode: self.channel_mode,
            range_policy: self.range_policy,
            collect_history: self.collect_history,
        }
    }
}
