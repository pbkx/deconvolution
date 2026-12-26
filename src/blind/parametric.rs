//! Estimate blur parameters from the observed spectrum before restoring an image.

use image::DynamicImage;
use ndarray::Array2;

use crate::algorithms::run_array;
use crate::core::diagnostics::history_value;
use crate::core::grid::volume;
use crate::core::ops::relative_change;
use crate::core::spectral_model::{ObservedSpectrum, SpectrumFit};
use crate::core::validate::{finite, nonnegative, positive, to_buffer};
use crate::iterative::RichardsonLucy;
use crate::psf::basic::{box2d, defocus_profile, gaussian2d, motion_profile, oriented_gaussian};
use crate::psf::constraints::apply_constraints;
use crate::psf::support::fit_to_dims;
use crate::psf::{Kernel2D, PsfConstraint};
use crate::{Boundary, Error, Result, StopReason};

use super::rl::restore_gray;
use super::{BlindOutput, BlindReport};

/// Ratio between neighboring sizes in the initial scan.
const SCAN_RATIO: f32 = 1.6;
/// Angles tried per size in the initial scan.
const SCAN_ANGLES: usize = 10;
/// Frequencies used to compare models during the scan.
const SCAN_SAMPLES: usize = 2048;
/// White noise power added to a coarse scan, relative to its mean power.
const SCAN_NOISE_SHARE: f64 = 5e-3;
/// Step scale after leaving a local optimum, whose angle is already accurate.
const ESCAPE_STEP_SCALE: f32 = 0.05;
/// Extra angles on either side of the best coarse angle.
const FINE_ANGLES: usize = 3;
/// Largest step scale the search may grow to.
const MAX_STEP_SCALE: f32 = 1.0;
/// Angle change in degrees for a step scale of one.
const ANGLE_STEP_DEG: f32 = 30.0;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Parametric 2D PSF model optimized by [`BlindParametric`].
pub enum ParametricPsf {
    /// Isotropic Gaussian PSF with `sigma` in pixels.
    Gaussian {
        /// Standard deviation in pixels.
        sigma: f32,
    },
    /// Linear motion PSF.
    MotionLinear {
        /// Motion length in pixels.
        length: f32,
        /// Motion angle in degrees.
        angle_deg: f32,
    },
    /// Circular defocus PSF.
    Defocus {
        /// Disk radius in pixels.
        radius: f32,
    },
    /// Anisotropic Gaussian PSF with a major and minor axis.
    OrientedGaussian {
        /// Major-axis standard deviation in pixels.
        sigma_major: f32,
        /// Minor-axis standard deviation in pixels.
        sigma_minor: f32,
        /// Major-axis angle in degrees.
        angle_deg: f32,
    },
}

impl ParametricPsf {
    /// Preserve the same ellipse when refinement moves one width past the
    /// other. Order the axes before realization so the returned model, PSF
    /// and fit always describe the same orientation.
    fn ordered_axes(self) -> Self {
        match self {
            Self::OrientedGaussian {
                sigma_major,
                sigma_minor,
                angle_deg,
            } if sigma_minor > sigma_major => Self::OrientedGaussian {
                sigma_major: sigma_minor,
                sigma_minor: sigma_major,
                angle_deg: wrap_angle(f64::from(angle_deg) + 90.0),
            },
            _ => self,
        }
    }

    /// Build a normalized 2D kernel from this parametric model.
    ///
    /// `dims` is `(height, width)` in pixels. Motion and defocus models are
    /// centered, cropped, or padded to those dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error for empty dimensions, non-finite or out-of-range model
    /// parameters, or kernels that cannot be normalized.
    pub fn realize(&self, dims: (usize, usize)) -> Result<Kernel2D> {
        validate_dims(dims)?;
        match *self {
            Self::Gaussian { sigma } => gaussian2d(dims, sigma),
            Self::MotionLinear { length, angle_deg } => {
                let base = motion_profile(length, angle_deg, Some(dims))?;
                fit_and_normalize(base.as_array(), dims)
            }
            Self::Defocus { radius } => {
                let base = defocus_profile(radius, Some(dims))?;
                fit_and_normalize(base.as_array(), dims)
            }
            Self::OrientedGaussian {
                sigma_major,
                sigma_minor,
                angle_deg,
            } => oriented_gaussian(dims, sigma_major, sigma_minor, angle_deg),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Configuration for blind deconvolution over a small parametric PSF family.
///
/// The search scores candidate kernels by marginal likelihood. It models
/// the image spectrum as a power-law scene blurred by the candidate, with
/// additive white noise. A small noise floor helps the coarse scan find
/// defocus and long motion blur in nearly clean images. Defocus uses this
/// scan to initialize the radius. Linear motion also tries a scan without
/// the floor. Final refinement, comparisons and noise estimation use the
/// original spectrum.
///
/// Each refinement takes up to 24 iterations by default. [`parametric_with`]
/// then runs Richardson-Lucy once with the fitted PSF (18 image updates by
/// default).
///
/// The model suits natural scenes. Strongly periodic images can mislead it.
pub struct BlindParametric {
    /// Maximum refinement iterations.
    iterations: usize,
    /// Iterations for the final fixed-PSF restoration.
    image_iterations: usize,
    /// Relative change criterion for the fitted PSF.
    relative_update_tolerance: Option<f32>,
    /// Minimum prediction relative to each count in the final restoration.
    filter_epsilon: f32,
    /// Initial coordinate search scale.
    initial_step_scale: f32,
    /// Smallest useful coordinate search scale.
    min_step_scale: f32,
    /// Projections applied before scoring each kernel.
    psf_constraints: Vec<PsfConstraint>,
    /// Extension for the final restoration.
    boundary: Option<Boundary>,
    /// Whether to record the refinement history.
    collect_history: bool,
}

impl Default for BlindParametric {
    fn default() -> Self {
        Self {
            iterations: 24,
            image_iterations: 18,
            relative_update_tolerance: None,
            filter_epsilon: 1e-6,
            initial_step_scale: 0.35,
            min_step_scale: 0.01,
            psf_constraints: vec![PsfConstraint::Nonnegative, PsfConstraint::NormalizeSum],
            boundary: None,
            collect_history: true,
        }
    }
}

impl BlindParametric {
    /// Create a blind parametric config with nonnegative normalized PSF constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum iterations per refinement. The report describes
    /// only the winning refinement on the original spectrum.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self
    }

    /// Set the Richardson-Lucy iterations used to restore the image.
    pub fn image_iterations(mut self, value: usize) -> Self {
        self.image_iterations = value;
        self
    }

    /// Set the relative PSF change at which the search stops.
    ///
    /// Only iterations that move the PSF count. `None` disables this criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set the final Richardson-Lucy prediction floor as a fraction of
    /// each observed count. See [`RichardsonLucy::filter_epsilon`].
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.filter_epsilon = value;
        self
    }

    /// Set the initial search step relative to each PSF parameter.
    ///
    /// Steps grow while they keep improving the fit and shrink otherwise.
    pub fn initial_step_scale(mut self, value: f32) -> Self {
        self.initial_step_scale = value;
        self
    }

    /// Set the step scale at which the search has converged.
    pub fn min_step_scale(mut self, value: f32) -> Self {
        self.min_step_scale = value;
        self
    }

    /// Replace the constraints applied to each candidate. The final
    /// constrained kernel is normalized to unit gain before scoring.
    pub fn psf_constraints(mut self, value: Vec<PsfConstraint>) -> Self {
        self.psf_constraints = value;
        self
    }

    /// Add a 2D support mask before normalization.
    ///
    /// The mask shape must match `psf_dims`.
    pub fn support_mask(mut self, mask: Array2<bool>) -> Self {
        if let Some(index) = self
            .psf_constraints
            .iter()
            .position(|constraint| matches!(constraint, PsfConstraint::NormalizeSum))
        {
            self.psf_constraints
                .insert(index, PsfConstraint::SupportMask(mask));
        } else {
            self.psf_constraints.push(PsfConstraint::SupportMask(mask));
        }
        self
    }

    /// Assume what surrounds the frame for the final restoration.
    /// Spectral estimation always tapers the observation at its edges.
    ///
    /// By default the solver estimates the strip outside the frame that the PSF can
    /// see, which suits most images. Set [`Boundary::Zero`] for objects on a truly
    /// black background, or [`Boundary::Periodic`] for data made with
    /// [`crate::simulate::blur::blur`].
    pub fn boundary(mut self, value: Boundary) -> Self {
        self.boundary = Some(value);
        self
    }

    /// Enable or disable objective and update histories in [`BlindReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Blur parameters estimated by [`estimate_parametric_psf`].
pub struct ParametricEstimate {
    /// Estimated PSF model. Oriented Gaussians report the larger standard
    /// deviation as `sigma_major` and the corresponding major-axis angle.
    pub model: ParametricPsf,
    /// The model realized as a kernel after applying the PSF constraints.
    pub psf: Kernel2D,
    /// Estimated standard deviation of white noise in the input's sample
    /// units. Zero indicates no measurable noise or no usable spectrum.
    /// Positive values outside the finite `f32` range are limited to its
    /// smallest or largest positive finite value.
    pub noise_sigma: f32,
    /// Diagnostics for the winning refinement on the original spectrum.
    /// The objective is the negative log marginal likelihood per frequency.
    pub report: BlindReport,
}

/// Estimate a blur model, PSF and white noise level from a 2D image.
///
/// Combine the returned kernel with any known-PSF solver. Both the input
/// and `psf_dims` use `(height, width)` order. The starting model selects
/// the family. Positive sizes are bounded by the search range and angles
/// wrap every 180 degrees. If a mask removes the entire initial kernel, the
/// search starts from a model that reaches the allowed support. If the image
/// is constant or has too few frequencies to fit, this starting model is kept
/// with zero refinement iterations and a noise estimate of zero.
///
/// # Example
///
/// ```
/// use deconvolution::blind::{BlindParametric, ParametricPsf, estimate_parametric_psf};
/// use ndarray::Array2;
///
/// let frame = Array2::from_shape_fn((32, 32), |(y, x)| {
///     if (8..24).contains(&x) && (8..24).contains(&y) { 1.0 } else { 0.0 }
/// });
/// let initial = ParametricPsf::Gaussian { sigma: 1.5 };
/// let fit = estimate_parametric_psf(&frame, initial, (9, 9), &BlindParametric::new())?;
/// assert_eq!(fit.psf.dims(), (9, 9));
/// assert!(fit.noise_sigma.is_finite());
/// # Ok::<(), deconvolution::Error>(())
/// ```
///
/// # Errors
///
/// Returns an error for empty or non-finite images, invalid dimensions,
/// nonpositive sizes, non-finite parameters, invalid settings or masks,
/// or a support that excludes every candidate.
pub fn estimate_parametric_psf(
    image: &Array2<f32>,
    initial_model: ParametricPsf,
    psf_dims: (usize, usize),
    config: &BlindParametric,
) -> Result<ParametricEstimate> {
    validate_config(config)?;
    validate_dims(psf_dims)?;
    let start = clamp_model(initial_model, psf_dims)?.ordered_axes();
    let (values, dims) = to_buffer(image)?;
    let constraints = &config.psf_constraints;
    let (start, initial_psf) = starting_kernel(start, psf_dims, constraints)?;
    let Some(spectrum) = ObservedSpectrum::new(&[&values], dims)? else {
        return Ok(ParametricEstimate {
            model: start,
            psf: initial_psf,
            noise_sigma: 0.0,
            report: BlindReport {
                stop_reason: StopReason::RelativeUpdate,
                ..BlindReport::new()
            },
        });
    };
    let search = Search {
        spectrum: &spectrum,
        psf_dims,
        constraints,
    };
    let (current, report) = search.estimate(start, initial_psf, config)?;
    let noise = spectrum
        .noise_variance(&current.transfer, &current.fit)
        .sqrt();
    finite(&[noise])?;
    Ok(ParametricEstimate {
        model: current.model,
        psf: current.psf,
        noise_sigma: history_value(noise),
        report,
    })
}

/// Estimate an image and parametric PSF from an integer grayscale image.
///
/// `psf_dims` is `(height, width)` in pixels for the realized PSF.
///
/// # Errors
///
/// Returns an error for invalid image data, empty PSF dimensions, invalid model
/// parameters, invalid constraints or support masks, or non-finite updates.
pub fn parametric(
    image: &DynamicImage,
    initial_model: ParametricPsf,
    psf_dims: (usize, usize),
) -> Result<BlindOutput<DynamicImage>> {
    parametric_with(image, initial_model, psf_dims, &BlindParametric::new())
}

/// Estimate an image and parametric PSF with explicit search settings.
///
/// `psf_dims` is `(height, width)` in pixels for the realized PSF.
///
/// # Errors
///
/// Returns an error for invalid image data, empty PSF dimensions, invalid model
/// parameters, invalid constraints or support masks, or non-finite updates.
pub fn parametric_with(
    image: &DynamicImage,
    initial_model: ParametricPsf,
    psf_dims: (usize, usize),
    config: &BlindParametric,
) -> Result<BlindOutput<DynamicImage>> {
    validate_config(config)?;
    validate_dims(psf_dims)?;
    restore_gray(image, |observed| {
        let estimate = estimate_parametric_psf(observed, initial_model, psf_dims, config)?;
        let mut solver = RichardsonLucy::new()
            .iterations(config.image_iterations)
            .filter_epsilon(config.filter_epsilon)
            .collect_history(false);
        if let Some(boundary) = config.boundary {
            solver = solver.boundary(boundary);
        }
        let (restored, _) = run_array(observed, estimate.psf.as_array(), &solver)?;
        Ok(BlindOutput {
            image: restored,
            psf: estimate.psf,
            report: estimate.report,
        })
    })
}

/// Frequency samples and fixed support shared by all candidates.
struct Search<'a> {
    /// Coarsely sampled spectrum during the scan, full sample set during refinement.
    spectrum: &'a ObservedSpectrum,
    /// Kernel height and width.
    psf_dims: (usize, usize),
    /// Projections applied before scoring.
    constraints: &'a [PsfConstraint],
}

/// A fitted model together with the exact kernel and transfer used to score it.
struct Candidate {
    /// Model before the support mask.
    model: ParametricPsf,
    /// Unit-sum kernel after applying constraints.
    psf: Kernel2D,
    /// Power at the sampled frequencies, reused to estimate noise.
    transfer: Vec<f64>,
    /// Scene and noise parameters fitted to this candidate.
    fit: SpectrumFit,
}

/// Apply the support before scoring. A mask can exclude every tap of one
/// trial (e.g. a short line) without excluding the rest of the family.
fn constrained_psf(
    model: ParametricPsf,
    dims: (usize, usize),
    constraints: &[PsfConstraint],
) -> Result<Option<Kernel2D>> {
    let kernel = model.realize(dims)?;
    match apply_constraints(&kernel, constraints) {
        Ok(mut psf) if psf.sum() > 0.0 => {
            psf.normalize()?;
            Ok(Some(psf))
        }
        Ok(_) | Err(Error::InvalidPsf) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Find a feasible initial kernel even if every coarse angle or size would
/// miss a narrow support. A projected box gives the intersection of all masks.
fn starting_kernel(
    start: ParametricPsf,
    dims: (usize, usize),
    constraints: &[PsfConstraint],
) -> Result<(ParametricPsf, Kernel2D)> {
    if let Some(psf) = constrained_psf(start, dims, constraints)? {
        return Ok((start, psf));
    }
    let support = apply_constraints(&box2d(dims)?, constraints)?;
    let ((y, x), _) = support
        .as_array()
        .indexed_iter()
        .find(|&(_, &tap)| tap > 0.0)
        .ok_or(Error::InvalidPsf)?;
    let dx = x as f64 - (dims.1 / 2) as f64;
    let dy = y as f64 - (dims.0 / 2) as f64;
    let distance = dx.hypot(dy);
    // A line through the selected tap can reach even a diagonal corner.
    // For a Gaussian, put the tap within three standard deviations.
    let sigma = (distance / 3.0) as f32;
    let seed = match start {
        ParametricPsf::MotionLinear { .. } => ParametricPsf::MotionLinear {
            length: (2.0 * distance + 1.0) as f32,
            angle_deg: wrap_angle(dy.atan2(dx).to_degrees()),
        },
        ParametricPsf::Defocus { .. } => ParametricPsf::Defocus {
            radius: (distance + 0.5) as f32,
        },
        ParametricPsf::Gaussian { .. } => ParametricPsf::Gaussian { sigma },
        ParametricPsf::OrientedGaussian {
            sigma_major,
            sigma_minor,
            angle_deg,
        } => ParametricPsf::OrientedGaussian {
            sigma_major: sigma_major.max(sigma),
            sigma_minor: sigma_minor.max(sigma),
            angle_deg,
        },
    };
    let psf = constrained_psf(seed, dims, constraints)?.ok_or(Error::InvalidPsf)?;
    Ok((seed, psf))
}

/// Borrow the standard-layout kernel without copying it for every trial.
fn samples(psf: &Kernel2D) -> Result<&[f32]> {
    psf.as_array().as_slice().ok_or(Error::InvalidPsf)
}

impl Search<'_> {
    /// Find a starting kernel and refine it on the observed spectrum.
    fn estimate(
        &self,
        start: ParametricPsf,
        initial: Kernel2D,
        config: &BlindParametric,
    ) -> Result<(Candidate, BlindReport)> {
        let coarse = Search {
            spectrum: &self.spectrum.thinned(SCAN_SAMPLES),
            ..*self
        };
        let ordinary = |psf| {
            let best = coarse.scan(start, psf)?;
            let mut current = self.score(best.model, best.psf, None)?;
            // Subsampling can reverse a comparison with a good starting guess.
            self.consider(&mut current, start)?;
            let report = self.refine(&mut current, config)?;
            Ok((current, report))
        };
        // A small radius or angle error can displace spectral zeros enough
        // to favor a much smaller blur. Soften the spectrum only to find a seed.
        let softened = |psf| -> Result<_> {
            let soft = Search {
                spectrum: &coarse.spectrum.softened(SCAN_NOISE_SHARE),
                ..*self
            };
            let mut seed = soft.scan(start, psf)?;
            soft.refine(&mut seed, config)?;
            let mut current = self.score(seed.model, seed.psf, None)?;
            let report = self.refine(&mut current, config)?;
            Ok((current, report))
        };
        match start {
            ParametricPsf::Defocus { .. } => {
                // Let the radius settle before comparing it with the starting
                // guess. An early comparison can discard the right disk.
                let (candidate, report) = softened(initial.clone())?;
                let mut supplied = self.score(start, initial, None)?;
                if supplied.fit.score < candidate.fit.score {
                    let report = self.refine(&mut supplied, config)?;
                    return Ok((supplied, report));
                }
                Ok((candidate, report))
            }
            ParametricPsf::MotionLinear { .. } => {
                let seed_psf = initial.clone();
                #[cfg(feature = "rayon")]
                let (first, second) = rayon::join(|| ordinary(initial), || softened(seed_psf));
                #[cfg(not(feature = "rayon"))]
                let (first, second) = (ordinary(initial), softened(seed_psf));
                let (candidate, report) = first?;
                let (alternative, other_report) = second?;
                if alternative.fit.score < candidate.fit.score {
                    Ok((alternative, other_report))
                } else {
                    Ok((candidate, report))
                }
            }
            ParametricPsf::Gaussian { .. } | ParametricPsf::OrientedGaussian { .. } => {
                ordinary(initial)
            }
        }
    }

    /// Scan the whole family, then align the angle before trying finer
    /// sizes. Small errors in either can displace sharp spectral zeros.
    fn scan(&self, start: ParametricPsf, initial_psf: Kernel2D) -> Result<Candidate> {
        let mut current = self.score(start, initial_psf, None)?;
        for model in scan_models(start, self.psf_dims) {
            self.consider(&mut current, model)?;
        }
        for model in fine_angles(current.model) {
            self.consider(&mut current, model)?;
        }
        for model in fine_sizes(current.model, self.psf_dims) {
            self.consider(&mut current, model)?;
        }
        Ok(current)
    }

    /// Refine one coordinate at a time on this search's frequency samples.
    fn refine(&self, current: &mut Candidate, config: &BlindParametric) -> Result<BlindReport> {
        let mut report = BlindReport::new();
        let mut scales = vec![f64::from(config.initial_step_scale); parameter_count(current.model)];
        let minimum = f64::from(config.min_step_scale);
        let maximum = f64::from(MAX_STEP_SCALE.max(config.initial_step_scale));
        for iteration in 1..=config.iterations {
            let previous = current.psf.clone();
            for (index, scale) in scales.iter_mut().enumerate() {
                let mut improved = false;
                for direction in [-1.0, 1.0] {
                    let model = step(current.model, index, direction * *scale, self.psf_dims)?;
                    if self.consider(current, model)? {
                        improved = true;
                        break;
                    }
                }
                *scale = if improved {
                    (*scale * 1.5).min(maximum)
                } else {
                    *scale * 0.5
                };
            }

            let mut change = relative_change(samples(&current.psf)?, samples(&previous)?)?;
            let small = config
                .relative_update_tolerance
                .is_some_and(|tolerance| change > 0.0 && change <= f64::from(tolerance));
            let mut settled = small || scales.iter().all(|&scale| scale < minimum);
            if settled || iteration == config.iterations {
                // A line of half the true length shares every other spectral
                // zero. Check the larger blur on every exit path, before
                // committing this iteration to the report.
                let mut escaped = false;
                for model in larger_twins(current.model) {
                    escaped |= self.consider(current, clamp_model(model, self.psf_dims)?)?;
                }
                if escaped {
                    change = relative_change(samples(&current.psf)?, samples(&previous)?)?;
                    scales.fill(f64::from(ESCAPE_STEP_SCALE).max(minimum));
                    settled = false;
                }
            }
            report.iterations = iteration;
            if config.collect_history {
                report.record(current.fit.score, 0.0, change);
            }
            if settled {
                report.stop_reason = StopReason::RelativeUpdate;
                break;
            }
        }
        Ok(report)
    }

    /// Accept a trial only if its marginal likelihood improves.
    fn consider(&self, current: &mut Candidate, model: ParametricPsf) -> Result<bool> {
        let model = model.ordered_axes();
        if model == current.model {
            return Ok(false);
        }
        let Some(psf) = constrained_psf(model, self.psf_dims, self.constraints)? else {
            return Ok(false);
        };
        // Equivalent clipped or masked kernels have the same likelihood.
        // A warm start of the inner fit must not count as a PSF update.
        if psf == current.psf {
            return Ok(false);
        }
        let candidate = self.score(model, psf, Some(&current.fit))?;
        if candidate.fit.score < current.fit.score {
            *current = candidate;
            return Ok(true);
        }
        Ok(false)
    }

    /// Fit a blurred power-law spectrum plus white noise for one candidate.
    fn score(
        &self,
        model: ParametricPsf,
        psf: Kernel2D,
        near: Option<&SpectrumFit>,
    ) -> Result<Candidate> {
        let dims = [1, self.psf_dims.0, self.psf_dims.1];
        let kernel = samples(&psf)?;
        let transfer = match model {
            ParametricPsf::MotionLinear { .. } | ParametricPsf::Defocus { .. } => {
                self.spectrum.sparse_transfer_power(kernel, dims)?
            }
            ParametricPsf::Gaussian { .. } | ParametricPsf::OrientedGaussian { .. } => {
                self.spectrum.transfer_power(kernel, dims)?
            }
        };
        let fit = self.spectrum.fit(&transfer, near);
        finite(&[fit.score])?;
        Ok(Candidate {
            model,
            psf,
            transfer,
            fit,
        })
    }
}

/// Angles between two neighbors of the coarse grid around a motion model.
fn fine_angles(model: ParametricPsf) -> Vec<ParametricPsf> {
    let ParametricPsf::MotionLinear { length, angle_deg } = model else {
        return Vec::new();
    };
    let spacing = 180.0 / SCAN_ANGLES as f32;
    (1..=FINE_ANGLES)
        .flat_map(|step| {
            let offset = 0.5 * spacing * step as f32 / FINE_ANGLES as f32;
            [-offset, offset]
        })
        .map(|offset| ParametricPsf::MotionLinear {
            length,
            angle_deg: wrap_angle(f64::from(angle_deg) + f64::from(offset)),
        })
        .collect()
}

/// Larger blurs whose spectral zeros include those of `model`.
fn larger_twins(model: ParametricPsf) -> Vec<ParametricPsf> {
    const DEVIATIONS: [f32; 7] = [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06];
    /// Ratio of the first two zeros of the disk transfer function.
    const DISK_RATIO: f32 = 1.83;
    DEVIATIONS
        .iter()
        .filter_map(|deviation| match model {
            ParametricPsf::MotionLinear { length, angle_deg } => {
                Some(ParametricPsf::MotionLinear {
                    length: 2.0 * deviation * length,
                    angle_deg,
                })
            }
            ParametricPsf::Defocus { radius } => Some(ParametricPsf::Defocus {
                radius: DISK_RATIO * deviation * radius,
            }),
            ParametricPsf::Gaussian { .. } | ParametricPsf::OrientedGaussian { .. } => None,
        })
        .collect()
}

/// Closely spaced sizes for models whose spectra have zeros.
fn fine_sizes(model: ParametricPsf, psf_dims: (usize, usize)) -> Vec<ParametricPsf> {
    let largest = psf_dims.0.max(psf_dims.1) as f32;
    let sizes = |last: f32| {
        std::iter::successors(Some(1.0_f32), |size| Some(size + (0.05 * size).max(0.5)))
            .take_while(move |size| *size <= last)
    };
    match model {
        ParametricPsf::MotionLinear { angle_deg, .. } => sizes(largest)
            .map(|length| ParametricPsf::MotionLinear { length, angle_deg })
            .collect(),
        ParametricPsf::Defocus { .. } => sizes(0.5 * largest)
            .map(|radius| ParametricPsf::Defocus { radius })
            .collect(),
        ParametricPsf::Gaussian { .. } | ParametricPsf::OrientedGaussian { .. } => Vec::new(),
    }
}

/// Coarse grid over the parameters of one PSF family.
fn scan_models(family: ParametricPsf, psf_dims: (usize, usize)) -> Vec<ParametricPsf> {
    let largest = psf_dims.0.max(psf_dims.1) as f32;
    let sizes = |first: f32, last: f32| {
        std::iter::successors(Some(first), |size| Some(size * SCAN_RATIO))
            .take_while(move |size| *size < last)
            .chain(std::iter::once(last.max(first)))
    };
    let angles = || (0..SCAN_ANGLES).map(|index| index as f32 * 180.0 / SCAN_ANGLES as f32 - 90.0);

    match family {
        ParametricPsf::Gaussian { .. } => sizes(0.5, 0.35 * largest)
            .map(|sigma| ParametricPsf::Gaussian { sigma })
            .collect(),
        ParametricPsf::Defocus { .. } => sizes(1.0, 0.5 * largest)
            .map(|radius| ParametricPsf::Defocus { radius })
            .collect(),
        ParametricPsf::MotionLinear { .. } => sizes(3.0, largest)
            .flat_map(|length| {
                angles().map(move |angle_deg| ParametricPsf::MotionLinear { length, angle_deg })
            })
            .collect(),
        ParametricPsf::OrientedGaussian { .. } => sizes(0.8, 0.35 * largest)
            .flat_map(|sigma_major| {
                angles().map(move |angle_deg| ParametricPsf::OrientedGaussian {
                    sigma_major,
                    sigma_minor: 0.5 * sigma_major,
                    angle_deg,
                })
            })
            .collect(),
    }
}

/// Map an orientation to `[-90, 90)` without losing the offset for large angles.
fn wrap_angle(angle_deg: f64) -> f32 {
    let angle = angle_deg % 180.0;
    let angle = if angle >= 90.0 {
        angle - 180.0
    } else if angle < -90.0 {
        angle + 180.0
    } else {
        angle
    } as f32;
    if angle == 90.0 { -90.0 } else { angle }
}

/// Check the original signs and finiteness before limiting the model to the search range.
fn clamp_model(mut model: ParametricPsf, psf_dims: (usize, usize)) -> Result<ParametricPsf> {
    for index in 0..parameter_count(model) {
        model = step(model, index, 0.0, psf_dims)?;
    }
    Ok(model)
}

/// Number of independent coordinates for a model family.
fn parameter_count(model: ParametricPsf) -> usize {
    match model {
        ParametricPsf::Gaussian { .. } | ParametricPsf::Defocus { .. } => 1,
        ParametricPsf::MotionLinear { .. } => 2,
        ParametricPsf::OrientedGaussian { .. } => 3,
    }
}

/// Move one coordinate by a signed fraction of its scale. Bound the result
/// in working precision so a large but finite step never overflows a trial.
fn step(
    mut model: ParametricPsf,
    index: usize,
    scale: f64,
    psf_dims: (usize, usize),
) -> Result<ParametricPsf> {
    use ParametricPsf::*;
    let (value, minimum) = match (&mut model, index) {
        (Gaussian { sigma }, 0) => (sigma, 0.2),
        (MotionLinear { length, .. }, 0) => (length, 1.0),
        (Defocus { radius }, 0) => (radius, 0.5),
        (OrientedGaussian { sigma_major, .. }, 0) => (sigma_major, 0.2),
        (OrientedGaussian { sigma_minor, .. }, 1) => (sigma_minor, 0.2),
        (MotionLinear { angle_deg, .. }, 1) | (OrientedGaussian { angle_deg, .. }, 2) => {
            if !angle_deg.is_finite() {
                return Err(Error::InvalidParameter);
            }
            *angle_deg =
                wrap_angle(f64::from(*angle_deg) + (f64::from(ANGLE_STEP_DEG) * scale) % 180.0);
            return Ok(model);
        }
        _ => return Err(Error::InvalidParameter),
    };
    let size = f64::from(positive(*value)?);
    let maximum = (2.0 * psf_dims.0.max(psf_dims.1) as f64).max(8.0);
    *value = (size + size.max(1.0) * scale).clamp(minimum, maximum) as f32;
    Ok(model)
}

/// Preserve the integer PSF origin when cropping or padding an analytic model.
fn fit_and_normalize(input: &Array2<f32>, dims: (usize, usize)) -> Result<Kernel2D> {
    let resized = fit_to_dims(input, dims)?;
    let mut kernel = Kernel2D::new(resized)?;
    kernel.normalize()?;
    Ok(kernel)
}

/// Check the full PSF allocation before building a model.
fn validate_dims(dims: (usize, usize)) -> Result<()> {
    if dims.0 == 0 || dims.1 == 0 {
        return Err(Error::InvalidParameter);
    }
    volume([1, dims.0, dims.1])?;
    Ok(())
}

/// Check refinement and restoration settings before any transforms.
fn validate_config(config: &BlindParametric) -> Result<()> {
    if config.iterations == 0 || config.image_iterations == 0 {
        return Err(Error::InvalidParameter);
    }
    nonnegative(config.relative_update_tolerance.unwrap_or(0.0))?;
    positive(config.filter_epsilon)?;
    positive(config.initial_step_scale)?;
    positive(config.min_step_scale)?;
    if config.min_step_scale > config.initial_step_scale || config.psf_constraints.is_empty() {
        return Err(Error::InvalidParameter);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::psf::basic::motion_linear;
    use crate::simulate::{blur::blur, noise::add_gaussian_noise};

    #[test]
    fn last_refinement_checks_double_length_before_recording_history() {
        let scene = add_gaussian_noise(&Array2::ones((64, 64)), 0.1, 31).unwrap();
        let frame = blur(&scene, &motion_linear(11.0, 0.0).unwrap()).unwrap();
        let (values, dims) = to_buffer(&frame).unwrap();
        let spectrum = ObservedSpectrum::new(&[&values], dims).unwrap().unwrap();
        // Start the refinement at the half-length local optimum. A single
        // tiny coordinate step cannot reach the other spectral zeros.
        let config = BlindParametric::new()
            .iterations(1)
            .initial_step_scale(0.001)
            .min_step_scale(0.0001);
        let search = Search {
            spectrum: &spectrum,
            psf_dims: (15, 15),
            constraints: &config.psf_constraints,
        };
        let half = ParametricPsf::MotionLinear {
            length: 5.5,
            angle_deg: 0.0,
        };
        let mut candidate = search
            .score(half, half.realize(search.psf_dims).unwrap(), None)
            .unwrap();
        let previous = candidate.psf.clone();
        let report = search.refine(&mut candidate, &config).unwrap();
        let ParametricPsf::MotionLinear { length, .. } = candidate.model else {
            unreachable!()
        };
        assert!((length - 11.0).abs() < 1.0, "{length}");
        let change = relative_change(
            samples(&candidate.psf).unwrap(),
            samples(&previous).unwrap(),
        )
        .unwrap();
        assert_eq!(report.psf_update_history, [change as f32]);
        assert_eq!(report.objective_history, [candidate.fit.score as f32]);
    }
}
