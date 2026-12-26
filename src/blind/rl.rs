//! Free-form blind Richardson-Lucy restoration.

use image::DynamicImage;
use ndarray::Array2;

use crate::core::conv::Convolution;
use crate::core::convert::{is_integer_gray, read_planar, write_planar};
use crate::core::ops::{compensated_sum, peak, relative_change, sum};
use crate::core::stopping::Limits;
use crate::core::validate::{finite, from_buffer, positive, to_buffer};
use crate::psf::constraints::apply_constraints;
use crate::psf::support::fit_to_dims;
use crate::psf::{Kernel2D, PsfConstraint};
use crate::solvers::poisson::divergence;
use crate::solvers::setup::{UnitPsf, mask_weak_exposure, multiplicative_start, positive_start};
use crate::{Boundary, Error, Result, StopReason};

use super::{BlindOutput, BlindReport};

/// PSF updates per image update.
///
/// The PSF has far fewer unknowns than the image. Letting it settle first keeps
/// the image from absorbing PSF errors.
const PSF_STEPS: usize = 5;

#[derive(Debug, Clone, PartialEq)]
/// Configuration for blind Richardson-Lucy deconvolution.
///
/// Each of the ten default iterations updates the image once and the PSF
/// five times. Both updates divide by the sensitivity to the observed frame.
/// When individual FFT corrections would cost more than the transform, the
/// image update holds samples below `1e-7` of peak sensitivity at their current
/// values. The solver checks sensitivity again after each round of PSF updates.
///
/// The initial PSF must be nonnegative, have positive mass and fit the frame.
/// Negative observations are clipped to zero.
///
/// The problem has many solutions and no image prior selects among them. Results
/// therefore depend on the initial PSF, and too many iterations sharpen noise.
/// A uniform starting PSF can make the result worse. Prefer [`super::parametric`]
/// when the kind of blur is known.
pub struct BlindRichardsonLucy {
    /// Maximum alternating updates.
    iterations: usize,
    /// Tolerance on both relative changes.
    relative_update_tolerance: Option<f32>,
    /// Denominator floor relative to the local count.
    filter_epsilon: f32,
    /// Projection of the initial support and control of PSF gain.
    psf_constraints: Vec<PsfConstraint>,
    /// Frame extension, estimated when omitted.
    boundary: Option<Boundary>,
    /// Whether to compute and store per-iteration diagnostics.
    collect_history: bool,
}

impl Default for BlindRichardsonLucy {
    fn default() -> Self {
        Self {
            iterations: 10,
            relative_update_tolerance: None,
            filter_epsilon: 1e-6,
            psf_constraints: vec![PsfConstraint::Nonnegative, PsfConstraint::NormalizeSum],
            boundary: None,
            collect_history: true,
        }
    }
}

impl BlindRichardsonLucy {
    /// Create a blind Richardson-Lucy config with nonnegative normalized PSF constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum number of alternating updates. Defaults to 10.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self
    }

    /// Stop when both relative update norms are at most this tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set the minimum prediction as a fraction of each observed count.
    ///
    /// Defaults to `1e-6`. Fractions above one use the count itself.
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.filter_epsilon = value;
        self
    }

    /// Replace the PSF constraints. Support masks apply to the starting
    /// kernel and excluded taps stay zero throughout the updates.
    ///
    /// The initial PSF is normalized. Include [`PsfConstraint::NormalizeSum`]
    /// to keep unit gain throughout the run. Otherwise image and PSF
    /// brightness are determined only jointly.
    pub fn psf_constraints(mut self, value: Vec<PsfConstraint>) -> Self {
        self.psf_constraints = value;
        self
    }

    /// Add a 2D support mask before normalization.
    ///
    /// The mask shape must match the PSF shape used by the solver.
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

    /// Enable or disable objective and update histories in [`BlindReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }

    /// Validate iteration limits and multiplicative update settings.
    fn validate(&self) -> Result<()> {
        Limits {
            iterations: self.iterations,
            tolerance: self.relative_update_tolerance,
            collect_history: self.collect_history,
        }
        .validate()?;
        positive(self.filter_epsilon)?;
        if self.psf_constraints.is_empty() {
            return Err(Error::InvalidParameter);
        }
        Ok(())
    }
}

/// Estimate both a restored image and PSF with blind Richardson-Lucy.
///
/// # Errors
///
/// Returns an error for invalid image data, invalid initial PSFs, invalid
/// constraints or support masks, invalid solver parameters, or non-finite updates.
pub fn richardson_lucy(
    image: &DynamicImage,
    initial_psf: &Kernel2D,
) -> Result<BlindOutput<DynamicImage>> {
    richardson_lucy_with(image, initial_psf, &BlindRichardsonLucy::new())
}

/// Estimate both a restored image and PSF with explicit blind RL settings.
///
/// # Errors
///
/// Returns an error for invalid image data, invalid initial PSFs, invalid
/// constraints or support masks, invalid solver parameters, or non-finite updates.
pub fn richardson_lucy_with(
    image: &DynamicImage,
    initial_psf: &Kernel2D,
    config: &BlindRichardsonLucy,
) -> Result<BlindOutput<DynamicImage>> {
    config.validate()?;
    restore_gray(image, |observed| {
        richardson_lucy_array2_with(observed, initial_psf, config)
    })
}

/// Run a blind solver on the gray channel, keeping the original depth and alpha.
pub(super) fn restore_gray(
    image: &DynamicImage,
    solve: impl FnOnce(&Array2<f32>) -> Result<BlindOutput<Array2<f32>>>,
) -> Result<BlindOutput<DynamicImage>> {
    if !is_integer_gray(image) {
        return Err(Error::UnsupportedPixelType);
    }
    let planar = read_planar(image)?;
    let gray = planar.color.into_iter().next().ok_or(Error::EmptyImage)?;
    let observed = Array2::from_shape_vec((planar.height, planar.width), gray)
        .map_err(|_| Error::DimensionMismatch)?;
    let output = solve(&observed)?;
    let (restored, _) = to_buffer(&output.image)?;
    Ok(BlindOutput {
        image: write_planar(image, &[restored])?,
        psf: output.psf,
        report: output.report,
    })
}

/// Alternate one image step with several PSF steps using the same frame geometry.
pub(crate) fn richardson_lucy_array2_with(
    image: &Array2<f32>,
    initial_psf: &Kernel2D,
    config: &BlindRichardsonLucy,
) -> Result<BlindOutput<Array2<f32>>> {
    config.validate()?;
    let (mut observed, dims) = to_buffer(image)?;
    for value in &mut observed {
        *value = value.max(0.0);
    }
    let (height, width) = initial_psf.dims();
    if height > dims[1] || width > dims[2] {
        return Err(Error::DimensionMismatch);
    }
    if initial_psf.as_array().iter().any(|&value| value < 0.0) {
        return Err(Error::InvalidPsf);
    }
    let projected = apply_constraints(initial_psf, &config.psf_constraints)?;
    let mut psf = UnitPsf::new(projected.as_array())?;
    // Zero taps stay zero under every multiplicative update. Keep padding
    // out of both the working grid and the estimated exterior.
    psf.trim_padding()?;
    let mut operator = psf.operator(dims, config.boundary)?;
    let mut taps = psf.values;
    // Multiplicative updates preserve all zeros, including every excluded tap.
    let normalize = config
        .psf_constraints
        .contains(&PsfConstraint::NormalizeSum);
    let epsilon = f64::from(config.filter_epsilon.min(1.0));
    let ones = vec![1.0_f32; observed.len()];
    let mut sensitivity = operator.adjoint_f64(&ones);
    // An initially unreachable count can never influence an active tap.
    // Keep it for the objective, but exclude it from the working scale and
    // every update so it cannot swamp the measurable signal.
    let mut signal = std::borrow::Cow::Borrowed(observed.as_slice());
    for index in operator.unreachable_rows(&sensitivity) {
        signal.to_mut()[index] = 0.0;
    }
    // Preserve positive fractions of faint counts between multiplicative
    // steps. Scaling up by a power of two retains every input bit.
    let maximum = peak(&signal);
    let scale = if maximum > 0.0 && maximum < 1.0 {
        let scale = 2.0_f64.powi(-(f64::from(maximum).log2().floor() as i32));
        for count in signal.to_mut() {
            *count = (f64::from(*count) * scale) as f32;
        }
        scale
    } else {
        1.0
    };
    let mut estimate = multiplicative_start(&signal, &operator, &mut sensitivity, positive_start);
    let mut report = BlindReport::new();
    if peak(&estimate) == 0.0 {
        report.stop_reason = StopReason::RelativeUpdate;
    } else {
        for iteration in 1..=config.iterations {
            if iteration > 1 {
                sensitivity = operator.adjoint_f64(&ones);
                // Ratios can be nonzero only where the signal has a count.
                if operator.costly_backprojection(&sensitivity, &signal) {
                    mask_weak_exposure(&mut sensitivity);
                }
            }
            let next_image = {
                let ratio = ratios(&signal, &operator, &estimate, &taps, normalize, epsilon)?;
                let gain = operator.backproject(&ratio, &sensitivity);
                update(&estimate, &gain, &sensitivity, &ratio, false)?
            };

            let exposure = operator.kernel_sensitivity(&next_image);
            let previous = taps.clone();
            for _ in 0..PSF_STEPS {
                let ratio = ratios(&signal, &operator, &next_image, &taps, normalize, epsilon)?;
                let gain = operator.kernel_adjoint_f64(&next_image, &ratio, |i| taps[i] != 0.0);
                taps = update(&taps, &gain, &exposure, &ratio, normalize)?;
                if peak(&taps) == 0.0 {
                    return Err(Error::InvalidPsf);
                }
                operator.set_kernel(&taps)?;
            }

            let image_update = relative_change(&next_image, &estimate)?;
            let psf_update = relative_change(&taps, &previous)?;
            if config.collect_history {
                let mut predicted = prediction(&operator, &next_image, &taps, normalize)?;
                for (mean, &count) in predicted.iter_mut().zip(&observed) {
                    *mean /= scale;
                    if *mean == 0.0 {
                        *mean = epsilon * f64::from(count);
                    }
                }
                let objective = divergence(&observed, &predicted);
                finite(&[objective])?;
                report.record(objective, image_update, psf_update);
            }
            report.iterations = iteration;
            estimate = next_image;
            if config
                .relative_update_tolerance
                .is_some_and(|tolerance| image_update.max(psf_update) <= f64::from(tolerance))
            {
                report.stop_reason = StopReason::RelativeUpdate;
                break;
            }
        }
    }
    let kernel = Array2::from_shape_vec((psf.dims[1], psf.dims[2]), taps)
        .map_err(|_| Error::DimensionMismatch)?;
    let kernel = if kernel.dim() == (height, width) {
        kernel
    } else {
        fit_to_dims(&kernel, (height, width))?
    };
    let mut restored = operator.frame(estimate);
    if scale != 1.0 {
        for value in &mut restored {
            *value = (f64::from(*value) / scale) as f32;
        }
    }
    Ok(BlindOutput {
        image: from_buffer(image, restored)?,
        psf: Kernel2D::new(kernel)?,
        report,
    })
}

/// Predict in sample units, correcting the rounding of unit-sum taps.
fn prediction(
    operator: &Convolution,
    scene: &[f32],
    taps: &[f32],
    normalize: bool,
) -> Result<Vec<f64>> {
    // Even without an explicit projection, an initially unit-sum kernel
    // can round down by half an ulp. A spurious gain above one would push
    // a constant image at f32::MAX out of range.
    let total = sum(taps);
    let mass = if normalize || (total - 1.0).abs() <= 0.5 * f64::from(f32::EPSILON) {
        total
    } else {
        1.0
    };
    let mut predicted = operator.apply_f64(scene);
    finite(&predicted)?;
    for value in &mut predicted {
        *value = value.max(0.0) / mass;
    }
    for index in operator.empty_rows(taps) {
        predicted[index] = 0.0;
    }
    Ok(predicted)
}

/// Floor each denominator relative to its own observation, as in known-PSF RL.
fn ratios(
    observed: &[f32],
    operator: &Convolution,
    scene: &[f32],
    taps: &[f32],
    normalize: bool,
    epsilon: f64,
) -> Result<Vec<f64>> {
    let mut predicted = prediction(operator, scene, taps, normalize)?;
    for (mean, &count) in predicted.iter_mut().zip(observed) {
        let count = f64::from(count);
        // Empty rows cannot contribute to any active tap. A large ratio
        // there would leak into adjacent samples through FFT roundoff.
        *mean = if *mean > 0.0 {
            count / mean.max(epsilon * count)
        } else {
            0.0
        };
    }
    Ok(predicted)
}

/// Multiply by the gain divided by exposure. An unobserved sample keeps its
/// old value. Normalize PSF updates before narrowing even a single tap.
fn update(
    current: &[f32],
    gain: &[f64],
    exposure: &[f64],
    ratios: &[f64],
    normalize: bool,
) -> Result<Vec<f32>> {
    debug_assert_eq!(current.len(), gain.len());
    debug_assert_eq!(current.len(), exposure.len());
    finite(gain)?;
    finite(exposure)?;
    // The exposure-corrected gain is a weighted average of local ratios.
    // Bound transform roundoff before it can overflow a bright sample.
    let maximum = ratios.iter().copied().fold(0.0, f64::max);
    let values = current
        .iter()
        .zip(gain)
        .zip(exposure)
        .map(|((&x, &g), &s)| {
            if s > 0.0 {
                f64::from(x) * (g / s).clamp(0.0, maximum)
            } else {
                f64::from(x)
            }
        });
    let mass = if normalize {
        let total = compensated_sum(values.clone());
        if !total.is_finite() || total <= 0.0 {
            return Err(Error::InvalidPsf);
        }
        total
    } else {
        1.0
    };
    let next: Vec<_> = values.map(|v| (v / mass) as f32).collect();
    finite(&next)?;
    Ok(next)
}
