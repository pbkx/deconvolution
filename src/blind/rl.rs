use image::DynamicImage;
use ndarray::Array2;

use crate::legacy::convert::{dynamic_luma_to_array2, rebuild_luma_dynamic_like};
use crate::legacy::projections::project_nonnegative_2d;
use crate::legacy::stopping::{StopCriteria, check_stop};
use crate::legacy::validate::finite_real_2d;
use crate::psf::constraints::apply_constraints;
use crate::psf::support::{flip, validate};
use crate::psf::{Kernel2D, PsfConstraint};
use crate::simulate::blur::blur;
use crate::{Error, Result, StopReason};

use super::{BlindOutput, BlindReport};

#[derive(Debug, Clone, PartialEq)]
/// Configuration for blind Richardson-Lucy deconvolution.
///
/// The solver alternates image and PSF updates and applies configured
/// [`PsfConstraint`] values after PSF updates.
pub struct BlindRichardsonLucy {
    iterations: usize,
    relative_update_tolerance: Option<f32>,
    filter_epsilon: f32,
    psf_constraints: Vec<PsfConstraint>,
    collect_history: bool,
}

impl Default for BlindRichardsonLucy {
    fn default() -> Self {
        Self {
            iterations: 30,
            relative_update_tolerance: None,
            filter_epsilon: 1e-6,
            psf_constraints: vec![PsfConstraint::Nonnegative, PsfConstraint::NormalizeSum],
            collect_history: true,
        }
    }
}

impl BlindRichardsonLucy {
    /// Create a blind Richardson-Lucy config with nonnegative normalized PSF constraints.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum alternating image/PSF iteration count.
    pub fn iterations(mut self, value: usize) -> Self {
        self.iterations = value;
        self
    }

    /// Set the relative update stopping tolerance.
    ///
    /// `None` disables this stopping criterion.
    pub fn relative_update_tolerance(mut self, value: Option<f32>) -> Self {
        self.relative_update_tolerance = value;
        self
    }

    /// Set the positive denominator floor used in multiplicative updates.
    pub fn filter_epsilon(mut self, value: f32) -> Self {
        self.filter_epsilon = value;
        self
    }

    /// Replace the PSF constraints applied after each PSF update.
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

    /// Enable or disable objective and update histories in [`BlindReport`].
    pub fn collect_history(mut self, value: bool) -> Self {
        self.collect_history = value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BlindPoissonEm {
    pub(crate) iterations: usize,
    pub(crate) relative_update_tolerance: Option<f32>,
    pub(crate) filter_epsilon: f32,
    pub(crate) psf_constraints: Vec<PsfConstraint>,
    pub(crate) collect_history: bool,
}

impl BlindPoissonEm {
    fn from_richardson_lucy(config: &BlindRichardsonLucy) -> Self {
        Self {
            iterations: config.iterations,
            relative_update_tolerance: config.relative_update_tolerance,
            filter_epsilon: config.filter_epsilon,
            psf_constraints: config.psf_constraints.clone(),
            collect_history: config.collect_history,
        }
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
    validate_config(config)?;
    let poisson = BlindPoissonEm::from_richardson_lucy(config);
    restore_poisson_em_dynamic(image, initial_psf, &poisson)
}

pub(crate) fn richardson_lucy_array2_with(
    image: &Array2<f32>,
    initial_psf: &Kernel2D,
    config: &BlindRichardsonLucy,
) -> Result<BlindOutput<Array2<f32>>> {
    validate_config(config)?;
    let poisson = BlindPoissonEm::from_richardson_lucy(config);
    restore_poisson_em_array2(image, initial_psf, &poisson)
}

pub(crate) fn restore_poisson_em_dynamic(
    image: &DynamicImage,
    initial_psf: &Kernel2D,
    config: &BlindPoissonEm,
) -> Result<BlindOutput<DynamicImage>> {
    let observed = dynamic_luma_to_array2(image)?;
    let output = restore_poisson_em_array2(&observed, initial_psf, config)?;
    let restored = rebuild_luma_dynamic_like(image, &output.image)?;
    Ok(BlindOutput {
        image: restored,
        psf: output.psf,
        report: output.report,
    })
}

pub(crate) fn restore_poisson_em_array2(
    image: &Array2<f32>,
    initial_psf: &Kernel2D,
    config: &BlindPoissonEm,
) -> Result<BlindOutput<Array2<f32>>> {
    validate(initial_psf)?;
    validate_blind_poisson_em_config(config)?;

    let mut observed = image.as_standard_layout().to_owned();
    observed = project_nonnegative_2d(&observed)?;
    finite_real_2d(&observed)?;

    let mut image_estimate = observed.to_owned();
    let mut psf_estimate = initialize_psf(initial_psf, observed.dim(), &config.psf_constraints)?;
    let criteria = StopCriteria {
        max_iterations: config.iterations,
        relative_update_tol: config.relative_update_tolerance,
        objective_plateau_window: 0,
        objective_plateau_tol: 0.0,
        divergence_factor: f32::MAX,
    };

    let mut objective_history = Vec::with_capacity(config.iterations);
    let mut image_update_history = Vec::with_capacity(config.iterations);
    let mut psf_update_history = Vec::with_capacity(config.iterations);
    let mut stop_reason = StopReason::MaxIterations;

    for iteration in 0..config.iterations {
        let predicted_for_image = blur(&image_estimate, &psf_estimate)?;
        let ratio_for_image =
            multiplicative_ratio(&observed, &predicted_for_image, config.filter_epsilon)?;
        let psf_flipped = flip(&psf_estimate)?;
        let image_correction = blur(&ratio_for_image, &psf_flipped)?;
        let mut next_image = elementwise_mul(&image_estimate, &image_correction)?;
        next_image = project_nonnegative_2d(&next_image)?;

        let predicted_for_psf = blur(&next_image, &psf_estimate)?;
        let ratio_for_psf =
            multiplicative_ratio(&observed, &predicted_for_psf, config.filter_epsilon)?;
        let psf_correction =
            psf_update_correction(&ratio_for_psf, &next_image, psf_estimate.dims())?;
        let mut next_psf = update_psf(&psf_estimate, &psf_correction, config.filter_epsilon)?;
        next_psf = apply_constraints(&next_psf, &config.psf_constraints)?;

        let predicted = blur(&next_image, &next_psf)?;
        let objective = poisson_objective(&observed, &predicted, config.filter_epsilon)?;
        let image_update = relative_update_norm(&next_image, &image_estimate)?;
        let psf_update = relative_update_norm(next_psf.as_array(), psf_estimate.as_array())?;
        let combined_update = image_update.max(psf_update);

        objective_history.push(objective);
        image_update_history.push(image_update);
        psf_update_history.push(psf_update);

        image_estimate = next_image;
        psf_estimate = next_psf;

        if let Some(reason) = check_stop(
            &criteria,
            iteration + 1,
            Some(combined_update),
            &objective_history,
        )? {
            stop_reason = reason;
            break;
        }
    }

    let mut report = BlindReport {
        iterations: objective_history.len(),
        stop_reason,
        objective_history,
        image_update_history,
        psf_update_history,
    };
    if !config.collect_history {
        report.objective_history.clear();
        report.image_update_history.clear();
        report.psf_update_history.clear();
    }

    Ok(BlindOutput {
        image: image_estimate,
        psf: psf_estimate,
        report,
    })
}

fn initialize_psf(
    initial_psf: &Kernel2D,
    image_dims: (usize, usize),
    constraints: &[PsfConstraint],
) -> Result<Kernel2D> {
    let (image_h, image_w) = image_dims;
    let (psf_h, psf_w) = initial_psf.dims();
    if psf_h > image_h || psf_w > image_w {
        return Err(Error::DimensionMismatch);
    }

    let mut psf = initial_psf.normalized()?;
    psf = apply_constraints(&psf, constraints)?;
    validate(&psf)?;
    Ok(psf)
}

fn multiplicative_ratio(
    observed: &Array2<f32>,
    predicted: &Array2<f32>,
    epsilon: f32,
) -> Result<Array2<f32>> {
    if observed.dim() != predicted.dim() {
        return Err(Error::DimensionMismatch);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::InvalidParameter);
    }

    let (height, width) = observed.dim();
    let mut ratio = Array2::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            let denominator = predicted[[y, x]].max(epsilon);
            let value = observed[[y, x]] / denominator;
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            ratio[[y, x]] = value;
        }
    }

    Ok(ratio)
}

fn psf_update_correction(
    ratio: &Array2<f32>,
    image: &Array2<f32>,
    psf_dims: (usize, usize),
) -> Result<Array2<f32>> {
    if ratio.dim() != image.dim() {
        return Err(Error::DimensionMismatch);
    }
    finite_real_2d(ratio)?;
    finite_real_2d(image)?;

    let (psf_h, psf_w) = psf_dims;
    if psf_h == 0 || psf_w == 0 {
        return Err(Error::InvalidParameter);
    }

    let (height, width) = ratio.dim();
    if psf_h > height || psf_w > width {
        return Err(Error::DimensionMismatch);
    }

    let center_y = to_i64(psf_h / 2)?;
    let center_x = to_i64(psf_w / 2)?;
    let mut correction = Array2::zeros((psf_h, psf_w));
    for ky in 0..psf_h {
        let ky_i64 = to_i64(ky)?;
        for kx in 0..psf_w {
            let kx_i64 = to_i64(kx)?;
            let mut acc = 0.0_f32;
            for y in 0..height {
                let y_i64 = to_i64(y)?;
                let iy = wrap_index(y_i64 - ky_i64 + center_y, height)?;
                for x in 0..width {
                    let x_i64 = to_i64(x)?;
                    let ix = wrap_index(x_i64 - kx_i64 + center_x, width)?;
                    acc += ratio[[y, x]] * image[[iy, ix]];
                }
            }
            if !acc.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            correction[[ky, kx]] = acc.max(0.0);
        }
    }

    Ok(correction)
}

fn update_psf(current: &Kernel2D, correction: &Array2<f32>, epsilon: f32) -> Result<Kernel2D> {
    if current.dims() != correction.dim() {
        return Err(Error::DimensionMismatch);
    }

    let (height, width) = correction.dim();
    let mut updated = Array2::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            let value = current.as_array()[[y, x]] * correction[[y, x]];
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            updated[[y, x]] = value.max(0.0);
        }
    }

    let sum = updated.sum();
    if !sum.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    if sum <= epsilon {
        return Ok(current.clone());
    }

    Kernel2D::new(updated)
}

fn elementwise_mul(lhs: &Array2<f32>, rhs: &Array2<f32>) -> Result<Array2<f32>> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::DimensionMismatch);
    }

    let (height, width) = lhs.dim();
    let mut output = Array2::zeros((height, width));
    for y in 0..height {
        for x in 0..width {
            let value = lhs[[y, x]] * rhs[[y, x]];
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            output[[y, x]] = value;
        }
    }
    Ok(output)
}

fn poisson_objective(observed: &Array2<f32>, predicted: &Array2<f32>, epsilon: f32) -> Result<f32> {
    if observed.dim() != predicted.dim() {
        return Err(Error::DimensionMismatch);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::InvalidParameter);
    }

    let mut objective = 0.0_f32;
    for ((y, x), value) in observed.indexed_iter() {
        let pred = predicted[[y, x]].max(epsilon);
        let term = pred - *value * pred.ln();
        if !term.is_finite() {
            return Err(Error::NonFiniteInput);
        }
        objective += term;
    }
    if !objective.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(objective)
}

fn relative_update_norm(next: &Array2<f32>, prev: &Array2<f32>) -> Result<f32> {
    if next.dim() != prev.dim() {
        return Err(Error::DimensionMismatch);
    }

    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for ((y, x), value) in next.indexed_iter() {
        let delta = *value - prev[[y, x]];
        num += delta * delta;
        den += prev[[y, x]] * prev[[y, x]];
    }

    let update = num.sqrt() / den.max(1e-12).sqrt();
    if !update.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    Ok(update)
}

fn to_i64(value: usize) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::DimensionMismatch)
}

fn wrap_index(value: i64, size: usize) -> Result<usize> {
    let size_i64 = to_i64(size)?;
    let wrapped = value.rem_euclid(size_i64);
    usize::try_from(wrapped).map_err(|_| Error::DimensionMismatch)
}

pub(crate) fn validate_blind_poisson_em_config(config: &BlindPoissonEm) -> Result<()> {
    if config.iterations == 0 {
        return Err(Error::InvalidParameter);
    }
    if let Some(tol) = config.relative_update_tolerance
        && (!tol.is_finite() || tol < 0.0)
    {
        return Err(Error::InvalidParameter);
    }
    if !config.filter_epsilon.is_finite() || config.filter_epsilon <= 0.0 {
        return Err(Error::InvalidParameter);
    }
    if config.psf_constraints.is_empty() {
        return Err(Error::InvalidParameter);
    }
    Ok(())
}

fn validate_config(config: &BlindRichardsonLucy) -> Result<()> {
    validate_blind_poisson_em_config(&BlindPoissonEm::from_richardson_lucy(config))
}
