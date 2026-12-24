//! Direct, stabilized and regularized spectral inversion.

use image::DynamicImage;
use ndarray::{Array, Dimension};
use num_complex::Complex64;

use super::known_psf::is_volume;
use super::spectral_grid::{SpectralFilter, SpectralGrid, SpectralPsf, closed_form_report};
use crate::core::channels::{Output, restore_array, restore_image};
use crate::core::conv::point_lag;
use crate::core::grid::{Dims, dims3};
use crate::core::regularizer::{RegOperator, RegOperator2D, RegOperator3D};
use crate::core::validate::{nonnegative, positive};
use crate::psf::Kernel2D;
use crate::{Boundary, ChannelMode, Error, Padding, RangePolicy, Result};

/// Transfer magnitude that counts as zero, the resolution of `f32` PSF samples.
const NO_TRANSFER: f64 = f32::EPSILON as f64;

#[derive(Debug, Clone, PartialEq)]
/// Configuration shared by naive, stabilized, and truncated inverse filters.
pub struct InverseFilter {
    /// Lower bound on transfer magnitude before inversion.
    stabilization_floor: f32,
    /// Discard frequencies with smaller transfer magnitude.
    truncation_cutoff: f32,
    /// Requested spectral grid size or padding policy.
    padding: Padding,
    /// Extension rule, or an estimate of the missing surroundings.
    boundary: Option<Boundary>,
    /// Clipping applied after restoration.
    range_policy: RangePolicy,
}

impl Default for InverseFilter {
    fn default() -> Self {
        Self {
            stabilization_floor: 1e-3,
            truncation_cutoff: 1e-2,
            padding: Padding::None,
            boundary: None,
            range_policy: RangePolicy::PreserveInput,
        }
    }
}

impl InverseFilter {
    /// Create an inverse-filter config with default floors and no padding.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the minimum transfer magnitude used by stabilized inversion.
    /// Frequencies indistinguishable from zero are discarded.
    pub fn stabilization_floor(mut self, value: f32) -> Self {
        self.stabilization_floor = value;
        self
    }

    /// Set the transfer magnitude cutoff for truncated inversion.
    pub fn truncation_cutoff(mut self, value: f32) -> Self {
        self.truncation_cutoff = value;
        self
    }

    /// Set the FFT padding policy.
    ///
    /// The default is [`Padding::None`]. Plain inversion amplifies any mismatch
    /// between padded samples and the blur model, so padding only helps when the
    /// floor or cutoff is generous.
    pub fn padding(mut self, value: Padding) -> Self {
        self.padding = value;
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

    /// Set output range handling after restoration.
    pub fn range_policy(mut self, value: RangePolicy) -> Self {
        self.range_policy = value;
        self
    }
}

#[derive(Debug, Clone, Copy)]
/// Configuration for inverse filtering with a borrowed regularization operator.
///
/// On the periodic grid, the filter minimizes `||y - A x||^2 + lambda ||L x||^2`
/// for deviations from the image mean, subject to the stabilization floor.
///
/// The regularizer reference must outlive the solver call.
pub struct RegularizedInverseFilter<'a> {
    /// Penalty weight, with a default chosen for the grid and operator.
    lambda: Option<f32>,
    /// Lower bound on transfer magnitude before inversion.
    stabilization_floor: f32,
    /// Requested spectral grid size or padding policy.
    padding: Option<Padding>,
    /// Extension rule, or an estimate of the missing surroundings.
    boundary: Option<Boundary>,
    /// Clipping applied after restoration.
    range_policy: RangePolicy,
    /// Penalty whose squared response enters the denominator.
    regularizer: RegOperator<'a>,
}

impl<'a> Default for RegularizedInverseFilter<'a> {
    fn default() -> Self {
        Self {
            lambda: None,
            stabilization_floor: 1e-3,
            padding: None,
            boundary: None,
            range_policy: RangePolicy::PreserveInput,
            regularizer: RegOperator::Image(RegOperator2D::Laplacian),
        }
    }
}

impl<'a> RegularizedInverseFilter<'a> {
    /// Create a regularized inverse-filter config with Laplacian defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the nonnegative regularization weight.
    ///
    /// The default is `0.1` for images. For volumes it is `0.001`, or `0.003` with an
    /// identity operator.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = Some(value);
        self
    }

    /// Set a positive stabilization floor. Its square bounds the denominator below.
    pub fn stabilization_floor(mut self, value: f32) -> Self {
        self.stabilization_floor = value;
        self
    }

    /// Set the FFT padding policy.
    ///
    /// The default is [`Padding::Same`]. A custom transfer or [`Boundary::Periodic`]
    /// uses [`Padding::None`] by default to preserve the grid period.
    pub fn padding(mut self, value: Padding) -> Self {
        self.padding = Some(value);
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

    /// Set output range handling after restoration.
    pub fn range_policy(mut self, value: RangePolicy) -> Self {
        self.range_policy = value;
        self
    }

    /// Set the borrowed regularization operator.
    ///
    /// The built-in operators also work on volumes, where they include the depth
    /// axis. Use [`Self::regularizer_3d`] for a custom one.
    pub fn regularizer(mut self, value: RegOperator2D<'a>) -> Self {
        self.regularizer = RegOperator::Image(value);
        self
    }

    /// Set the borrowed regularization operator for a volume.
    ///
    /// Built-in penalties also work on images. Custom 3D kernels and transfers
    /// require a volume, even when they contain a single slice.
    pub fn regularizer_3d(mut self, value: RegOperator3D<'a>) -> Self {
        self.regularizer = RegOperator::Volume(value);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Configuration for closed-form Tikhonov inverse filtering.
pub struct TikhonovInverseFilter {
    /// Penalty weight, with a default chosen for the grid and operator.
    lambda: Option<f32>,
    /// Lower bound on transfer magnitude before inversion.
    stabilization_floor: f32,
    /// Requested spectral grid size or padding policy.
    padding: Option<Padding>,
    /// Extension rule, or an estimate of the missing surroundings.
    boundary: Option<Boundary>,
    /// Clipping applied after restoration.
    range_policy: RangePolicy,
}

impl Default for TikhonovInverseFilter {
    fn default() -> Self {
        Self {
            lambda: None,
            stabilization_floor: 1e-3,
            padding: None,
            boundary: None,
            range_policy: RangePolicy::PreserveInput,
        }
    }
}

impl TikhonovInverseFilter {
    /// Create a Tikhonov inverse-filter config with default damping.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the nonnegative Tikhonov weight.
    ///
    /// The default is `0.1` for images and `0.003` for volumes.
    pub fn lambda(mut self, value: f32) -> Self {
        self.lambda = Some(value);
        self
    }

    /// Set a positive stabilization floor. Its square bounds the denominator below.
    pub fn stabilization_floor(mut self, value: f32) -> Self {
        self.stabilization_floor = value;
        self
    }

    /// Set the FFT padding policy.
    ///
    /// The default is [`Padding::Same`], or [`Padding::None`] for [`Boundary::Periodic`].
    pub fn padding(mut self, value: Padding) -> Self {
        self.padding = Some(value);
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

    /// Set output range handling after restoration.
    pub fn range_policy(mut self, value: RangePolicy) -> Self {
        self.range_policy = value;
        self
    }
}

/// Restore an image by direct division in the frequency domain.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding, zero transfer samples, or non-finite restored values.
pub fn naive_inverse_filter(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    naive_inverse_filter_with(image, psf, &InverseFilter::new())
}

/// Restore an image by direct division with explicit inverse-filter settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding, zero transfer samples, or non-finite restored values.
pub fn naive_inverse_filter_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &InverseFilter,
) -> Result<DynamicImage> {
    invert_image(image, psf, config, Mode::Naive)
}

/// Restore an image with stabilized inverse filtering.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding or floors, or non-finite restored values.
pub fn inverse_filter(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    inverse_filter_with(image, psf, &InverseFilter::new())
}

/// Restore an image with stabilized inverse filtering and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding or floors, or non-finite restored values.
pub fn inverse_filter_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &InverseFilter,
) -> Result<DynamicImage> {
    invert_image(image, psf, config, Mode::Stabilized)
}

/// Restore an image with truncated inverse filtering.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding or cutoffs, or non-finite restored values.
pub fn truncated_inverse_filter(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    truncated_inverse_filter_with(image, psf, &InverseFilter::new())
}

/// Restore an image with truncated inverse filtering and explicit settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// padding or cutoffs, or non-finite restored values.
pub fn truncated_inverse_filter_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &InverseFilter,
) -> Result<DynamicImage> {
    invert_image(image, psf, config, Mode::Truncated)
}

/// Restore an image with inverse filtering and a regularization operator.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// regularization settings, invalid padding, or non-finite restored values.
pub fn regularized_inverse_filter(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    regularized_inverse_filter_with(image, psf, &RegularizedInverseFilter::new())
}

/// Restore an image with explicit regularized inverse-filter settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// regularization settings, invalid padding, or non-finite restored values.
pub fn regularized_inverse_filter_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &RegularizedInverseFilter<'_>,
) -> Result<DynamicImage> {
    regularize_image(image, psf, config)
}

/// Restore an image with closed-form Tikhonov inverse filtering.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// Tikhonov settings, invalid padding, or non-finite restored values.
pub fn tikhonov_inverse_filter(image: &DynamicImage, psf: &Kernel2D) -> Result<DynamicImage> {
    tikhonov_inverse_filter_with(image, psf, &TikhonovInverseFilter::new())
}

/// Restore an image with explicit Tikhonov inverse-filter settings.
///
/// # Errors
///
/// Returns an error for invalid PSFs, empty or non-finite image data, invalid
/// Tikhonov settings, invalid padding, or non-finite restored values.
pub fn tikhonov_inverse_filter_with(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &TikhonovInverseFilter,
) -> Result<DynamicImage> {
    regularize_image(image, psf, &config.as_regularized())
}

#[derive(Debug, Clone, Copy)]
/// Treatment of weak frequencies in unregularized inversion.
enum Mode {
    /// Divide directly, failing at transfer zeros.
    Naive,
    /// Limit the gain using the stabilization floor.
    Stabilized,
    /// Discard weak frequencies and stabilize the others.
    Truncated,
}

/// Precomputed filter for one image size.
struct Filter {
    /// Shared transform plan and boundary geometry.
    grid: SpectralGrid,
    /// Response applied to every channel on the grid.
    filter: SpectralFilter,
}

impl InverseFilter {
    /// Prepare the filter once for the whole image.
    fn build(&self, psf: &SpectralPsf<'_>, image: Dims, mode: Mode) -> Result<Filter> {
        positive(self.stabilization_floor)?;
        nonnegative(self.truncation_cutoff)?;
        reject_volume_padding(self.padding)?;
        let grid = SpectralGrid::new(image, psf.dims, self.padding, self.boundary)?;
        let floor = f64::from(self.stabilization_floor);
        let cutoff = f64::from(self.truncation_cutoff);
        let filter = grid.design(psf, |_, transfer| {
            let magnitude = transfer.norm();
            Ok(match mode {
                Mode::Naive if magnitude <= NO_TRANSFER => return Err(Error::ConvergenceFailure),
                Mode::Truncated if magnitude < cutoff => Complex64::default(),
                // A missing frequency has no recoverable amplitude or phase.
                _ if magnitude == 0.0 => Complex64::default(),
                Mode::Stabilized | Mode::Truncated if magnitude <= floor => {
                    invert_with_floor(transfer, floor)
                }
                _ => transfer.inv(),
            })
        })?;
        Ok(Filter { grid, filter })
    }
}

/// Invert `transfer` as if its magnitude were `floor`, keeping its phase.
fn invert_with_floor(transfer: Complex64, floor: f64) -> Complex64 {
    let magnitude = transfer.norm();
    transfer.conj() / (magnitude * floor)
}

impl RegularizedInverseFilter<'_> {
    /// Volumes hold more samples per PSF, so they need a weaker penalty.
    fn default_lambda(&self, image: Dims) -> f32 {
        match (is_volume(image), self.regularizer) {
            (false, _) => 0.1,
            (true, RegOperator::Image(RegOperator2D::Identity))
            | (true, RegOperator::Volume(RegOperator3D::Identity)) => 0.003,
            (true, _) => 0.001,
        }
    }

    /// Prepare the filter once for the whole image.
    fn build(&self, psf: &SpectralPsf<'_>, image: Dims) -> Result<Filter> {
        let lambda = self.lambda.unwrap_or(self.default_lambda(image));
        nonnegative(lambda)?;
        positive(self.stabilization_floor)?;
        let padding = self.padding.unwrap_or(
            if self.regularizer.has_fixed_grid() || self.boundary == Some(Boundary::Periodic) {
                Padding::None
            } else {
                Padding::Same
            },
        );
        let support = if self.padding.is_none() && padding != Padding::None {
            let penalty = if lambda > 0.0 {
                self.regularizer.support()
            } else {
                [1; 3]
            };
            psf.support(image, penalty)
        } else {
            psf.dims
        };
        let grid = SpectralGrid::new(image, support, padding, self.boundary)?;
        let floor = f64::from(self.stabilization_floor).powi(2);
        let lambda = f64::from(lambda);
        let point = point_lag(psf.values, psf.dims, grid.dims);
        if point == Some([0; 3])
            && matches!(
                self.regularizer,
                RegOperator::Image(RegOperator2D::Identity)
                    | RegOperator::Volume(RegOperator3D::Identity)
            )
        {
            let filter = SpectralFilter::identity_blur(lambda.max(floor - 1.0));
            return Ok(Filter { grid, filter });
        }
        let mut penalty = self.regularizer.power(&grid.plan)?;
        let filter = if let Some(lag) = point {
            for p in &mut penalty {
                *p = (lambda * *p).max(floor - 1.0);
            }
            grid.regularized_point(lag, &mut penalty)
        } else {
            grid.design(psf, |index, transfer| {
                let denominator = transfer.norm_sqr() + lambda * penalty[index];
                Ok(transfer.conj() / denominator.max(floor))
            })?
        };
        Ok(Filter { grid, filter })
    }
}

impl TikhonovInverseFilter {
    /// Express Tikhonov damping as an identity penalty.
    pub(crate) fn as_regularized(&self) -> RegularizedInverseFilter<'static> {
        RegularizedInverseFilter {
            lambda: self.lambda,
            stabilization_floor: self.stabilization_floor,
            padding: self.padding,
            boundary: self.boundary,
            range_policy: self.range_policy,
            regularizer: RegOperator::Image(RegOperator2D::Identity),
        }
    }
}

/// A 2D image cannot use explicit depth padding.
fn reject_volume_padding(padding: Padding) -> Result<()> {
    if matches!(padding, Padding::Explicit3(..)) {
        return Err(Error::InvalidParameter);
    }
    Ok(())
}

/// Normalize the PSF and apply the selected direct inversion rule.
fn invert_image(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &InverseFilter,
    mode: Mode,
) -> Result<DynamicImage> {
    let psf = SpectralPsf::new(psf.as_array())?;
    filter_image(image, config.range_policy, |dims| {
        config.build(&psf, dims, mode)
    })
}

/// Check custom operator rank before applying a regularized image filter.
fn regularize_image(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &RegularizedInverseFilter<'_>,
) -> Result<DynamicImage> {
    if let Some(padding) = config.padding {
        reject_volume_padding(padding)?;
    }
    if matches!(
        config.regularizer,
        RegOperator::Volume(RegOperator3D::CustomKernel(_) | RegOperator3D::CustomTransfer(_))
    ) {
        return Err(Error::InvalidParameter);
    }
    let psf = SpectralPsf::new(psf.as_array())?;
    filter_image(image, config.range_policy, |dims| config.build(&psf, dims))
}

/// Apply the image filter's spectral response to a single array or volume.
pub(crate) fn regularized_inverse_array<D: Dimension>(
    image: &Array<f32, D>,
    psf: &Array<f32, D>,
    config: &RegularizedInverseFilter<'_>,
) -> Result<Array<f32, D>> {
    let volume = image.ndim() == 3;
    match config.padding {
        Some(Padding::Explicit2(..)) if volume => return Err(Error::InvalidParameter),
        Some(padding) if !volume => reject_volume_padding(padding)?,
        _ => {}
    }
    // Array rank determines the type of custom data, even for one slice.
    // Built-in penalties use all active axes regardless of their builder.
    match config.regularizer {
        RegOperator::Image(RegOperator2D::CustomKernel(_) | RegOperator2D::CustomTransfer(_))
            if volume =>
        {
            return Err(Error::DimensionMismatch);
        }
        RegOperator::Volume(RegOperator3D::CustomKernel(_) | RegOperator3D::CustomTransfer(_))
            if !volume =>
        {
            return Err(Error::DimensionMismatch);
        }
        _ => {}
    }
    let psf = SpectralPsf::new(psf)?;
    let filter = config.build(&psf, dims3(image.shape())?)?;
    let output = Output::new(ChannelMode::Independent, config.range_policy);
    let (restored, _) = restore_array(image, output, |channel| {
        let values = filter.grid.filter(channel.values, &filter.filter)?;
        Ok((values, closed_form_report()))
    })?;
    Ok(restored)
}

/// Share a single transform plan and response between color channels.
fn filter_image(
    image: &DynamicImage,
    range_policy: RangePolicy,
    build: impl Fn(Dims) -> Result<Filter>,
) -> Result<DynamicImage> {
    let height = usize::try_from(image.height()).map_err(|_| Error::DimensionMismatch)?;
    let width = usize::try_from(image.width()).map_err(|_| Error::DimensionMismatch)?;
    let filter = build([1, height, width])?;
    let output = Output::new(ChannelMode::Independent, range_policy);
    let (restored, _) = restore_image(image, output, |channel| {
        let values = filter.grid.filter(channel.values, &filter.filter)?;
        Ok((values, closed_form_report()))
    })?;
    Ok(restored)
}

#[cfg(test)]
mod tests {
    use ndarray::{Array3, array};
    use num_complex::Complex32;

    use super::{RegOperator3D, RegularizedInverseFilter, SpectralPsf};
    use crate::{Kernel3D, Padding, Transfer3D};

    #[test]
    fn volume_penalties_include_the_axial_frequency() {
        let dims = [4, 1, 1];
        let delta = array![[[1.0]]];
        let psf = SpectralPsf::new(&delta).unwrap();
        let difference = Kernel3D::new(array![[[1.0]], [[-1.0]]]).unwrap();
        let transfer = Transfer3D::new(Array3::from_elem(dims, Complex32::new(2.0, 0.0))).unwrap();

        // Alternating slices contain only DC and the axial Nyquist frequency.
        for (operator, power) in [
            (RegOperator3D::Identity, 1.0),
            (RegOperator3D::Gradient, 4.0),
            (RegOperator3D::Laplacian, 16.0),
            (RegOperator3D::CustomKernel(&difference), 4.0),
            (RegOperator3D::CustomTransfer(&transfer), 4.0),
        ] {
            let config = RegularizedInverseFilter::new()
                .regularizer_3d(operator)
                .lambda(0.25)
                .padding(Padding::None);
            let filter = config.build(&psf, dims).unwrap();
            let result = filter
                .grid
                .filter(&[1.0, 3.0, 1.0, 3.0], &filter.filter)
                .unwrap();
            let gain = 1.0_f64 / (1.0 + 0.25 * power);
            for (sample, sign) in result.iter().zip([-1.0, 1.0, -1.0, 1.0]) {
                assert!((sample - (2.0 + sign * gain)).abs() < 1e-14);
            }
        }
    }
}
