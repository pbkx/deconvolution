//! Glue between solver configurations and image or array inputs.

use image::DynamicImage;
use ndarray::{Array, Dimension};

use crate::core::channels::{Channel, Output, restore_array, restore_image};
use crate::core::conv::Convolution;
use crate::core::grid::{Dims, dims3};
use crate::core::ops::peak;
use crate::solvers::setup::UnitPsf;
use crate::{Boundary, Error, Kernel2D, Result, SolveReport};

/// Solver configuration for restoration with a known PSF.
pub(crate) trait KnownPsf {
    /// Whether the model or its exposure correction requires nonnegative taps.
    const NONNEGATIVE_PSF: bool = false;

    /// Check settings independently of the image dimensions.
    fn validate(&self) -> Result<()>;
    /// Assumed surroundings of the frame, or `None` to estimate them.
    fn boundary(&self) -> Option<Boundary>;
    /// Channel and output policies common to images and arrays.
    fn output(&self) -> Output;

    /// Restore one channel. The PSF is normalized to unit sum.
    ///
    /// The result covers the whole input of `operator`, which may be larger than
    /// the channel.
    fn solve(
        &self,
        channel: Channel<'_>,
        psf: &UnitPsf,
        operator: &Convolution,
    ) -> Result<(Vec<f32>, SolveReport)>;
}

/// Prepare one blur operator and reuse it for every color channel.
pub(crate) fn run_image<C: KnownPsf>(
    image: &DynamicImage,
    psf: &Kernel2D,
    config: &C,
) -> Result<(DynamicImage, SolveReport)> {
    config.validate()?;
    let psf = unit_psf::<C, _>(psf.as_array())?;
    let height = usize::try_from(image.height()).map_err(|_| Error::DimensionMismatch)?;
    let width = usize::try_from(image.width()).map_err(|_| Error::DimensionMismatch)?;
    let operator = psf.operator([1, height, width], config.boundary())?;
    restore_image(image, config.output(), |channel| {
        let (scene, report) = config.solve(channel, &psf, &operator)?;
        Ok((operator.frame(scene), report))
    })
}

/// Prepare the same solver for one array of spatial samples.
pub(crate) fn run_array<C: KnownPsf, D: Dimension>(
    image: &Array<f32, D>,
    psf: &Array<f32, D>,
    config: &C,
) -> Result<(Array<f32, D>, SolveReport)> {
    config.validate()?;
    let psf = unit_psf::<C, D>(psf)?;
    let operator = psf.operator(dims3(image.shape())?, config.boundary())?;
    restore_array(image, config.output(), |channel| {
        let (scene, report) = config.solve(channel, &psf, &operator)?;
        Ok((operator.frame(scene), report))
    })
}

/// Check the original signs before normalization can erase a weak negative tap.
fn unit_psf<C: KnownPsf, D: Dimension>(psf: &Array<f32, D>) -> Result<UnitPsf> {
    if C::NONNEGATIVE_PSF && psf.iter().any(|&v| v < 0.0) {
        return Err(Error::InvalidPsf);
    }
    let mut kernel = UnitPsf::new(psf)?;
    // Empty planes must not enlarge the scene over which penalties act.
    kernel.trim_padding()?;
    Ok(kernel)
}

/// Whether samples have neighbors along the optical axis.
pub(crate) fn is_volume(dims: Dims) -> bool {
    dims[0] > 1
}

/// White level of integer images, or the peak magnitude of floating-point data.
pub(crate) fn intensity_scale(channel: Channel<'_>) -> f32 {
    channel.sample_max.unwrap_or_else(|| peak(channel.values))
}
