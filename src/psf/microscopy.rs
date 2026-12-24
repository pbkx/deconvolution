//! Microscopy PSF models for 3D deconvolution.
//!
//! Use parameter builders such as [`BornWolfParams`] and [`GibsonLanniParams`]
//! to generate normalized `(depth, height, width)` PSFs. The 3D models evaluate
//! their diffraction integrals numerically on the pixel grid you specify, so set
//! `lateral_step_um` and `axial_step_um` to the spacing of your data. They default
//! to 0.1 and 0.2 µm, respectively. All four models use the vacuum wavelength.
//! Each axis measures displacement from the [PSF origin](crate::psf), including
//! even lengths. Normalization gives the entire sampled volume unit sum.
//!
//! Dimensions must be nonempty and fit in memory. Wavelengths, indices,
//! numerical apertures, spacings and coverslip thicknesses must be finite
//! and strictly positive. The generators return [`Error::InvalidParameter`]
//! for invalid parameters, an unrepresentable grid, or a pupil that needs
//! more than 32,768 quadrature nodes. They return [`Error::InvalidPsf`] if
//! there is no energy in the sampled volume.
//!
//! ```
//! use deconvolution::psf::microscopy::{GibsonLanniParams, gibson_lanni};
//!
//! let psf = gibson_lanni(
//!     &GibsonLanniParams::new()
//!         .dims((41, 65, 65))
//!         .wavelength_um(0.52)
//!         .numerical_aperture(1.4)
//!         .immersion_index(1.515)
//!         .specimen_index(1.38)
//!         .particle_depth_um(5.0)
//!         .lateral_step_um(0.065)
//!         .axial_step_um(0.2),
//! )?;
//! assert_eq!(psf.dims(), (41, 65, 65));
//! # Ok::<(), deconvolution::Error>(())
//! ```
//!
//! [`lorentz2d`], [`astigmatic`], and [`double_helix`] are phenomenological
//! shapes with widths in pixels.

use std::f64::consts::TAU;

use ndarray::{Array2, Array3};
use num_complex::Complex64;

use super::{basic, offset, validate_dims_2d, validate_dims_3d};
use crate::core::ops::{Accumulator, compensated_sum};
use crate::core::parallel::for_chunks;
use crate::{Error, Kernel2D, Kernel3D, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
/// Parameters for a scalar Born-Wolf 3D microscopy PSF.
///
/// Dimensions use `(depth, height, width)` order. Optical distances are in
/// micrometers.
pub struct BornWolfParams {
    /// Output shape in (depth, height, width) order.
    dims: (usize, usize, usize),
    /// Vacuum wavelength in micrometers.
    wavelength_um: f32,
    /// Objective numerical aperture.
    numerical_aperture: f32,
    /// Homogeneous medium index.
    refractive_index: f32,
    /// Slice spacing in micrometers.
    axial_step_um: f32,
    /// Object-space pixel spacing in micrometers.
    lateral_step_um: f32,
}

impl Default for BornWolfParams {
    fn default() -> Self {
        Self {
            dims: (33, 33, 33),
            wavelength_um: 0.55,
            numerical_aperture: 1.2,
            refractive_index: 1.33,
            axial_step_um: 0.2,
            lateral_step_um: 0.1,
        }
    }
}

impl BornWolfParams {
    /// Create Born-Wolf parameters with default dimensions and optical values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set output dimensions in `(depth, height, width)` order.
    pub fn dims(mut self, value: (usize, usize, usize)) -> Self {
        self.dims = value;
        self
    }

    /// Set the vacuum emission wavelength in micrometers.
    pub fn wavelength_um(mut self, value: f32) -> Self {
        self.wavelength_um = value;
        self
    }

    /// Set the objective numerical aperture.
    pub fn numerical_aperture(mut self, value: f32) -> Self {
        self.numerical_aperture = value;
        self
    }

    /// Set the sample refractive index.
    pub fn refractive_index(mut self, value: f32) -> Self {
        self.refractive_index = value;
        self
    }

    /// Set lateral sample spacing in micrometers per pixel.
    ///
    /// Use the camera pixel size divided by the magnification. Defaults to 0.1.
    pub fn lateral_step_um(mut self, value: f32) -> Self {
        self.lateral_step_um = value;
        self
    }

    /// Set axial sample spacing in micrometers per z slice. Defaults to 0.2.
    pub fn axial_step_um(mut self, value: f32) -> Self {
        self.axial_step_um = value;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Parameters for a Gibson-Lanni 3D microscopy PSF.
///
/// Dimensions use `(depth, height, width)` order. All distances are in
/// micrometers. By default the emitter is at the coverslip (zero depth).
pub struct GibsonLanniParams {
    /// Output shape in (depth, height, width) order.
    dims: (usize, usize, usize),
    /// Vacuum wavelength in micrometers.
    wavelength_um: f32,
    /// Objective numerical aperture.
    numerical_aperture: f32,
    /// Refractive index of the immersion medium.
    immersion_index: f32,
    /// Refractive index of the specimen.
    specimen_index: f32,
    /// Measured coverslip index.
    coverslip_index: f32,
    /// Nominal coverslip index.
    design_coverslip_index: f32,
    /// Measured coverslip thickness in micrometers.
    coverslip_thickness_um: f32,
    /// Nominal coverslip thickness in micrometers.
    design_coverslip_thickness_um: f32,
    /// Slice spacing in micrometers.
    axial_step_um: f32,
    /// Object-space pixel spacing in micrometers.
    lateral_step_um: f32,
    /// Distance into the specimen in micrometers.
    particle_depth_um: f32,
}

impl Default for GibsonLanniParams {
    fn default() -> Self {
        Self {
            dims: (33, 33, 33),
            wavelength_um: 0.55,
            numerical_aperture: 1.3,
            immersion_index: 1.515,
            specimen_index: 1.33,
            coverslip_index: 1.52,
            design_coverslip_index: 1.52,
            coverslip_thickness_um: 170.0,
            design_coverslip_thickness_um: 170.0,
            axial_step_um: 0.2,
            lateral_step_um: 0.1,
            particle_depth_um: 0.0,
        }
    }
}

impl GibsonLanniParams {
    /// Create Gibson-Lanni parameters with default dimensions and optical values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set output dimensions in `(depth, height, width)` order.
    pub fn dims(mut self, value: (usize, usize, usize)) -> Self {
        self.dims = value;
        self
    }

    /// Set the vacuum emission wavelength in micrometers.
    pub fn wavelength_um(mut self, value: f32) -> Self {
        self.wavelength_um = value;
        self
    }

    /// Set the objective numerical aperture.
    pub fn numerical_aperture(mut self, value: f32) -> Self {
        self.numerical_aperture = value;
        self
    }

    /// Set immersion medium refractive index.
    pub fn immersion_index(mut self, value: f32) -> Self {
        self.immersion_index = value;
        self
    }

    /// Set specimen refractive index.
    pub fn specimen_index(mut self, value: f32) -> Self {
        self.specimen_index = value;
        self
    }

    /// Set actual coverslip refractive index.
    pub fn coverslip_index(mut self, value: f32) -> Self {
        self.coverslip_index = value;
        self
    }

    /// Set design coverslip refractive index.
    pub fn design_coverslip_index(mut self, value: f32) -> Self {
        self.design_coverslip_index = value;
        self
    }

    /// Set actual coverslip thickness in micrometers.
    pub fn coverslip_thickness_um(mut self, value: f32) -> Self {
        self.coverslip_thickness_um = value;
        self
    }

    /// Set design coverslip thickness in micrometers.
    pub fn design_coverslip_thickness_um(mut self, value: f32) -> Self {
        self.design_coverslip_thickness_um = value;
        self
    }

    /// Set the depth of the emitter below the coverslip in micrometers.
    ///
    /// Spherical aberration from the specimen index grows with this depth and
    /// vanishes at `0.0`.
    pub fn particle_depth_um(mut self, value: f32) -> Self {
        self.particle_depth_um = value;
        self
    }

    /// Set lateral sample spacing in micrometers per pixel.
    ///
    /// Use the camera pixel size divided by the magnification. Defaults to 0.1.
    pub fn lateral_step_um(mut self, value: f32) -> Self {
        self.lateral_step_um = value;
        self
    }

    /// Set axial sample spacing in micrometers per z slice. Defaults to 0.2.
    pub fn axial_step_um(mut self, value: f32) -> Self {
        self.axial_step_um = value;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Parameters for a Gibson-Lanni PSF with depth-varying refractive index.
///
/// The refractive index changes from `refractive_index_start` at the coverslip to
/// `refractive_index_end` at the emitter, `particle_depth_um` below it. The
/// default is a linear profile over 5 µm.
pub struct VariableRiGibsonLanniParams {
    /// Output shape in (depth, height, width) order.
    dims: (usize, usize, usize),
    /// Vacuum wavelength in micrometers.
    wavelength_um: f32,
    /// Objective numerical aperture.
    numerical_aperture: f32,
    /// Refractive index of the immersion medium.
    immersion_index: f32,
    /// Specimen index at the coverslip.
    refractive_index_start: f32,
    /// Specimen index at the emitter.
    refractive_index_end: f32,
    /// Power of the fractional depth in the index profile.
    profile_exponent: f32,
    /// Measured coverslip index.
    coverslip_index: f32,
    /// Nominal coverslip index.
    design_coverslip_index: f32,
    /// Measured coverslip thickness in micrometers.
    coverslip_thickness_um: f32,
    /// Nominal coverslip thickness in micrometers.
    design_coverslip_thickness_um: f32,
    /// Slice spacing in micrometers.
    axial_step_um: f32,
    /// Object-space pixel spacing in micrometers.
    lateral_step_um: f32,
    /// Distance into the specimen in micrometers.
    particle_depth_um: f32,
}

impl Default for VariableRiGibsonLanniParams {
    fn default() -> Self {
        Self {
            dims: (33, 33, 33),
            wavelength_um: 0.55,
            numerical_aperture: 1.3,
            immersion_index: 1.515,
            refractive_index_start: 1.33,
            refractive_index_end: 1.40,
            profile_exponent: 1.0,
            coverslip_index: 1.52,
            design_coverslip_index: 1.52,
            coverslip_thickness_um: 170.0,
            design_coverslip_thickness_um: 170.0,
            axial_step_um: 0.2,
            lateral_step_um: 0.1,
            particle_depth_um: 5.0,
        }
    }
}

impl VariableRiGibsonLanniParams {
    /// Create variable-RI Gibson-Lanni parameters with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set output dimensions in `(depth, height, width)` order.
    pub fn dims(mut self, value: (usize, usize, usize)) -> Self {
        self.dims = value;
        self
    }

    /// Set the vacuum emission wavelength in micrometers.
    pub fn wavelength_um(mut self, value: f32) -> Self {
        self.wavelength_um = value;
        self
    }

    /// Set the objective numerical aperture.
    pub fn numerical_aperture(mut self, value: f32) -> Self {
        self.numerical_aperture = value;
        self
    }

    /// Set immersion medium refractive index.
    pub fn immersion_index(mut self, value: f32) -> Self {
        self.immersion_index = value;
        self
    }

    /// Set the specimen index at the coverslip.
    pub fn refractive_index_start(mut self, value: f32) -> Self {
        self.refractive_index_start = value;
        self
    }

    /// Set the specimen index at the emitter.
    pub fn refractive_index_end(mut self, value: f32) -> Self {
        self.refractive_index_end = value;
        self
    }

    /// Set the positive exponent on fractional depth. The default of 1 gives
    /// a linear profile. Larger values concentrate the change near the emitter.
    pub fn profile_exponent(mut self, value: f32) -> Self {
        self.profile_exponent = value;
        self
    }

    /// Set actual coverslip refractive index.
    pub fn coverslip_index(mut self, value: f32) -> Self {
        self.coverslip_index = value;
        self
    }

    /// Set design coverslip refractive index.
    pub fn design_coverslip_index(mut self, value: f32) -> Self {
        self.design_coverslip_index = value;
        self
    }

    /// Set actual coverslip thickness in micrometers.
    pub fn coverslip_thickness_um(mut self, value: f32) -> Self {
        self.coverslip_thickness_um = value;
        self
    }

    /// Set design coverslip thickness in micrometers.
    pub fn design_coverslip_thickness_um(mut self, value: f32) -> Self {
        self.design_coverslip_thickness_um = value;
        self
    }

    /// Set the depth of the emitter below the coverslip in micrometers.
    ///
    /// Spherical aberration from the specimen index grows with this depth and
    /// vanishes at `0.0`.
    pub fn particle_depth_um(mut self, value: f32) -> Self {
        self.particle_depth_um = value;
        self
    }

    /// Set lateral sample spacing in micrometers per pixel.
    ///
    /// Use the camera pixel size divided by the magnification. Defaults to 0.1.
    pub fn lateral_step_um(mut self, value: f32) -> Self {
        self.lateral_step_um = value;
        self
    }

    /// Set axial sample spacing in micrometers per z slice. Defaults to 0.2.
    pub fn axial_step_um(mut self, value: f32) -> Self {
        self.axial_step_um = value;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Parameters for a vectorial Richards-Wolf 3D microscopy PSF.
///
/// Dimensions use `(depth, height, width)` order. Optical distances are in
/// micrometers.
pub struct RichardsWolfParams {
    /// Output shape in (depth, height, width) order.
    dims: (usize, usize, usize),
    /// Vacuum wavelength in micrometers.
    wavelength_um: f32,
    /// Objective numerical aperture.
    numerical_aperture: f32,
    /// Refractive index of the immersion medium.
    immersion_index: f32,
    /// Refractive index of the specimen.
    specimen_index: f32,
    /// Relative intensity of the off-axis polarization terms.
    polarization_weight: f32,
    /// Slice spacing in micrometers.
    axial_step_um: f32,
    /// Object-space pixel spacing in micrometers.
    lateral_step_um: f32,
}

impl Default for RichardsWolfParams {
    fn default() -> Self {
        Self {
            dims: (33, 33, 33),
            wavelength_um: 0.55,
            numerical_aperture: 1.3,
            immersion_index: 1.515,
            specimen_index: 1.33,
            polarization_weight: 1.0,
            axial_step_um: 0.2,
            lateral_step_um: 0.1,
        }
    }
}

impl RichardsWolfParams {
    /// Create Richards-Wolf parameters with default dimensions and optical values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set output dimensions in `(depth, height, width)` order.
    pub fn dims(mut self, value: (usize, usize, usize)) -> Self {
        self.dims = value;
        self
    }

    /// Set the vacuum emission wavelength in micrometers.
    pub fn wavelength_um(mut self, value: f32) -> Self {
        self.wavelength_um = value;
        self
    }

    /// Set the objective numerical aperture.
    pub fn numerical_aperture(mut self, value: f32) -> Self {
        self.numerical_aperture = value;
        self
    }

    /// Set immersion medium refractive index.
    pub fn immersion_index(mut self, value: f32) -> Self {
        self.immersion_index = value;
        self
    }

    /// Set specimen refractive index.
    ///
    /// This limits the propagating pupil. The vector field is evaluated in
    /// the immersion medium. Use [`gibson_lanni`] for depth-dependent aberration.
    pub fn specimen_index(mut self, value: f32) -> Self {
        self.specimen_index = value;
        self
    }

    /// Set the weight of the off-axis polarization terms in `[0, 1]`.
    ///
    /// `1.0`, the default, is the physical intensity for unpolarized light.
    pub fn polarization_weight(mut self, value: f32) -> Self {
        self.polarization_weight = value;
        self
    }

    /// Set lateral sample spacing in micrometers per pixel.
    ///
    /// Use the camera pixel size divided by the magnification. Defaults to 0.1.
    pub fn lateral_step_um(mut self, value: f32) -> Self {
        self.lateral_step_um = value;
        self
    }

    /// Set axial sample spacing in micrometers per z slice. Defaults to 0.2.
    pub fn axial_step_um(mut self, value: f32) -> Self {
        self.axial_step_um = value;
        self
    }
}

/// Generate a normalized scalar Born-Wolf 3D PSF.
///
/// For vacuum wavenumber `k = 2π / wavelength`, radial distance `r` and defocus
/// `z`, the field is the integral of
/// `J0(k NA r p) exp(-i k z NA² p² / (2 n)) p dp` over `0 ≤ p ≤ 1`.
/// Its squared magnitude reduces to the Airy pattern in focus.
///
/// # Errors
///
/// Returns an error for invalid [sampling or optics](crate::psf::microscopy), or if the
/// numerical aperture reaches or exceeds the refractive index.
pub fn born_wolf(params: &BornWolfParams) -> Result<Kernel3D> {
    let grid = Sampling::new(
        params.dims,
        (params.lateral_step_um, params.axial_step_um),
        params.wavelength_um,
        params.numerical_aperture,
        params.refractive_index,
        params.numerical_aperture,
    )?;
    let index = f64::from(params.refractive_index);
    grid.scalar(|s| (0.0, -s * s / (2.0 * index)))
}

/// Generate a normalized Gibson-Lanni 3D PSF.
///
/// The scalar diffraction integral uses the optical path difference of Gibson
/// and Lanni (1992) for the emitter depth and actual and design coverslips.
/// At the origin, paraxial rays focus at the emitter. Increasing the slice
/// index increases the immersion path. Aberration can shift the peak.
///
/// The specimen and both coverslip indices limit the propagating pupil,
/// including at zero emitter depth. This follows [Li et al., Eq. 2].
///
/// [Li et al., Eq. 2]: https://www.ee.cuhk.edu.hk/~tblu/monsite/pdfs/li1702.pdf#page=3
///
/// # Errors
///
/// Returns an error for invalid [sampling or optics](crate::psf::microscopy), a numerical
/// aperture at or above the immersion index, or a negative or non-finite depth.
pub fn gibson_lanni(params: &GibsonLanniParams) -> Result<Kernel3D> {
    stratified_psf(params, f64::from(params.specimen_index), &[])
}

/// Generate a normalized Gibson-Lanni 3D PSF with depth-varying refractive index.
///
/// At fractional depth `t` from coverslip to emitter the index is
/// `start + (end - start) t^profile_exponent`. The optical path is integrated
/// over that profile. The lower endpoint index limits the specimen pupil,
/// including in the limit of zero depth.
/// Equal endpoints give the [constant-index model](gibson_lanni).
///
/// # Errors
///
/// Returns an error for invalid [sampling or optics](crate::psf::microscopy), a numerical
/// aperture at or above the immersion index, a negative or non-finite depth,
/// or a nonpositive or non-finite profile exponent.
pub fn variable_ri_gibson_lanni(params: &VariableRiGibsonLanniParams) -> Result<Kernel3D> {
    validate_positive(params.refractive_index_start)?;
    validate_positive(params.refractive_index_end)?;
    validate_positive(params.profile_exponent)?;
    let fixed = GibsonLanniParams {
        dims: params.dims,
        wavelength_um: params.wavelength_um,
        numerical_aperture: params.numerical_aperture,
        immersion_index: params.immersion_index,
        specimen_index: params
            .refractive_index_start
            .min(params.refractive_index_end),
        coverslip_index: params.coverslip_index,
        design_coverslip_index: params.design_coverslip_index,
        coverslip_thickness_um: params.coverslip_thickness_um,
        design_coverslip_thickness_um: params.design_coverslip_thickness_um,
        axial_step_um: params.axial_step_um,
        lateral_step_um: params.lateral_step_um,
        particle_depth_um: params.particle_depth_um,
    };
    if params.particle_depth_um == 0.0
        || params.refractive_index_start == params.refractive_index_end
    {
        return gibson_lanni(&fixed);
    }

    // Integrate the departure from the nearly constant endpoint. For
    // steep profiles the change is confined to a thin layer at the emitter.
    // Substitute u = t^exponent there so that even that layer spans [0, 1].
    let start = f64::from(params.refractive_index_start);
    let end = f64::from(params.refractive_index_end);
    let exponent = f64::from(params.profile_exponent);
    let reference = if exponent > 1.0 { start } else { end };
    let mut layers = Vec::with_capacity(128);
    for panel in 0..4 {
        for (v, weight) in gauss_legendre(panel as f64 / 4.0, 0.25) {
            // Cluster the nodes at both interfaces, including grazing rays.
            let half = 0.5 * v.powi(4);
            for u in [half, 1.0 - half] {
                let w = weight * 2.0 * v.powi(3);
                let layer = if exponent > 1.0 {
                    Layer {
                        index: start * (1.0 - u) + end * u,
                        difference: (end - start) * u,
                        weight: w * u.powf(1.0 / exponent) / (exponent * u),
                    }
                } else {
                    // Compute 1 - u^exponent accurately for nearly flat profiles.
                    let log = exponent * u.ln();
                    let fraction = -log.exp_m1();
                    Layer {
                        index: start * fraction + end * log.exp(),
                        difference: (start - end) * fraction,
                        weight: w,
                    }
                };
                layers.push(layer);
            }
        }
    }
    stratified_psf(&fixed, reference, &layers)
}

/// Generate a normalized vectorial Richards-Wolf 3D PSF.
///
/// Evaluates the three diffraction integrals of an aplanatic lens in the
/// immersion medium (Richards and Wolf, 1959). The specimen index limits the
/// propagating aperture. This model omits interface transmission losses and
/// depth-dependent aberration.
///
/// The intensity is `|I0|² + w (2 |I1|² + |I2|²)`. The default
/// [polarization weight](RichardsWolfParams::polarization_weight) of `1`
/// gives unpolarized intensity. Setting it to zero keeps only `I0`.
///
/// # Errors
///
/// Returns an error for invalid [sampling or optics](crate::psf::microscopy), a numerical
/// aperture at or above the immersion index, or a weight outside `[0, 1]`.
pub fn richards_wolf(params: &RichardsWolfParams) -> Result<Kernel3D> {
    validate_positive(params.specimen_index)?;
    if !(0.0..=1.0).contains(&params.polarization_weight) {
        return Err(Error::InvalidParameter);
    }
    let grid = Sampling::new(
        params.dims,
        (params.lateral_step_um, params.axial_step_um),
        params.wavelength_um,
        params.numerical_aperture,
        params.immersion_index,
        params.specimen_index,
    )?;
    let n = f64::from(params.immersion_index);
    let rays = grid.pupil(|s| (0.0, defocus_slope(n, s)))?;
    let mut intensity = grid.empty_intensity()?;
    let weight = f64::from(params.polarization_weight);
    for (order, scale) in [(0, 1.0), (1, 2.0 * weight), (2, weight)] {
        if scale == 0.0 {
            continue;
        }
        // In pupil coordinates sin(theta) d(theta) contributes p dp / cos(theta)
        // up to a common constant. The aplanatic amplitude adds sqrt(cos(theta)).
        grid.add_component(&mut intensity, &rays, order, scale, |s| {
            let sin = s / n;
            let cos = cosine(n, s);
            let factor = match order {
                0 => 1.0 + cos,
                1 => sin,
                _ => sin * sin / (1.0 + cos),
            };
            factor / cos.sqrt()
        })?;
    }
    Kernel3D::new(basic::unit_profile(intensity)?)
}

/// One sample of the depth-dependent specimen index.
struct Layer {
    /// Refractive index at the quadrature node.
    index: f64,
    /// Signed change from the reference endpoint, before adding its index.
    difference: f64,
    /// Fraction of the specimen path, including the change of variable.
    weight: f64,
}

/// Evaluate the optical path of a uniform specimen plus any index variation.
fn stratified_psf(
    params: &GibsonLanniParams,
    reference: f64,
    layers: &[Layer],
) -> Result<Kernel3D> {
    for value in [
        params.specimen_index,
        params.coverslip_index,
        params.design_coverslip_index,
        params.coverslip_thickness_um,
        params.design_coverslip_thickness_um,
    ] {
        validate_positive(value)?;
    }
    if !params.particle_depth_um.is_finite() || params.particle_depth_um < 0.0 {
        return Err(Error::InvalidParameter);
    }
    let limit = params
        .coverslip_index
        .min(params.design_coverslip_index)
        .min(params.specimen_index);
    let grid = Sampling::new(
        params.dims,
        (params.lateral_step_um, params.axial_step_um),
        params.wavelength_um,
        params.numerical_aperture,
        params.immersion_index,
        limit,
    )?;

    let immersion = f64::from(params.immersion_index);
    let depth = f64::from(params.particle_depth_um);
    let glass = f64::from(params.coverslip_index);
    let design = f64::from(params.design_coverslip_index);
    let thickness = f64::from(params.coverslip_thickness_um);
    let nominal = f64::from(params.design_coverslip_thickness_um);
    // A layer close to the design glass can cancel most of its path.
    // Express such layers relative to that glass, combining their lengths
    // before multiplication. Keep index-matched layers relative to the oil.
    let near_design = |n: f64| (n - design).abs() < (n - immersion).abs().min(design);
    let sample_near = near_design(reference);
    let glass_near = near_design(glass);
    let design_length = compensated_sum([
        if sample_near { depth } else { 0.0 },
        if glass_near { thickness } else { 0.0 },
        -nominal,
    ]);

    grid.scalar(|s| {
        let aberration = |n| mismatch(n, immersion, n - immersion, s);
        let design_path = aberration(design);
        let layer_path = |n, near| {
            if near {
                path_difference(n, design, n - design, design_path, s)
            } else {
                aberration(n)
            }
        };
        let base = aberration(reference);
        let correction = compensated_sum(layers.iter().map(|layer| {
            layer.weight * path_difference(layer.index, reference, layer.difference, base, s)
        }));
        let path = compensated_sum([
            depth * layer_path(reference, sample_near),
            depth * correction,
            thickness * layer_path(glass, glass_near),
            design_length * design_path,
        ]);
        (path, defocus_slope(immersion, s))
    })
}

/// Change in aberration from a reference layer to a nearby layer. For
/// aberration M in the immersion medium, M(n) - M(r) equals the mismatch
/// relative to r minus (n - r) M(r) / n.
fn path_difference(n: f64, reference: f64, delta: f64, base: f64, s: f64) -> f64 {
    mismatch(n, reference, delta, s) - delta * base / n
}

/// Direction cosine of a propagating ray with transverse index `s = n sin(theta)`.
fn cosine(n: f64, s: f64) -> f64 {
    ((n - s).max(0.0) * (n + s)).sqrt() / n
}

/// Axial path per micrometer, relative to the on-axis ray. Subtract the
/// constant phase analytically so small apertures retain their defocus.
fn defocus_slope(n: f64, s: f64) -> f64 {
    -s * s / (n * (1.0 + cosine(n, s)))
}

/// Path per micrometer of a layer after refocusing the paraxial rays.
///
/// This is `defocus_slope(n, s) - (reference / n) * defocus_slope(reference, s)`.
/// The argument `delta` is the difference `n - reference` before rounding.
/// Rationalizing the difference of cosines keeps the fourth-order residual
/// even for a small aperture or nearly index-matched media.
fn mismatch(n: f64, reference: f64, delta: f64, s: f64) -> f64 {
    if delta == 0.0 {
        return 0.0;
    }
    let ci = cosine(reference, s);
    // At the critical angle n can round to the reference even though the
    // direction cosine is nonzero. Use the original difference there.
    let c = if reference == s {
        (delta * (n + s)).sqrt() / n
    } else {
        cosine(n, s)
    };
    let difference = (s / reference).powi(2) * (delta / n) * (1.0 + reference / n);
    (s * s / n) * difference / ((c + ci) * (1.0 + c) * (1.0 + ci))
}

/// A 16-point Gauss-Legendre rule on `[start, start + width]`.
fn gauss_legendre(start: f64, width: f64) -> impl Iterator<Item = (f64, f64)> {
    // Positive abscissas and weights on [-1, 1]. Reflect through the midpoint.
    const HALF: [(f64, f64); 8] = [
        (0.09501250983763744, 0.1894506104550685),
        (0.2816035507792589, 0.1826034150449236),
        (0.45801677765722737, 0.16915651939500254),
        (0.6178762444026438, 0.14959598881657673),
        (0.755404408355003, 0.12462897125553387),
        (0.8656312023878318, 0.09515851168249278),
        (0.9445750230732326, 0.06225352393864789),
        (0.9894009349916499, 0.027152459411754095),
    ];
    let half = width / 2.0;
    HALF.into_iter().flat_map(move |(x, w)| {
        [
            (start + half * (1.0 - x), half * w),
            (start + half * (1.0 + x), half * w),
        ]
    })
}

/// One weighted pupil sample shared by all radii and slices.
struct Ray {
    /// Transverse refractive index.
    s: f64,
    /// Radial measure `p dp`, omitting the constant squared aperture.
    weight: f64,
    /// Phase at the nominal focus, in radians.
    phase: f64,
    /// Phase increment per slice, in radians.
    step: f64,
}

/// Reserve the output-dependent workspaces fallibly. Shape checks alone
/// cannot ensure that the host can address an allocation of this size.
fn workspace<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::InvalidParameter)?;
    data.resize(len, T::default());
    Ok(data)
}

/// How to tabulate the radii needed by one image plane.
enum Radii {
    /// A uniform table for interpolation, with an integral number of knots per pixel.
    Uniform {
        /// Number of radial samples per lateral pixel.
        density: f64,
    },
    /// One entry per pixel in the nonnegative quadrant, including the axes.
    Quadrant {
        /// Number of columns in the quadrant.
        width: usize,
    },
}

/// Object-space sampling grid and effective pupil.
struct Sampling {
    /// Output shape in (depth, height, width) order.
    dims: (usize, usize, usize),
    /// Vacuum wavenumber in radians per micrometer.
    k: f64,
    /// Maximum transverse index after truncating the pupil.
    aperture: f64,
    /// Distance between slices in micrometers.
    axial_step: f64,
    /// Object-space lateral pixel size in micrometers.
    pixel: f64,
    /// Layout of the sampled field in each plane.
    radii: Radii,
    /// Length of a radial profile including interpolation support.
    columns: usize,
}

impl Sampling {
    /// Check optical parameters and bound the radial workspace before allocation.
    fn new(
        dims: (usize, usize, usize),
        (lateral_um, axial_um): (f32, f32),
        wavelength_um: f32,
        numerical_aperture: f32,
        index: f32,
        limit: f32,
    ) -> Result<Self> {
        validate_dims_3d(dims)?;
        for value in [
            lateral_um,
            axial_um,
            wavelength_um,
            numerical_aperture,
            index,
        ] {
            validate_positive(value)?;
        }
        if numerical_aperture >= index {
            return Err(Error::InvalidParameter);
        }
        let aperture = f64::from(numerical_aperture.min(limit));
        let wavelength = f64::from(wavelength_um);
        let pixel = f64::from(lateral_um);
        // Use a uniform table for dense images. For narrow or coarsely
        // sampled grids it is cheaper and more accurate to evaluate the
        // actual pixel radii in one quadrant and reflect the results.
        let density = (48.0 * pixel * aperture / wavelength).ceil().max(4.0);
        let farthest = offset(0, dims.1).hypot(offset(0, dims.2));
        let knots = (farthest * density) as usize;
        let width = dims.2 / 2 + 1;
        // Each quadrant dimension is bounded by the validated output shape.
        let quadrant = width * (dims.1 / 2 + 1);
        let (radii, columns) = if knots.saturating_add(4) < quadrant {
            (Radii::Uniform { density }, knots + 4)
        } else {
            (Radii::Quadrant { width }, quadrant)
        };
        Ok(Self {
            dims,
            k: TAU / wavelength,
            aperture,
            axial_step: f64::from(axial_um),
            pixel,
            radii,
            columns,
        })
    }

    /// Physical radius of a tabulated sample in micrometers.
    fn radius(&self, column: usize) -> f64 {
        let pixels = match self.radii {
            Radii::Uniform { density } => column as f64 / density,
            Radii::Quadrant { width } => ((column / width) as f64).hypot((column % width) as f64),
        };
        pixels * self.pixel
    }

    /// Allocate the validated image volume before accumulating any fields.
    fn empty_intensity(&self) -> Result<Array3<f64>> {
        let (depth, height, width) = self.dims;
        let data = workspace(depth * height * width)?;
        Array3::from_shape_vec(self.dims, data).map_err(|_| Error::InvalidParameter)
    }

    /// Integrate a scalar field with unit pupil amplitude.
    fn scalar(&self, path: impl Fn(f64) -> (f64, f64)) -> Result<Kernel3D> {
        let rays = self.pupil(path)?;
        let mut intensity = self.empty_intensity()?;
        self.add_component(&mut intensity, &rays, 0, 1.0, |_| 1.0)?;
        Kernel3D::new(basic::unit_profile(intensity)?)
    }

    /// Resolve the fastest radial and axial oscillations on the output grid.
    /// The path returns the aberration and the change per unit defocus.
    fn pupil(&self, path: impl Fn(f64) -> (f64, f64)) -> Result<Vec<Ray>> {
        // p = 1 - t⁴ resolves grazing rays at the rim. The Jacobian 4t³
        // also regularizes the vector field's inverse square root of cosine.
        let sample = |t: f64| {
            let p = 1.0 - t.powi(4);
            let s = self.aperture * p;
            let (path, slope) = path(s);
            Ray {
                s,
                weight: 4.0 * t.powi(3) * p,
                phase: self.k * path,
                step: self.k * slope * self.axial_step,
            }
        };
        let radius = self.radius(self.columns - 1);
        let defocus = (self.dims.0 / 2) as f64;
        let change = |a: &Ray, b: &Ray| {
            (a.phase - b.phase).abs()
                + defocus * (a.step - b.step).abs()
                + self.k * radius * (a.s - b.s).abs()
        };

        // Subdivide until a 16-point rule spans at most eight radians.
        // Reject unresolved inputs instead of aliasing the phase at a node cap.
        const MAX_NODES: usize = 1 << 15;
        const PANEL_PHASE: f64 = 8.0;
        // The end-to-end change is a lower bound on total variation.
        if change(&sample(0.0), &sample(1.0)) > PANEL_PHASE * (MAX_NODES / 16) as f64 {
            return Err(Error::InvalidParameter);
        }
        let mut rays = Vec::new();
        let mut panels = vec![(0.0, 1.0)];
        while let Some((left, right)) = panels.pop() {
            let width = right - left;
            let mid = left + 0.5 * width;
            let center = sample(mid);
            let variation = change(&sample(left), &center) + change(&center, &sample(right));
            if !variation.is_finite() || mid == left || mid == right || rays.len() >= MAX_NODES {
                return Err(Error::InvalidParameter);
            }
            if width > 0.125 || variation > PANEL_PHASE {
                panels.push((mid, right));
                panels.push((left, mid));
                continue;
            }
            for (t, weight) in gauss_legendre(left, width) {
                let mut ray = sample(t);
                ray.weight *= weight;
                rays.push(ray);
            }
        }
        Ok(rays)
    }

    /// Add one squared field to the volume. Bessel factors depend on radius
    /// alone, so each tile serves all slices without a full radii-by-rays table.
    fn add_component(
        &self,
        intensity: &mut Array3<f64>,
        rays: &[Ray],
        order: i32,
        scale: f64,
        amplitude: impl Fn(f64) -> f64,
    ) -> Result<()> {
        let weights: Vec<_> = rays
            .iter()
            .map(|ray| ray.weight * amplitude(ray.s))
            .collect();
        let nodes = rays.len();
        let (depth, height, width) = self.dims;
        // Without aberration opposite defocus values give conjugate fields.
        // Store just their nonnegative distances, including the unpaired
        // far plane on an even axis. Aberrated stacks retain signed defocus.
        let symmetric = rays.iter().all(|ray| ray.phase == 0.0);
        let planes = if symmetric { depth / 2 + 1 } else { depth };
        let mut field = workspace::<Complex64>(planes * self.columns)?;
        // Bound the temporary Bessel table at 4 MiB.
        let tile = self.columns.min((1 << 19) / nodes);
        let mut table = vec![0.0; tile * nodes];
        for first in (0..self.columns).step_by(tile) {
            let count = tile.min(self.columns - first);
            let factors = &mut table[..count * nodes];
            for_chunks(
                factors,
                nodes,
                || (),
                |(), column, row| {
                    let kr = self.k * self.radius(first + column);
                    for ((value, ray), weight) in row.iter_mut().zip(rays).zip(&weights) {
                        *value = weight * libm::jn(order, kr * ray.s);
                    }
                },
            );
            for_chunks(
                &mut field,
                self.columns,
                || vec![Complex64::default(); nodes],
                |phases, slice, row| {
                    let z = if symmetric {
                        slice as f64
                    } else {
                        offset(slice, depth)
                    };
                    for (phase, ray) in phases.iter_mut().zip(rays) {
                        *phase = Complex64::from_polar(1.0, ray.phase + z * ray.step);
                    }
                    for (value, column) in row[first..].iter_mut().zip(factors.chunks_exact(nodes))
                    {
                        let mut real = Accumulator::default();
                        let mut imag = Accumulator::default();
                        for (factor, phase) in column.iter().zip(phases.iter()) {
                            real.add(factor * phase.re);
                            imag.add(factor * phase.im);
                        }
                        *value = Complex64::new(real.total(), imag.total());
                    }
                },
            );
        }

        for ((z, y, x), value) in intensity.indexed_iter_mut() {
            let dy = y.abs_diff(height / 2);
            let dx = x.abs_diff(width / 2);
            let plane = if symmetric { z.abs_diff(depth / 2) } else { z };
            let row = &field[plane * self.columns..(plane + 1) * self.columns];
            let amplitude = match self.radii {
                Radii::Quadrant { width } => row[dy * width + dx],
                Radii::Uniform { density } => {
                    interpolate(row, (dy as f64).hypot(dx as f64) * density)
                }
            };
            *value += scale * amplitude.norm_sqr();
        }
        Ok(())
    }
}

/// Evaluate a field at a pixel radius using six-point Lagrange interpolation.
/// Squaring after interpolation preserves dark rings and nonnegative intensity.
fn interpolate(row: &[Complex64], position: f64) -> Complex64 {
    let i = position as usize;
    let f = position - i as f64;
    if f == 0.0 {
        return row[i];
    }
    // A noncentral pixel is at least four knots from the origin. The
    // table includes three extra knots beyond the farthest pixel.
    let left = (1.0 - f) * (2.0 - f) * (3.0 - f);
    let right = f * (1.0 + f) * (2.0 + f);
    let low = row[i] * ((1.0 + f) * (2.0 + f)) - row[i - 1] * (0.5 * f * (2.0 + f))
        + row[i - 2] * (0.1 * f * (1.0 + f));
    let high = row[i + 1] * ((2.0 - f) * (3.0 - f)) - row[i + 2] * (0.5 * (1.0 - f) * (3.0 - f))
        + row[i + 3] * (0.1 * (1.0 - f) * (2.0 - f));
    (low * left + high * right) / 12.0
}

/// Generate a normalized 2D Lorentzian PSF.
///
/// `dims` is `(height, width)` and `gamma` is the width parameter in pixels.
///
/// # Errors
///
/// Returns an error when dimensions are empty, `gamma` is not positive and
/// finite, or generated values cannot be normalized.
pub fn lorentz2d(dims: (usize, usize), gamma: f32) -> Result<Kernel2D> {
    validate_dims_2d(dims)?;
    validate_positive(gamma)?;

    let (height, width) = dims;
    let gamma2 = f64::from(gamma).powi(2);
    let profile = Array2::from_shape_fn(dims, |(y, x)| {
        let dx = offset(x, width);
        let dy = offset(y, height);
        1.0 / (1.0 + (dx * dx + dy * dy) / gamma2)
    });
    Kernel2D::new(basic::unit_profile(profile)?)
}

/// Generate a normalized rotated astigmatic Gaussian PSF.
///
/// `sigma_major` and `sigma_minor` are measured in pixels. `angle_deg` rotates
/// the major axis in degrees.
///
/// # Errors
///
/// Returns an error when dimensions are empty, sigmas are not positive and
/// finite, `angle_deg` is non-finite, or generated values cannot be normalized.
pub fn astigmatic(
    dims: (usize, usize),
    sigma_major: f32,
    sigma_minor: f32,
    angle_deg: f32,
) -> Result<Kernel2D> {
    basic::oriented_gaussian(dims, sigma_major, sigma_minor, angle_deg)
}

/// Generate a normalized double-helix 2D PSF.
///
/// `sigma` and `lobe_separation` are measured in pixels. `angle_deg` rotates
/// the lobe axis in degrees.
///
/// # Errors
///
/// Returns an error when dimensions are empty, `sigma` or `lobe_separation` is
/// not positive and finite, `angle_deg` is non-finite, or generated values
/// cannot be normalized.
pub fn double_helix(
    dims: (usize, usize),
    sigma: f32,
    lobe_separation: f32,
    angle_deg: f32,
) -> Result<Kernel2D> {
    validate_dims_2d(dims)?;
    validate_positive(sigma)?;
    validate_positive(lobe_separation)?;
    if !angle_deg.is_finite() {
        return Err(Error::InvalidParameter);
    }

    let (height, width) = dims;
    let (dir_x, dir_y) = basic::direction(angle_deg);
    let half_sep = 0.5 * f64::from(lobe_separation);
    let lobe_dx = half_sep * dir_x;
    let lobe_dy = half_sep * dir_y;
    let sigma2 = f64::from(sigma).powi(2);

    // Measure both lobes relative to the closest sampled point. Factoring
    // the squared-distance differences keeps a large displacement on one
    // axis from erasing the Gaussian profile on the other.
    let nearest = |length, center: f64| {
        center
            .round()
            .clamp(offset(0, length), offset(length - 1, length))
    };
    let x1 = nearest(width, lobe_dx);
    let y1 = nearest(height, lobe_dy);
    let x2 = nearest(width, -lobe_dx);
    let y2 = nearest(height, -lobe_dy);
    let difference =
        |x: f64, reference: f64, center: f64| (x - reference) * (x + reference - 2.0 * center);
    // The nearest points need not be mirror images on even supports.
    let radius_difference = (x1 - x2) * (x1 + x2) + (y1 - y2) * (y1 + y2);
    let bias = radius_difference - 2.0 * ((x1 + x2) * lobe_dx + (y1 + y2) * lobe_dy);
    let profile = Array2::from_shape_fn(dims, |(y, x)| {
        let dx = offset(x, width);
        let dy = offset(y, height);
        let first = difference(dx, x1, lobe_dx) + difference(dy, y1, lobe_dy) + bias.max(0.0);
        let second = difference(dx, x2, -lobe_dx) + difference(dy, y2, -lobe_dy) + (-bias).max(0.0);
        (-0.5 * first / sigma2).exp() + (-0.5 * second / sigma2).exp()
    });
    Kernel2D::new(basic::unit_profile(profile)?)
}

/// Check a strictly positive physical parameter.
fn validate_positive(value: f32) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(Error::InvalidParameter);
    }
    Ok(())
}
