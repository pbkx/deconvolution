//! Microscopy PSFs against diffraction theory.

mod common;

use common::scenes::max_error;
use deconvolution::psf::microscopy::{
    BornWolfParams, GibsonLanniParams, RichardsWolfParams, VariableRiGibsonLanniParams, born_wolf,
    gibson_lanni, richards_wolf, variable_ri_gibson_lanni,
};
use deconvolution::{Error, Kernel3D};
use ndarray::Axis;

fn born_wolf_volume(wavelength: f32, aperture: f32) -> Kernel3D {
    born_wolf(
        &BornWolfParams::new()
            .dims((41, 65, 65))
            .wavelength_um(wavelength)
            .numerical_aperture(aperture)
            .refractive_index(1.33)
            .lateral_step_um(0.02)
            .axial_step_um(0.1),
    )
    .unwrap()
}

/// Radius of the first minimum along +x in the focal plane, in pixels.
fn first_dark_ring(psf: &Kernel3D) -> usize {
    let (depth, height, width) = psf.dims();
    let row = |offset: usize| psf.as_array()[[depth / 2, height / 2, width / 2 + offset]];
    (1..width / 2)
        .find(|offset| row(offset + 1) > row(*offset))
        .unwrap()
}

#[test]
fn born_wolf_follows_diffraction_theory() {
    // First Airy zero at 0.61 wavelength / NA.
    let psf = born_wolf_volume(0.5, 0.9);
    assert!((first_dark_ring(&psf) as f32 * 0.02 - 0.61 * 0.5 / 0.9).abs() <= 0.02);
    // Longer wavelengths widen the pattern proportionally.
    let red = born_wolf_volume(0.7, 0.9);
    assert!((first_dark_ring(&red) as f32 * 0.02 - 0.61 * 0.7 / 0.9).abs() <= 0.02);

    // On axis, I(z) / I(0) = (sin(u) / u)^2 with u = pi NA^2 z / (2 n lambda).
    let axis = |slice: usize| psf.as_array()[[slice, 32, 32]] / psf.as_array()[[20, 32, 32]];
    for slice in 0..41 {
        let defocus = (slice as f32 - 20.0) * 0.1;
        let u = std::f32::consts::PI * 0.81 * defocus / (2.0 * 1.33 * 0.5);
        let expected = if u == 0.0 { 1.0 } else { (u.sin() / u).powi(2) };
        assert!((axis(slice) - expected).abs() < 1e-6, "slice {slice}");
    }
}

#[test]
fn gibson_lanni_depth_adds_spherical_aberration() {
    let model = |depth: f32| {
        gibson_lanni(
            &GibsonLanniParams::new()
                .dims((61, 33, 33))
                .numerical_aperture(1.2)
                .immersion_index(1.515)
                .specimen_index(1.33)
                .particle_depth_um(depth)
                .lateral_step_um(0.06)
                .axial_step_um(0.15),
        )
        .unwrap()
    };
    let asymmetry = |psf: &Kernel3D| {
        let data = psf.as_array();
        (0..61)
            .map(|slice| (data[[slice, 16, 16]] - data[[60 - slice, 16, 16]]).abs())
            .sum::<f32>()
            / data.index_axis(Axis(1), 16).index_axis(Axis(1), 16).sum()
    };
    let (shallow, deep) = (model(0.0), model(10.0));
    assert!(asymmetry(&shallow) < 1e-3);
    assert!(asymmetry(&deep) > 0.3);
    // Aberration lowers the peak of a PSF with the same total energy.
    let peak = |psf: &Kernel3D| psf.as_array().iter().copied().fold(0.0, f32::max);
    assert!(peak(&deep) < 0.7 * peak(&shallow));
}

#[test]
fn a_constant_profile_reduces_to_gibson_lanni() {
    let fixed = gibson_lanni(
        &GibsonLanniParams::new()
            .dims((15, 21, 21))
            .specimen_index(1.38)
            .particle_depth_um(4.0),
    )
    .unwrap();
    let varying = variable_ri_gibson_lanni(
        &VariableRiGibsonLanniParams::new()
            .dims((15, 21, 21))
            .refractive_index_start(1.38)
            .refractive_index_end(1.38)
            .particle_depth_um(4.0),
    )
    .unwrap();
    assert_eq!(fixed, varying);
}

#[test]
fn richards_wolf_matches_scalar_theory_at_low_aperture() {
    let vectorial = richards_wolf(
        &RichardsWolfParams::new()
            .dims((9, 41, 41))
            .numerical_aperture(0.2)
            .immersion_index(1.33)
            .specimen_index(1.33)
            .lateral_step_um(0.2)
            .axial_step_um(1.0),
    )
    .unwrap();
    let scalar = born_wolf(
        &BornWolfParams::new()
            .dims((9, 41, 41))
            .numerical_aperture(0.2)
            .refractive_index(1.33)
            .lateral_step_um(0.2)
            .axial_step_um(1.0),
    )
    .unwrap();
    let peak = scalar.as_array().iter().copied().fold(0.0, f32::max);
    assert!(max_error(vectorial.as_array(), scalar.as_array()) < 0.02 * peak);
}

#[test]
fn focal_plane_samples_follow_the_airy_pattern_on_an_even_grid() {
    let psf = born_wolf(
        &BornWolfParams::new()
            .dims((2, 18, 24))
            .wavelength_um(0.5)
            .numerical_aperture(1.0)
            .lateral_step_um(0.125),
    )
    .unwrap();
    let a = psf.as_array();
    let peak = f64::from(a[[1, 9, 12]]);
    for ((y, x), &value) in a.index_axis(Axis(0), 1).indexed_iter() {
        let radius = (y as f64 - 9.0).hypot(x as f64 - 12.0) * 0.125;
        let u = std::f64::consts::TAU * radius / 0.5;
        let airy = if u == 0.0 {
            1.0
        } else {
            (2.0 * libm::j1(u) / u).powi(2)
        };
        assert!((f64::from(value) / peak - airy).abs() < 2e-6, "({y}, {x})");
    }
}

#[test]
fn only_propagating_rays_contribute() {
    let dims = (7, 8, 9);
    let fixed = GibsonLanniParams::new()
        .dims(dims)
        .specimen_index(1.33)
        .particle_depth_um(4.0);
    let varying = VariableRiGibsonLanniParams::new()
        .dims(dims)
        .refractive_index_start(1.45)
        .refractive_index_end(1.33);
    let vector = RichardsWolfParams::new().dims(dims).specimen_index(1.33);
    assert_eq!(
        gibson_lanni(&fixed.numerical_aperture(1.4)).unwrap(),
        gibson_lanni(&fixed.numerical_aperture(1.33)).unwrap()
    );
    assert_eq!(
        variable_ri_gibson_lanni(&varying.numerical_aperture(1.4)).unwrap(),
        variable_ri_gibson_lanni(&varying.numerical_aperture(1.33)).unwrap()
    );
    assert_eq!(
        richards_wolf(&vector.numerical_aperture(1.4)).unwrap(),
        richards_wolf(&vector.numerical_aperture(1.33)).unwrap()
    );

    // The propagating pupil is continuous through zero emitter depth.
    let surface = fixed.particle_depth_um(0.0).numerical_aperture(1.4);
    let expected = gibson_lanni(&surface.numerical_aperture(1.33)).unwrap();
    assert_eq!(gibson_lanni(&surface).unwrap(), expected);
    assert_eq!(
        gibson_lanni(&surface.particle_depth_um(1e-30)).unwrap(),
        expected
    );
    let gradient = varying.numerical_aperture(1.4);
    assert_eq!(
        variable_ri_gibson_lanni(&gradient.particle_depth_um(0.0)).unwrap(),
        expected
    );
    assert_eq!(
        variable_ri_gibson_lanni(&gradient.particle_depth_um(1e-30)).unwrap(),
        expected
    );
}

/// Compare to independent, direct quadrature at the pixel radii. Ratios
/// remove the common normalization over the finite volume.
fn check_samples(psf: &Kernel3D, expected: [f64; 3]) {
    let a = psf.as_array();
    for (point, value) in [[0, 2, 2], [2, 2, 3], [3, 3, 4]].into_iter().zip(expected) {
        let ratio = f64::from(a[point]) / f64::from(a[[2, 2, 2]]);
        assert!(
            (ratio - value).abs() < 3e-6,
            "{point:?}: {ratio} vs {value}"
        );
    }
}

#[test]
fn glass_and_depth_profiles_preserve_the_direction_of_focal_shift() {
    // Reference integrals use the full optical paths of oil, glass and
    // specimen, with s = 1.33 sin(theta) and 1024 Gauss-Legendre nodes.
    let fixed = gibson_lanni(
        &GibsonLanniParams::new()
            .dims((5, 5, 5))
            .numerical_aperture(1.4)
            .coverslip_index(1.51)
            .coverslip_thickness_um(175.0)
            .particle_depth_um(4.0)
            .lateral_step_um(0.08)
            .axial_step_um(0.18),
    )
    .unwrap();
    check_samples(&fixed, [1.7937478161, 0.8782184941, 0.4172690148]);

    let varying = variable_ri_gibson_lanni(
        &VariableRiGibsonLanniParams::new()
            .dims((5, 5, 5))
            .numerical_aperture(1.4)
            .refractive_index_start(1.43)
            .refractive_index_end(1.33)
            .profile_exponent(2.5)
            .particle_depth_um(4.0)
            .lateral_step_um(0.08)
            .axial_step_um(0.18),
    )
    .unwrap();
    check_samples(&varying, [1.9173455533, 0.7929749425, 0.2431538203]);
}

#[test]
fn cancelling_layers_preserve_the_remaining_glass_path() {
    // Equal specimen and design paths cancel at every angle. Even when
    // both dwarf the actual coverslip, its aberration must remain.
    let model = |depth| {
        gibson_lanni(
            &GibsonLanniParams::new()
                .dims((9, 5, 5))
                .numerical_aperture(1.28)
                .coverslip_thickness_um(5.0)
                .design_coverslip_index(1.33)
                .design_coverslip_thickness_um(depth)
                .specimen_index(1.33)
                .particle_depth_um(depth),
        )
        .unwrap()
    };
    assert_eq!(model(1.0), model(1e35));
}

#[test]
fn equal_index_paths_cancel_before_multiplication() {
    // The actual glass and specimen together have the design thickness.
    // Rounding three optical paths separately leaves a spurious residual.
    let kernel = |unit| {
        gibson_lanni(
            &GibsonLanniParams::new()
                .dims((5, 5, 5))
                .coverslip_index(1.33)
                .design_coverslip_index(1.33)
                .specimen_index(1.33)
                .coverslip_thickness_um(2.0 * unit)
                .design_coverslip_thickness_um(3.0 * unit)
                .particle_depth_um(unit),
        )
        .unwrap()
    };
    assert_eq!(kernel(1.0), kernel(2.0_f32.powi(60)));
}

#[test]
fn nearly_equal_indices_preserve_second_order_aberration() {
    // The indices straddle the design value by one f32 step. With equal
    // thicknesses the first-order terms cancel. Reference ratios integrate
    // the second derivative of the path at the design index.
    let low = 1.33_f32;
    let design = low.next_up();
    let depth = 2.0_f32.powi(44);
    let kernel = gibson_lanni(
        &GibsonLanniParams::new()
            .dims((5, 5, 5))
            .numerical_aperture(1.2)
            .specimen_index(low)
            .coverslip_index(design.next_up())
            .design_coverslip_index(design)
            .particle_depth_um(depth)
            .coverslip_thickness_um(depth)
            .design_coverslip_thickness_um(2.0 * depth),
    )
    .unwrap();
    check_samples(&kernel, [1.5808007821, 0.7947479937, 0.2654073150]);
}

#[test]
fn thin_index_transitions_retain_their_optical_path() {
    // Scale depth inversely with the transition's contribution. The bulk
    // matches the immersion index, so both limits retain finite aberration.
    let profile = |start, end, exponent| {
        let psf = variable_ri_gibson_lanni(
            &VariableRiGibsonLanniParams::new()
                .dims((7, 7, 7))
                .refractive_index_start(start)
                .refractive_index_end(end)
                .profile_exponent(exponent)
                .particle_depth_um(1e31),
        )
        .unwrap();
        let data = psf.as_array();
        f64::from(data[[1, 3, 3]]) / f64::from(data[[3, 3, 3]])
    };
    // Small exponents give the index derivative of the matched path.
    // For large exponents integrate the mismatch against du / u, u = t^exponent.
    assert!((profile(1.33, 1.515, 1e-30) - 1.94703643).abs() < 1e-6);
    assert!((profile(1.515, 1.33, 1e30) - 1.74382374).abs() < 1e-6);
}

#[test]
fn sparse_and_dense_grids_agree_at_shared_radii() {
    let params = BornWolfParams::new().lateral_step_um(0.065);
    let small = born_wolf(&params.dims((3, 10, 8))).unwrap();
    let wide = born_wolf(&params.dims((3, 50, 54))).unwrap();
    let a = small.as_array();
    let b = wide.as_array();
    for ((z, y, x), &value) in a.indexed_iter() {
        let relative = f64::from(value) / f64::from(a[[1, 5, 4]]);
        let expected = f64::from(b[[z, y + 20, x + 23]]) / f64::from(b[[1, 25, 27]]);
        assert!((relative - expected).abs() < 1e-7, "({z}, {y}, {x})");
    }
}

#[test]
fn richards_wolf_matches_angular_integrals_at_high_aperture() {
    // Integrate I0, I1 and I2 in theta from 0 to asin(NA / n), independently
    // of the pupil substitution and radial interpolation used by the model.
    let params = RichardsWolfParams::new()
        .dims((5, 5, 5))
        .numerical_aperture(1.4)
        .specimen_index(1.515)
        .lateral_step_um(0.08)
        .axial_step_um(0.18);
    let unpolarized = richards_wolf(&params).unwrap();
    check_samples(&unpolarized, [0.2663957755, 0.7019204441, 0.1392130671]);
    let scalar_term = richards_wolf(&params.polarization_weight(0.0)).unwrap();
    check_samples(&scalar_term, [0.2663957755, 0.6502059442, 0.0803299949]);
    let grazing = richards_wolf(&params.numerical_aperture(1.515_f32.next_down())).unwrap();
    check_samples(&grazing, [0.0744161338, 0.6783866253, 0.1221648146]);
}

#[test]
fn tiny_apertures_retain_defocus_after_removing_the_common_phase() {
    let dims = (7, 5, 5);
    let scalar = born_wolf(
        &BornWolfParams::new()
            .dims(dims)
            .numerical_aperture(1e-9)
            .refractive_index(1.515)
            .lateral_step_um(1e8)
            .axial_step_um(1e18),
    )
    .unwrap();
    let vector = richards_wolf(
        &RichardsWolfParams::new()
            .dims(dims)
            .numerical_aperture(1e-9)
            .lateral_step_um(1e8)
            .axial_step_um(1e18),
    )
    .unwrap();
    let matched = gibson_lanni(
        &GibsonLanniParams::new()
            .dims(dims)
            .numerical_aperture(1e-9)
            .specimen_index(1.515)
            .particle_depth_um(f32::MAX)
            .lateral_step_um(1e8)
            .axial_step_um(1e18),
    )
    .unwrap();
    let peak = scalar.as_array()[[3, 2, 2]];
    assert!(scalar.as_array()[[2, 2, 2]] < 0.5 * peak);
    for psf in [vector, matched] {
        assert!(max_error(scalar.as_array(), psf.as_array()) < 1e-6 * peak);
    }
}

#[test]
fn invalid_or_unresolvable_grids_return_errors() {
    let params = BornWolfParams::new().dims((3, 3, 3));
    for invalid in [
        params.dims((0, 3, 3)),
        params.dims((1, usize::MAX, 3)),
        params.lateral_step_um(0.0),
        params.lateral_step_um(f32::NAN),
        params.lateral_step_um(f32::MAX),
        params.axial_step_um(f32::MAX),
        params.wavelength_um(f32::from_bits(1)),
    ] {
        assert_eq!(born_wolf(&invalid).unwrap_err(), Error::InvalidParameter);
    }
    for invalid in [-1.0, f32::INFINITY, f32::NAN] {
        assert_eq!(
            gibson_lanni(&GibsonLanniParams::new().particle_depth_um(invalid)).unwrap_err(),
            Error::InvalidParameter
        );
        assert_eq!(
            variable_ri_gibson_lanni(
                &VariableRiGibsonLanniParams::new().particle_depth_um(invalid)
            )
            .unwrap_err(),
            Error::InvalidParameter
        );
        assert_eq!(
            richards_wolf(&RichardsWolfParams::new().lateral_step_um(invalid)).unwrap_err(),
            Error::InvalidParameter
        );
    }
    let single = params
        .dims((1, 1, 1))
        .lateral_step_um(f32::MAX)
        .axial_step_um(f32::MAX);
    assert_eq!(born_wolf(&single).unwrap().as_array()[[0, 0, 0]], 1.0);
}
