//! Checks that blind solvers find the true blur.

mod common;

use common::scenes::{centroid, luma8, photo, photograph};
use deconvolution::blind::{
    self, BlindMaximumLikelihood, BlindParametric, BlindRichardsonLucy, ParametricPsf,
    estimate_parametric_psf,
};
use deconvolution::psf::basic::{defocus, gaussian2d, motion_linear};
use deconvolution::psf::{Kernel2D, PsfConstraint};
use deconvolution::simulate::blur::blur_with;
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::{Boundary, Error, StopReason, iterative, nd};
use ndarray::{Array2, array};

#[test]
fn blind_solvers_run_every_iteration_on_integer_images() {
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    let blurred = blur_with(&photo(64, 1), &psf, Boundary::Reflect).unwrap();
    let config = BlindRichardsonLucy::new().iterations(8);
    let output = blind::richardson_lucy_with(&luma8(&blurred), &psf, &config).unwrap();
    assert_eq!(output.report.iterations, 8);
}

#[test]
fn blind_restoration_with_an_even_psf_does_not_drift() {
    let mut sharp = Array2::from_elem((41, 41), 0.02_f32);
    for ((y, x), value) in sharp.indexed_iter_mut() {
        if (y as f32 - 20.0).hypot(x as f32 - 20.0) < 5.0 {
            *value = 1.0;
        }
    }
    let psf = gaussian2d((8, 8), 1.5).unwrap();
    let image = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    let config = BlindRichardsonLucy::new().iterations(15);
    let output = nd::blind::richardson_lucy_with(&image, psf.as_array(), &config).unwrap();
    let peak = output.image.mapv(|value| (value - 0.1).max(0.0));
    let (cy, cx) = centroid(peak.view());
    assert!((cy - 20.0).abs() < 0.25 && (cx - 20.0).abs() < 0.25);
    assert!((output.psf.sum() - 1.0).abs() < 1e-5);
}

#[test]
fn parametric_search_recovers_the_true_blur() {
    let sharp = photo(128, 14);
    let config = BlindParametric::new();
    let estimate = |psf: &Kernel2D, start: ParametricPsf| {
        let blurred = blur_with(&sharp, psf, Boundary::Reflect).unwrap();
        let noisy = add_gaussian_noise(&blurred, 0.004, 31).unwrap();
        let estimate = estimate_parametric_psf(&noisy, start, (25, 25), &config).unwrap();
        assert!((estimate.noise_sigma - 0.004).abs() < 0.001);
        let report = &estimate.report;
        assert_eq!(report.objective_history.len(), report.iterations);
        assert!(report.objective_history.windows(2).all(|v| v[1] <= v[0]));
        assert_eq!(report.psf_update_history.len(), report.iterations);
        assert_eq!(report.image_update_history, vec![0.; report.iterations]);
        estimate.model
    };

    let psf = gaussian2d((25, 25), 2.0).unwrap();
    // Starting at the truth must not drift toward "no blur".
    for start in [0.8, 2.0, 4.0] {
        match estimate(&psf, ParametricPsf::Gaussian { sigma: start }) {
            ParametricPsf::Gaussian { sigma } => {
                assert!((sigma - 2.0).abs() < 0.2, "from {start}: {sigma}");
            }
            other => panic!("unexpected model {other:?}"),
        }
    }

    let psf = motion_linear(11.0, 30.0).unwrap();
    let start = ParametricPsf::MotionLinear {
        length: 5.0,
        angle_deg: 100.0,
    };
    match estimate(&psf, start) {
        ParametricPsf::MotionLinear { length, angle_deg } => {
            let turn = (angle_deg - 30.0).rem_euclid(180.0);
            assert!((length - 11.0).abs() < 1.0, "length {length}");
            assert!(turn.min(180.0 - turn) < 5.0, "angle {angle_deg}");
        }
        other => panic!("unexpected model {other:?}"),
    }
}

#[test]
fn long_motion_is_found_in_nearly_clean_images() {
    // A coarse angle grid can favor a short line on a nearly clean image.
    let scene = photo(240, 14);
    let config = BlindParametric::new();
    let start = ParametricPsf::MotionLinear {
        length: 5.0,
        angle_deg: 0.0,
    };
    for (length, angle, seed) in [(18.0, -9.1, 38), (21.0, 12.3, 40), (15.0, -30.5, 36)] {
        let psf = motion_linear(length, angle).unwrap();
        let (_, blurred) = photograph(&scene, &psf, 20);
        let noisy = add_gaussian_noise(&blurred, 0.0015, seed).unwrap();
        let estimate = estimate_parametric_psf(&noisy, start, (31, 31), &config).unwrap();
        let ParametricPsf::MotionLinear {
            length: found,
            angle_deg,
        } = estimate.model
        else {
            panic!("unexpected model")
        };
        let turn = (angle_deg - angle).rem_euclid(180.0);
        assert!((found - length).abs() < 1.5, "length {found} for {length}");
        assert!(
            turn.min(180.0 - turn) < 4.0,
            "angle {angle_deg} for {angle}"
        );
        // The extra power used to find a starting point must not appear in
        // the reported noise level or convergence history.
        assert!(
            (estimate.noise_sigma - 0.0015).abs() < 0.0005,
            "{}",
            estimate.noise_sigma
        );
        let report = &estimate.report;
        assert!((1..=24).contains(&report.iterations));
        assert_eq!(report.objective_history.len(), report.iterations);
        assert_eq!(report.psf_update_history.len(), report.iterations);
        assert!(report.objective_history.windows(2).all(|v| v[1] <= v[0]));
    }
}

#[test]
fn defocus_is_found_in_nearly_clean_images() {
    // The unmodified coarse spectrum favors disks with radii near 1 or 2.
    let start = ParametricPsf::Defocus { radius: 2.0 };
    let config = BlindParametric::new();
    for (side, radius) in [(200, 2.25), (200, 6.3), (240, 7.8)] {
        let (_, blurred) = photograph(&photo(side, 14), &defocus(radius).unwrap(), 20);
        let noisy = add_gaussian_noise(&blurred, 0.0015, 31).unwrap();
        let fit = estimate_parametric_psf(&noisy, start, (31, 31), &config).unwrap();
        let ParametricPsf::Defocus { radius: found } = fit.model else {
            panic!("expected defocus")
        };
        assert!((found - radius).abs() < 0.3, "radius {found} for {radius}");
        // Only the fit to the original spectrum belongs in the result.
        assert!((fit.noise_sigma - 0.0015).abs() < 0.0005);
        let report = &fit.report;
        assert!((1..=24).contains(&report.iterations));
        assert_eq!(report.objective_history.len(), report.iterations);
        assert!(report.objective_history.windows(2).all(|v| v[1] <= v[0]));
    }
}

#[test]
fn defocus_keeps_a_better_start_on_the_original_spectrum() {
    // The softened scan prefers radius 6.0. One refinement step cannot
    // reach the better starting radius from there.
    let start = ParametricPsf::Defocus { radius: 6.3 };
    let dims = (31, 31);
    let psf = start.realize(dims).unwrap();
    let (_, blurred) = photograph(&photo(200, 14), &psf, 20);
    let noisy = add_gaussian_noise(&blurred, 0.0015, 31).unwrap();
    let config = BlindParametric::new().iterations(1);
    let fit = estimate_parametric_psf(&noisy, start, dims, &config).unwrap();
    assert_eq!(fit.model, start);
    assert_eq!(fit.psf, psf.normalized().unwrap());
    assert_eq!(fit.report.iterations, 1);
    assert_eq!(fit.report.psf_update_history, [0.0]);
}

#[test]
fn even_kernel_updates_use_both_exposures_at_a_zero_boundary() {
    // Hx = [(x0+x1)/2, (x1+x2)/2, x2/2]. The first column of H has
    // half exposure. For the PSF transpose the two columns are [x1,x2,0]
    // and [x0,x1,x2], so the tap exposures differ too.
    let image = array![[2.0_f32, 4., 1.]];
    let initial = array![[0.5, 0.5]];
    let config = BlindRichardsonLucy::new()
        .boundary(Boundary::Zero)
        .iterations(1);
    let result = nd::blind::richardson_lucy_with(&image, &initial, &config).unwrap();
    for (&x, expected) in result.image.iter().zip([4. / 3., 68. / 15., 9. / 5.]) {
        assert!((x - expected).abs() < 1e-6);
    }
    // Five normalized PSF updates with that image held fixed.
    assert!((result.psf.as_array()[[0, 0]] - 0.3075896).abs() < 1e-6);
    assert!((result.report.objective_history[0] - 0.0614164).abs() < 1e-6);

    let ml = BlindMaximumLikelihood::new()
        .boundary(Boundary::Zero)
        .iterations(1);
    assert_eq!(
        nd::blind::maximum_likelihood_with(&image, &initial, &ml).unwrap(),
        result
    );
}

#[test]
fn weakly_exposed_pixels_are_updated_and_unreachable_counts_do_not_leak() {
    let config = BlindRichardsonLucy::new()
        .boundary(Boundary::Zero)
        .iterations(1);
    // The first scene sample reaches only the first count, through a
    // weight of 1e-8. Its update factor is still approximately two.
    let image = array![[2.0_f32, 1., 1.]];
    let result = nd::blind::richardson_lucy_with(&image, &array![[1., 1e-8]], &config).unwrap();
    assert!((result.image[[0, 0]] - 4.).abs() < 1e-6);

    // Removing that tap makes the last observation impossible to explain.
    let shifted = array![[1., 0.]];
    let strong = array![[2., 1., f32::MAX]];
    let result = nd::blind::richardson_lucy_with(&strong, &shifted, &config).unwrap();
    assert_eq!(result.image, array![[0., 2., 1.]]);
    assert_eq!(result.psf.as_array(), &shifted);
    assert_eq!(result.report.objective_history, [f32::MAX]);
}

#[test]
fn exposure_division_preserves_extreme_samples_without_an_explicit_normalization() {
    let config = BlindRichardsonLucy::new()
        .psf_constraints(vec![PsfConstraint::Nonnegative])
        .iterations(3);
    let psf = gaussian2d((9, 9), 1.0).unwrap();
    for level in [f32::from_bits(1), 1.0, f32::MAX] {
        let image = Array2::from_elem((51, 51), level);
        let result = nd::blind::richardson_lucy_with(&image, psf.as_array(), &config).unwrap();
        assert_eq!(result.image, image);
        assert!((result.psf.sum() - 1.).abs() < 1e-6);
        assert!(
            result
                .report
                .objective_history
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[test]
fn blind_updates_use_local_counts_and_preserve_history_settings() {
    let image = array![[0., f32::from_bits(1), 1., f32::MAX]];
    let initial = array![[1.]];
    let result = nd::blind::richardson_lucy(&image, &initial).unwrap();
    assert_eq!(result.image, image);
    assert_eq!(result.report.iterations, 10);
    assert_eq!(result.report.objective_history, vec![0.; 10]);
    let config = BlindMaximumLikelihood::new()
        .collect_history(false)
        .relative_update_tolerance(Some(0.0));
    let result = nd::blind::maximum_likelihood_with(&image, &initial, &config).unwrap();
    assert_eq!(result.image, image);
    assert_eq!(result.report.iterations, 1);
    assert_eq!(result.report.stop_reason, StopReason::RelativeUpdate);
    assert!(result.report.objective_history.is_empty());
    assert!(result.report.psf_update_history.is_empty());
    assert!(result.report.image_update_history.is_empty());
}

#[test]
fn blind_updates_check_the_original_psf_and_support() {
    let image = Array2::ones((8, 8));
    for kernel in [array![[-f32::from_bits(1), f32::MAX]], array![[0., 0.]]] {
        assert_eq!(
            nd::blind::richardson_lucy(&image, &kernel).unwrap_err(),
            Error::InvalidPsf
        );
    }
    let config = BlindRichardsonLucy::new().support_mask(array![[true, false]]);
    assert_eq!(
        nd::blind::richardson_lucy_with(&image, &array![[0., 1.]], &config).unwrap_err(),
        Error::InvalidPsf
    );
    assert_eq!(
        nd::blind::richardson_lucy_with(&image, &array![[1.]], &config).unwrap_err(),
        Error::DimensionMismatch
    );
    let black = Array2::zeros((8, 8));
    let result = nd::blind::richardson_lucy_with(&black, &array![[1., 2.]], &config).unwrap();
    assert_eq!(result.image, black);
    assert_eq!(result.psf.as_array(), &array![[1., 0.]]);
    assert_eq!(result.report.iterations, 0);
}

#[test]
fn parametric_estimation_validates_before_clamping_or_scanning() {
    let image = Array2::ones((7, 7));
    let config = BlindParametric::new();
    let valid = ParametricPsf::Gaussian { sigma: 1.2 };
    for value in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for model in [
            ParametricPsf::Gaussian { sigma: value },
            ParametricPsf::Defocus { radius: value },
            ParametricPsf::MotionLinear {
                length: value,
                angle_deg: 1.,
            },
            ParametricPsf::OrientedGaussian {
                sigma_major: 2.,
                sigma_minor: value,
                angle_deg: 0.,
            },
        ] {
            assert_eq!(
                estimate_parametric_psf(&image, model, (3, 3), &config).unwrap_err(),
                Error::InvalidParameter
            );
        }
    }
    let invalid_angle = ParametricPsf::MotionLinear {
        length: 3.,
        angle_deg: f32::INFINITY,
    };
    assert_eq!(
        estimate_parametric_psf(&image, invalid_angle, (3, 3), &config).unwrap_err(),
        Error::InvalidParameter
    );
    for dims in [(0, 7), (usize::MAX, 3)] {
        assert_eq!(
            estimate_parametric_psf(&image, valid, dims, &config).unwrap_err(),
            Error::InvalidParameter
        );
    }
    assert_eq!(
        estimate_parametric_psf(&array![[f32::NAN]], valid, (3, 3), &config).unwrap_err(),
        Error::NonFiniteInput
    );
    let result = estimate_parametric_psf(&image, valid, (4, 6), &config).unwrap();
    assert_eq!(result.model, valid);
    assert_eq!(result.psf, valid.realize((4, 6)).unwrap());
    assert_eq!(result.noise_sigma, 0.);
    assert_eq!(result.report.iterations, 0);
    assert!(result.report.objective_history.is_empty());
}

#[test]
fn a_mask_can_exclude_one_trial_without_excluding_the_whole_family() {
    let mut mask = Array2::from_elem((7, 7), false);
    mask[[3, 5]] = true;
    let config = BlindParametric::new()
        .support_mask(mask)
        .iterations(1)
        .collect_history(false);
    for model in [
        ParametricPsf::MotionLinear {
            length: 1.,
            angle_deg: 90.,
        },
        ParametricPsf::Defocus { radius: 1. },
    ] {
        let result = estimate_parametric_psf(&photo(32, 5), model, (7, 7), &config).unwrap();
        assert_eq!(result.psf.as_array()[[3, 5]], 1.);
        assert_eq!(result.report.iterations, 1);
        assert!(result.report.objective_history.is_empty());
        assert!(result.report.image_update_history.is_empty());
        assert!(result.report.psf_update_history.is_empty());
    }
}

#[test]
fn parametric_restoration_matches_one_known_psf_run() {
    let image = luma8(&photo(32, 6));
    let config = BlindParametric::new()
        .iterations(2)
        .image_iterations(3)
        .filter_epsilon(1e-3)
        .boundary(Boundary::Periodic);
    let model = ParametricPsf::Gaussian { sigma: 1. };
    let result = blind::parametric_with(&image, model, (7, 7), &config).unwrap();
    let reference = iterative::richardson_lucy_with(
        &image,
        &result.psf,
        &iterative::RichardsonLucy::new()
            .iterations(3)
            .filter_epsilon(1e-3)
            .boundary(Boundary::Periodic),
    )
    .unwrap();
    assert_eq!(result.image, reference.0);
}

#[test]
fn oriented_estimates_report_the_actual_major_axis() {
    let reversed = ParametricPsf::OrientedGaussian {
        sigma_major: 1.,
        sigma_minor: 2.,
        angle_deg: 20.,
    };
    let dims = (9, 9);
    let config = BlindParametric::new();
    let flat = estimate_parametric_psf(&Array2::ones((16, 16)), reversed, dims, &config).unwrap();
    assert_eq!(
        flat.model,
        ParametricPsf::OrientedGaussian {
            sigma_major: 2.,
            sigma_minor: 1.,
            angle_deg: -70.,
        }
    );
    let original = reversed.realize(dims).unwrap();
    for (actual, expected) in flat.psf.as_array().iter().zip(original.as_array()) {
        assert!((actual - expected).abs() < 1e-7);
    }

    // The two fitted sigmas can cross even from an ordered start.
    let blur = gaussian2d(dims, 1.5).unwrap();
    let blurred = blur_with(&photo(64, 2), &blur, Boundary::Reflect).unwrap();
    let image = add_gaussian_noise(&blurred, 0.004, 31).unwrap();
    let start = ParametricPsf::OrientedGaussian {
        sigma_major: 1.6,
        sigma_minor: 1.5,
        angle_deg: 0.,
    };
    let fit = estimate_parametric_psf(&image, start, dims, &config).unwrap();
    let ParametricPsf::OrientedGaussian {
        sigma_major,
        sigma_minor,
        angle_deg,
    } = fit.model
    else {
        panic!("expected an oriented Gaussian")
    };
    assert!(sigma_major >= sigma_minor);
    assert!((-90.0..90.0).contains(&angle_deg));
    assert_eq!(
        fit.psf,
        fit.model.realize(dims).unwrap().normalized().unwrap()
    );
}

#[test]
fn support_can_miss_the_whole_coarse_grid() {
    let image = photo(24, 5);
    let dims = (17, 17);
    // The initial line and the last geometric step both fall short of the ends.
    let ends = Array2::from_shape_fn(dims, |(y, x)| y == 8 && (x <= 1 || x >= 15));
    // The corner requires a longer line and an angle between grid points.
    let corner = Array2::from_shape_fn(dims, |pos| pos == (0, 1));
    let start = ParametricPsf::MotionLinear {
        length: 1.,
        angle_deg: 0.,
    };
    for mask in [&ends, &corner] {
        let config = BlindParametric::new()
            .iterations(1)
            .support_mask(mask.clone());
        let fit = estimate_parametric_psf(&image, start, dims, &config).unwrap();
        assert!((fit.psf.sum() - 1.).abs() < 1e-6);
        for (pos, tap) in fit.psf.as_array().indexed_iter() {
            assert!(mask[pos] || *tap == 0.);
        }
    }
    // Every feasible candidate under a one-tap mask is the same kernel.
    // Refinement should leave its model and history unchanged.
    let config = BlindParametric::new()
        .iterations(2)
        .support_mask(corner.clone());
    let initial = estimate_parametric_psf(&Array2::ones((4, 4)), start, dims, &config).unwrap();
    let fit = estimate_parametric_psf(&image, start, dims, &config).unwrap();
    assert_eq!(fit.model, initial.model);
    assert_eq!(fit.report.psf_update_history, [0.; 2]);
    let disjoint = BlindParametric::new()
        .support_mask(ends)
        .support_mask(corner);
    assert_eq!(
        estimate_parametric_psf(&image, start, dims, &disjoint).unwrap_err(),
        Error::InvalidPsf
    );
}

#[test]
fn padding_does_not_change_the_fit_or_the_requested_output_shape() {
    use deconvolution::psf::support::pad_to;
    let image = photo(32, 6);
    let kernel = Kernel2D::new(array![[0.3, 0., 0.1], [0., 0.6, 0.]]).unwrap();
    let padded = pad_to(&kernel, (24, 25)).unwrap();
    for config in [
        BlindRichardsonLucy::new().iterations(2),
        BlindRichardsonLucy::new()
            .iterations(2)
            .boundary(Boundary::Reflect),
    ] {
        let small = nd::blind::richardson_lucy_with(&image, kernel.as_array(), &config).unwrap();
        let large = nd::blind::richardson_lucy_with(&image, padded.as_array(), &config).unwrap();
        assert_eq!(large.image, small.image);
        assert_eq!(large.psf, pad_to(&small.psf, padded.dims()).unwrap());
        assert_eq!(large.report, small.report);
    }
}

#[test]
fn faint_counts_keep_their_relative_information_during_the_fit() {
    let config = BlindRichardsonLucy::new()
        .boundary(Boundary::Zero)
        .iterations(3);
    let taps = array![[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]];
    let mut image = Array2::zeros((9, 9));
    image[[0, 0]] = 1.;
    let reference = nd::blind::richardson_lucy_with(&image, &taps, &config).unwrap();
    for scale in [f32::from_bits(1), f32::MIN_POSITIVE, 0.25] {
        let mut signal = image.mapv(|x| x * scale);
        let faint = nd::blind::richardson_lucy_with(&signal, &taps, &config).unwrap();
        assert_eq!(faint.image, reference.image.mapv(|x| x * scale));
        assert_eq!(faint.psf, reference.psf);
        assert_eq!(
            faint.report.image_update_history,
            reference.report.image_update_history
        );
        if scale == 0.25 {
            for (&value, &expected) in faint
                .report
                .objective_history
                .iter()
                .zip(&reference.report.objective_history)
            {
                assert_eq!(value, expected * scale);
            }
        }
        // The last column lies outside the nonzero kernel's reach.
        signal[[8, 8]] = f32::MAX;
        let bright = nd::blind::richardson_lucy_with(&signal, &taps, &config).unwrap();
        assert_eq!(bright.image, faint.image);
        assert_eq!(bright.psf, faint.psf);
        assert_eq!(bright.report.objective_history, [f32::MAX; 3]);
    }
}

#[test]
fn long_models_are_sampled_only_on_the_requested_support() {
    for model in [
        ParametricPsf::MotionLinear {
            length: 100_001.,
            angle_deg: 0.,
        },
        ParametricPsf::Defocus { radius: 50_000. },
    ] {
        let kernel = model.realize((1, 8)).unwrap();
        assert_eq!(kernel.as_array(), &Array2::from_elem((1, 8), 0.125_f32));
    }
}
