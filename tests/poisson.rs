//! Known answers for Richardson-Lucy and its maximum-likelihood variants.

mod common;

use common::scenes::{is_nonincreasing, luma8, luma16, max_error, photo};
use deconvolution::iterative::{
    RichardsonLucy, RichardsonLucyTv, richardson_lucy_tv_with, richardson_lucy_with,
};
use deconvolution::nd::{known_psf, microscopy as volume};
use deconvolution::optimization::{Cmle, Gmle, Qmle, cmle_with, gmle_with, qmle_with};
use deconvolution::psf::Kernel2D;
use deconvolution::psf::basic::{box2d, gaussian2d, gaussian3d, motion_linear};
use deconvolution::simulate::blur::{blur_3d, blur_with};
use deconvolution::simulate::noise::add_poisson_noise;
use deconvolution::{Boundary, Error, InitialEstimate, StopReason};
use ndarray::{Array2, Array3, Axis, array};

#[test]
fn poisson_solvers_run_all_iterations_on_integer_images() {
    let psf = gaussian2d((5, 5), 1.0).unwrap();
    let blurred = blur_with(&photo(16, 1), &psf, Boundary::Reflect).unwrap();
    for image in [luma8(&blurred), luma16(&blurred)] {
        for (_, report) in [
            richardson_lucy_with(&image, &psf, &RichardsonLucy::new().iterations(100)).unwrap(),
            richardson_lucy_tv_with(&image, &psf, &RichardsonLucyTv::new().iterations(100))
                .unwrap(),
            cmle_with(&image, &psf, &Cmle::new().iterations(100)).unwrap(),
            gmle_with(&image, &psf, &Gmle::new().iterations(100)).unwrap(),
            qmle_with(&image, &psf, &Qmle::new().iterations(100)).unwrap(),
        ] {
            assert_eq!(report.stop_reason, StopReason::MaxIterations);
            assert_eq!(report.iterations, 100);
            assert_eq!(report.objective_history.len(), 100);
            assert_eq!(report.residual_history.len(), 100);
            assert!(
                report
                    .objective_history
                    .iter()
                    .all(|v| v.is_finite() && *v >= 0.0)
            );
            assert!(is_nonincreasing(&report.objective_history));
        }
    }
}

#[test]
fn a_dark_surround_does_not_darken_the_restored_border() {
    // Light leaves the frame at the border, so only a solver that divides by the
    // true sensitivity recovers the flat scene.
    let sharp = Array2::from_elem((12, 12), 1.0_f32);
    let psf = box2d((5, 5)).unwrap();
    let observed = blur_with(&sharp, &psf, Boundary::Zero).unwrap();
    assert!(observed[[0, 0]] < 0.4);
    let config = RichardsonLucy::new()
        .iterations(200)
        .boundary(Boundary::Zero);
    let (restored, _) =
        known_psf::richardson_lucy_with(&observed, psf.as_array(), &config).unwrap();
    assert!(max_error(&restored, &sharp) < 0.02);
}

#[test]
fn matching_boundaries_recover_scenes_at_the_border() {
    let sharp = photo(48, 3);
    let psf = gaussian2d((9, 9), 1.4).unwrap();
    for boundary in [
        Boundary::Zero,
        Boundary::Replicate,
        Boundary::Reflect,
        Boundary::Symmetric,
        Boundary::Periodic,
    ] {
        let observed = blur_with(&sharp, &psf, boundary).unwrap();
        let config = RichardsonLucy::new().iterations(150).boundary(boundary);
        let (restored, _) =
            known_psf::richardson_lucy_with(&observed, psf.as_array(), &config).unwrap();
        let border = |input: &Array2<f32>| input.index_axis(Axis(0), 0).to_owned();
        let error = |input: &Array2<f32>| {
            (border(input) - border(&sharp))
                .mapv(|v| v * v)
                .mean()
                .unwrap()
        };
        assert!(
            error(&restored) < 0.8 * error(&observed),
            "{boundary:?}: {} vs {}",
            error(&restored),
            error(&observed)
        );
    }
}

#[test]
fn zeros_in_the_observation_do_not_lock_the_estimate() {
    // Two points blurred by a box, with one observed sample lost to a dead pixel.
    let mut sharp = Array2::zeros((21, 21));
    sharp[[10, 10]] = 9.0;
    let psf = box2d((3, 3)).unwrap();
    let mut observed = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    observed[[10, 10]] = 0.0;
    for initial in [InitialEstimate::Backprojection, InitialEstimate::Observed] {
        let config = RichardsonLucy::new()
            .iterations(100)
            .initial_estimate(initial);
        let (restored, _) =
            known_psf::richardson_lucy_with(&observed, psf.as_array(), &config).unwrap();
        assert!(
            restored[[10, 10]] > 1.0,
            "{initial:?}: {}",
            restored[[10, 10]]
        );
    }
}

#[test]
fn a_single_slice_volume_matches_the_image_solver() {
    let psf = motion_linear(7.0, 20.0).unwrap().into_inner();
    let image = photo(32, 4);
    let (volume, kernel) = (
        image.clone().insert_axis(Axis(0)),
        psf.clone().insert_axis(Axis(0)),
    );
    let config = RichardsonLucy::new().iterations(12);
    let flat = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    let deep = volume::richardson_lucy_with(&volume, &kernel, &config).unwrap();
    assert!(max_error(&flat.0, &deep.0.index_axis_move(Axis(0), 0)) < 1e-6);
}

#[test]
fn em_updates_never_raise_the_penalized_objective() {
    let psf = gaussian2d((9, 9), 1.8).unwrap();
    let blurred = blur_with(&photo(48, 8), &psf, Boundary::Reflect).unwrap();
    let image = add_poisson_noise(&blurred, 40.0, 3).unwrap();
    let psf = psf.into_inner();
    let slice = image.clone().insert_axis(Axis(0));
    let kernel = psf.clone().insert_axis(Axis(0));
    for weight in [0.0, 0.01, 1.0, 100.0] {
        let config = RichardsonLucyTv::new().iterations(30).tv_weight(weight);
        let (_, report) = known_psf::richardson_lucy_tv_with(&image, &psf, &config).unwrap();
        assert!(is_nonincreasing(&report.objective_history), "TV {weight}");
        let config = Gmle::new().iterations(30).roughness(weight);
        let (_, report) = volume::gmle_with(&slice, &kernel, &config).unwrap();
        assert!(
            is_nonincreasing(&report.objective_history),
            "roughness {weight}"
        );
    }
}

#[test]
fn noise_and_background_options_are_unbiased() {
    let image = Array2::from_elem((20, 20), 30.0_f32);
    let psf = gaussian2d((5, 5), 1.0).unwrap().into_inner();
    let config = RichardsonLucy::new().readout_noise(25.0);
    let (restored, _) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    assert!((restored.mean().unwrap() - 30.0).abs() < 0.01);

    let config = RichardsonLucy::new().background(10.0);
    let (restored, _) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    assert!((restored.mean().unwrap() - 20.0).abs() < 0.01);
}

#[test]
fn acceleration_reaches_a_lower_objective_in_equal_iterations() {
    let psf = gaussian2d((9, 9), 1.8).unwrap();
    let image = blur_with(&photo(48, 10), &psf, Boundary::Reflect).unwrap();
    let last = |accelerate: bool| {
        let config = RichardsonLucy::new().iterations(40).accelerate(accelerate);
        let (_, report) = known_psf::richardson_lucy_with(&image, psf.as_array(), &config).unwrap();
        *report.objective_history.last().unwrap()
    };
    assert!(last(true) < 0.5 * last(false));
}

#[test]
fn poisson_solvers_reject_signed_psfs_and_clip_negative_data() {
    let mut image = photo(16, 16);
    let signed = array![[-0.5_f32, 2.0, -0.5]];
    assert_eq!(
        known_psf::richardson_lucy(&image, &signed).unwrap_err(),
        Error::InvalidPsf
    );
    let negative = array![[1.0, -f32::from_bits(1)]];
    assert_eq!(
        known_psf::richardson_lucy(&image, &negative).unwrap_err(),
        Error::InvalidPsf
    );
    image[[3, 3]] = -0.2;
    let psf = gaussian2d((5, 5), 1.0).unwrap().into_inner();
    let (restored, _) = known_psf::richardson_lucy(&image, &psf).unwrap();
    assert!(restored.iter().all(|value| *value >= 0.0));
}

/// Identity blur should preserve samples even if their ratio exceeds the
/// dynamic range of a single-precision denominator.
#[test]
fn identity_preserves_faint_and_bright_samples() {
    let image = array![[0.0, f32::from_bits(1), 1e-15, 1.0, f32::MAX]];
    let psf = array![[1.0]];
    for variance in [0.0, 1.0, f32::MAX] {
        let config = RichardsonLucy::new().iterations(4).readout_noise(variance);
        let (result, report) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
        assert_eq!(result, image);
        assert_eq!(report.objective_history, [0.0; 4]);
        assert_eq!(report.residual_history, [0.0; 4]);
    }
}

#[test]
fn negative_observations_are_clipped_before_the_noise_model() {
    let input = array![[-1.0, 2.0, 4.0]];
    let clipped = array![[0.0, 2.0, 4.0]];
    let psf = array![[0.5, 0.5]];
    let config = RichardsonLucy::new().iterations(10).readout_noise(2.0);
    let restore = |image| known_psf::richardson_lucy_with(image, &psf, &config).unwrap();
    assert_eq!(restore(&input), restore(&clipped));

    let psf = psf.insert_axis(Axis(0));
    let estimate = |image| volume::gmle(&image, &psf).unwrap();
    assert_eq!(
        estimate(input.insert_axis(Axis(0))),
        estimate(clipped.insert_axis(Axis(0)))
    );
}

#[test]
fn even_a_weakly_exposed_pixel_receives_its_update() {
    // Only the weak central tap sees the first pixel. Its exposure divides
    // out exactly, so the first update doubles the flat starting value.
    let image = array![[2.0_f32, 0.]];
    let psf = array![[1., 1e-6, 0.]];
    let config = RichardsonLucy::new()
        .iterations(1)
        .boundary(Boundary::Zero)
        .initial_estimate(InitialEstimate::Flat);
    let (result, _) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    assert!((result[[0, 0]] - 2.).abs() < 1e-6);
}

#[test]
fn a_weak_row_still_updates_a_well_exposed_column() {
    // Only the first scene sample has negligible exposure. Both observations
    // see the second sample, even though one sees it through a very weak tap.
    let image = array![[2.0_f32, 1.0]];
    let psf = array![[1.0, 1e-8]];
    let config = RichardsonLucy::new()
        .iterations(1)
        .boundary(Boundary::Zero)
        .initial_estimate(InitialEstimate::Flat);
    let (result, _) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    assert_eq!(result[[0, 0]], 1.5);
    assert!((result[[0, 1]] - 3.0).abs() < 1e-6);
}

#[test]
fn counts_beyond_the_reach_of_the_psf_do_not_corrupt_the_scene() {
    // The PSF peaks 14 pixels off center. Under a black border it sees the
    // first rows through taps near 1e-20, although they hold a background.
    let psf = Array2::from_shape_fn((31, 31), |(y, x)| {
        let (dy, dx) = (y as f32 - 29.0, x as f32 - 15.0);
        (-(dy * dy + dx * dx) / 4.5).exp()
    });
    let kernel = Kernel2D::new(psf).unwrap().normalized().unwrap();
    let blurred = blur_with(&photo(48, 7), &kernel, Boundary::Zero).unwrap();
    let data = blurred.mapv(|v| 100.0 * v + 5.0);
    let psf = kernel.as_array();
    let config = RichardsonLucy::new()
        .iterations(30)
        .boundary(Boundary::Zero);
    let tv = RichardsonLucyTv::new()
        .iterations(30)
        .boundary(Boundary::Zero);
    for (result, report) in [
        known_psf::richardson_lucy_with(&data, psf, &config).unwrap(),
        known_psf::damped_richardson_lucy_with(&data, psf, &config).unwrap(),
        known_psf::richardson_lucy_tv_with(&data, psf, &tv).unwrap(),
    ] {
        let brightest = result.iter().copied().fold(0.0, f32::max);
        assert!((50.0..500.0).contains(&brightest), "{brightest}");
        assert!(is_nonincreasing(&report.objective_history));
    }
}

#[test]
fn bounded_ratios_preserve_faint_measurements_on_the_fft() {
    // Only the center tap sees the bright top row. The other 36 equal taps
    // project that row onto the next four, where no counts were recorded.
    let psf = Array2::from_shape_fn((9, 9), |(y, x)| {
        if (y, x) == (4, 4) {
            1e-6
        } else {
            f32::from(y > 4)
        }
    });
    let image = Array2::from_shape_fn((24, 24), |(y, _)| if y == 0 { 2.0 } else { 0.0 });
    let config = RichardsonLucy::new()
        .iterations(1)
        .initial_estimate(InitialEstimate::Observed)
        .boundary(Boundary::Zero);
    let top = |cfg| {
        known_psf::richardson_lucy_with(&image, &psf, &cfg)
            .unwrap()
            .0[[0, 12]]
    };
    assert_eq!(top(config.clone()), 0.0);
    assert!((top(config.clone().filter_epsilon(1e-6)) - 2.0 / 36.0).abs() < 1e-6);
    assert!((top(config.clone().background(1.0)) - 2e-6 / 36.0).abs() < 1e-12);
    assert!((top(config.readout_noise(2.0)) - 1.6).abs() < 1e-6);
}

#[test]
fn fft_roundoff_on_a_black_background_does_not_swamp_a_point_source() {
    let mut scene = Array2::zeros((63, 65));
    scene[[31, 32]] = 1.0;
    let psf = gaussian2d((15, 15), 1.0).unwrap();
    let data = blur_with(&scene, &psf, Boundary::Periodic).unwrap();
    let config = RichardsonLucy::new().iterations(10);
    let (result, report) = known_psf::richardson_lucy_with(&data, psf.as_array(), &config).unwrap();
    assert_eq!(report.iterations, 10);
    assert!(result[[31, 32]] > data[[31, 32]]);
    assert!((result.sum() - 1.0).abs() < 1e-5);
}

#[test]
fn cmle_stays_finite_with_faint_gaussian_tails_on_a_volume() {
    let mut scene = Array3::zeros((7, 16, 19));
    scene[[0, 2, 5]] = 1.0;
    scene[[5, 9, 12]] = 0.2;
    let psf = gaussian3d((9, 13, 13), 0.8).unwrap();
    let data = blur_3d(&scene, &psf).unwrap();
    let config = Cmle::new().iterations(20);
    let (result, report) = volume::cmle_with(&data, psf.as_array(), &config).unwrap();
    assert_eq!(report.iterations, 20);
    assert!(is_nonincreasing(&report.objective_history));
    assert!(result.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(result[[5, 9, 12]] > data[[5, 9, 12]]);
}

#[test]
fn fixed_counts_include_dark_channels_and_respect_explicit_stopping() {
    let image = array![[0., 0., 0.]];
    let psf = array![[1.]];
    let config = RichardsonLucy::new().iterations(8).collect_history(false);
    let run = |cfg: &RichardsonLucy| {
        known_psf::richardson_lucy_with(&image, &psf, cfg)
            .unwrap()
            .1
    };
    let report = run(&config);
    assert_eq!(report.stop_reason, StopReason::MaxIterations);
    assert_eq!(report.iterations, 8);
    assert!(report.objective_history.is_empty() && report.residual_history.is_empty());
    let report = run(&config.relative_update_tolerance(Some(0.0)));
    assert_eq!(report.stop_reason, StopReason::RelativeUpdate);
    assert_eq!(report.iterations, 1);
}

#[test]
fn the_report_describes_the_completed_update() {
    // On a periodic pair this PSF predicts the mean at both pixels.
    // From a flat start the exact multiplier is one at both points.
    let image = array![[1., 3.]];
    let psf = array![[0.5, 0.5]];
    let config = RichardsonLucy::new()
        .iterations(1)
        .boundary(Boundary::Periodic);
    let (result, report) = known_psf::richardson_lucy_with(&image, &psf, &config).unwrap();
    assert_eq!(result, array![[2., 2.]]);
    let kl = 0.5_f64.ln() + 3. * 1.5_f64.ln();
    assert!((f64::from(report.objective_history[0]) - kl).abs() < 1e-7);

    // This identity update moves from the mean to the observations in one step.
    let config = config.initial_estimate(InitialEstimate::Flat);
    let (result, report) = known_psf::richardson_lucy_with(&image, &array![[1.]], &config).unwrap();
    assert_eq!(result, image);
    assert_eq!(report.objective_history, [0.]);
    assert_eq!(report.residual_history, [0.5]);
}

#[test]
fn masks_apply_to_every_slice_and_validate_before_early_stopping() {
    let data = array![[[1., 2., 5.]], [[7., 4., 2.]]];
    let psf = array![[[1., 2., 1.]]];
    let config = RichardsonLucy::new()
        .iterations(10)
        .accelerate(true)
        .background(0.5)
        .weights(array![[0., 1., 0.]]);
    let (output, _) = volume::richardson_lucy_with(&data, &psf, &config).unwrap();
    for z in 0..2 {
        for x in [0, 2] {
            assert_eq!(output[[z, 0, x]], data[[z, 0, x]] - 0.5);
        }
    }
    let zero = Array2::zeros((1, 2));
    let run = |config| known_psf::richardson_lucy_with(&zero, &array![[1.]], &config).unwrap_err();
    assert_eq!(run(config), Error::DimensionMismatch);
    assert_eq!(
        run(RichardsonLucy::new().weights(array![[0., f32::NAN]])),
        Error::InvalidParameter
    );
}

#[test]
fn penalties_are_independent_of_sample_units() {
    let image = array![
        [[0.1, 1., 0.5], [0.2, 0.4, 0.8]],
        [[0.5, 0.4, 0.2], [0.8, 0.1, 0.6]]
    ];
    let psf = array![[[0.2, 0.5]], [[0.1, 0.2]]];
    let restore = |v: &_| {
        let tv = RichardsonLucyTv::new().iterations(10).tv_weight(0.02);
        let good = Gmle::new().iterations(10).roughness(0.5).snr(3.);
        [
            volume::richardson_lucy_tv_with(v, &psf, &tv).unwrap().0,
            volume::gmle_with(v, &psf, &good).unwrap().0,
        ]
    };
    let reference = restore(&image);
    for scale in [2.0_f32.powi(-120), 2.0_f32.powi(120)] {
        for (result, expected) in restore(&(&image * scale)).into_iter().zip(&reference) {
            assert!(max_error(&(result / scale), expected) < 1e-6);
        }
    }
}

#[test]
fn flat_start_retains_subnormal_signal_and_wide_ratios() {
    let tiny = f32::from_bits(1);
    let config = RichardsonLucy::new()
        .iterations(1)
        .initial_estimate(InitialEstimate::Flat)
        .filter_epsilon(tiny)
        .boundary(Boundary::Zero);
    let input = array![[tiny, 0., 0.]];
    let (out, _) = known_psf::richardson_lucy_with(&input, &array![[1.]], &config).unwrap();
    assert_eq!(out, input);

    // Only the center tap sees this one-pixel image. The correction ratio
    // exceeds f32::MAX, but the recovered signal is exactly one.
    let (out, _) =
        known_psf::richardson_lucy_with(&array![[tiny]], &array![[1., tiny]], &config).unwrap();
    assert_eq!(out, array![[1.]]);
}

#[test]
fn automatic_noise_stopping_and_explicit_limits_are_distinct() {
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    let blurred = blur_with(&photo(48, 22), &psf, Boundary::Reflect).unwrap();
    let image = deconvolution::simulate::noise::add_gaussian_noise(&blurred, 0.03, 9).unwrap();
    let (_, automatic) = known_psf::richardson_lucy(&image, psf.as_array()).unwrap();
    assert_eq!(automatic.stop_reason, StopReason::NoiseLevel);
    assert!(automatic.iterations < 100);

    let flat = array![[[2., 2.]]];
    let identity = array![[[1.]]];
    let cap = Cmle::new().snr(10.).iterations(20);
    let (out, report) = volume::cmle_with(&flat, &identity, &cap).unwrap();
    assert_eq!(out, flat);
    assert_eq!(report.stop_reason, StopReason::NoiseLevel);
    assert_eq!(report.iterations, 0);
    assert!(report.objective_history.is_empty());
    let regularized = Gmle::new().snr(10.).iterations(20);
    let (out, report) = volume::gmle_with(&flat, &identity, &regularized).unwrap();
    assert_eq!(out, flat);
    assert_eq!(report.stop_reason, StopReason::MaxIterations);
    assert_eq!(report.iterations, 20);
}

#[test]
fn volume_defaults_depend_on_the_number_of_slices() {
    for (depth, weight, strength, iterations) in [(1, 0.01, 1., 20), (3, 0.0003, 0.1, 100)] {
        let image =
            ndarray::Array3::from_shape_fn((depth, 3, 4), |(z, y, x)| (x + 3 * y + 4 * z) as f32);
        let psf = array![[[0.1, 0.6, 0.3]]];
        let tv = |config| volume::richardson_lucy_tv_with(&image, &psf, &config).unwrap();
        let default = RichardsonLucyTv::new().iterations(5);
        assert_eq!(tv(default.clone()), tv(default.tv_weight(weight)));
        let good = |config| volume::gmle_with(&image, &psf, &config).unwrap();
        let automatic = good(Gmle::new());
        assert_eq!(automatic.1.iterations, iterations);
        assert_eq!(
            automatic,
            good(Gmle::new().roughness(strength).iterations(iterations))
        );
    }
}

#[test]
fn regularizers_ignore_unobserved_neighbors() {
    // A diagonal support leaves some exterior corners unobserved even
    // after trimming all of the PSF's outer zero planes.
    let image = Array2::ones((6, 7));
    let kernel = array![[1., 0., 0.], [0., 3., 0.], [0., 0., 1.]];
    let tv = RichardsonLucyTv::new().iterations(20).tv_weight(0.5);
    let (out, _) = known_psf::richardson_lucy_tv_with(&image, &kernel, &tv).unwrap();
    assert!(max_error(&out, &image) < 1e-6);

    let image = image.insert_axis(Axis(0));
    let kernel = kernel.insert_axis(Axis(0));
    let good = Gmle::new().iterations(20).snr(4.);
    let (out, _) = volume::gmle_with(&image, &kernel, &good).unwrap();
    assert!(max_error(&out, &image) < 1e-6);
}

#[test]
fn padding_a_psf_preserves_estimates_and_objective_histories() {
    let image = ndarray::Array3::from_shape_fn((3, 6, 8), |(z, y, x)| (x + 3 * y + 2 * z) as f32);
    let kernel = deconvolution::Kernel3D::new(array![[[1., 0.]], [[2., 3.]]]).unwrap();
    let padded = deconvolution::psf::support::pad_to_3d(&kernel, (6, 7, 5)).unwrap();
    let cfg = RichardsonLucyTv::new().iterations(8).tv_weight(0.2);
    let tv = |psf| volume::richardson_lucy_tv_with(&image, psf, &cfg).unwrap();
    assert_eq!(tv(kernel.as_array()), tv(padded.as_array()));
    let cfg = Gmle::new().iterations(8).snr(3.);
    let good = |psf| volume::gmle_with(&image, psf, &cfg).unwrap();
    assert_eq!(good(kernel.as_array()), good(padded.as_array()));
}

#[test]
fn a_rounded_psf_preserves_full_scale_flat_images() {
    let image = Array2::from_elem((9, 10), f32::MAX);
    let config = RichardsonLucy::new()
        .iterations(4)
        .boundary(Boundary::Reflect);
    for kernel in [box2d((11, 11)).unwrap(), gaussian2d((11, 11), 1.6).unwrap()] {
        let (out, _) = known_psf::richardson_lucy_with(&image, kernel.as_array(), &config).unwrap();
        assert_eq!(out, image);
    }
}

#[test]
fn zero_boundary_excludes_impossible_observations_from_the_update() {
    // A one-sided PSF never illuminates the top row. A large value there
    // must have no effect even when the transpose runs on the FFT.
    let psf = Array2::from_shape_fn((10, 9), |(y, _)| f32::from(y > 5));
    let cfg = RichardsonLucy::new().iterations(6).boundary(Boundary::Zero);
    let image = Array2::from_shape_fn(
        (16, 19),
        |(y, x)| if y == 0 { 1. + (x % 2) as f32 } else { 0. },
    );
    let (out, report) = known_psf::richardson_lucy_with(&image, &psf, &cfg).unwrap();
    assert!(out.iter().all(|&v| v == 0.));
    assert!(report.objective_history.windows(2).all(|p| p[0] == p[1]));
}

#[test]
fn positive_predictions_survive_extremely_low_exposure() {
    // The center tap is the only light path to a one-pixel frame. A
    // fixed six-decade ceiling on the EM ratio would discard this signal.
    let weak = 1e-25_f32;
    let cfg = RichardsonLucy::new().iterations(1).boundary(Boundary::Zero);
    let data = array![[weak]];
    let kernel = array![[1., weak]];
    let (out, _) = known_psf::richardson_lucy_with(&data, &kernel, &cfg).unwrap();
    assert_eq!(out, array![[1.]]);
    let limited = cfg.filter_epsilon(0.25);
    let (out, _) = known_psf::richardson_lucy_with(&data, &kernel, &limited).unwrap();
    assert_eq!(out, array![[weak * 4.]]);
}
