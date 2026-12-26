//! Known answers for least-squares solvers.

mod common;

use common::scenes::{is_nonincreasing, luma8, luma16, mse, photo, unit_range};
use deconvolution::iterative::{
    Ictm, Landweber, RichardsonLucy, TikhonovMiller, VanCittert, richardson_lucy_with,
};
use deconvolution::nd::known_psf;
use deconvolution::optimization::{
    Bvls, Cgls, Fista, Hybr, Ista, Mrnsd, Nnls, SparseBasis, Wpl, bvls,
};
use deconvolution::psf::basic::gaussian2d;
use deconvolution::simulate::blur::{blur, blur_with};
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::{Boundary, RangePolicy, StopReason};
use ndarray::{Array2, array};

#[test]
fn range_policies_follow_the_white_level() {
    let psf = gaussian2d((7, 7), 1.0).unwrap();
    let sharp = photo(40, 9);
    let blurred = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    for image in [luma8(&blurred), luma16(&blurred)] {
        let config = RichardsonLucy::new().range_policy(RangePolicy::Clamp01);
        let (clamped, _) = richardson_lucy_with(&image, &psf, &config).unwrap();
        assert!(mse(&unit_range(&clamped), &sharp) < mse(&blurred, &sharp));

        let (bounded, _) = bvls(&image, &psf).unwrap();
        assert!(mse(&unit_range(&bounded), &sharp) < mse(&blurred, &sharp));
    }
}

#[test]
fn regularized_descent_is_stable_for_any_weight() {
    let psf = gaussian2d((9, 9), 1.8).unwrap();
    let image = blur_with(&photo(48, 7), &psf, Boundary::Reflect).unwrap();
    let psf = psf.into_inner();
    for lambda in [0.0, 1e-3, 0.02, 1.0, 50.0] {
        let config = TikhonovMiller::new().lambda(lambda).iterations(40);
        let (_, linear) = known_psf::tikhonov_miller_with(&image, &psf, &config).unwrap();
        let config = Ictm::new().lambda(lambda).iterations(40);
        let (_, constrained) = known_psf::ictm_with(&image, &psf, &config).unwrap();
        for report in [linear, constrained] {
            assert_eq!(report.stop_reason, StopReason::MaxIterations);
            assert_eq!(report.iterations, 40);
            assert!(is_nonincreasing(&report.objective_history), "{lambda}");
        }
    }
}

#[test]
fn a_known_noise_level_stops_before_noise_is_fitted() {
    let sharp = photo(64, 11);
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    let blurred = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    let sigma = 0.03;
    let image = add_gaussian_noise(&blurred, sigma, 5).unwrap();
    let run = |noise: Option<f32>| {
        let config = Cgls::new()
            .iterations(200)
            .relative_update_tolerance(None)
            .noise_sigma(noise);
        known_psf::cgls_with(&image, psf.as_array(), &config).unwrap()
    };
    let (stopped, report) = run(Some(sigma));
    let (exhausted, _) = run(None);
    assert_eq!(report.stop_reason, StopReason::NoiseLevel);
    assert!(mse(&stopped, &sharp) < mse(&image, &sharp));
    assert!(mse(&stopped, &sharp) < 0.5 * mse(&exhausted, &sharp));
}

#[test]
fn repeating_patterns_do_not_stop_iterations_early() {
    // A fine checkerboard puts all its detail into a few spectral lines.
    let sharp = deconvolution::simulate::phantom::checkerboard_2d((64, 64), 4, 0.0, 1.0).unwrap();
    let psf = gaussian2d((9, 9), 1.6).unwrap();
    let blurred = blur(&sharp, &psf).unwrap();
    let image = add_gaussian_noise(&blurred, 0.14, 43).unwrap();
    let config = Landweber::new().boundary(Boundary::Periodic);
    let (restored, report) = known_psf::landweber_with(&image, psf.as_array(), &config).unwrap();
    assert!(report.iterations >= 5);
    assert!(mse(&restored, &sharp) < 0.85 * mse(&image, &sharp));
}

#[test]
fn an_explicit_iteration_count_is_exact() {
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    let blurred = blur_with(&photo(48, 22), &psf, Boundary::Reflect).unwrap();
    let image = add_gaussian_noise(&blurred, 0.03, 9).unwrap();
    let psf = psf.into_inner();
    let automatic = known_psf::nnls(&image, &psf).unwrap().1;
    assert_eq!(automatic.stop_reason, StopReason::NoiseLevel);
    let fixed = known_psf::nnls_with(&image, &psf, &Nnls::new().iterations(35))
        .unwrap()
        .1;
    assert_eq!(fixed.iterations, 35);
    let capped = Nnls::new().iterations(35).noise_sigma(Some(0.03));
    let capped = known_psf::nnls_with(&image, &psf, &capped).unwrap().1;
    assert_eq!(capped.stop_reason, StopReason::NoiseLevel);

    let automatic = known_psf::richardson_lucy(&image, &psf).unwrap().1;
    assert_eq!(automatic.stop_reason, StopReason::NoiseLevel);
    let fixed = RichardsonLucy::new().iterations(35);
    let fixed = known_psf::richardson_lucy_with(&image, &psf, &fixed)
        .unwrap()
        .1;
    assert_eq!(fixed.iterations, 35);
}

#[test]
fn fixed_iterations_and_noise_stops_apply_to_exact_fits() {
    let image = Array2::<f32>::zeros((3, 5));
    let kernel = array![[1.0]];
    macro_rules! check {
        ($solve:ident, $config:ident) => {{
            let run = |config| known_psf::$solve(&image, &kernel, &config).unwrap().1;
            let fixed = run($config::new().iterations(35));
            assert_eq!(fixed.stop_reason, StopReason::MaxIterations);
            assert_eq!(fixed.iterations, 35);
            assert_eq!(fixed.objective_history, [0.0; 35]);
            assert_eq!(fixed.residual_history, [0.0; 35]);

            let early = run($config::new().noise_sigma(Some(0.0)).iterations(35));
            assert_eq!(early.stop_reason, StopReason::NoiseLevel);
            assert_eq!(early.iterations, 0);
            assert!(early.objective_history.is_empty());
            assert!(early.residual_history.is_empty());

            let tolerance = run($config::new()
                .iterations(35)
                .relative_update_tolerance(Some(0.0)));
            assert_eq!(tolerance.stop_reason, StopReason::RelativeUpdate);
            assert_eq!(tolerance.iterations, 1);
        }};
    }
    check!(landweber_with, Landweber);
    check!(van_cittert_with, VanCittert);
    check!(tikhonov_miller_with, TikhonovMiller);
    check!(ictm_with, Ictm);
    check!(nnls_with, Nnls);
    check!(bvls_with, Bvls);
    check!(ista_with, Ista);
    check!(fista_with, Fista);
    check!(mrnsd_with, Mrnsd);
    check!(cgls_with, Cgls);
    check!(wpl_with, Wpl);
    check!(hybr_with, Hybr);
}

#[test]
fn reports_describe_the_accepted_update() {
    let image = array![[0.0, 1.0, 0.25, 0.75]];
    let psf = array![[0.25, 0.5, 0.25]];
    let cfg = Landweber::new().boundary(Boundary::Periodic).iterations(1);
    let (x, report) = known_psf::landweber_with(&image, &psf, &cfg).unwrap();
    let rms = |x: &Array2<f32>| {
        let mut energy = 0.0;
        for i in 0..4 {
            let prediction = 0.25 * (x[[0, (i + 3) % 4]] + 2.0 * x[[0, i]] + x[[0, (i + 1) % 4]]);
            energy += (prediction - image[[0, i]]).powi(2);
        }
        (energy / 4.0).sqrt()
    };
    let residual = rms(&x);
    assert!((report.objective_history[0] - 2.0 * residual.powi(2)).abs() < 1e-6);
    let capped = cfg.noise_sigma(Some(residual + 1e-4));
    let (same, report) = known_psf::landweber_with(&image, &psf, &capped).unwrap();
    assert_eq!(same, x);
    assert_eq!(report.iterations, 1);
    assert_eq!(report.stop_reason, StopReason::NoiseLevel);
}

#[test]
fn a_zero_hybrid_weight_preserves_small_samples_beside_bright_ones() {
    let image = array![[1.0_f32, 1e-20, 1e20, -2.0]];
    let config = Hybr::new().lambda(0.0).iterations(2);
    let (x, _) = known_psf::hybr_with(&image, &array![[1.0]], &config).unwrap();
    assert_eq!(x, image);
}

#[test]
fn haar_preserves_flat_fields_at_odd_edges_and_full_scale() {
    let config = Fista::new().basis(SparseBasis::Haar).iterations(4);
    for level in [0.5, f32::MAX] {
        let image = Array2::from_elem((7, 9), level);
        let (restored, _) = known_psf::fista_with(&image, &array![[1.0]], &config).unwrap();
        assert_eq!(image, restored);
    }
}

#[test]
fn unreachable_observations_count_as_error_without_driving_the_fft_update() {
    let kernel = Array2::from_shape_fn((17, 17), |(y, _)| if y > 8 { 1.0 } else { 0.0 });
    let mut image = Array2::from_shape_fn((64, 71), |(y, x)| ((y * 13 + x * 9) % 17) as f32 / 16.0);
    image.row_mut(0).fill(0.0);
    let cfg = Nnls::new().iterations(5).boundary(Boundary::Zero);
    let (reference, _) = known_psf::nnls_with(&image, &kernel, &cfg).unwrap();
    image.row_mut(0).fill(1e10);
    let (x, report) = known_psf::nnls_with(&image, &kernel, &cfg.noise_sigma(Some(1.0))).unwrap();
    assert_eq!(x, reference);
    assert_eq!(report.stop_reason, StopReason::MaxIterations);
    assert_eq!(report.objective_history, [0.5 * 71.0 * 1e20; 5]);
}

#[test]
fn search_directions_are_independent_of_sample_units() {
    let kernel = array![[0.1, 0.2], [0.3, 0.4]];
    let image = Array2::from_shape_fn((8, 9), |(y, x)| ((y * 11 + x * 17) % 19) as f32 / 64.0);
    macro_rules! compare {
        ($solver:ident, $config:expr) => {{
            let cfg = $config.iterations(8).boundary(Boundary::Reflect);
            let (reference, _) = known_psf::$solver(&image, &kernel, &cfg).unwrap();
            for exponent in [-120, 126] {
                let scale = 2.0_f32.powi(exponent);
                let scaled = image.mapv(|value| value * scale);
                let (x, report) = known_psf::$solver(&scaled, &kernel, &cfg).unwrap();
                assert_eq!(report.iterations, 8);
                assert!(
                    x.iter()
                        .zip(&reference)
                        .all(|(a, b)| (a / scale - b).abs() < 1e-5)
                );
            }
        }};
    }
    compare!(mrnsd_with, Mrnsd::new());
    compare!(ictm_with, Ictm::new().lambda(50.0));
    compare!(tikhonov_miller_with, TikhonovMiller::new().lambda(50.0));
    compare!(wpl_with, Wpl::new());
    compare!(fista_with, Fista::new().basis(SparseBasis::Haar));
}

#[test]
fn hybrid_weight_can_be_overridden_and_reestimated() {
    let kernel = gaussian2d((5, 5), 1.2).unwrap();
    let image = blur(&photo(32, 6), &kernel).unwrap();
    let run = |cfg| known_psf::hybr_with(&image, kernel.as_array(), &cfg).unwrap();
    let default = run(Hybr::new());
    let fixed = Hybr::new().lambda(0.25);
    let (_, report) = run(fixed.clone());
    assert_eq!(report.estimated_nsr, Some(0.25));
    let weight = default.1.estimated_nsr.unwrap();
    assert!(weight.is_finite() && weight > 0.0 && weight != 0.25);
    assert_eq!(default, run(fixed.automatic_lambda()));
}

#[test]
fn mrnsd_preserves_a_constant_scene_with_a_wide_psf() {
    let kernel = gaussian2d((31, 31), 2.0).unwrap();
    let config = Mrnsd::new().iterations(3);
    for level in [0.0, 1.0, f32::MAX] {
        let image = Array2::from_elem((32, 35), level);
        let (restored, _) = known_psf::mrnsd_with(&image, kernel.as_array(), &config).unwrap();
        assert_eq!(restored, image);
    }
}

#[test]
fn wpl_does_not_amplify_roundoff_in_weakly_exposed_pixels() {
    // Every strong tap shifts the source down or right. The bottom-right
    // corner is visible only through the optional weak central tap.
    let image = Array2::from_shape_fn((59, 67), |(y, x)| ((y * 23 + x * 13) % 19) as f32 / 19.0);
    let mut psf = Array2::from_shape_fn((31, 31), |(y, x)| {
        if y + x > 31 && y < 30 && x < 30 {
            1.0
        } else {
            0.0
        }
    });
    let config = Wpl::new()
        .iterations(6)
        .precondition_epsilon(f32::from_bits(1));
    for tap in [0.0, 1e-6] {
        psf[[15, 15]] = tap;
        let (restored, report) = known_psf::wpl_with(&image, &psf, &config).unwrap();
        for (y, x) in [(58, 66), (57, 66), (58, 65)] {
            assert_eq!(restored[[y, x]], image[[y, x]]);
        }
        assert!(is_nonincreasing(&report.objective_history));
    }
}

#[test]
fn transform_roundoff_does_not_stop_a_fixed_run() {
    let flat = Array2::from_elem((16, 17), 0.73);
    let psf = gaussian2d((8, 8), 1.5).unwrap();
    let config = VanCittert::new().iterations(35).boundary(Boundary::Reflect);
    let (x, report) = known_psf::van_cittert_with(&flat, psf.as_array(), &config).unwrap();
    assert_eq!(x, flat);
    assert_eq!(report.objective_history, [0.0; 35]);
    assert_eq!(report.stop_reason, StopReason::MaxIterations);

    // A nearly invertible blur fits to the accuracy of the FFT. The last
    // few bits of the remaining residual may grow in relative terms.
    let image = Array2::from_shape_fn((1, 17), |(_, x)| 0.1 + ((17 * x) % 7) as f32 / 8.0);
    let mut taps = Array2::from_elem((11, 11), 1e-11);
    taps[[5, 5]] = 1.0;
    let cfg = Fista::new()
        .boundary(Boundary::Periodic)
        .lambda(0.0)
        .iterations(35);
    let (x, report) = known_psf::fista_with(&image, &taps, &cfg).unwrap();
    assert_eq!(report.stop_reason, StopReason::MaxIterations);
    assert_eq!(report.iterations, 35);
    assert!(mse(&x, &image) < 1e-12);
}

#[test]
fn divergence_discards_history_after_the_returned_estimate() {
    let image = array![[1.0, 0.25, 0.5, 2.0]];
    let kernel = array![[0.25, 0.5, 0.25]];
    let cfg = Landweber::new()
        .boundary(Boundary::Reflect)
        .step_size(Some(3.0))
        .positivity(false);
    let (x, report) =
        known_psf::landweber_with(&image, &kernel, &cfg.clone().iterations(25)).unwrap();
    assert_eq!(report.stop_reason, StopReason::Divergence);
    assert!(report.iterations > 0);
    let (best, history) =
        known_psf::landweber_with(&image, &kernel, &cfg.iterations(report.iterations)).unwrap();
    assert_eq!(x, best);
    assert_eq!(report.objective_history, history.objective_history);
    assert_eq!(report.residual_history, history.residual_history);

    let unstable = Ista::new().lambda(0.1).step_size(Some(20.0)).iterations(8);
    let (x, report) = known_psf::ista_with(&image, &array![[1.0]], &unstable).unwrap();
    assert_eq!(x, image);
    assert_eq!(report.stop_reason, StopReason::Divergence);
    assert_eq!(report.iterations, 0);
    assert!(report.objective_history.is_empty());
}

#[test]
fn nonnegative_haar_shrinkage_solves_the_joint_constraint() {
    // At the solution two detail coefficients are positive and one is
    // zero. Their subgradient [1, 0, 0, -1] cancels the data gradient
    // except for an outward descent direction at the active lower bound.
    let image = array![[1.5, 0.25], [0.25, -1.5]];
    let cfg = Ista::new()
        .basis(SparseBasis::Haar)
        .lambda(1.0)
        .step_size(Some(1.0))
        .iterations(1);
    let (x, _) = known_psf::ista_with(&image, &array![[1.0]], &cfg).unwrap();
    assert_eq!(x, array![[0.5, 0.25], [0.25, 0.0]]);
}

#[test]
fn bright_samples_do_not_erase_neighboring_haar_details() {
    let image = array![[1.0_f32, 0.0], [1e25, 1e25]];
    let cfg = Fista::new()
        .basis(SparseBasis::Haar)
        .lambda(0.1)
        .step_size(Some(1.0))
        .iterations(1);
    let run = |image| {
        known_psf::fista_with(image, &array![[1.0]], &cfg)
            .unwrap()
            .0
    };
    let result = run(&image);
    assert_eq!(result, run(&image.t().to_owned()).t());
    assert_eq!(result, array![[0.95, 0.15], [1e25, 1e25]]);
}
