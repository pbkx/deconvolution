//! Cross-check default settings and sample types for every fixed-PSF array solver.

mod common;

use common::scenes::{max_error, mse, photo};
use deconvolution::iterative::RichardsonLucy;
use deconvolution::nd::{NdSample, known_psf, microscopy as volume};
use deconvolution::optimization::Cgls;
use deconvolution::psf::basic::{gaussian2d, gaussian3d};
use deconvolution::simulate::blur::{blur_3d_with, blur_with};
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::{Boundary, Result};
use ndarray::{Array2, Array3, Axis};

type Restore<A> = fn(&A, &A) -> Result<A>;
type Solver<T> = (&'static str, Restore<Array2<T>>, Restore<Array3<T>>);

/// Pair each default image solver with its volume counterpart.
fn solvers<T: NdSample>() -> [Solver<T>; 22] {
    macro_rules! with_report {
        ($name:ident) => {
            (
                stringify!($name),
                |image, psf| known_psf::$name(image, psf).map(|(x, _)| x),
                |volume, psf| volume::$name(volume, psf).map(|(x, _)| x),
            )
        };
    }

    [
        with_report!(richardson_lucy),
        with_report!(richardson_lucy_tv),
        with_report!(landweber),
        with_report!(van_cittert),
        with_report!(tikhonov_miller),
        with_report!(ictm),
        with_report!(nnls),
        with_report!(bvls),
        with_report!(ista),
        with_report!(fista),
        with_report!(mrnsd),
        with_report!(cgls),
        with_report!(wpl),
        with_report!(hybr),
        with_report!(cmle),
        with_report!(gmle),
        with_report!(qmle),
        with_report!(damped_richardson_lucy),
        with_report!(unsupervised_wiener),
        ("wiener", known_psf::wiener, volume::wiener),
        (
            "regularized_inverse_filter",
            known_psf::regularized_inverse_filter,
            volume::regularized_inverse_filter,
        ),
        (
            "tikhonov_inverse_filter",
            known_psf::tikhonov_inverse_filter,
            volume::tikhonov_inverse_filter,
        ),
    ]
}

#[test]
fn flat_images_and_volumes_stay_flat_up_to_the_border() {
    let image = Array2::from_elem((24, 31), 0.6_f32);
    let psf = gaussian2d((9, 7), 1.6).unwrap();
    let volume = Array3::from_elem((4, 9, 13), 0.6_f32);
    let kernel = gaussian3d((3, 5, 5), 0.9).unwrap();
    for (name, solve_2d, solve_3d) in solvers() {
        let error = max_error(&solve_2d(&image, psf.as_array()).unwrap(), &image);
        let volume_error = max_error(&solve_3d(&volume, kernel.as_array()).unwrap(), &volume);
        // The sparse solvers shrink by their threshold by design.
        let limit = if name.contains("ista") { 0.002 } else { 1e-4 };
        assert!(
            error < limit && volume_error < limit,
            "{name}: {error}, {volume_error}"
        );
    }
}

#[test]
fn solvers_do_not_depend_on_the_sample_scale() {
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    let image = blur_with(&photo(40, 5), &psf, Boundary::Reflect).unwrap();
    let kernel = gaussian3d((3, 5, 5), 0.9).unwrap();
    let object = Array3::from_shape_fn((4, 9, 13), |(z, y, x)| {
        0.1 + ((z * 239 + y * 99 + x * 13) % 87) as f32 * 0.01
    });
    let volume = blur_3d_with(&object, &kernel, Boundary::Reflect).unwrap();
    for (name, solve_2d, solve_3d) in solvers() {
        let expected = solve_2d(&image, psf.as_array()).unwrap();
        let expected_volume = solve_3d(&volume, kernel.as_array()).unwrap();
        for exponent in [-100, -20, 16, 100] {
            let scale = 2.0_f32.powi(exponent);
            let restored = solve_2d(&(&image * scale), psf.as_array()).unwrap() / scale;
            let result = solve_3d(&(&volume * scale), kernel.as_array()).unwrap() / scale;
            let error = max_error(&restored, &expected);
            let volume_error = max_error(&result, &expected_volume);
            assert!(
                error < 5e-3 && volume_error < 5e-3,
                "{name} at 2^{exponent}: {error}, {volume_error}"
            );
        }
    }
}

#[test]
fn every_solver_sharpens_a_photo_with_default_settings() {
    let sharp = photo(96, 6);
    let psf = gaussian2d((11, 11), 1.6).unwrap();
    let blurred = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    let observed = add_gaussian_noise(&blurred, 0.005, 17).unwrap();
    let before = mse(&observed, &sharp);
    for (name, solve, _) in solvers() {
        let after = mse(&solve(&observed, psf.as_array()).unwrap(), &sharp);
        // These two filters deliberately suppress more high-frequency detail.
        let limit = match name {
            "damped_richardson_lucy" | "tikhonov_inverse_filter" => 0.97,
            _ => 0.9,
        };
        assert!(after < limit * before, "{name}: {after} vs {before}");
    }
}

#[test]
fn default_least_squares_solvers_do_not_amplify_noise() {
    // A smooth scene has little detail to gain, so every extra iteration hurts.
    let sharp = Array2::from_shape_fn((80, 80), |(y, x)| {
        let blob = |cy: f32, cx: f32, width: f32| {
            (-((y as f32 - cy).powi(2) + (x as f32 - cx).powi(2)) / (2.0 * width * width)).exp()
        };
        0.1 + 0.6 * blob(30.0, 26.0, 9.0) + 0.3 * blob(52.0, 55.0, 7.0)
    });
    let psf = gaussian2d((11, 11), 1.5).unwrap();
    let blurred = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
    let image = add_gaussian_noise(&blurred, 0.01, 41).unwrap();
    let before = mse(&image, &sharp);
    for (name, solve, _) in solvers() {
        // Van Cittert and damped RL retain noise in the initial estimate.
        if matches!(
            name,
            "van_cittert"
                | "damped_richardson_lucy"
                | "tikhonov_inverse_filter"
                | "regularized_inverse_filter"
        ) {
            continue;
        }
        let after = mse(&solve(&image, psf.as_array()).unwrap(), &sharp);
        let limit = if name.ends_with("wiener") { 0.3 } else { 0.5 };
        assert!(after < limit * before, "{name}: {after} vs {before}");
    }
}

#[test]
fn double_precision_arrays_and_single_slices_match_the_image_solver() {
    let image = photo(24, 15);
    let psf = gaussian2d((5, 5), 1.0).unwrap().into_inner();
    let double = image.mapv(f64::from);
    let taps = psf.mapv(f64::from);
    let slice = double.clone().insert_axis(Axis(0));
    let kernel = taps.clone().insert_axis(Axis(0));
    for ((name, single, _), (_, solve_2d, solve_3d)) in solvers().into_iter().zip(solvers()) {
        let expected = single(&image, &psf).unwrap().mapv(f64::from);
        assert_eq!(solve_2d(&double, &taps).unwrap(), expected, "{name}");
        let restored = solve_3d(&slice, &kernel).unwrap();
        assert_eq!(restored, expected.insert_axis(Axis(0)), "{name}");
    }
}

#[cfg(feature = "f16")]
#[test]
fn half_precision_volumes_round_the_single_precision_result() {
    use half::f16;

    let samples = Array3::from_shape_fn((3, 5, 7), |(z, y, x)| {
        f16::from_f32((z + y + x) as f32 / 15.0)
    });
    let psf = gaussian3d((3, 3, 3), 0.9)
        .unwrap()
        .into_inner()
        .mapv(f16::from_f32);
    let volume = samples.mapv(f16::to_f32);
    let taps = psf.mapv(f16::to_f32);
    for ((name, _, single), (_, _, half)) in solvers().into_iter().zip(solvers()) {
        let expected = single(&volume, &taps).unwrap().mapv(f16::from_f32);
        assert_eq!(half(&samples, &psf).unwrap(), expected, "{name}");
    }
}

#[test]
fn volumes_support_every_boundary_and_solver_family() {
    let sharp = Array3::from_shape_fn((10, 20, 20), |(z, y, x)| {
        let near = |cz: f32, cy: f32, cx: f32| {
            (-((z as f32 - cz).powi(2) + (y as f32 - cy).powi(2) + (x as f32 - cx).powi(2)) / 4.0)
                .exp()
        };
        0.05 + near(0.0, 8.0, 8.0) + 0.7 * near(6.0, 13.0, 19.0)
    });
    let psf = gaussian3d((5, 7, 7), 1.0).unwrap();
    let error = |restored: &Array3<f32>| {
        (restored - &sharp)
            .mapv(|value| value * value)
            .mean()
            .unwrap()
    };
    for boundary in [Boundary::Zero, Boundary::Reflect, Boundary::Periodic] {
        let blurred = blur_3d_with(&sharp, &psf, boundary).unwrap();
        let config = RichardsonLucy::new().iterations(60).boundary(boundary);
        let (restored, _) =
            volume::richardson_lucy_with(&blurred, psf.as_array(), &config).unwrap();
        assert!(error(&restored) < 0.3 * error(&blurred), "{boundary:?}");
        let config = Cgls::new().boundary(boundary);
        let (restored, _) = volume::cgls_with(&blurred, psf.as_array(), &config).unwrap();
        assert!(error(&restored) < 0.3 * error(&blurred), "{boundary:?}");
    }
}

#[test]
fn default_penalties_do_not_erase_small_objects_in_volumes() {
    // A weight that suits images flattened these beads.
    let sharp = Array3::from_shape_fn((20, 40, 40), |(z, y, x)| {
        let near = |cz: f32, cy: f32, cx: f32| {
            let squared =
                (z as f32 - cz).powi(2) + (y as f32 - cy).powi(2) + (x as f32 - cx).powi(2);
            1.0 / (1.0 + (4.0 * (squared.sqrt() - 1.5)).exp())
        };
        0.02 + near(6.0, 12.0, 14.0) + near(12.0, 26.0, 10.0) + near(10.0, 18.0, 30.0)
    });
    let psf = gaussian3d((9, 9, 9), 1.6).unwrap();
    let blurred = blur_3d_with(&sharp, &psf, Boundary::Reflect).unwrap();
    let mut image = blurred;
    for (mut plane, seed) in image.outer_iter_mut().zip(1..) {
        let noisy = add_gaussian_noise(&plane.to_owned(), 0.004, seed).unwrap();
        plane.assign(&noisy);
    }
    let error = |restored: &Array3<f32>| {
        (restored - &sharp)
            .mapv(|value| value * value)
            .mean()
            .unwrap()
    };
    let psf = psf.as_array();
    let results = [
        volume::cmle(&image, psf),
        volume::gmle(&image, psf),
        volume::richardson_lucy_tv(&image, psf),
    ];
    for result in results {
        let (before, after) = (error(&image), error(&result.unwrap().0));
        assert!(after < 0.2 * before, "{after} vs {before}");
    }
}
