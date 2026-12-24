//! Known answers for Wiener and inverse filters.

mod common;

use common::scenes::{border_mse, luma8, max_error, mse, photo, photograph, unit_range};
use deconvolution::nd::{known_psf, microscopy as volume};
use deconvolution::optimization::Nnls;
use deconvolution::psf::basic::{gaussian2d, motion_linear};
use deconvolution::simulate::blur::{blur_3d_with, blur_with};
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::spectral::{
    self, RegOperator2D, RegOperator3D, RegularizedInverseFilter, TikhonovInverseFilter,
    UnsupervisedWiener, Wiener, wiener,
};
use deconvolution::{
    Boundary, ChannelMode, Error, Kernel2D, Kernel3D, Padding, RangePolicy, Transfer2D, Transfer3D,
};
use image::{DynamicImage, ImageBuffer, Luma, Rgb, Rgba};
use ndarray::{Array2, Array3, Axis, Slice, array};
use num_complex::Complex32;

#[test]
fn a_single_slice_volume_matches_the_image_filter() {
    let psf = motion_linear(7.0, 20.0).unwrap().into_inner();
    let image = photo(32, 4);
    let slice = image.clone().insert_axis(Axis(0));
    let kernel = psf.clone().insert_axis(Axis(0));
    let flat = known_psf::wiener(&image, &psf).unwrap();
    let deep = volume::wiener(&slice, &kernel).unwrap();
    assert!(max_error(&flat, &deep.index_axis_move(Axis(0), 0)) < 1e-5);
}

#[test]
fn unsupervised_wiener_is_close_to_the_best_fixed_ratio() {
    for (sigma, noise) in [(1.2, 0.002), (2.0, 0.01), (1.5, 0.05)] {
        let sharp = photo(96, 13);
        let psf = gaussian2d((13, 13), sigma).unwrap();
        let blurred = blur_with(&sharp, &psf, Boundary::Reflect).unwrap();
        let image = add_gaussian_noise(&blurred, noise, 29).unwrap();
        let best = (0..40)
            .map(|step| {
                let config = Wiener::new().nsr(10.0_f32.powf(-6.0 + 0.2 * step as f32));
                mse(
                    &known_psf::wiener_with(&image, psf.as_array(), &config).unwrap(),
                    &sharp,
                )
            })
            .fold(f32::INFINITY, f32::min);
        let config = UnsupervisedWiener::new();
        let (restored, _) =
            known_psf::unsupervised_wiener_with(&image, psf.as_array(), &config).unwrap();
        let loss = 10.0 * (mse(&restored, &sharp) / best).log10();
        assert!(loss < 0.3, "sigma {sigma}, noise {noise}: {loss} dB");
    }
}

#[test]
fn wiener_does_not_wrap_opposite_borders() {
    // Bright left half, dark right half: periodic filtering rings at both sides.
    let scene = Array2::from_shape_fn((96, 96), |(_, x)| if x < 48 { 0.9 } else { 0.1 });
    let psf = gaussian2d((13, 13), 2.0).unwrap();
    let (_, image) = photograph(&scene, &psf, 24);
    let run = |config: &Wiener| {
        let restored = known_psf::wiener_with(&image, psf.as_array(), config).unwrap();
        let left = (restored[[24, 0]] - 0.9).abs();
        left.max((restored[[24, 47]] - 0.1).abs())
    };
    let config = Wiener::new().nsr(1e-3);
    assert!(run(&config) < 0.05);
    assert!(run(&config.padding(Padding::None)) > 0.2);
}

#[test]
fn estimated_surroundings_beat_every_assumption() {
    let scene = photo(112, 21);
    let psf = motion_linear(9.0, 30.0).unwrap();
    let (sharp, blurred) = photograph(&scene, &psf, 16);
    let image = add_gaussian_noise(&blurred, 0.003, 7).unwrap();
    let psf = psf.into_inner();
    let solve = |boundary: Option<Boundary>| {
        let mut nnls = Nnls::new().iterations(40);
        let mut filter = Wiener::new();
        if let Some(boundary) = boundary {
            nnls = nnls.boundary(boundary);
            filter = filter.boundary(boundary);
        }
        [
            known_psf::nnls_with(&image, &psf, &nnls).unwrap().0,
            known_psf::wiener_with(&image, &psf, &filter).unwrap(),
        ]
        .map(|restored| border_mse(&restored, &sharp))
    };
    let estimated = solve(None);
    let input = border_mse(&image, &sharp);
    assert!(estimated.iter().all(|error| *error < 0.6 * input));
    for boundary in [
        Boundary::Zero,
        Boundary::Replicate,
        Boundary::Reflect,
        Boundary::Symmetric,
        Boundary::Periodic,
    ] {
        for (assumed, estimated) in solve(Some(boundary)).iter().zip(&estimated) {
            assert!(
                estimated < assumed,
                "{boundary:?}: {estimated} vs {assumed}"
            );
        }
    }
}

#[test]
fn compressed_photos_do_not_trigger_over_sharpening() {
    // Dropping fine detail, as JPEG does, hides the noise where it is measured.
    let scene = photo(128, 23);
    let psf = gaussian2d((11, 11), 1.5).unwrap();
    let (sharp, blurred) = photograph(&scene, &psf, 16);
    let noisy = add_gaussian_noise(&blurred, 0.012, 11).unwrap();
    let smoothing = gaussian2d((5, 5), 0.8).unwrap();
    let image = luma8(&blur_with(&noisy, &smoothing, Boundary::Reflect).unwrap());
    let before = mse(&unit_range(&image), &sharp);
    let restored = unit_range(&wiener(&image, &psf).unwrap());
    assert!(mse(&restored, &sharp) < before);
    let restored = unit_range(&deconvolution::optimization::cgls(&image, &psf).unwrap().0);
    assert!(mse(&restored, &sharp) < before);
}

#[test]
fn filters_keep_the_mean_brightness() {
    let flat = Array2::from_elem((20, 24), 0.7_f32);
    let psf = gaussian2d((7, 7), 1.2).unwrap().into_inner();
    let restored = known_psf::wiener_with(&flat, &psf, &Wiener::new().nsr(0.5)).unwrap();
    assert!(max_error(&restored, &flat) < 1e-5);
}

/// Scene, blurred volume, and PSF without an optical-section response.
///
/// Defocus spreads light without losing any, so every plane of a widefield PSF
/// has the same sum. The blurred volume then says nothing about brightness changes
/// along the optical axis, and a filter must not try to restore them.
fn widefield() -> (Array3<f32>, Array3<f32>, Kernel3D) {
    let mut psf = Array3::from_shape_fn((13, 21, 21), |(z, y, x)| {
        let defocus = 0.6 * (z as f32 - 6.0);
        let squared = (y as f32 - 10.0).powi(2) + (x as f32 - 10.0).powi(2);
        (-squared / (2.0 * (1.2 + defocus * defocus))).exp()
    });
    let planes = psf.len_of(Axis(0)) as f32;
    for mut plane in psf.outer_iter_mut() {
        plane /= planes * plane.sum();
    }
    let psf = Kernel3D::new(psf).unwrap();
    let scene = Array3::from_shape_fn((36, 52, 52), |(z, y, x)| {
        let near = |value: usize, step: usize| (value % step) as f32 - step as f32 / 2.0;
        let squared = near(z, 12).powi(2) + near(y, 12).powi(2) + near(x, 12).powi(2);
        0.05 + z as f32 / 36.0 / (1.0 + (2.0 * (squared.sqrt() - 3.0)).exp())
    });
    let blurred = blur_3d_with(&scene, &psf, Boundary::Reflect).unwrap();
    let cut = |input: &Array3<f32>| {
        input
            .slice_each_axis(|axis| Slice::from(6..axis.len - 6))
            .to_owned()
    };
    (cut(&scene), cut(&blurred), psf)
}

fn volume_mse(actual: &Array3<f32>, expected: &Array3<f32>) -> f32 {
    (actual - expected)
        .mapv(|value| value * value)
        .mean()
        .unwrap()
}

#[test]
fn widefield_volumes_do_not_drift_between_slices() {
    let (sharp, image, psf) = widefield();
    let restored = volume::wiener(&image, psf.as_array()).unwrap();
    let (before, after) = (volume_mse(&image, &sharp), volume_mse(&restored, &sharp));
    assert!(after < before, "{after} vs {before}");
    let drift = |volume: &Array3<f32>| {
        volume
            .outer_iter()
            .zip(sharp.outer_iter())
            .map(|(actual, target)| (actual.mean().unwrap() - target.mean().unwrap()).powi(2))
            .sum::<f32>()
    };
    assert!(drift(&restored) < drift(&image));
}

#[test]
fn tiny_fixed_nsr_uses_the_supplied_ratio_and_preserves_psf_zeros() {
    let image = array![[1.0_f32, -1.0, 1.0, -1.0]];
    // Only the Nyquist frequency is present. Its blur gain is (b - a) / (a + b).
    let nsr = 1e-11_f32;
    let config = Wiener::new().nsr(nsr).padding(Padding::None);
    let taps = array![[100_000.0_f32, 100_001.0]];
    let h = 1.0_f64 / 200_001.0;
    let expected = (h / (h * h + f64::from(nsr))) as f32;
    for scale in [1.0, -2.0, 2.0_f32.powi(-100), 2.0_f32.powi(100)] {
        let restored = known_psf::wiener_with(&image, &(&taps * scale), &config).unwrap();
        assert_eq!(restored, &image * expected);
    }

    // Rounding the three normalized taps separately breaks this exact null.
    let null = array![[1.0, 3.0, 2.0]];
    let restored = known_psf::wiener_with(&image, &null, &config).unwrap();
    assert_eq!(restored, Array2::<f32>::zeros(image.dim()));

    // A box spanning the full period has only DC, even where the transform
    // leaves a tiny nonzero remainder at an odd length.
    let config = config.nsr(1e-40);
    for width in [3, 7, 11, 16, 31] {
        let input = Array2::from_shape_fn((1, width), |(_, x)| (x % 2) as f32);
        let psf = Array2::ones(input.dim());
        let restored = known_psf::wiener_with(&input, &psf, &config).unwrap();
        assert!(restored.iter().all(|&v| v == input.mean().unwrap()));
    }
}

#[test]
fn identity_filter_keeps_faint_and_bright_samples_together() {
    let image = array![[f32::MAX, 1.0, f32::from_bits(1), -1.0, -f32::MAX]];
    let config = Wiener::new().nsr(0.0);
    let restored = known_psf::wiener_with(&image, &array![[1.0]], &config).unwrap();
    assert_eq!(restored, image);
}

#[test]
fn inverse_filters_handle_missing_frequencies_and_keep_the_mean() {
    let input = DynamicImage::ImageLuma8(ImageBuffer::from_fn(8, 3, |x, _| {
        Luma([if x % 2 == 0 { 150 } else { 50 }])
    }));
    let psf = Kernel2D::new(array![[1.0, 1.0]]).unwrap();
    assert_eq!(
        spectral::naive_inverse_filter(&input, &psf).unwrap_err(),
        Error::ConvergenceFailure
    );
    for restored in [
        spectral::inverse_filter(&input, &psf),
        spectral::truncated_inverse_filter(&input, &psf),
        spectral::tikhonov_inverse_filter_with(
            &input,
            &psf,
            &spectral::TikhonovInverseFilter::new().padding(Padding::None),
        ),
        spectral::regularized_inverse_filter_with(
            &input,
            &psf,
            &spectral::RegularizedInverseFilter::new().padding(Padding::None),
        ),
    ] {
        assert!(
            restored
                .unwrap()
                .to_luma8()
                .pixels()
                .all(|pixel| pixel[0] == 100)
        );
    }
}

#[test]
fn paired_autocorrelations_use_both_frequencies_and_ignore_common_scale() {
    // A cosine has energy at positive and negative frequency one. The two
    // supplied ratios are 1 and 3, so the real gain is (1/2 + 1/4) / 2.
    let input = array![[5.0_f32, 1.0, -3.0, 1.0]];
    for scale in [1.0_f32, 1e-30, 1e30] {
        let spectrum = |values: Array2<f32>| {
            Transfer2D::new(values.mapv(|value| Complex32::new(value * scale, 0.0))).unwrap()
        };
        let config = Wiener::new()
            .noise_autocorr(spectrum(array![[0.0, 1.0, 0.0, 3.0]]))
            .image_autocorr(spectrum(array![[1.0, 1.0, 1.0, 1.0]]));
        let restored = known_psf::wiener_with(&input, &array![[1.0]], &config).unwrap();
        assert!(max_error(&restored, &array![[2.5, 1.0, -0.5, 1.0]]) < 1e-6);
    }
}

#[test]
fn grid_validation_uses_array_rank_even_for_one_slice() {
    let image = array![[1.0_f32, 2.0, 3.0]];
    let kernel = array![[1.0_f32]];
    let slice = image.clone().insert_axis(Axis(0));
    let psf = kernel.clone().insert_axis(Axis(0));
    let two = Wiener::new().padding(Padding::Explicit2(1, 3));
    let three = Wiener::new().padding(Padding::Explicit3(1, 1, 3));
    assert_eq!(
        known_psf::wiener_with(&image, &kernel, &three).unwrap_err(),
        Error::InvalidParameter
    );
    assert_eq!(
        volume::wiener_with(&slice, &psf, &two).unwrap_err(),
        Error::InvalidParameter
    );
    assert_eq!(
        known_psf::wiener_with(&image, &kernel, &two).unwrap(),
        volume::wiener_with(&slice, &psf, &three)
            .unwrap()
            .index_axis_move(Axis(0), 0)
    );
    let invalid = Wiener::new().padding(Padding::Explicit2(usize::MAX, 3));
    assert_eq!(
        known_psf::wiener_with(&image, &kernel, &invalid).unwrap_err(),
        Error::InvalidParameter
    );
}

#[test]
fn auto_fit_ignores_hidden_color_in_premultiplied_mode() {
    let kernel = gaussian2d((5, 5), 1.1).unwrap();
    let config = UnsupervisedWiener::new().channel_mode(ChannelMode::PremultipliedAlpha);
    let restore = |hidden| {
        let image = DynamicImage::ImageRgba8(ImageBuffer::from_fn(12, 13, |x, y| {
            if x < 5 {
                Rgba([hidden, 0, hidden, 0])
            } else {
                Rgba([(10 * x + 4 * y) as u8, 120, 90, 255])
            }
        }));
        spectral::unsupervised_wiener_with(&image, &kernel, &config).unwrap()
    };
    let (dark, first) = restore(0);
    let (light, second) = restore(255);
    assert_eq!(first, second);
    for (a, b) in dark.to_rgba8().pixels().zip(light.to_rgba8().pixels()) {
        if a[3] != 0 {
            assert_eq!(a, b);
        } else {
            assert_eq!(a[0], 0);
            assert_eq!(b[0], 255);
        }
    }
}

#[test]
fn fixed_wiener_inverts_even_off_center_psfs_on_a_periodic_volume() {
    let input = Array3::from_shape_fn((3, 5, 7), |(z, y, x)| (z * 35 + y * 7 + x) as f32);
    let mut taps = Array3::zeros((2, 4, 2));
    taps[[0, 0, 0]] = 0.125;
    taps[[1, 2, 1]] = 0.875;
    let psf = Kernel3D::new(taps).unwrap();
    let blurred = blur_3d_with(&input, &psf, Boundary::Periodic).unwrap();
    let config = Wiener::new().nsr(0.0).padding(Padding::None);
    let restored = volume::wiener_with(&blurred, psf.as_array(), &config).unwrap();
    assert!(
        input
            .iter()
            .zip(restored)
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
}

#[test]
fn custom_volume_operator_is_rejected_for_an_image() {
    let image = DynamicImage::new_luma8(6, 5);
    let psf = Kernel2D::new(array![[1.0]]).unwrap();
    let kernel = Kernel3D::new(array![[[1.0]]]).unwrap();
    let config = spectral::RegularizedInverseFilter::new()
        .regularizer_3d(spectral::RegOperator3D::CustomKernel(&kernel));
    assert_eq!(
        spectral::regularized_inverse_filter_with(&image, &psf, &config).unwrap_err(),
        Error::InvalidParameter
    );
}

#[test]
fn periodic_boundary_preserves_the_frame_period() {
    let input = photo(31, 7);
    let kernel = Kernel2D::new(array![[0.4, 0.6]]).unwrap();
    let blurred = blur_with(&input, &kernel, Boundary::Periodic).unwrap();
    let config = Wiener::new().nsr(0.0).boundary(Boundary::Periodic);
    let restored = known_psf::wiener_with(&blurred, kernel.as_array(), &config).unwrap();
    assert!(max_error(&restored, &input) < 1e-5);

    let image = luma8(&input);
    let config = spectral::RegularizedInverseFilter::new().boundary(Boundary::Periodic);
    let solve =
        |config| spectral::regularized_inverse_filter_with(&image, &kernel, config).unwrap();
    assert_eq!(solve(&config), solve(&config.padding(Padding::None)));
}

#[test]
fn automatic_padding_accounts_for_the_penalty_and_ignores_storage_zeros() {
    let image = DynamicImage::ImageRgb32F(ImageBuffer::from_fn(32, 5, |x, _| {
        Rgb([if x < 16 { 1.0 } else { 0.0 }; 3])
    }));
    // The blur acts only vertically, but the regularizer also couples columns.
    let psf = Kernel2D::new(array![[0.125], [0.75], [0.125]]).unwrap();
    let padded = deconvolution::psf::support::pad_to(&psf, (8, 7)).unwrap();
    let config = spectral::RegularizedInverseFilter::new()
        .regularizer(spectral::RegOperator2D::Gradient)
        .lambda(0.3);
    let edge = |kernel: &Kernel2D, config: &spectral::RegularizedInverseFilter<'_>| {
        spectral::regularized_inverse_filter_with(&image, kernel, config)
            .unwrap()
            .to_rgb32f()
            .get_pixel(31, 2)[0]
    };
    assert!(edge(&psf, &config) < 0.05);
    assert!(edge(&psf, &config.boundary(Boundary::Reflect)).abs() < 0.01);
    assert!(edge(&psf, &config.boundary(Boundary::Periodic)) > 0.15);
    assert_eq!(edge(&psf, &config), edge(&padded, &config));

    let input = photo(31, 7);
    for config in [Wiener::new(), Wiener::new().nsr(0.01)] {
        let restore = |kernel| known_psf::wiener_with(&input, kernel, &config).unwrap();
        assert!(max_error(&restore(psf.as_array()), &restore(padded.as_array())) < 1e-6);
    }
}

#[test]
fn spectral_outputs_are_clipped_before_narrowing() {
    // Inverting the Nyquist gain of 1/2 yields finite values outside f32.
    let input = array![[f32::MAX, -f32::MAX]];
    let kernel = Kernel2D::new(array![[1.0, 3.0]]).unwrap();
    let config = Wiener::new().nsr(0.0).padding(Padding::None);
    let run = |config: &Wiener| known_psf::wiener_with(&input, kernel.as_array(), config);
    assert_eq!(run(&config).unwrap_err(), Error::NonFiniteInput);
    let config = config.range_policy(RangePolicy::Clamp01);
    assert_eq!(run(&config).unwrap(), array![[1., 0.]]);

    let inverse = RegularizedInverseFilter::new()
        .padding(Padding::None)
        .lambda(0.0);
    let restore = |config: &RegularizedInverseFilter<'_>| {
        known_psf::regularized_inverse_filter_with(&input, kernel.as_array(), config)
    };
    assert_eq!(restore(&inverse).unwrap_err(), Error::NonFiniteInput);
    assert_eq!(
        restore(&inverse.range_policy(RangePolicy::Clamp01)).unwrap(),
        array![[1., 0.]]
    );

    let image = DynamicImage::ImageRgb32F(ImageBuffer::from_fn(2, 1, |x, _| {
        Rgb([input[[0, x as usize]]; 3])
    }));
    let inverse = spectral::InverseFilter::new().range_policy(RangePolicy::Clamp01);
    let expected = [1., 1., 1., 0., 0., 0.];
    let restored = spectral::inverse_filter_with(&image, &kernel, &inverse).unwrap();
    assert_eq!(restored.to_rgb32f().into_raw(), expected);
    let config = config.channel_mode(ChannelMode::LumaOnly);
    let restored = spectral::wiener_with(&image, &kernel, &config).unwrap();
    assert_eq!(restored.to_rgb32f().into_raw(), expected);
}

#[test]
fn uniform_gains_preserve_small_contributions() {
    // Prime-length FFTs may introduce roundoff even for a centered impulse.
    let input = Array2::from_shape_fn((1, 83), |(_, x)| if x == 0 { 1e31_f32 } else { 1.0 });
    let kernel = array![[0., 100., 0.]];
    let restored = known_psf::wiener_with(&input, &kernel, &Wiener::new().nsr(0.0)).unwrap();
    assert_eq!(restored, input);

    // The small ratio can contribute a visible offset even if 1 + nsr rounds to 1.
    let input = array![[1e20_f32, 0.0]];
    let restored = known_psf::wiener_with(&input, &kernel, &Wiener::new().nsr(1e-20)).unwrap();
    assert!((restored[[0, 1]] - 0.5).abs() < 1e-7);
}

#[test]
fn fitting_with_history_keeps_the_same_solution_and_stopping_point() {
    let input = photo(40, 13);
    let kernel = gaussian2d((7, 7), 1.3).unwrap();
    let image = blur_with(&input, &kernel, Boundary::Reflect).unwrap();
    for (min, max) in [(1, 1), (3, 30), (10, 14)] {
        let run = |history| {
            let config = UnsupervisedWiener::new()
                .min_iterations(min)
                .max_iterations(max)
                .collect_history(history);
            known_psf::unsupervised_wiener_with(&image, kernel.as_array(), &config).unwrap()
        };
        let (plain, expected) = run(false);
        let (recorded, mut report) = run(true);
        assert_eq!(plain, recorded);
        assert_eq!(report.iterations, report.objective_history.len());
        assert_eq!(report.iterations, report.residual_history.len());
        assert!(
            report
                .objective_history
                .windows(2)
                .all(|pair| pair[1] <= pair[0])
        );
        assert!(
            report
                .residual_history
                .iter()
                .all(|v| v.is_finite() && *v >= 0.0)
        );
        report.objective_history.clear();
        report.residual_history.clear();
        assert_eq!(report, expected);
    }
}

#[test]
fn regularized_inverse_filters_restore_volumes() {
    let (sharp, image, psf) = widefield();
    let before = volume_mse(&image, &sharp);
    let restore = |config: &RegularizedInverseFilter<'_>| {
        volume::regularized_inverse_filter_with(&image, psf.as_array(), config)
    };
    let curvature = restore(&RegularizedInverseFilter::new()).unwrap();
    assert!(volume_mse(&curvature, &sharp) < 0.5 * before);
    let config = TikhonovInverseFilter::new();
    let intensity = volume::tikhonov_inverse_filter_with(&image, psf.as_array(), &config).unwrap();
    assert!(volume_mse(&intensity, &sharp) < 0.5 * before);

    // The built-in Laplacian includes the depth axis.
    let mut stencil = Array3::zeros((3, 3, 3));
    for index in [
        (0, 1, 1),
        (2, 1, 1),
        (1, 0, 1),
        (1, 2, 1),
        (1, 1, 0),
        (1, 1, 2),
    ] {
        stencil[index] = -1.0;
    }
    stencil[(1, 1, 1)] = 6.0;
    let stencil = Kernel3D::new(stencil).unwrap();
    let custom = RegOperator3D::CustomKernel(&stencil);
    let config = RegularizedInverseFilter::new().regularizer_3d(custom);
    assert!(max_error(&restore(&config).unwrap(), &curvature) < 1e-4);

    let flat = Kernel2D::new(Array2::ones((3, 3))).unwrap();
    let config = RegularizedInverseFilter::new().regularizer(RegOperator2D::CustomKernel(&flat));
    assert_eq!(restore(&config).unwrap_err(), Error::DimensionMismatch);
}

#[test]
fn inverse_filters_check_custom_operator_and_padding_rank_even_for_one_slice() {
    let image = array![[1.0_f64, 3.0]];
    let kernel = array![[1.0]];
    let slice = image.clone().insert_axis(Axis(0));
    let psf = kernel.clone().insert_axis(Axis(0));
    let solve_2d = |config: &RegularizedInverseFilter<'_>| {
        known_psf::regularized_inverse_filter_with(&image, &kernel, config)
    };
    let solve_3d = |config: &RegularizedInverseFilter<'_>| {
        volume::regularized_inverse_filter_with(&slice, &psf, config)
    };
    let two = RegularizedInverseFilter::new().padding(Padding::Explicit2(1, 2));
    let three = RegularizedInverseFilter::new().padding(Padding::Explicit3(1, 1, 2));
    assert_eq!(solve_2d(&three).unwrap_err(), Error::InvalidParameter);
    assert_eq!(solve_3d(&two).unwrap_err(), Error::InvalidParameter);

    let flat = Transfer2D::new(Array2::ones(image.dim())).unwrap();
    let deep = Transfer3D::new(Array3::ones(slice.dim())).unwrap();
    let two = two.regularizer(RegOperator2D::CustomTransfer(&flat));
    let three = three.regularizer_3d(RegOperator3D::CustomTransfer(&deep));
    let expected = known_psf::tikhonov_inverse_filter(&image, &kernel).unwrap();
    assert_eq!(solve_2d(&two).unwrap(), expected);
    assert_eq!(solve_3d(&three).unwrap(), expected.insert_axis(Axis(0)));

    let config = RegularizedInverseFilter::new().regularizer(RegOperator2D::CustomTransfer(&flat));
    assert_eq!(solve_3d(&config).unwrap_err(), Error::DimensionMismatch);
    let config =
        RegularizedInverseFilter::new().regularizer_3d(RegOperator3D::CustomTransfer(&deep));
    assert_eq!(solve_2d(&config).unwrap_err(), Error::DimensionMismatch);
    let stencil = Kernel3D::new(Array3::ones((1, 1, 1))).unwrap();
    let config =
        RegularizedInverseFilter::new().regularizer_3d(RegOperator3D::CustomKernel(&stencil));
    assert_eq!(solve_2d(&config).unwrap_err(), Error::DimensionMismatch);
}

#[test]
fn volume_penalties_have_the_expected_gain_along_depth() {
    // The alternating component has Laplacian eigenvalue 4 and mean zero.
    let image = array![[[1.0_f32]], [[3.0]], [[1.0]], [[3.0]]];
    let delta = array![[[1.0]]];
    let expected = |penalty: f32| image.mapv(|x| 2.0 + (x - 2.0) / (1.0 + penalty));
    let curvature = RegularizedInverseFilter::new().padding(Padding::None);
    let result = volume::regularized_inverse_filter_with(&image, &delta, &curvature).unwrap();
    assert!(max_error(&result, &expected(16.0 * 0.001)) < 5e-7);
    let result = volume::tikhonov_inverse_filter(&image, &delta).unwrap();
    assert!(max_error(&result, &expected(0.003)) < 5e-7);
}

#[test]
fn small_penalties_can_have_visible_effects_beside_bright_samples() {
    // With two samples there is a single non-DC mode. The dark sample
    // receives mean * penalty / (1 + penalty), even if 1 + penalty rounds to 1.
    let bright = 1e20_f32;
    let image = array![[bright, 0.0]];
    let delta = array![[0.0_f32, 7.0, 0.0]];
    let depth = array![[[bright]], [[0.0]]];
    let kernel = array![[[7.0_f32]]];
    let custom = Kernel2D::new(array![[1.0]]).unwrap();
    let transfer = Transfer3D::new(Array3::ones(depth.dim())).unwrap();
    for (flat, axial, power) in [
        (
            RegOperator2D::CustomKernel(&custom),
            RegOperator3D::CustomTransfer(&transfer),
            1.0,
        ),
        (RegOperator2D::Gradient, RegOperator3D::Gradient, 4.0),
        (RegOperator2D::Laplacian, RegOperator3D::Laplacian, 16.0),
    ] {
        for weight in [0.0_f32, 1e-20, 1e-10, 0.125, 1e20] {
            let p = f64::from(weight) * power;
            let expected = (0.5 * f64::from(bright) * p / (1.0 + p)) as f32;
            let config = RegularizedInverseFilter::new()
                .padding(Padding::None)
                .lambda(weight);
            let a = known_psf::regularized_inverse_filter_with(
                &image,
                &delta,
                &config.regularizer(flat),
            )
            .unwrap();
            let b = volume::regularized_inverse_filter_with(
                &depth,
                &kernel,
                &config.regularizer_3d(axial),
            )
            .unwrap();
            for value in [a[[0, 1]], b[[1, 0, 0]]] {
                assert!(
                    (value - expected).abs() <= f32::EPSILON * expected,
                    "{weight}, {power}: {value} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn inverse_filters_undo_point_shifts_without_mixing_bright_and_faint_samples() {
    let image = Array3::from_shape_fn((3, 4, 83), |(z, y, x)| {
        if (z, y, x) == (1, 2, 7) {
            1e29_f32
        } else {
            (1 + z * 400 + y * 83 + x) as f32
        }
    });
    // The origin of this even kernel is (1, 1, 2), so the lag is (-1, 1, -2).
    let mut psf = Array3::zeros((2, 3, 4));
    psf[[0, 2, 0]] = 3.0;
    for boundary in [Boundary::Periodic, Boundary::Zero] {
        let expected = Array3::from_shape_fn(image.dim(), |(z, y, x)| {
            if boundary == Boundary::Zero && (z == 0 || y == 3 || x < 2) {
                0.0
            } else {
                image[[(z + 2) % 3, (y + 1) % 4, (x + 81) % 83]]
            }
        });
        let config = RegularizedInverseFilter::new()
            .lambda(0.0)
            .boundary(boundary);
        assert_eq!(
            volume::regularized_inverse_filter_with(&image, &psf, &config).unwrap(),
            expected
        );
        let config = TikhonovInverseFilter::new().lambda(0.0).boundary(boundary);
        assert_eq!(
            volume::tikhonov_inverse_filter_with(&image, &psf, &config).unwrap(),
            expected
        );
    }
}

#[test]
fn folded_taps_and_a_custom_dc_weight_preserve_the_nonzero_mode() {
    let image = array![[1e20_f64, 0.0]];
    // Only the alternating mode acts on the centered observation.
    let weights = Transfer2D::new(array![[
        Complex32::new(1e20, 0.0),
        Complex32::new(1.0, 0.0)
    ]])
    .unwrap();
    let config = RegularizedInverseFilter::new()
        .regularizer(RegOperator2D::CustomTransfer(&weights))
        .lambda(1e-20)
        .padding(Padding::None);
    for psf in [
        array![[1.0]],
        array![[1.0, 0.0, 2.0, 0.0, 1.0]],
        array![[1.0, 1.0, 2.0, -1.0, 1.0]],
    ] {
        let restored = known_psf::regularized_inverse_filter_with(&image, &psf, &config).unwrap();
        assert!((restored[[0, 1]] - 0.5).abs() < 1e-6);
    }
}
