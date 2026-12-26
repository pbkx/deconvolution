//! Known answers for noise estimation and simulation.

mod common;

use common::scenes::photo;
use deconvolution::preprocess::{estimate_noise_sigma, estimate_nsr};
use deconvolution::psf::basic::gaussian2d;
use deconvolution::simulate::blur::blur;
use deconvolution::simulate::noise::{add_gaussian_noise, add_readout_noise};
use deconvolution::spectral::UnsupervisedWiener;
use deconvolution::{Error, Wiener, nd};
use ndarray::{Array2, array};

#[test]
fn noise_estimates_ignore_the_scene() {
    let blurred = blur(&photo(128, 12), &gaussian2d((9, 9), 1.5).unwrap()).unwrap();
    for sigma in [0.01_f32, 0.05] {
        let noisy = add_gaussian_noise(&blurred, sigma, 23).unwrap();
        let estimate = estimate_noise_sigma(&noisy).unwrap();
        assert!((estimate / sigma - 1.0).abs() < 0.25, "{sigma}: {estimate}");
        let nsr = estimate_nsr(&noisy).unwrap();
        assert!(nsr.is_finite() && nsr > 0.0);
    }
}

#[test]
fn invalid_inputs_are_rejected_before_measuring() {
    for (input, error) in [
        (Array2::zeros((0, 2)), Error::EmptyImage),
        (array![[f32::NAN]], Error::NonFiniteInput),
        (array![[1., f32::INFINITY]], Error::NonFiniteInput),
    ] {
        assert_eq!(estimate_noise_sigma(&input).unwrap_err(), error);
        assert_eq!(estimate_nsr(&input).unwrap_err(), error);
    }
}

#[test]
fn flat_and_single_axis_images_have_no_diagonal_detail() {
    for input in [
        Array2::from_elem((6, 7), f32::MAX),
        array![[1., 5., 0.]],
        array![[2.], [4.]],
        array![[0.]],
    ] {
        assert_eq!(estimate_noise_sigma(&input).unwrap(), 0.0);
        assert_eq!(estimate_nsr(&input).unwrap(), f32::EPSILON);
    }
}

#[test]
fn a_single_bright_pixel_cannot_set_the_noise_level() {
    let mut image = Array2::zeros((32, 32));
    image[[16, 16]] = 1.0;
    assert_eq!(estimate_noise_sigma(&image).unwrap(), 0.0);

    let mut noisy = add_gaussian_noise(&image, 0.1, 53).unwrap();
    noisy[[16, 16]] = 1e20;
    assert!((estimate_noise_sigma(&noisy).unwrap() - 0.1).abs() < 0.01);
}

#[test]
fn reversible_offsets_leave_both_estimates_unchanged() {
    let small = array![
        [0., 0., 0., 0., 0., 0., 0., 0.],
        [0., 0., 0., 0., 1., 0., 1., 6.]
    ];
    let field = Array2::from_elem((128, 128), 128.);
    let quantized = |sigma| {
        add_gaussian_noise(&field, sigma, 7)
            .unwrap()
            .mapv(f32::round)
    };
    for image in [small, quantized(0.35), quantized(0.5)] {
        let offset = 2.0_f32.powi(20);
        let shifted = &image + offset;
        assert_eq!(&shifted - offset, image);
        assert_eq!(estimate_noise_sigma(&image), estimate_noise_sigma(&shifted));
        assert_eq!(estimate_nsr(&image), estimate_nsr(&shifted));
    }
}

#[test]
fn sparse_quantization_noise_is_measured_and_regularized() {
    let flat = Array2::from_elem((128, 128), 128.);
    let psf = gaussian2d((9, 9), 1.5).unwrap();
    for sigma in [0.2, 0.35, 0.37] {
        let noisy = add_gaussian_noise(&flat, sigma, 7)
            .unwrap()
            .mapv(f32::round);
        let rms = |image: &Array2<f32>| (image - &flat).mapv(|v| v * v).mean().unwrap().sqrt();
        let measured = estimate_noise_sigma(&noisy).unwrap();
        assert!((measured / rms(&noisy) - 1.).abs() < 0.15);
        let normalized = estimate_noise_sigma(&(&noisy / 255.)).unwrap();
        assert!((normalized * 255. / measured - 1.).abs() < 1e-4);
        let config = Wiener::new().nsr(estimate_nsr(&noisy).unwrap());
        let restored = nd::known_psf::wiener_with(&noisy, psf.as_array(), &config).unwrap();
        assert!(rms(&restored) < rms(&noisy));
    }
}

#[test]
fn scalar_wiener_preserves_the_mean_and_shrinks_deviations() {
    let flat = Array2::from_elem((128, 128), 0.5);
    let noisy = add_gaussian_noise(&flat, 0.01, 7).unwrap();
    let nsr = estimate_nsr(&noisy).unwrap();
    assert!(nsr > 1.0);
    let config = Wiener::new().nsr(nsr);
    let restored = nd::known_psf::wiener_with(&noisy, &array![[1.]], &config).unwrap();
    let mean = noisy.mapv(f64::from).mean().unwrap() as f32;
    for (&value, &input) in restored.iter().zip(&noisy) {
        assert!((value - (mean + (input - mean) / (1. + nsr))).abs() < 1e-6);
    }
    let volume = array![[[1., 3.]], [[1., 3.]]];
    let restored = nd::microscopy::wiener_with(&volume, &array![[[1.]]], &config).unwrap();
    for (&value, &input) in restored.iter().zip(&volume) {
        assert!((value - (2. + (input - 2.) / (1. + nsr))).abs() < 1e-6);
    }
}

#[test]
fn unsupervised_fit_uses_the_configured_fallback_for_flat_images() {
    let input = Array2::from_elem((8, 8), 0.5_f32);
    for (initial, expected) in [(0.25, 0.25), (0.0, 3e-4)] {
        let config = UnsupervisedWiener::new()
            .initial_nsr(initial)
            .collect_history(true);
        let (restored, report) =
            nd::known_psf::unsupervised_wiener_with(&input, &array![[1.]], &config).unwrap();
        assert_eq!(report.estimated_nsr, Some(expected));
        assert_eq!(report.iterations, 0);
        assert!(report.objective_history.is_empty());
        assert!(report.residual_history.is_empty());
        assert_eq!(restored, input);
    }
}

#[test]
fn noise_scales_with_the_samples_and_nsr_is_dimensionless() {
    let image = array![[0., 1., 2.], [3., 4., 7.]];
    // Absolute diagonal coefficients of 0 and 1 give a median of 0.5.
    let sigma = 0.5 / 0.674_489_75;
    let nsr = estimate_nsr(&image).unwrap();
    for scale in [2.0_f32.powi(-120), 1., 255., 65535., 2.0_f32.powi(120)] {
        let scaled = image.mapv(|v| v * scale).reversed_axes();
        assert!((estimate_noise_sigma(&scaled).unwrap() / scale - sigma).abs() < 1e-6);
        assert!((estimate_nsr(&scaled).unwrap() / nsr - 1.0).abs() < 1e-6);
    }
}

#[test]
fn ratio_remains_finite_when_sigma_exceeds_the_sample_range() {
    let image = array![[1., -1.], [-1., 1.]];
    let large = image.mapv(|v| v * f32::MAX);
    assert_eq!(estimate_noise_sigma(&large), Err(Error::NonFiniteInput));
    assert_eq!(estimate_nsr(&large).unwrap(), estimate_nsr(&image).unwrap());
}

#[test]
fn gaussian_noise_scales_with_the_image_units() {
    let scene = photo(32, 12);
    let sigma = 0.125;
    let noisy = add_gaussian_noise(&scene, sigma, 5).unwrap();
    assert_ne!(noisy, scene);
    // Powers of two scale the samples exactly. The first puts sigma at f32::EPSILON.
    for scale in [2.0_f32.powi(-20), 2.0_f32.powi(-30)] {
        let faint = add_gaussian_noise(&(&scene * scale), sigma * scale, 5).unwrap();
        assert_eq!(faint, &noisy * scale);
    }
}

#[test]
fn gaussian_noise_distinguishes_zero_from_the_smallest_positive_sigma() {
    let dark = Array2::zeros((16, 16));
    let sigma = f32::from_bits(1);
    assert_eq!(add_gaussian_noise(&dark, 0.0, 5).unwrap(), dark);
    let noisy = add_gaussian_noise(&dark, sigma, 5).unwrap();
    assert!(noisy.iter().any(|&v| v != 0.0));
    assert_eq!(add_readout_noise(&dark, sigma, 5).unwrap(), noisy);
    assert_eq!(
        add_gaussian_noise(&dark, -sigma, 5),
        Err(Error::InvalidParameter)
    );
}
