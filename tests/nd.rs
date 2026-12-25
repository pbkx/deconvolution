use deconvolution::iterative::RichardsonLucy;
use deconvolution::nd;
use deconvolution::optimization::{Cmle, Gmle, Qmle};
use deconvolution::psf::basic::{delta2d, delta3d, gaussian3d, motion_linear};
use deconvolution::psf::init::uniform;
use deconvolution::simulate::blur::{blur, blur_3d};
use deconvolution::simulate::noise::add_poisson_noise;
use deconvolution::simulate::phantom::{checkerboard_2d, phantom_3d};
use deconvolution::spectral::Wiener;
use deconvolution::{Error, Result, blind::BlindRichardsonLucy};
use ndarray::{Array2, Array3, Axis};

#[test]
fn microscopy_wiener_3d_improves_phantom_restoration() {
    let sharp = phantom_3d((9, 40, 40)).unwrap();
    let psf_3d = gaussian3d((7, 9, 9), 1.4).unwrap();
    let degraded = blur_3d(&sharp, &psf_3d).unwrap();

    let restored =
        nd::microscopy::wiener_with(&degraded, psf_3d.as_array(), &Wiener::new().nsr(2e-2))
            .unwrap();

    let baseline_mse = mse3(&sharp, &degraded).unwrap();
    let restored_mse = mse3(&sharp, &restored).unwrap();
    assert!(restored_mse < baseline_mse);
}

#[test]
fn microscopy_richardson_lucy_3d_improves_phantom_restoration() {
    let sharp = phantom_3d((9, 40, 40)).unwrap();
    let psf_3d = gaussian3d((7, 9, 9), 1.3).unwrap();
    let degraded = blur_3d(&sharp, &psf_3d).unwrap();

    let (restored, report) = nd::microscopy::richardson_lucy_with(
        &degraded,
        psf_3d.as_array(),
        &RichardsonLucy::new()
            .iterations(18)
            .filter_epsilon(1e-3)
            .collect_history(true),
    )
    .unwrap();

    let baseline_mse = mse3(&sharp, &degraded).unwrap();
    let restored_mse = mse3(&sharp, &restored).unwrap();
    assert!(restored_mse < baseline_mse);
    assert!(report.iterations >= 1);
}

#[test]
fn nd_known_psf_wiener_retains_fractional_precision() {
    let input = Array2::from_shape_fn((17, 19), |(y, x)| {
        0.07 + (((y * 19 + x) as f32 * 0.017_231 + 0.123_45) % 0.86)
    });
    let psf = delta2d((3, 3)).unwrap();
    let restored =
        nd::known_psf::wiener_with(&input, psf.as_array(), &Wiener::new().nsr(0.0)).unwrap();

    let direct_diff = max_abs_diff_2d(&input, &restored).unwrap();
    assert!(direct_diff < 1e-4);

    let quantized = input.mapv(quantize_u8_step);
    let quantized_diff = max_abs_diff_2d(&quantized, &restored).unwrap();
    assert!(quantized_diff > 5e-4);
}

#[test]
fn nd_microscopy_wiener_retains_fractional_precision() {
    let input = Array3::from_shape_fn((4, 9, 11), |(z, y, x)| {
        0.05 + (((z * 99 + y * 11 + x) as f32 * 0.013_579 + 0.234_56) % 0.88)
    });
    let psf = delta3d((3, 3, 3)).unwrap();
    let restored =
        nd::microscopy::wiener_with(&input, psf.as_array(), &Wiener::new().nsr(0.0)).unwrap();

    let direct_diff = max_abs_diff_3d(&input, &restored).unwrap();
    assert!(direct_diff < 1e-4);

    let quantized = input.mapv(quantize_u8_step);
    let quantized_diff = max_abs_diff_3d(&quantized, &restored).unwrap();
    assert!(quantized_diff > 5e-4);
}

#[cfg(feature = "f16")]
#[test]
fn nd_known_psf_accepts_f16_arrays() {
    use half::f16;

    let input_f32 = Array2::from_shape_fn((11, 13), |(y, x)| {
        0.08 + (((y * 13 + x) as f32 * 0.021_337 + 0.198_76) % 0.84)
    });
    let psf_f32 = delta2d((3, 3)).unwrap().as_array().to_owned();
    let input = input_f32.mapv(f16::from_f32);
    let psf = psf_f32.mapv(f16::from_f32);

    let restored = nd::known_psf::wiener_with(&input, &psf, &Wiener::new().nsr(0.0)).unwrap();
    let restored_f32 =
        nd::known_psf::wiener_with(&input_f32, &psf_f32, &Wiener::new().nsr(0.0)).unwrap();
    let restored_as_f32 = restored.mapv(f16::to_f32);

    assert_eq!(restored.dim(), input.dim());
    assert!(restored_as_f32.iter().all(|value| value.is_finite()));
    assert!(restored_as_f32.iter().any(|value| value.abs() > 0.0));
    assert!(max_abs_diff_2d(&restored_as_f32, &restored_f32).unwrap() < 2e-3);

    let (rl_restored, report) = nd::known_psf::richardson_lucy_with(
        &input,
        &psf,
        &RichardsonLucy::new()
            .iterations(2)
            .filter_epsilon(1e-3)
            .collect_history(true),
    )
    .unwrap();
    let rl_as_f32 = rl_restored.mapv(f16::to_f32);
    assert_eq!(rl_restored.dim(), input.dim());
    assert!(rl_as_f32.iter().all(|value| value.is_finite()));
    assert!(rl_as_f32.iter().any(|value| value.abs() > 0.0));
    assert!(report.iterations >= 1);
}

#[cfg(feature = "f16")]
#[test]
fn nd_blind_richardson_lucy_accepts_f16_arrays() {
    use half::f16;

    let input_f32 = Array2::from_shape_fn((17, 19), |(y, x)| {
        0.09 + (((y * 19 + x) as f32 * 0.019_531 + 0.246_8) % 0.82)
    });
    let psf_f32 = uniform((3, 3)).unwrap().as_array().to_owned();
    let input = input_f32.mapv(f16::from_f32);
    let psf = psf_f32.mapv(f16::from_f32);
    let config = BlindRichardsonLucy::new()
        .iterations(2)
        .filter_epsilon(1e-3)
        .collect_history(true);

    let output = nd::blind::richardson_lucy_with(&input, &psf, &config).unwrap();
    let output_f32 = nd::blind::richardson_lucy_with(&input_f32, &psf_f32, &config).unwrap();
    let restored_as_f32 = output.image.mapv(f16::to_f32);

    assert_eq!(output.image.dim(), input.dim());
    assert!(restored_as_f32.iter().all(|value| value.is_finite()));
    assert!(restored_as_f32.iter().any(|value| value.abs() > 0.0));
    assert!(max_abs_diff_2d(&restored_as_f32, &output_f32.image).unwrap() < 3e-3);
    assert_eq!(output.psf.dims(), output_f32.psf.dims());
    assert!((output.psf.sum() - 1.0).abs() < 1e-6);
}

#[cfg(feature = "f16")]
#[test]
fn nd_blind_maximum_likelihood_accepts_f16_arrays() {
    use deconvolution::blind::BlindMaximumLikelihood;
    use half::f16;

    let input_f32 = Array2::from_shape_fn((15, 17), |(y, x)| {
        0.11 + (((y * 17 + x) as f32 * 0.017_089 + 0.357_9) % 0.78)
    });
    let psf_f32 = uniform((3, 3)).unwrap().as_array().to_owned();
    let input = input_f32.mapv(f16::from_f32);
    let psf = psf_f32.mapv(f16::from_f32);
    let config = BlindMaximumLikelihood::new()
        .iterations(2)
        .filter_epsilon(1e-3)
        .collect_history(true);

    let output = nd::blind::maximum_likelihood_with(&input, &psf, &config).unwrap();
    let output_f32 = nd::blind::maximum_likelihood_with(&input_f32, &psf_f32, &config).unwrap();
    let restored_as_f32 = output.image.mapv(f16::to_f32);

    assert_eq!(output.image.dim(), input.dim());
    assert!(restored_as_f32.iter().all(|value| value.is_finite()));
    assert!(restored_as_f32.iter().any(|value| value.abs() > 0.0));
    assert!(max_abs_diff_2d(&restored_as_f32, &output_f32.image).unwrap() < 3e-3);
    assert_eq!(output.psf.dims(), output_f32.psf.dims());
    assert!((output.psf.sum() - 1.0).abs() < 1e-6);
}

#[test]
fn blind_nd_path_returns_normalized_psf() {
    let sharp = checkerboard_2d((56, 56), 4, 0.0, 1.0).unwrap();
    let true_psf = motion_linear(11.0, 28.0).unwrap();
    let blurred = blur(&sharp, &true_psf).unwrap();
    let degraded = add_poisson_noise(&blurred, 40.0, 731).unwrap();
    let initial_psf = uniform(true_psf.dims()).unwrap();

    let output = nd::blind::richardson_lucy_with(
        &degraded,
        initial_psf.as_array(),
        &BlindRichardsonLucy::new()
            .iterations(20)
            .filter_epsilon(1e-3)
            .collect_history(true),
    )
    .unwrap();

    assert_eq!(output.image.dim(), degraded.dim());
    assert!((output.psf.sum() - 1.0).abs() < 1e-6);
    assert!(output.psf.as_array().iter().all(|value| *value >= 0.0));
}

#[test]
fn nd_mle_family_improves_on_microscopy_volume_fixture() {
    let sharp = phantom_3d((9, 40, 40)).unwrap();
    let psf_3d = gaussian3d((7, 9, 9), 1.5).unwrap();
    let blurred = blur_3d(&sharp, &psf_3d).unwrap();
    let degraded = add_poisson_noise_volume_slicewise(&blurred, 80.0, 9021).unwrap();

    let (cmle_restored, cmle_report) = nd::microscopy::cmle_with(
        &degraded,
        psf_3d.as_array(),
        &Cmle::new().iterations(5).snr(80.0).acuity(1.0),
    )
    .unwrap();
    let (gmle_restored, gmle_report) = nd::microscopy::gmle_with(
        &degraded,
        psf_3d.as_array(),
        &Gmle::new()
            .iterations(14)
            .snr(80.0)
            .acuity(0.85)
            .roughness(1.1),
    )
    .unwrap();
    let (qmle_restored, qmle_report) = nd::microscopy::qmle_with(
        &degraded,
        psf_3d.as_array(),
        &Qmle::new().iterations(4).snr(120.0).acuity(1.1),
    )
    .unwrap();

    let baseline_mse = mse3(&sharp, &degraded).unwrap();
    let cmle_mse = mse3(&sharp, &cmle_restored).unwrap();
    let gmle_mse = mse3(&sharp, &gmle_restored).unwrap();
    let qmle_mse = mse3(&sharp, &qmle_restored).unwrap();
    assert!(cmle_mse < baseline_mse);
    assert!(gmle_mse < baseline_mse);
    assert!(qmle_mse < baseline_mse);
    assert!(is_nonnegative_3d(&cmle_restored));
    assert!(is_nonnegative_3d(&gmle_restored));
    assert!(is_nonnegative_3d(&qmle_restored));
    assert!(is_finite_3d(&cmle_restored));
    assert!(is_finite_3d(&gmle_restored));
    assert!(is_finite_3d(&qmle_restored));
    assert!(cmle_report.iterations >= 1);
    assert!(gmle_report.iterations >= 1);
    assert!(qmle_report.iterations >= 1);
}

#[test]
fn nd_gmle_is_not_worse_than_nd_cmle_on_high_noise_volume() {
    let sharp = phantom_3d((9, 40, 40)).unwrap();
    let psf_3d = gaussian3d((7, 9, 9), 1.6).unwrap();
    let blurred = blur_3d(&sharp, &psf_3d).unwrap();
    let degraded = add_poisson_noise_volume_slicewise(&blurred, 7.0, 12303).unwrap();

    let (cmle_restored, _) = nd::microscopy::cmle_with(
        &degraded,
        psf_3d.as_array(),
        &Cmle::new().iterations(22).snr(8.0).acuity(1.15),
    )
    .unwrap();
    let (gmle_restored, _) = nd::microscopy::gmle_with(
        &degraded,
        psf_3d.as_array(),
        &Gmle::new()
            .iterations(14)
            .snr(8.0)
            .acuity(0.95)
            .roughness(0.2),
    )
    .unwrap();

    let cmle_mse = mse3(&sharp, &cmle_restored).unwrap();
    let gmle_mse = mse3(&sharp, &gmle_restored).unwrap();
    assert!(gmle_mse <= cmle_mse * 1.01 + 1e-6);
}

#[test]
fn f64_conversion_checks_inputs_and_kernels_before_rounding() {
    use nd::NdSample;

    let max = f64::from(f32::MAX);
    let min = f64::from(f32::from_bits(1));
    for sample in [min, -min, max, -max, 0.0, -0.0] {
        assert_eq!(
            f64::from(sample.to_f32().unwrap()).to_bits(),
            sample.to_bits()
        );
    }
    for sample in [min / 2.0, -min / 2.0] {
        assert_eq!(
            sample.to_f32().unwrap().to_bits(),
            (sample as f32).to_bits()
        );
    }
    let image = Array2::ones((3, 4));
    let volume = Array3::ones((2, 3, 4));
    for invalid in [
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        max.next_up(),
        -max.next_up(),
    ] {
        assert_eq!(invalid.to_f32(), Err(Error::NonFiniteInput));
        let mut psf = Array2::ones((1, 3));
        psf[(0, 2)] = invalid;
        assert_eq!(
            nd::known_psf::cmle(&image, &psf).unwrap_err(),
            Error::NonFiniteInput
        );
        assert_eq!(
            nd::blind::maximum_likelihood(&image, &psf).unwrap_err(),
            Error::NonFiniteInput
        );

        let bad = psf.insert_axis(Axis(0));
        let delta = Array3::ones((1, 1, 1));
        assert_eq!(
            nd::microscopy::cgls(&bad, &delta).unwrap_err(),
            Error::NonFiniteInput
        );
        assert_eq!(
            nd::microscopy::wiener(&volume, &bad).unwrap_err(),
            Error::NonFiniteInput
        );
    }
    let negative = ndarray::array![[1.0, -min, 1.0]];
    assert_eq!(
        nd::known_psf::cmle(&image, &negative).unwrap_err(),
        Error::InvalidPsf
    );
    let empty = Array3::zeros((0, 2, 3));
    assert_eq!(
        nd::microscopy::gmle(&volume, &empty).unwrap_err(),
        Error::InvalidPsf
    );
    assert_eq!(
        nd::microscopy::gmle(&empty, &volume).unwrap_err(),
        Error::EmptyImage
    );
}

#[test]
fn strided_volumes_keep_axis_order_and_solver_diagnostics() {
    let mut image =
        Array3::from_shape_fn((7, 5, 3), |(x, y, z)| (x + y * 7 + z * 35) as f32 / 100.0);
    image.swap_axes(0, 2);
    image.invert_axis(Axis(1));
    let mut psf = Array3::from_shape_fn((3, 1, 3), |(x, _, z)| (1 + x + 3 * z) as f32);
    psf.swap_axes(0, 2);
    psf.invert_axis(Axis(0));
    let config = RichardsonLucy::new()
        .iterations(4)
        .collect_history(true)
        .damping(Some(0.025));
    let (expected, report) = nd::microscopy::richardson_lucy_with(
        &image.as_standard_layout().to_owned(),
        &psf.as_standard_layout().to_owned(),
        &config,
    )
    .unwrap();
    assert!(!report.residual_history.is_empty());
    let (restored, actual) =
        nd::microscopy::damped_richardson_lucy_with(&image, &psf, &config).unwrap();
    assert_eq!(restored, expected);
    assert_eq!(actual, report);
    let (double, actual) = nd::microscopy::damped_richardson_lucy_with(
        &image.mapv(f64::from),
        &psf.mapv(f64::from),
        &config,
    )
    .unwrap();
    assert_eq!(double, expected.mapv(f64::from));
    assert_eq!(actual, report);
}

#[test]
fn f64_gaussian_tails_match_explicit_f32_rounding() {
    // At sigma 1 the corner is exp(-225), which rounds to zero in f32.
    let psf = Array2::from_shape_fn((31, 31), |(y, x)| {
        (-0.5 * ((y as f64 - 15.0).powi(2) + (x as f64 - 15.0).powi(2))).exp()
    });
    let mut image = Array2::from_shape_fn((24, 20), |(y, x)| 1.0 + ((x * y) % 7) as f64);
    image[(0, 0)] = 1e-60;
    let (restored, report) = nd::known_psf::richardson_lucy(&image, &psf).unwrap();
    let (expected, single_report) =
        nd::known_psf::richardson_lucy(&image.mapv(|v| v as f32), &psf.mapv(|v| v as f32)).unwrap();
    assert_eq!(restored, expected.mapv(f64::from));
    assert_eq!(report, single_report);
}

#[test]
fn f64_underflow_is_checked_separately_for_each_array() {
    let tiny = f64::from(f32::from_bits(1)) / 2.0;
    let normal = f64::from(f32::MIN_POSITIVE);
    let subnormal = f64::from(f32::MIN_POSITIVE.next_down());
    let delta = Array3::ones((1, 1, 1));
    let restore = |a, b| nd::microscopy::wiener(&ndarray::array![[[a, b]]], &delta);
    assert!(restore(0.0, -0.0).is_ok());
    assert!(restore(subnormal, 0.0).is_ok());
    assert!(restore(-tiny, normal).is_ok());
    assert_eq!(restore(tiny, subnormal).unwrap_err(), Error::NonFiniteInput);
    assert_eq!(restore(0.0, -tiny).unwrap_err(), Error::NonFiniteInput);
    assert_eq!(
        nd::microscopy::wiener(&delta, &ndarray::array![[[tiny]]]).unwrap_err(),
        Error::NonFiniteInput
    );
}

#[test]
fn blind_f64_arrays_preserve_the_estimated_psf_and_report() {
    let image = checkerboard_2d((12, 16), 4, 0.0, 1.0).unwrap();
    let psf = uniform((3, 3)).unwrap().into_inner();
    let double = image.mapv(f64::from);
    let taps = psf.mapv(f64::from);
    for (single, double) in [
        (
            nd::blind::richardson_lucy(&image, &psf),
            nd::blind::richardson_lucy(&double, &taps),
        ),
        (
            nd::blind::maximum_likelihood(&image, &psf),
            nd::blind::maximum_likelihood(&double, &taps),
        ),
    ] {
        let (single, double) = (single.unwrap(), double.unwrap());
        assert_eq!(double.image, single.image.mapv(f64::from));
        assert_eq!(double.psf.as_array(), single.psf.as_array());
        assert_eq!(double.report, single.report);
    }
}

#[cfg(feature = "f16")]
#[test]
fn volume_conversion_rejects_half_overflow_after_range_handling() {
    use deconvolution::{Boundary, RangePolicy};
    use half::f16;

    let image = ndarray::array![[[f16::MAX, f16::ZERO]]];
    let psf = ndarray::array![[[f16::ONE, f16::from_f32(2.0)]]];
    let config = Wiener::new().boundary(Boundary::Periodic).nsr(0.0);
    let restore = |config: &Wiener| nd::microscopy::wiener_with(&image, &psf, config);
    assert_eq!(restore(&config).unwrap_err(), Error::NonFiniteInput);
    let clamped = restore(&config.range_policy(RangePolicy::Clamp01)).unwrap();
    assert_eq!(clamped, ndarray::array![[[f16::ONE, f16::ZERO]]]);
}

fn add_poisson_noise_volume_slicewise(
    volume: &Array3<f32>,
    peak: f32,
    seed: u64,
) -> Result<Array3<f32>> {
    if volume.is_empty() {
        return Err(Error::EmptyImage);
    }
    if volume.iter().any(|value| !value.is_finite()) {
        return Err(Error::NonFiniteInput);
    }
    if !peak.is_finite() || peak <= 0.0 {
        return Err(Error::InvalidParameter);
    }

    let (depth, height, width) = volume.dim();
    let mut output = Array3::zeros((depth, height, width));
    for z in 0..depth {
        let slice = volume.index_axis(Axis(0), z).to_owned();
        let slice_seed = seed.wrapping_add((z as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let noisy = add_poisson_noise(&slice, peak, slice_seed)?;
        output.index_axis_mut(Axis(0), z).assign(&noisy);
    }
    Ok(output)
}

fn mse3(lhs: &Array3<f32>, rhs: &Array3<f32>) -> Result<f32> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::DimensionMismatch);
    }
    if lhs.is_empty() {
        return Err(Error::InvalidParameter);
    }

    let mut sum = 0.0_f32;
    let count = lhs.len() as f32;
    for ((z, y, x), value) in lhs.indexed_iter() {
        let diff = *value - rhs[[z, y, x]];
        sum += diff * diff;
    }
    Ok(sum / count)
}

fn max_abs_diff_2d(lhs: &Array2<f32>, rhs: &Array2<f32>) -> Result<f32> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::DimensionMismatch);
    }
    if lhs.is_empty() {
        return Err(Error::InvalidParameter);
    }

    let mut max_diff = 0.0_f32;
    for ((y, x), value) in lhs.indexed_iter() {
        let diff = (*value - rhs[[y, x]]).abs();
        if !diff.is_finite() {
            return Err(Error::NonFiniteInput);
        }
        max_diff = max_diff.max(diff);
    }
    Ok(max_diff)
}

fn max_abs_diff_3d(lhs: &Array3<f32>, rhs: &Array3<f32>) -> Result<f32> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::DimensionMismatch);
    }
    if lhs.is_empty() {
        return Err(Error::InvalidParameter);
    }

    let mut max_diff = 0.0_f32;
    for ((z, y, x), value) in lhs.indexed_iter() {
        let diff = (*value - rhs[[z, y, x]]).abs();
        if !diff.is_finite() {
            return Err(Error::NonFiniteInput);
        }
        max_diff = max_diff.max(diff);
    }
    Ok(max_diff)
}

fn quantize_u8_step(value: f32) -> f32 {
    (value.clamp(0.0, 1.0) * 255.0).round() / 255.0
}

fn is_finite_3d(input: &Array3<f32>) -> bool {
    input.iter().all(|value| value.is_finite())
}

fn is_nonnegative_3d(input: &Array3<f32>) -> bool {
    input.iter().all(|value| *value >= 0.0)
}
