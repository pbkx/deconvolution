//! Checks that blurring and tapering keep light in place.

mod common;

use common::scenes::{centroid, max_error};
use deconvolution::blind::ParametricPsf;
use deconvolution::otf::convert::{otf2psf, otf2psf_3d, psf2otf, psf2otf_3d};
use deconvolution::otf::spectra::{defocus_otf, koehler_otf};
use deconvolution::preprocess::{apodize::window_edges, edgetaper};
use deconvolution::psf::basic::{
    delta2d, delta3d, gaussian2d, gaussian3d, motion_linear, oriented_gaussian,
};
use deconvolution::psf::init::motion_guess;
use deconvolution::psf::microscopy::{
    BornWolfParams, astigmatic, born_wolf, double_helix, lorentz2d,
};
use deconvolution::psf::support::{
    center, crop_to, crop_to_3d, pad_to, pad_to_3d, support_mask, support_mask_3d, validate,
};
use deconvolution::simulate::blur::{
    blur, blur_3d, blur_3d_with, blur_otf, blur_otf_3d, blur_with,
};
use deconvolution::{Boundary, Error, Kernel2D, Kernel3D, Transfer2D, Transfer3D};
use ndarray::{Array2, Array3, array};
use num_complex::Complex32;

#[test]
fn gaussian_psfs_are_centered_on_the_origin_for_every_size() {
    for size in [7, 8] {
        let psf = gaussian2d((size, size), 1.0).unwrap();
        let mut point = Array2::zeros((24, 24));
        point[[12, 12]] = 1.0;
        let (cy, cx) = centroid(blur(&point, &psf).unwrap().view());
        assert!((cy - 12.0).abs() < 0.01 && (cx - 12.0).abs() < 0.01);
    }
}

#[test]
fn edgetaper_blurs_in_the_direction_of_the_psf() {
    // Both PSFs move a point one pixel to the right. The outer row is fully
    // blurred, so this checks the sign, wrap-around and gain independently.
    for taps in [array![[0., 0., 2.]], array![[0., 0., 0., 2.]]] {
        let psf = Kernel2D::new(taps).unwrap();
        let mut image = Array2::zeros((9, 12));
        image[[0, 4]] = 1.0;
        image[[0, 11]] = 3.0;
        image[[4, 4]] = 5.0;
        let mut expected = Array2::zeros(image.dim());
        expected[[0, 5]] = 1.0;
        expected[[0, 0]] = 3.0;
        expected[[4, 4]] = 5.0;
        assert_eq!(edgetaper(&image, &psf).unwrap(), expected);
    }
}

#[test]
fn padding_and_cropping_preserve_signed_displacements_on_every_axis() {
    for height in 2..=5 {
        for width in 2..=5 {
            let dims = (height, width);
            let source = Array2::from_shape_fn(dims, |(y, x)| (1 + y * width + x) as f32);
            let psf = Kernel2D::new(source).unwrap();
            let padded = pad_to(&psf, (6, 7)).unwrap();
            for ((y, x), &v) in psf.as_array().indexed_iter() {
                assert_eq!(
                    padded.as_array()[[y + 3 - height / 2, x + 3 - width / 2]],
                    v
                );
            }
            assert_eq!(crop_to(&padded, dims).unwrap(), psf);
        }
    }
    let psf = delta3d((3, 2, 5)).unwrap();
    let padded = pad_to_3d(&psf, (6, 5, 6)).unwrap();
    assert_eq!(padded, delta3d(padded.dims()).unwrap());
    assert_eq!(crop_to_3d(&padded, psf.dims()).unwrap(), psf);
}

#[test]
fn guesses_and_microscopy_models_use_the_same_discrete_origin() {
    let dims = (4, 8);
    let model = ParametricPsf::MotionLinear {
        length: 5.0,
        angle_deg: 0.0,
    };
    let motion = motion_guess(dims, 5.0, 0.0).unwrap();
    assert_eq!(model.realize(dims).unwrap(), motion);
    assert_eq!(centroid(motion.as_array().view()), (2.0, 4.0));
    assert_eq!(center(&motion).unwrap(), motion);
    let defocus = ParametricPsf::Defocus { radius: 1.0 }
        .realize(dims)
        .unwrap();
    assert_eq!(centroid(defocus.as_array().view()), (2.0, 4.0));

    for psf in [
        lorentz2d(dims, 1.0).unwrap(),
        astigmatic(dims, 1.0, 0.5, 30.0).unwrap(),
    ] {
        let taps = psf.as_array();
        assert!(taps[[2, 4]] > taps[[1, 3]]);
        assert_eq!(taps[[1, 3]], taps[[3, 5]]);
    }
    let lobes = double_helix(dims, 0.1, 4.0, 0.0).unwrap();
    assert_eq!(lobes.as_array()[[2, 2]], lobes.as_array()[[2, 6]]);
    assert!(lobes.as_array()[[2, 2]] > 0.49);

    let dims = (4, 6, 8);
    for psf in [
        gaussian3d(dims, 1.0).unwrap(),
        born_wolf(&BornWolfParams::new().dims(dims)).unwrap(),
    ] {
        let taps = psf.as_array();
        assert!(taps[[2, 3, 4]] > taps[[1, 3, 4]]);
        assert!(taps[[2, 3, 4]] > taps[[2, 2, 3]]);
        assert_eq!(taps[[1, 3, 4]], taps[[3, 3, 4]]);
    }
}

#[test]
fn explicit_boundaries_match_hand_computed_samples_in_2d_and_3d() {
    // The leftmost tap reads two places ahead, past the end of the frame.
    let image = array![[1., 2., 4.]];
    let volume = image.clone().into_shape_with_order((3, 1, 1)).unwrap();
    let psf = Kernel2D::new(array![[1., 0., 0., 0.]]).unwrap();
    let psf3 = Kernel3D::new(array![[[1.]], [[0.]], [[0.]], [[0.]]]).unwrap();
    for (boundary, expected) in [
        (Boundary::Zero, [4., 0., 0.]),
        (Boundary::Replicate, [4., 4., 4.]),
        (Boundary::Reflect, [4., 2., 1.]),
        (Boundary::Symmetric, [4., 4., 2.]),
        (Boundary::Periodic, [4., 1., 2.]),
    ] {
        let actual = blur_with(&image, &psf, boundary).unwrap();
        let actual3 = blur_3d_with(&volume, &psf3, boundary).unwrap();
        assert_eq!(actual.as_slice().unwrap(), &expected);
        assert_eq!(actual3.as_slice().unwrap(), &expected);
        if boundary == Boundary::Periodic {
            assert_eq!(actual, blur(&image, &psf).unwrap());
            assert_eq!(actual3, blur_3d(&volume, &psf3).unwrap());
        }
    }
}

#[test]
fn raw_gain_and_origin_agree_in_spatial_and_frequency_domains() {
    let image = Array2::from_shape_fn((7, 5), |(y, x)| (3 * y + x) as f32).reversed_axes();
    let psf = Kernel2D::new(array![[1., 0., 0.], [0., 2., -0.5]]).unwrap();
    let transfer = psf2otf(&psf, image.dim()).unwrap();
    assert_eq!(transfer.as_array()[[0, 0]], Complex32::new(2.5, 0.));
    let recovered = otf2psf(&transfer, psf.dims()).unwrap();
    assert!(max_error(recovered.as_array(), psf.as_array()) < 1e-6);
    let spatial = blur(&image, &psf).unwrap();
    let spectral = blur_otf(&image, &transfer).unwrap();
    assert!(max_error(&spatial, &spectral) < 1e-5);
    let flat = Array2::from_elem(image.dim(), 4.0);
    assert_eq!(
        blur(&flat, &psf).unwrap(),
        Array2::from_elem(flat.dim(), 10.0)
    );
    assert_eq!(
        blur_otf(&flat, &transfer.with_unit_dc().unwrap()).unwrap(),
        flat
    );

    let volume = Array3::from_shape_fn((5, 4, 7), |(z, y, x)| (z + 2 * y + x) as f32);
    let psf = Kernel3D::new(array![[[1., 0.]], [[0., 2.]]]).unwrap();
    let transfer = psf2otf_3d(&psf, volume.dim()).unwrap();
    let recovered = otf2psf_3d(&transfer, psf.dims()).unwrap();
    assert!(max_error(recovered.as_array(), psf.as_array()) < 1e-6);
    let spatial = blur_3d(&volume, &psf).unwrap();
    let spectral = blur_otf_3d(&volume, &transfer).unwrap();
    assert!(max_error(&spatial, &spectral) < 1e-5);
}

#[test]
fn normalization_and_support_are_independent_of_sample_units() {
    for scale in [f32::from_bits(1), 1e-20, 1., 1e25, f32::MAX] {
        let psf = Kernel2D::new(array![[0., scale, scale]]).unwrap();
        let psf3 = Kernel3D::new(array![[[0., scale, scale]]]).unwrap();
        assert_eq!(
            psf.normalized().unwrap().as_array(),
            &array![[0., 0.5, 0.5]]
        );
        assert_eq!(
            psf3.normalized().unwrap().as_array(),
            &array![[[0., 0.5, 0.5]]]
        );
        assert_eq!(
            support_mask(&psf, 0.5).unwrap(),
            array![[false, true, true]]
        );
        assert_eq!(
            support_mask_3d(&psf3, 0.5).unwrap(),
            array![[[false, true, true]]]
        );
        let flat = Array2::from_elem((5, 5), f32::MAX);
        assert_eq!(edgetaper(&flat, &psf).unwrap(), flat);

        let dc = Complex32::new(scale, scale);
        let sample = Complex32::new(scale, 0.);
        let transfer = Transfer2D::new(array![[dc, sample]]).unwrap();
        let transfer3 = Transfer3D::new(array![[[dc, sample]]]).unwrap();
        let one = Complex32::new(1., 0.);
        let half = Complex32::new(0.5, -0.5);
        assert_eq!(
            transfer.with_unit_dc().unwrap().into_inner(),
            array![[one, half]]
        );
        assert_eq!(
            transfer3.with_unit_dc().unwrap().into_inner(),
            array![[[one, half]]]
        );
        assert_eq!(transfer.as_array()[[0, 0]], dc);
        assert!((transfer.normalized().unwrap().sum() - one).norm() < 1e-6);
    }
}

#[test]
fn cancellation_and_unrepresentable_gains_fail_without_mutation() {
    let large = 2.0_f32.powi(80);
    let mut psf = Kernel2D::new(array![[large, 1., -large]]).unwrap();
    let original = psf.clone();
    assert_eq!(psf.sum(), 1.0);
    assert_eq!(psf2otf(&psf, (1, 3)).unwrap().as_array()[[0, 0]].re, 1.0);
    assert_eq!(validate(&psf), Err(Error::InvalidPsf));
    assert_eq!(psf.normalize(), Err(Error::InvalidPsf));
    assert_eq!(psf, original);

    let one = Complex32::new(1., 0.);
    let mut transfer = Transfer2D::new(array![[one, -one]]).unwrap();
    let original = transfer.clone();
    assert_eq!(transfer.normalize(), Err(Error::InvalidTransfer));
    assert_eq!(transfer, original);
    assert_eq!(transfer.with_unit_dc().unwrap(), original);
    for gain in [0., f32::from_bits(1)] {
        let transfer = Transfer3D::new(array![[[Complex32::new(gain, 0.), one]]]).unwrap();
        assert_eq!(transfer.with_unit_dc(), Err(Error::InvalidTransfer));
    }
}

#[test]
fn filtering_and_windowing_narrow_only_the_final_result() {
    let gain = Complex32::new(0.5, 0.0);
    let mut image = Array2::from_elem((4, 4), f32::MAX);
    let otf = Transfer2D::new(Array2::from_elem(image.dim(), gain)).unwrap();
    assert_eq!(blur_otf(&image, &otf).unwrap(), &image * 0.5);
    let volume = Array3::from_elem((2, 3, 4), f32::MAX);
    let otf = Transfer3D::new(Array3::from_elem(volume.dim(), gain)).unwrap();
    assert_eq!(blur_otf_3d(&volume, &otf).unwrap(), &volume * 0.5);

    image[[2, 2]] = -f32::MAX;
    image[[1, 1]] = f32::from_bits(1);
    assert_eq!(window_edges(&image, 1).unwrap(), image);
    let edge = array![[f32::MAX, 1.0, -f32::MAX], [0., 0., 0.]];
    assert_eq!(
        window_edges(&edge, 1).unwrap(),
        Array2::from_elem(edge.dim(), 1. / 6.)
    );
}

#[test]
fn narrow_profiles_and_large_parameters_have_finite_limits() {
    let tiny = f32::from_bits(1);
    assert_eq!(gaussian2d((4, 6), tiny).unwrap(), delta2d((4, 6)).unwrap());
    assert_eq!(
        gaussian3d((2, 3, 4), tiny).unwrap(),
        delta3d((2, 3, 4)).unwrap()
    );
    // Each lobe falls exactly between two pixels. They share the origin.
    let lobes = double_helix((4, 6), tiny, 1., 0.).unwrap();
    assert_eq!(lobes.as_array().row(2), array![0., 0., 0.25, 0.5, 0.25, 0.]);
    let vertical = oriented_gaussian((4, 6), 1., tiny, 90.).unwrap();
    assert!(vertical.as_array()[[1, 3]] > 0.2);
    assert_eq!(vertical.as_array()[[2, 4]], 0.0);
    let defocused = defocus_otf((4, 6), 1., f32::MAX).unwrap();
    assert_eq!(defocused.as_array()[[0, 0]], Complex32::new(1., 0.));
}

#[test]
fn impossible_grids_are_rejected_before_allocation() {
    let psf = delta2d((1, 1)).unwrap();
    let dims = (usize::MAX, 2);
    assert_eq!(pad_to(&psf, dims), Err(Error::InvalidParameter));
    assert_eq!(psf2otf(&psf, dims), Err(Error::InvalidParameter));
    assert_eq!(koehler_otf(dims, 1.), Err(Error::InvalidParameter));
    assert_eq!(gaussian2d(dims, 1.), Err(Error::InvalidParameter));
    assert_eq!(motion_linear(f32::MAX, 0.), Err(Error::InvalidParameter));
}

#[test]
fn normalized_signed_samples_survive_validation_and_reuse() {
    // Dividing the stored samples by their near-unit sum a second time can
    // move the gain farther from one than the original rounding error.
    let values = array![[0.14713335, -0.16734503, 0.022326589]];
    let psf = Kernel2D::new(values.clone()).unwrap().normalized().unwrap();
    validate(&psf).unwrap();
    assert_eq!(psf.normalized().unwrap(), psf);
    let flat = Array2::ones((3, 5));
    assert!(max_error(&blur(&flat, &psf).unwrap(), &flat) < 1e-6);
    assert_eq!(edgetaper(&flat, &psf).unwrap(), flat);

    let transfer = Transfer2D::new(values.mapv(|v| Complex32::new(v, v * 0.5))).unwrap();
    let unit = transfer.normalized().unwrap();
    assert_eq!(unit.normalized().unwrap(), unit);
    assert!((unit.sum() - 1.).norm() < 1e-6);
}

#[test]
fn identity_and_constant_fields_do_not_leak_between_frequencies() {
    // A prime axis can require a convolution inside the FFT itself.
    let dims = (3, 107);
    let one = Complex32::new(1., 0.);
    let delta = delta2d((2, 4)).unwrap();
    let identity = psf2otf(&delta, dims).unwrap();
    assert!(identity.as_array().iter().all(|&z| z == one));
    assert_eq!(otf2psf(&identity, delta.dims()).unwrap(), delta);
    let mut image = Array2::ones(dims);
    image[[0, 0]] = f32::MAX;
    image[[2, 3]] = f32::from_bits(1);
    assert_eq!(blur_otf(&image, &identity).unwrap(), image);

    let mut data = Array2::from_elem(dims, Complex32::new(f32::MAX, 0.));
    data[[0, 0]] = one;
    let transfer = Transfer2D::new(data).unwrap();
    let flat = Array2::from_elem(dims, f32::MAX);
    assert_eq!(blur_otf(&flat, &transfer).unwrap(), flat);

    let box_psf = Kernel2D::new(Array2::ones(dims)).unwrap();
    let dc = psf2otf(&box_psf, dims).unwrap();
    assert!(
        dc.as_array()
            .iter()
            .skip(1)
            .all(|&v| v == Complex32::default())
    );
}

#[test]
fn imaginary_only_output_cannot_overwhelm_real_signal() {
    // Adding an imaginary constant to every frequency adds only i times
    // the real input to the complex inverse. The real result is unchanged.
    let input = Array3::from_shape_fn((2, 3, 7), |(z, y, x)| (x + y + z) as f32);
    let psf = Kernel3D::new(array![[[1., 2., 1.]]]).unwrap();
    let h = psf2otf_3d(&psf, input.dim()).unwrap();
    let with_imaginary =
        Transfer3D::new(h.as_array().mapv(|v| Complex32::new(v.re, f32::MAX))).unwrap();
    let reference = blur_3d(&input, &psf).unwrap();
    assert!(max_error(&blur_otf_3d(&input, &with_imaginary).unwrap(), &reference) < 1e-5);
    let recovered = otf2psf_3d(&with_imaginary, psf.dims()).unwrap();
    assert!(max_error(recovered.as_array(), psf.as_array()) < 1e-6);
}

#[test]
fn one_sided_transfer_preserves_the_real_part_on_every_axis() {
    // A unit impulse shifted by one sample on each axis contributes a
    // phase shift. A single imaginary bin then gives a negative sine.
    let mut point = Array3::zeros((3, 5, 6));
    point[[1, 1, 1]] = 1.0;
    // Include both endpoints of the packed spectrum and a frequency
    // that is stored only through its conjugate in a real FFT.
    for k in [0, 1, 3, 5] {
        let mut bins = Array3::zeros(point.dim());
        bins[[1, 2, k]] = Complex32::new(0.0, point.len() as f32);
        let output = blur_otf_3d(&point, &Transfer3D::new(bins).unwrap()).unwrap();
        let expected = Array3::from_shape_fn(point.dim(), |(z, y, x)| {
            let cycles = (z as f64 - 1.0) / 3.0
                + 2.0 * (y as f64 - 1.0) / 5.0
                + k as f64 * (x as f64 - 1.0) / 6.0;
            -(std::f64::consts::TAU * cycles).sin() as f32
        });
        assert!(max_error(&output, &expected) < 1e-6, "frequency {k}");
    }
}

#[test]
fn edge_midpoint_cancels_opposite_samples_exactly() {
    let mut input = Array2::zeros((9, 12));
    input[[4, 0]] = f32::MAX;
    input[[4, 1]] = -f32::MAX;
    let shift = Kernel2D::new(array![[0., 0., 0., 1., 0.]]).unwrap();
    assert_eq!(edgetaper(&input, &shift).unwrap()[[4, 1]], 0.0);
}

#[test]
fn distant_horizontal_lobes_preserve_the_vertical_gaussian() {
    for separation in [4., 1e21, f32::MAX] {
        let kernel = double_helix((7, 7), 1., separation, 0.).unwrap();
        let taps = kernel.as_array();
        let ratio = taps[[2, 0]] / taps[[3, 0]];
        assert!((ratio - (-0.5_f32).exp()).abs() < 1e-6);
    }
}

#[test]
fn sparse_volume_blur_is_invariant_under_zero_padding() {
    let input = Array3::from_shape_fn((6, 7, 8), |(z, y, x)| (x + y * 8 + z * 56) as f32);
    let psf = Kernel3D::new(array![[[0., 1.], [0., 0.]], [[0., 0.], [0.5, 0.]]]).unwrap();
    let padded = pad_to_3d(&psf, input.dim()).unwrap();
    for rule in [Boundary::Reflect, Boundary::Periodic, Boundary::Zero] {
        let blurred = blur_3d_with(&input, &padded, rule).unwrap();
        assert_eq!(blurred, blur_3d_with(&input, &psf, rule).unwrap());
    }
}

#[test]
fn inverse_origin_retains_small_terms_between_opposite_frequencies() {
    let large = Complex32::new(2.0_f32.powi(80), 0.);
    let otf = Transfer2D::new(array![[large, Complex32::new(1., 0.), -large]]).unwrap();
    let point = array![[1., 0., 0.]];
    assert_eq!(otf2psf(&otf, (1, 1)).unwrap().sum(), 1. / 3.);
    assert_eq!(blur_otf(&point, &otf).unwrap()[[0, 0]], 1. / 3.);
}
