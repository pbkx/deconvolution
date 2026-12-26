use deconvolution::Boundary;
use deconvolution::blind::{BlindParametric, ParametricPsf, parametric_with};
use deconvolution::psf::basic::motion_linear;
use deconvolution::simulate::blur::blur_with;
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::simulate::phantom::phantom_3d;
use image::{DynamicImage, GrayImage, Luma};
use ndarray::{Array2, Axis};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    // A repeating pattern can mislead the spectral fit. Use one slice of a phantom.
    let sharp = phantom_3d((1, 256, 256))?.index_axis_move(Axis(0), 0);
    let true_psf = motion_linear(13.0, 30.0)?;
    let boundary = Boundary::Reflect;
    let blurred = blur_with(&sharp, &true_psf, boundary)?;
    let degraded = add_gaussian_noise(&blurred, 0.005, 404)?;
    let degraded_image = DynamicImage::ImageLuma8(array_to_gray(&degraded)?);

    // Start with a rough length in pixels and a clockwise angle in degrees.
    let start = ParametricPsf::MotionLinear {
        length: 9.0,
        angle_deg: 15.0,
    };
    let output = parametric_with(
        &degraded_image,
        start,
        (17, 17),
        &BlindParametric::new().boundary(boundary),
    )?;

    println!(
        "blind output: {}x{}, psf={}x{}, refinement iterations={}",
        output.image.width(),
        output.image.height(),
        output.psf.dims().1,
        output.psf.dims().0,
        output.report.iterations
    );
    Ok(())
}

fn array_to_gray(input: &Array2<f32>) -> deconvolution::Result<GrayImage> {
    let (height, width) = input.dim();
    let width_u32 = u32::try_from(width).map_err(|_| deconvolution::Error::DimensionMismatch)?;
    let height_u32 = u32::try_from(height).map_err(|_| deconvolution::Error::DimensionMismatch)?;
    let mut image = GrayImage::new(width_u32, height_u32);

    for y in 0..height {
        let y_u32 = u32::try_from(y).map_err(|_| deconvolution::Error::DimensionMismatch)?;
        for x in 0..width {
            let x_u32 = u32::try_from(x).map_err(|_| deconvolution::Error::DimensionMismatch)?;
            let value = (input[[y, x]].clamp(0.0, 1.0) * 255.0).round() as u8;
            image.put_pixel(x_u32, y_u32, Luma([value]));
        }
    }

    Ok(image)
}
