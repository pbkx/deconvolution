use deconvolution::Boundary;
use deconvolution::psf::basic::gaussian2d;
use deconvolution::simulate::blur::blur_with;
use deconvolution::simulate::noise::add_gaussian_noise;
use deconvolution::simulate::phantom::checkerboard_2d;
use deconvolution::spectral::{
    RegOperator2D, RegularizedInverseFilter, regularized_inverse_filter_with,
};
use image::{DynamicImage, GrayImage, Luma};
use ndarray::{Array2, array};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let sharp = checkerboard_2d((128, 128), 8, 0.0, 1.0)?;
    let psf = gaussian2d((9, 9), 1.5)?;
    let boundary = Boundary::Reflect;
    let blurred = blur_with(&sharp, &psf, boundary)?;
    let degraded = add_gaussian_noise(&blurred, 0.03, 777)?;
    let degraded_image = DynamicImage::ImageLuma8(array_to_gray(&degraded)?);

    // This discrete Laplacian penalizes curvature and leaves flat regions alone.
    let reg_kernel = deconvolution::Kernel2D::new(array![
        [0.0_f32, -1.0_f32, 0.0_f32],
        [-1.0_f32, 4.0_f32, -1.0_f32],
        [0.0_f32, -1.0_f32, 0.0_f32]
    ])?;
    let restored = regularized_inverse_filter_with(
        &degraded_image,
        &psf,
        &RegularizedInverseFilter::new()
            .boundary(boundary)
            .lambda(1e-3)
            .regularizer(RegOperator2D::CustomKernel(&reg_kernel)),
    )?;

    println!(
        "custom regularizer output: {}x{}",
        restored.width(),
        restored.height()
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
