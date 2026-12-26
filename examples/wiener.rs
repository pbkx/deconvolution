use std::env;

use deconvolution::Boundary;
use deconvolution::psf::basic::gaussian2d;
use deconvolution::simulate::blur::blur_with;
use deconvolution::simulate::phantom::checkerboard_2d;
use deconvolution::spectral::{Wiener, wiener, wiener_with};
use image::{DynamicImage, GrayImage, Luma};
use ndarray::Array2;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let restored = if let Some(path) = args.get(1) {
        // Replace the sample photo's PSF with the one for your image.
        // Wiener estimates the noise and the light outside the frame.
        let psf = gaussian2d((15, 15), 2.15)?;
        wiener(&image::open(path)?, &psf)?
    } else {
        let sharp = checkerboard_2d((128, 128), 8, 0.0, 1.0)?;
        let psf = gaussian2d((9, 9), 1.6)?;
        let boundary = Boundary::Reflect;
        let blurred = blur_with(&sharp, &psf, boundary)?;
        let input = DynamicImage::ImageLuma8(array_to_gray(&blurred)?);
        wiener_with(&input, &psf, &Wiener::new().boundary(boundary))?
    };

    if let Some(path) = args.get(2) {
        restored.save(path)?;
    }

    println!("wiener output: {}x{}", restored.width(), restored.height());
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
