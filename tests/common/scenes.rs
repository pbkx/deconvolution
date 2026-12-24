//! Synthetic scenes and error measures.

use deconvolution::Boundary;
use deconvolution::psf::Kernel2D;
use deconvolution::simulate::blur::blur_with;
use image::{DynamicImage, ImageBuffer, Luma};
use ndarray::{Array2, ArrayView2};

/// Overlapping disks of random size and brightness.
///
/// This "dead leaves" scene has the edges and power-law spectrum of a photo.
pub fn photo(side: usize, seed: u32) -> Array2<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).max(1);
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let extent = side as f32;
    let mut scene = Array2::from_elem((side, side), 0.5);
    for _ in 0..1500 {
        let radius = 2.0 / (random() * 0.97 + 0.03);
        let (cy, cx) = (random() * extent, random() * extent);
        let value = 0.05 + 0.9 * random();
        let span = |center: f32| {
            let first = (center - radius).max(0.0) as usize;
            first..side.min((center + radius) as usize + 1)
        };
        for y in span(cy) {
            for x in span(cx) {
                if (y as f32 - cy).hypot(x as f32 - cx) < radius {
                    scene[[y, x]] = value;
                }
            }
        }
    }
    scene
}

/// Mean squared error over all samples in equally sized images.
pub fn mse(left: &Array2<f32>, right: &Array2<f32>) -> f32 {
    assert_eq!(left.dim(), right.dim());
    assert!(!left.is_empty());
    let total = left
        .iter()
        .zip(right)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>();
    (total / left.len() as f64) as f32
}

/// Maximum absolute error, rejecting non-finite samples before comparison.
pub fn max_error<D: ndarray::Dimension>(
    left: &ndarray::Array<f32, D>,
    right: &ndarray::Array<f32, D>,
) -> f32 {
    assert_eq!(left.dim(), right.dim());
    left.iter()
        .zip(right)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f32::max)
}

/// Center of mass in row and column coordinates.
pub fn centroid(kernel: ArrayView2<'_, f32>) -> (f32, f32) {
    let sum = kernel.iter().copied().map(f64::from).sum::<f64>();
    assert!(sum.is_finite() && sum != 0.0);
    let (mut cy, mut cx) = (0.0, 0.0);
    for ((y, x), value) in kernel.indexed_iter() {
        cy += y as f64 * f64::from(*value);
        cx += x as f64 * f64::from(*value);
    }
    ((cy / sum) as f32, (cx / sum) as f32)
}

/// Quantize a unit-range image to 8-bit grayscale.
pub fn luma8(input: &Array2<f32>) -> DynamicImage {
    let (height, width) = input.dim();
    DynamicImage::ImageLuma8(ImageBuffer::from_fn(width as u32, height as u32, |x, y| {
        Luma([(input[[y as usize, x as usize]].clamp(0.0, 1.0) * 255.0).round() as u8])
    }))
}

/// Quantize a unit-range image to 16-bit grayscale.
pub fn luma16(input: &Array2<f32>) -> DynamicImage {
    let (height, width) = input.dim();
    DynamicImage::ImageLuma16(ImageBuffer::from_fn(width as u32, height as u32, |x, y| {
        Luma([(input[[y as usize, x as usize]].clamp(0.0, 1.0) * 65535.0).round() as u16])
    }))
}

/// Read grayscale samples as floating-point intensities in the unit interval.
pub fn unit_range(image: &DynamicImage) -> Array2<f32> {
    let gray = image.to_luma16();
    Array2::from_shape_fn((gray.height() as usize, gray.width() as usize), |(y, x)| {
        f32::from(gray.get_pixel(x as u32, y as u32)[0]) / 65535.0
    })
}

/// Check that each step is nonincreasing within a relative tolerance.
pub fn is_nonincreasing(history: &[f32]) -> bool {
    if history.iter().any(|v| !v.is_finite()) {
        return false;
    }
    history
        .windows(2)
        .all(|pair| pair[1] <= pair[0] + 1e-5 * pair[0].abs())
}

/// Blur a scene and cut out the middle, so light from outside the frame remains.
pub fn photograph(
    scene: &Array2<f32>,
    psf: &Kernel2D,
    margin: usize,
) -> (Array2<f32>, Array2<f32>) {
    let (height, width) = scene.dim();
    let cut = |input: &Array2<f32>| {
        Array2::from_shape_fn((height - 2 * margin, width - 2 * margin), |(y, x)| {
            input[[y + margin, x + margin]]
        })
    };
    let blurred = blur_with(scene, psf, Boundary::Reflect).unwrap();
    (cut(scene), cut(&blurred))
}

/// Mean squared error in the outer six pixels.
pub fn border_mse(left: &Array2<f32>, right: &Array2<f32>) -> f32 {
    let (height, width) = left.dim();
    assert_eq!(left.dim(), right.dim());
    assert!(!left.is_empty());
    let near = |index: usize, len: usize| index < 6 || index >= len.saturating_sub(6);
    let (mut total, mut count) = (0.0, 0_usize);
    for ((y, x), &value) in left.indexed_iter() {
        if near(y, height) || near(x, width) {
            total += (f64::from(value) - f64::from(right[[y, x]])).powi(2);
            count += 1;
        }
    }
    (total / count as f64) as f32
}
