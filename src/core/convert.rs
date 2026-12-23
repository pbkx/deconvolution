//! Conversion between interleaved image buffers and planar `f32` channels.

use image::{DynamicImage, ImageBuffer, Pixel};

use crate::{Error, Result};

/// Image samples split into one buffer per color channel.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Planar {
    /// Number of rows in each plane.
    pub(crate) height: usize,
    /// Number of samples per row.
    pub(crate) width: usize,
    /// One plane for gray images and three for RGB, in native sample units.
    pub(crate) color: Vec<Vec<f32>>,
    /// Opacity scaled to `[0, 1]`.
    pub(crate) alpha: Option<Vec<f32>>,
    /// Largest representable sample for integer images.
    pub(crate) sample_max: Option<f32>,
}

/// Pixel component that can pass through the `f32` compute path.
pub(crate) trait Sample: Copy {
    /// Largest representable value, or `None` for floating-point samples.
    const MAX: Option<f32>;

    /// Convert to working precision in native sample units.
    fn to_f32(self) -> f32;
    /// Convert a finite sample back to its original type.
    fn from_f32(value: f32) -> Self;
}

impl Sample for u8 {
    const MAX: Option<f32> = Some(255.0);

    fn to_f32(self) -> f32 {
        f32::from(self)
    }

    fn from_f32(value: f32) -> Self {
        // Float-to-integer casts saturate at the target range.
        value.round() as Self
    }
}

impl Sample for u16 {
    const MAX: Option<f32> = Some(65_535.0);

    fn to_f32(self) -> f32 {
        f32::from(self)
    }

    fn from_f32(value: f32) -> Self {
        value.round() as Self
    }
}

impl Sample for f32 {
    const MAX: Option<f32> = None;

    fn to_f32(self) -> f32 {
        self
    }

    fn from_f32(value: f32) -> Self {
        value
    }
}

/// Run one expression for whichever supported buffer `image` holds.
macro_rules! with_buffer {
    ($image:expr, $buffer:ident => $body:expr, $wrap:ident) => {
        match $image {
            DynamicImage::ImageLuma8($buffer) => $wrap!(ImageLuma8, $body),
            DynamicImage::ImageLumaA8($buffer) => $wrap!(ImageLumaA8, $body),
            DynamicImage::ImageRgb8($buffer) => $wrap!(ImageRgb8, $body),
            DynamicImage::ImageRgba8($buffer) => $wrap!(ImageRgba8, $body),
            DynamicImage::ImageLuma16($buffer) => $wrap!(ImageLuma16, $body),
            DynamicImage::ImageLumaA16($buffer) => $wrap!(ImageLumaA16, $body),
            DynamicImage::ImageRgb16($buffer) => $wrap!(ImageRgb16, $body),
            DynamicImage::ImageRgba16($buffer) => $wrap!(ImageRgba16, $body),
            DynamicImage::ImageRgb32F($buffer) => $wrap!(ImageRgb32F, $body),
            DynamicImage::ImageRgba32F($buffer) => $wrap!(ImageRgba32F, $body),
            _ => Err(Error::UnsupportedPixelType),
        }
    };
}

/// Return the common planar representation from a variant-specific read.
macro_rules! unwrapped {
    ($variant:ident, $body:expr) => {
        $body
    };
}

/// Wrap a reconstructed pixel buffer in its original image variant.
macro_rules! rewrapped {
    ($variant:ident, $body:expr) => {
        Ok(DynamicImage::$variant($body?))
    };
}

/// Split an image into planar channels.
pub(crate) fn read_planar(image: &DynamicImage) -> Result<Planar> {
    with_buffer!(image, buffer => read_buffer(buffer), unwrapped)
}

/// Copy `source`, replacing its color samples and keeping alpha untouched.
pub(crate) fn write_planar(source: &DynamicImage, color: &[Vec<f32>]) -> Result<DynamicImage> {
    with_buffer!(source, buffer => write_buffer(buffer, color), rewrapped)
}

/// Whether `image` is an integer grayscale image, with or without alpha.
pub(crate) fn is_integer_gray(image: &DynamicImage) -> bool {
    matches!(
        image,
        DynamicImage::ImageLuma8(_)
            | DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
    )
}

/// Number of grayscale or RGB channels, excluding any alpha channel.
fn color_channels<P: Pixel>() -> usize {
    if P::CHANNEL_COUNT >= 3 { 3 } else { 1 }
}

/// Deinterleave native samples and normalize the optional alpha plane.
fn read_buffer<P>(buffer: &ImageBuffer<P, Vec<P::Subpixel>>) -> Result<Planar>
where
    P: Pixel,
    P::Subpixel: Sample,
{
    let width = usize::try_from(buffer.width()).map_err(|_| Error::DimensionMismatch)?;
    let height = usize::try_from(buffer.height()).map_err(|_| Error::DimensionMismatch)?;
    if width == 0 || height == 0 {
        return Err(Error::EmptyImage);
    }

    let channels = color_channels::<P>();
    let has_alpha = usize::from(P::CHANNEL_COUNT) > channels;
    let len = buffer.pixels().len();
    let mut color: Vec<_> = (0..channels).map(|_| Vec::with_capacity(len)).collect();
    let mut alpha = has_alpha.then(|| Vec::with_capacity(len));
    let opaque = P::Subpixel::MAX.unwrap_or(1.0);

    for pixel in buffer.pixels() {
        let samples = pixel.channels();
        if samples.iter().any(|sample| !sample.to_f32().is_finite()) {
            return Err(Error::NonFiniteInput);
        }
        for (plane, sample) in color.iter_mut().zip(samples) {
            plane.push(sample.to_f32());
        }
        if let Some(alpha) = alpha.as_mut() {
            alpha.push((samples[channels].to_f32() / opaque).clamp(0.0, 1.0));
        }
    }

    Ok(Planar {
        height,
        width,
        color,
        alpha,
        sample_max: P::Subpixel::MAX,
    })
}

/// Interleave restored planes into a copy that retains alpha and color metadata.
fn write_buffer<P>(
    source: &ImageBuffer<P, Vec<P::Subpixel>>,
    color: &[Vec<f32>],
) -> Result<ImageBuffer<P, Vec<P::Subpixel>>>
where
    P: Pixel,
    P::Subpixel: Sample,
{
    let len = source.pixels().len();
    if color.len() != color_channels::<P>() || color.iter().any(|plane| plane.len() != len) {
        return Err(Error::DimensionMismatch);
    }

    let mut output = source.clone();
    for (index, pixel) in output.pixels_mut().enumerate() {
        for (plane, sample) in color.iter().zip(pixel.channels_mut()) {
            let value = plane[index];
            if !value.is_finite() {
                return Err(Error::NonFiniteInput);
            }
            *sample = P::Subpixel::from_f32(value);
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GrayImage, ImageBuffer, Rgb, Rgba};

    use super::{read_planar, write_planar};
    use crate::Error;

    fn roundtrip(image: &DynamicImage) {
        let planar = read_planar(image).unwrap();
        assert_eq!(&write_planar(image, &planar.color).unwrap(), image);
    }

    #[test]
    fn every_supported_variant_roundtrips() {
        let rgba = ImageBuffer::from_fn(5, 3, |x, y| {
            Rgba([
                (x * 40) as u8,
                (y * 70) as u8,
                (x * y * 9) as u8,
                (x + y) as u8,
            ])
        });
        let image = DynamicImage::ImageRgba8(rgba);
        for variant in [
            image.clone(),
            DynamicImage::ImageLuma8(image.to_luma8()),
            DynamicImage::ImageLumaA8(image.to_luma_alpha8()),
            DynamicImage::ImageRgb8(image.to_rgb8()),
            DynamicImage::ImageLuma16(image.to_luma16()),
            DynamicImage::ImageLumaA16(image.to_luma_alpha16()),
            DynamicImage::ImageRgb16(image.to_rgb16()),
            DynamicImage::ImageRgba16(image.to_rgba16()),
            DynamicImage::ImageRgb32F(image.to_rgb32f()),
            DynamicImage::ImageRgba32F(image.to_rgba32f()),
        ] {
            roundtrip(&variant);
        }
    }

    #[test]
    fn planes_use_row_major_order_and_normalized_alpha() {
        let image = ImageBuffer::from_fn(3, 2, |x, y| {
            Rgba([(10 * y + x) as u8, 100, 200, if x == 0 { 255 } else { 0 }])
        });
        let planar = read_planar(&DynamicImage::ImageRgba8(image)).unwrap();
        assert_eq!((planar.height, planar.width), (2, 3));
        assert_eq!(planar.color[0], [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);
        assert_eq!(planar.color[2], [200.0; 6]);
        assert_eq!(planar.alpha.unwrap(), [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn integer_output_rounds_and_saturates() {
        let image = DynamicImage::ImageLuma8(GrayImage::new(3, 1));
        let written = write_planar(&image, &[vec![-4.0, 12.6, 400.0]]).unwrap();
        assert_eq!(written.to_luma8().into_raw(), [0, 13, 255]);
    }

    #[test]
    fn invalid_images_are_rejected() {
        let empty = DynamicImage::ImageLuma8(GrayImage::new(0, 4));
        assert_eq!(read_planar(&empty).unwrap_err(), Error::EmptyImage);

        let nan = ImageBuffer::from_pixel(2, 2, Rgb([0.5_f32, f32::NAN, 0.5]));
        assert_eq!(
            read_planar(&DynamicImage::ImageRgb32F(nan)).unwrap_err(),
            Error::NonFiniteInput
        );
    }
}
