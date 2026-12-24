//! Robust noise measurements from diagonal wavelet details.
//!
//! Blur suppresses diagonal detail. Taking a median limits the influence of
//! isolated edges on the estimated noise level.

use super::grid::Dims;
use super::ops::compensated_sum;

/// Median absolute value of a standard normal variable.
const NORMAL_MEDIAN: f64 = 0.674_489_750_196_081_7;

/// Standard deviation of additive white noise.
///
/// Returns zero when no slice has at least `2 x 2` samples.
pub(crate) fn additive_sigma(values: &[f32], dims: Dims) -> f64 {
    debug_assert_eq!(values.len(), dims.iter().product::<usize>());
    if dims[1] < 2 || dims[2] < 2 {
        return 0.0;
    }
    let details: Vec<_> = diagonal_details(values, dims).map(f64::abs).collect();
    let zeros = details.iter().filter(|&&v| v == 0.0).count();
    if zeros == details.len() {
        return 0.0;
    }
    // Switch once the lower quartile is zero. Waiting for a zero median
    // makes the result depend on whether rescaling byte samples left a few
    // half-code cancellations one rounding error away from zero.
    if zeros >= details.len().div_ceil(4)
        && let Some(sigma) = sparse_sigma(&details, dims)
    {
        return sigma;
    }
    median_detail(details) / NORMAL_MEDIAN
}

/// Diagonal Haar detail of every `2 x 2` block.
fn diagonal_details(values: &[f32], dims: Dims) -> impl Iterator<Item = f64> {
    let [depth, height, width] = dims;
    (0..depth).flat_map(move |z| {
        (1..height).flat_map(move |y| {
            let row = (z * height + y) * width;
            (1..width).map(move |x| {
                let at = |index: usize| f64::from(values[index]);
                let (a, b) = (at(row - width + x - 1), at(row - width + x));
                let (c, d) = (at(row + x - 1), at(row + x));
                0.5 * compensated_sum([a, -b, -c, d])
            })
        })
    })
}

/// When rounding hides many details, their mean square still estimates the
/// noise variance.
/// Take the median across tiles to keep a concentrated edge or outlier from
/// setting the variance of the whole image.
fn sparse_sigma(details: &[f64], [depth, height, width]: Dims) -> Option<f64> {
    let (rows, cols) = (height - 1, width - 1);
    // A single pixel can touch four tiles. Use at least nine, distributing
    // any partial rows and columns evenly around the target size of 16.
    let tiles = |len: usize| len.div_ceil(16).max(3).min(len);
    let (ny, nx) = (tiles(rows), tiles(cols));
    if depth * ny * nx < 9 {
        return None;
    }
    let bounds = |i: usize, len: usize, count: usize| {
        let start = i * (len / count) + i.min(len % count);
        start..start + len / count + usize::from(i < len % count)
    };
    let mut powers = Vec::with_capacity(depth * ny * nx);
    for plane in details.chunks_exact(rows * cols) {
        for y in 0..ny {
            let lines = bounds(y, rows, ny);
            for x in 0..nx {
                let columns = bounds(x, cols, nx);
                let mut power = 0.0;
                for row in lines.clone() {
                    for v in &plane[row * cols..][columns.clone()] {
                        power += v * v;
                    }
                }
                powers.push(power / (lines.len() * columns.len()) as f64);
            }
        }
    }
    Some(median(&mut powers).sqrt())
}

/// Median of a nonempty set of nonnegative measurements.
fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, center, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even {
        0.5 * (*center + lower.iter().copied().fold(0.0, f64::max))
    } else {
        *center
    }
}

/// Median of a nonempty set of absolute details.
///
/// Quantized images can contain many ties. Interpolate within the middle
/// level using the smaller gap to its neighbors. A lone outlier can make
/// one gap arbitrarily wide. At either extreme keep the ordinary median,
/// so a few isolated edges in a flat field cannot generate noise.
fn median_detail(mut values: Vec<f64>) -> f64 {
    let half = 0.5 * values.len() as f64;
    let center = median(&mut values);
    if center == 0.0 {
        return 0.0;
    }

    // Four samples rounded on a normalized byte grid can perturb a half-code
    // detail. Scale the tolerance by the detail itself so an offset or one
    // extreme pixel cannot merge otherwise distinguishable levels.
    let tolerance = 4.0 * f64::from(u8::MAX) * f64::from(f32::EPSILON) * center;
    let (mut below, mut ties) = (0_usize, 0_usize);
    let (mut previous, mut next) = (f64::NEG_INFINITY, f64::INFINITY);
    for value in values {
        if value < center - tolerance {
            below += 1;
            previous = previous.max(value);
        } else if value > center + tolerance {
            next = next.min(value);
        } else {
            ties += 1;
        }
    }
    if ties <= 1 || !previous.is_finite() || !next.is_finite() {
        return center;
    }
    let width = (center - previous).min(next - center);
    let fraction = ((half - below as f64) / ties as f64).clamp(0.0, 1.0);
    center + (fraction - 0.5) * width
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;

    use super::{additive_sigma, diagonal_details, median_detail};
    use crate::simulate::noise::add_gaussian_noise;

    #[test]
    fn isolated_details_do_not_shift_the_median() {
        assert_eq!(median_detail(vec![0., 1., 100.]), 1.);
        assert_eq!(median_detail(vec![0., 1., 3., 100.]), 2.);
        assert_eq!(median_detail(vec![0., 0., 0., 100.]), 0.);
        assert_eq!(median_detail(vec![0., 1., 1., 1., 100.]), 1.);
    }

    #[test]
    fn details_preserve_cancellation_and_do_not_cross_slices() {
        let large = 2.0_f32.powi(80);
        let values = [large, 1., large, 0., 2., 0., 0., 2.];
        let details: Vec<_> = diagonal_details(&values, [2, 2, 2]).collect();
        assert_eq!(details, [-0.5, 2.0]);
    }

    fn gradient_image() -> Array2<f32> {
        Array2::from_shape_fn((120, 140), |(y, x)| {
            0.3 + 0.004 * x as f32 + 0.001 * y as f32
        })
    }

    #[test]
    fn additive_noise_is_measured_through_a_gradient() {
        for sigma in [0.002_f32, 0.05] {
            let noisy = add_gaussian_noise(&gradient_image(), sigma, 5).unwrap();
            let values: Vec<f32> = noisy.iter().copied().collect();
            let estimate = additive_sigma(&values, [1, 120, 140]);
            assert!(
                (estimate / f64::from(sigma) - 1.0).abs() < 0.04,
                "{estimate}"
            );
        }
    }

    #[test]
    fn additive_noise_is_measured_on_quantized_images() {
        for sigma in [0.002_f32, 0.01] {
            let noisy = add_gaussian_noise(&gradient_image(), sigma, 5).unwrap();
            let values: Vec<f32> = noisy
                .iter()
                .map(|value| (value * 255.0).round() / 255.0)
                .collect();
            let estimate = additive_sigma(&values, [1, 120, 140]);
            // Rounding adds the variance of a uniform error.
            let expected = f64::from(sigma).hypot(1.0 / 255.0 / 12.0_f64.sqrt());
            assert!((estimate / expected - 1.0).abs() < 0.08, "{estimate}");
        }
    }
}
