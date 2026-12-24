//! Finite-difference penalties on row-major grids with reflecting borders.

use super::grid::{Dims, active_axes};
use super::ops::Accumulator;
use super::parallel::for_chunks;

/// Upper bound on the largest eigenvalue of [`negative_laplacian`], four per active axis.
pub(crate) fn laplacian_norm(dims: Dims) -> f64 {
    4.0 * active_axes(dims).count() as f64
}

/// Apply the graph Laplacian `-(d2/dx2 + d2/dy2 + d2/dz2)`.
///
/// It equals `G'G` for the forward-difference gradient `G`, is symmetric, and
/// maps constants to zero. Keep both applications in double precision when
/// differentiating the squared Laplacian penalty.
pub(crate) fn negative_laplacian(input: &[impl Copy + Into<f64> + Sync], dims: Dims) -> Vec<f64> {
    let mut output = vec![0.0; input.len()];
    for_each_sample(&mut output, dims, |index, position| {
        let step = |other: usize| input[index].into() - input[other].into();
        let mut sum = Accumulator::default();
        for (axis, stride) in strides(dims).into_iter().enumerate() {
            if position[axis] > 0 {
                sum.add(step(index - stride));
            }
            if position[axis] + 1 < dims[axis] {
                sum.add(step(index + stride));
            }
        }
        sum.total()
    });
    output
}

/// Separable quadratic bound of a pairwise penalty around the current image.
///
/// For each sample the penalty is at most `curvature * v^2 - pull * v + const`,
/// with equality at the current value. Minimizing the bound can therefore never
/// increase the penalty, however large its weight is (De Pierro, 1995).
#[derive(Clone, Copy, Default)]
pub(crate) struct Bound {
    /// Coefficient of the squared sample.
    pub(crate) curvature: f64,
    /// Magnitude of the linear term toward the neighboring samples.
    pub(crate) pull: f64,
}

/// Scene samples connected by the regularizer. A zero column of the blur
/// operator represents no measured light. Treat its edges as missing so that
/// zero padding of a PSF cannot act as a black border around the estimate.
#[derive(Clone, Copy)]
pub(crate) struct PenaltyGrid<'a> {
    /// Scene dimensions, including any estimated exterior.
    pub(crate) dims: Dims,
    /// Column sums of the nonnegative blur operator.
    pub(crate) sensitivity: &'a [f64],
}

impl PenaltyGrid<'_> {
    /// Both endpoints must contribute to the measured frame.
    fn connected(self, a: usize, b: usize) -> bool {
        self.sensitivity[a] > 0.0 && self.sensitivity[b] > 0.0
    }
}

/// Bound `sum_edges weight(edge) * (v_i - v_j)^2`.
///
/// Each edge is weighted at the sample owning its forward difference. With
/// `m` the previous sum of the endpoints, the bound on their squared difference
/// is `((2a - m)^2 + (2b - m)^2) / 2`. Compute both coefficients in one pass.
fn quadratic_bound(
    values: &[impl Copy + Into<f64> + Sync],
    grid: PenaltyGrid<'_>,
    weight: impl Fn(usize) -> f64 + Send + Sync,
) -> Vec<Bound> {
    let dims = grid.dims;
    let mut bound = vec![Bound::default(); values.len()];
    for_each_sample(&mut bound, dims, |index, position| {
        let mut terms = Bound::default();
        let mut add = |other: usize, w: f64| {
            terms.curvature += 2.0 * w;
            terms.pull += 2.0 * w * (values[index].into() + values[other].into());
        };
        for (axis, stride) in strides(dims).into_iter().enumerate() {
            if position[axis] > 0 && grid.connected(index, index - stride) {
                add(index - stride, weight(index - stride));
            }
            if position[axis] + 1 < dims[axis] && grid.connected(index, index + stride) {
                add(index + stride, weight(index));
            }
        }
        terms
    });
    bound
}

/// Bound of [`total_variation`] as a function of the image.
///
/// Its weights grow as samples shrink, so they do not fit into `f32`.
pub(crate) fn total_variation_bound(
    input: &[f32],
    grid: PenaltyGrid<'_>,
    epsilon: f64,
) -> Vec<Bound> {
    let mut weight = vec![0.0; input.len()];
    for_each_sample(&mut weight, grid.dims, |index, position| {
        let squared = squared_gradient(input, grid, index, position);
        0.5 / (squared + epsilon * epsilon).sqrt()
    });
    quadratic_bound(input, grid, |index| weight[index])
}

/// Bound of [`roughness`] as a function of the square root of the image.
pub(crate) fn roughness_bound(root: &[f64], grid: PenaltyGrid<'_>) -> Vec<Bound> {
    quadratic_bound(root, grid, |_| 4.0)
}

/// Isotropic total variation, smoothed so that it is differentiable at zero.
pub(crate) fn total_variation(input: &[f32], grid: PenaltyGrid<'_>, epsilon: f64) -> f64 {
    sum_over_samples(grid.dims, |index, position| {
        let squared = squared_gradient(input, grid, index, position);
        // Rationalize the difference to preserve small gradients.
        squared / ((squared + epsilon * epsilon).sqrt() + epsilon)
    })
}

/// Good's roughness `sum |grad x|^2 / x`, evaluated as `4 sum |grad sqrt(x)|^2`.
pub(crate) fn roughness(input: &[f32], grid: PenaltyGrid<'_>) -> f64 {
    let root = square_root(input);
    4.0 * sum_over_samples(grid.dims, |index, position| {
        squared_gradient(&root, grid, index, position)
    })
}

/// Transform the nonnegative estimate for the roughness penalty.
pub(crate) fn square_root(input: &[f32]) -> Vec<f64> {
    input.iter().map(|&value| f64::from(value).sqrt()).collect()
}

/// Depth, row, and column increments in a row-major buffer.
fn strides(dims: Dims) -> Dims {
    [dims[1] * dims[2], dims[2], 1]
}

/// Squared magnitude of the forward-difference gradient at one sample.
fn squared_gradient(
    input: &[impl Copy + Into<f64>],
    grid: PenaltyGrid<'_>,
    index: usize,
    position: Dims,
) -> f64 {
    let dims = grid.dims;
    let mut sum = 0.0;
    for (axis, stride) in strides(dims).into_iter().enumerate() {
        if position[axis] + 1 < dims[axis] && grid.connected(index, index + stride) {
            let step = input[index + stride].into() - input[index].into();
            sum += step * step;
        }
    }
    sum
}

/// Fill rows independently, passing both linear and grid coordinates.
fn for_each_sample<T: Send>(
    output: &mut [T],
    dims: Dims,
    body: impl Fn(usize, Dims) -> T + Send + Sync,
) {
    let width = dims[2];
    for_chunks(
        output,
        width,
        || (),
        |(), row, line| {
            let (z, y) = (row / dims[1], row % dims[1]);
            for (x, value) in line.iter_mut().enumerate() {
                *value = body(row * width + x, [z, y, x]);
            }
        },
    );
}

/// Sum nonnegative penalty terms in grid order.
fn sum_over_samples(dims: Dims, body: impl Fn(usize, Dims) -> f64) -> f64 {
    let mut sum = Accumulator::default();
    let mut index = 0;
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            for x in 0..dims[2] {
                sum.add(body(index, [z, y, x]));
                index += 1;
            }
        }
    }
    sum.total()
}

#[cfg(test)]
mod tests {
    use super::{
        Bound, PenaltyGrid, laplacian_norm, negative_laplacian, roughness, roughness_bound,
        square_root, total_variation, total_variation_bound,
    };
    use crate::core::grid::Dims;
    use crate::core::ops::dot;

    const DIMS: [Dims; 4] = [[1, 7, 6], [1, 1, 9], [3, 4, 5], [5, 1, 4]];

    fn image(dims: Dims, seed: usize) -> Vec<f32> {
        (0..dims.iter().product())
            .map(|index| 0.2 + ((index * 7919 + 31 * seed) % 997) as f32 / 997.0)
            .collect()
    }

    /// The bound must touch the penalty at `at` and lie above it elsewhere.
    fn check_bound<T: Copy + Into<f64>>(
        penalty: impl Fn(&[T]) -> f64,
        bound: &[Bound],
        at: &[T],
        other: &[T],
    ) {
        let quadratic = |values: &[T]| {
            crate::core::ops::compensated_sum(values.iter().zip(bound).map(|(&v, b)| {
                let v = v.into();
                v * (b.curvature * v - b.pull)
            }))
        };
        let predicted = quadratic(other) - quadratic(at);
        let actual = penalty(other) - penalty(at);
        assert!(actual <= predicted + 1e-9, "{actual} > {predicted}");
    }

    #[test]
    fn laplacian_matches_the_five_point_stencil() {
        // f(y, x) = (x - y)^2 has a true Laplacian of 4 everywhere.
        let dims = [1, 9, 9];
        let input: Vec<f32> = (0..81)
            .map(|index| ((index % 9) as f32 - (index / 9) as f32).powi(2))
            .collect();
        assert_eq!(negative_laplacian(&input, dims)[4 * 9 + 4], -4.0);
    }

    #[test]
    fn laplacian_is_symmetric_bounded_and_ignores_constants() {
        for dims in DIMS {
            let x = image(dims, 1);
            let y = image(dims, 2);
            let left = dot(&negative_laplacian(&x, dims), &y);
            let right = dot(&x, &negative_laplacian(&y, dims));
            assert!((left - right).abs() < 1e-4);

            let applied = negative_laplacian(&x, dims);
            let energy = dot(&applied, &applied);
            assert!(energy <= laplacian_norm(dims).powi(2) * dot(&x, &x));

            let constant = vec![3.0; x.len()];
            assert!(
                negative_laplacian(&constant, dims)
                    .iter()
                    .all(|v| *v == 0.0)
            );
        }
    }

    #[test]
    fn quadratic_bounds_majorize_their_penalties() {
        for dims in DIMS {
            let at = image(dims, 1);
            for seed in 2..6 {
                let mut sensitivity = vec![1.0; at.len()];
                if seed % 2 == 0 {
                    sensitivity.iter_mut().step_by(3).for_each(|s| *s = 0.0);
                }
                let grid = PenaltyGrid {
                    dims,
                    sensitivity: &sensitivity,
                };
                let other = image(dims, seed);
                check_bound(
                    |v| total_variation(v, grid, 0.05),
                    &total_variation_bound(&at, grid, 0.05),
                    &at,
                    &other,
                );
                check_bound(
                    |u| roughness(&u.iter().map(|v| (v * v) as f32).collect::<Vec<_>>(), grid),
                    &roughness_bound(&square_root(&at), grid),
                    &square_root(&at),
                    &square_root(&other),
                );
            }
        }
    }
}
