//! ISTA and FISTA iterations for sparse deconvolution.

use super::gradient::{LeastSquares, samples};
use crate::algorithms::SparseBasis;
use crate::core::diagnostics::SolveReport;
use crate::core::grid::Dims;
use crate::core::ops::{compensated_sum, relative_change, sum_squares};
use crate::core::stopping::Limits;
use crate::{Result, StopReason};

/// Proximal gradient with optional Nesterov extrapolation.
pub(crate) struct ProximalGradient {
    /// Update limit, tolerance and optional diagnostics.
    pub(crate) limits: Limits,
    /// Gradient step before thresholding.
    pub(crate) step: f64,
    /// Weight of the sparsity penalty in sample units.
    pub(crate) lambda: f64,
    /// Coefficients to shrink.
    pub(crate) basis: SparseBasis,
    /// Project the thresholded scene onto nonnegative values.
    pub(crate) positivity: bool,
    /// Enable FISTA momentum with a restart on overshoot.
    pub(crate) accelerate: bool,
}

impl ProximalGradient {
    /// Evaluate the data term and penalty at each completed iterate.
    pub(crate) fn solve(&self, problem: &LeastSquares<'_>) -> Result<(Vec<f32>, SolveReport)> {
        let dims = problem.operator.input_dims();
        // Weight the pixel penalty by exposure so that partially observed
        // samples near the boundary are not penalized disproportionately.
        let weights: Vec<_> = if self.basis == SparseBasis::Pixel {
            problem
                .adjoint(&vec![1.0; problem.observed.len()])
                .into_iter()
                .map(|v| v.max(0.0))
                .collect()
        } else {
            Vec::new()
        };
        let project = |scene: &mut [f64]| {
            if self.positivity {
                for value in scene {
                    *value = value.max(0.0);
                }
            }
        };
        let objective = |x: &[f64], misfit: f64| {
            0.5 * misfit + self.lambda * sparse_norm(x, &weights, self.basis, dims)
        };
        let mut monitor = self.limits.monitor();
        let mut estimate = problem.start();
        project(&mut estimate);
        let mut residual = problem.residual(&estimate);
        let misfit = sum_squares(&residual);
        let roundoff = problem.roundoff();
        let mut previous_objective = objective(&estimate, misfit);
        let mut point = estimate.clone();
        let mut point_residual = residual.clone();
        let mut factor = 1.0_f64;
        let mut momentum = 0.0;

        if problem.at_noise_level(misfit) {
            return Ok((samples(estimate), monitor.finish(StopReason::NoiseLevel)));
        }
        let stop_reason = loop {
            let mut next = point;
            for (value, slope) in next.iter_mut().zip(problem.adjoint(&point_residual)) {
                *value = self.step.mul_add(slope, *value);
            }
            if self.lambda > 0.0 {
                shrink(
                    &mut next,
                    self.step * self.lambda,
                    &weights,
                    self.basis,
                    dims,
                    self.positivity,
                );
            }
            project(&mut next);
            let next_residual = problem.residual(&next);
            let next_misfit = sum_squares(&next_residual);
            let next_objective = objective(&next, next_misfit);
            if momentum > 0.0 && next_objective > previous_objective {
                // Retry from the accepted scene. A rejected trial is not an update.
                factor = 1.0;
                momentum = 0.0;
                point = estimate.clone();
                point_residual.clone_from(&residual);
                continue;
            }
            // With no momentum, an uphill step signals an excessive fixed
            // step size. Keep the last accepted scene and its history.
            if !next_objective.is_finite()
                || next_objective > previous_objective * (1.0 + f64::from(f32::EPSILON)) + roundoff
            {
                break StopReason::Divergence;
            }
            let update = relative_change(&next, &estimate)?;
            if let Some(reason) =
                problem.record(&mut monitor, next_misfit, next_objective, update)?
            {
                estimate = next;
                break reason;
            }
            if self.accelerate {
                let updated = 0.5 * (1.0 + (1.0 + 4.0 * factor * factor).sqrt());
                momentum = (factor - 1.0) / updated;
                factor = updated;
            }
            // The residual is affine in the scene, so extrapolating both
            // avoids a second blur at the extrapolated point.
            point = extrapolate(&next, &estimate, momentum);
            point_residual = extrapolate(&next_residual, &residual, momentum);
            estimate = next;
            residual = next_residual;
            previous_objective = next_objective;
        };
        Ok((samples(estimate), monitor.finish(stop_reason)))
    }
}

/// Extrapolate a scene or its residual by the same momentum.
fn extrapolate(next: &[f64], previous: &[f64], momentum: f64) -> Vec<f64> {
    next.iter()
        .zip(previous)
        .map(|(a, b)| a + momentum * (a - b))
        .collect()
}

/// Soft thresholding. `weights` scale the threshold in the pixel basis only.
fn shrink(
    values: &mut [f64],
    threshold: f64,
    weights: &[f64],
    basis: SparseBasis,
    dims: Dims,
    positivity: bool,
) {
    let soft = |value: f64, limit: f64| value.signum() * (value.abs() - limit).max(0.0);
    match basis {
        SparseBasis::Pixel => {
            for (value, weight) in values.iter_mut().zip(weights) {
                *value = soft(*value, threshold * weight);
            }
        }
        SparseBasis::Haar => haar_blocks(dims, |indices| {
            let mut block = [0.0; 8];
            for (value, &i) in block.iter_mut().zip(indices) {
                *value = values[i];
            }
            shrink_block(&mut block[..indices.len()], threshold, positivity);
            for (&i, value) in indices.iter().zip(block) {
                values[i] = value;
            }
        }),
    }
}

/// Proximal map for one independent block. For the orthonormal detail
/// rows `D`, the solution has the form `x = max(y - D' p, 0)`. The dual
/// update projects `p + D x` onto the threshold interval. The first step
/// is ordinary shrinkage. Iterate only if positivity changes the solution.
///
/// Subtract the removed detail from the original samples. Reconstructing
/// the entire block would lose a faint pixel next to a very bright one.
fn shrink_block(values: &mut [f64], threshold: f64, positivity: bool) {
    let n = values.len();
    if n == 1 {
        return;
    }
    let mut input = [0.0; 8];
    input[..n].copy_from_slice(values);
    let mut dual = [0.0; 8];
    // The unnormalized transform W satisfies W'W = n I. Store p / sqrt(n)
    // to avoid repeated rounding by the irrational normalization factor.
    let limit = threshold / (n as f64).sqrt();
    // A block has at most seven detail coefficients. Bound the work even
    // if the last few bits of the projected dual iterate oscillate.
    const MAX_DUAL_STEPS: usize = 256;
    for iteration in 0..MAX_DUAL_STEPS {
        let mut detail = [0.0; 8];
        detail[..n].copy_from_slice(values);
        haar(&mut detail[..n]);
        let mut changed = false;
        for i in 1..n {
            let next = (dual[i] + detail[i] / n as f64).clamp(-limit, limit);
            changed |= next != dual[i];
            dual[i] = next;
        }
        if !changed {
            break;
        }
        let mut correction = dual;
        haar(&mut correction[..n]);
        let mut clipped = false;
        for i in 0..n {
            let x = input[i] - correction[i];
            clipped |= x < 0.0;
            values[i] = if positivity { x.max(0.0) } else { x };
        }
        // For a single difference, clipping preserves the order of the
        // pair and suffices. Larger blocks can couple several active bounds.
        if !positivity || n == 2 || (iteration == 0 && !clipped) {
            break;
        }
    }
}

/// Weighted pixel L1 norm or the L1 norm of the detail coefficients.
fn sparse_norm(values: &[f64], weights: &[f64], basis: SparseBasis, dims: Dims) -> f64 {
    match basis {
        SparseBasis::Pixel => values
            .iter()
            .zip(weights)
            .map(|(value, weight)| value.abs() * weight)
            .sum(),
        SparseBasis::Haar => {
            let mut total = 0.0;
            haar_blocks(dims, |indices| {
                let mut block = [0.0; 8];
                for (value, &i) in block.iter_mut().zip(indices) {
                    *value = values[i];
                }
                let n = indices.len();
                haar(&mut block[..n]);
                total += block[1..n].iter().map(|v| v.abs()).sum::<f64>() / (n as f64).sqrt();
            });
            total
        }
    }
}

/// Visit the disjoint single-level Haar blocks in a plane or volume.
/// An unpaired sample on an odd axis has no detail along that axis.
fn haar_blocks([depth, height, width]: Dims, mut visit: impl FnMut(&[usize])) {
    for z in (0..depth).step_by(2) {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                let mut indices = [0; 8];
                let mut n = 0;
                for k in z..(z + 2).min(depth) {
                    for j in y..(y + 2).min(height) {
                        for i in x..(x + 2).min(width) {
                            indices[n] = (k * height + j) * width + i;
                            n += 1;
                        }
                    }
                }
                visit(&indices[..n]);
            }
        }
    }
}

/// Separable pairwise sums and differences within a single Haar block.
/// Index zero holds the sum. Dividing all entries by sqrt(n) gives the
/// orthonormal transform, which is its own inverse.
fn haar(block: &mut [f64]) {
    // Each coefficient changes sign once per differing pair on a detail
    // axis. Sum the signed terms directly with compensation. Rounding
    // intermediate pair sums can erase a faint detail between bright samples.
    let mut input = [0.0; 8];
    let n = block.len();
    input[..n].copy_from_slice(block);
    for (axis_mask, coefficient) in block.iter_mut().enumerate() {
        *coefficient = compensated_sum(input[..n].iter().enumerate().map(|(i, &x)| {
            if (i & axis_mask).count_ones().is_multiple_of(2) {
                x
            } else {
                -x
            }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::{haar, haar_blocks, shrink, sparse_norm};
    use crate::algorithms::SparseBasis;
    use crate::core::ops::sum_squares;

    #[test]
    fn haar_is_orthonormal_and_self_inverse() {
        for dims in [[1, 6, 8], [1, 5, 7], [3, 4, 5], [1, 1, 9]] {
            let len: usize = dims.iter().product();
            let input: Vec<f64> = (0..len).map(|i| ((i * 37) % 23) as f64 - 9.0).collect();
            let mut values = input.clone();
            let transform = |values: &mut [f64]| {
                haar_blocks(dims, |indices| {
                    let mut block: Vec<_> = indices.iter().map(|&i| values[i]).collect();
                    haar(&mut block);
                    for (&i, value) in indices.iter().zip(block) {
                        values[i] = value / (indices.len() as f64).sqrt();
                    }
                });
            };
            transform(&mut values);
            assert!((sum_squares(&values) - sum_squares(&input)).abs() < 1e-10);
            transform(&mut values);
            for (a, b) in values.iter().zip(&input) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn smooth_images_survive_haar_shrinkage_on_odd_sizes() {
        // Unpaired samples on odd axes used to be shrunk like details.
        for dims in [[1, 4, 4], [1, 5, 5], [1, 5, 4]] {
            let mut values = vec![2.0_f64; dims.iter().product()];
            assert_eq!(sparse_norm(&values, &[], SparseBasis::Haar, dims), 0.0);
            shrink(&mut values, 0.5, &[], SparseBasis::Haar, dims, true);
            assert!(values.iter().all(|value| (value - 2.0).abs() < 1e-12));
        }
    }
}
