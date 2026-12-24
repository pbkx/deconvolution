//! Elementwise kernels and reductions used by the iterative solvers.
//!
//! Reductions accumulate in `f64`. A running `f32` sum stops growing once it is
//! about `2^24` times larger than the values being added, which megapixel
//! images and volumes reach easily.

use crate::{Error, Result};

/// Neumaier compensated sum. Retain the low bits of each addition so a large
/// positive and negative pair cannot erase a smaller intervening term.
#[derive(Clone, Copy, Default)]
pub(crate) struct Accumulator {
    /// Running sum rounded to the nearest representable value.
    sum: f64,
    /// Accumulated rounding errors.
    correction: f64,
}

impl Accumulator {
    /// Add a term, tracking the rounding error of the larger operand.
    pub(crate) fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    /// Combine partial sums without discarding their corrections.
    pub(crate) fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.correction);
    }

    /// Apply the accumulated correction once.
    pub(crate) fn total(self) -> f64 {
        self.sum + self.correction
    }
}

impl From<f64> for Accumulator {
    fn from(sum: f64) -> Self {
        Self {
            sum,
            correction: 0.0,
        }
    }
}

/// Sum signed terms in their original order.
pub(crate) fn compensated_sum(terms: impl IntoIterator<Item = f64>) -> f64 {
    let mut acc = Accumulator::default();
    for term in terms {
        acc.add(term);
    }
    acc.total()
}

/// Sum samples in double precision, retaining their signs.
pub(crate) fn sum(values: &[f32]) -> f64 {
    compensated_sum(values.iter().copied().map(f64::from))
}

/// Squared Euclidean norm.
pub(crate) fn sum_squares(values: &[impl Copy + Into<f64>]) -> f64 {
    values.iter().map(|&v| v.into().powi(2)).sum()
}

/// Inner product of two equal-length buffers.
pub(crate) fn dot(left: &[impl Copy + Into<f64>], right: &[impl Copy + Into<f64>]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    compensated_sum(
        left.iter()
            .zip(right)
            .map(|(a, b)| (*a).into() * (*b).into()),
    )
}

/// Largest absolute value, propagating any NaN in the input.
pub(crate) fn peak(values: &[f32]) -> f32 {
    let mut largest = 0.0_f32;
    for &value in values {
        if value.is_nan() {
            return value;
        }
        largest = largest.max(value.abs());
    }
    largest
}

/// `left - right`.
pub(crate) fn subtract(left: &[f32], right: &[f32]) -> Vec<f32> {
    debug_assert_eq!(left.len(), right.len());
    left.iter().zip(right).map(|(a, b)| a - b).collect()
}

/// `target += scale * direction`.
pub(crate) fn add_scaled(target: &mut [f32], scale: f32, direction: &[f32]) {
    debug_assert_eq!(target.len(), direction.len());
    for (value, step) in target.iter_mut().zip(direction) {
        *value = scale.mul_add(*step, *value);
    }
}

/// Relative update norm, defined as one when changing from an all-zero estimate.
pub(crate) fn relative_change<T: Copy + Into<f64>>(next: &[T], previous: &[T]) -> Result<f64> {
    if next.len() != previous.len() {
        return Err(Error::DimensionMismatch);
    }
    let (mut change, mut scale) = (0.0_f64, 0.0_f64);
    for (a, b) in next.iter().zip(previous) {
        let (a, b) = ((*a).into(), (*b).into());
        change += (a - b) * (a - b);
        scale += b * b;
    }
    if !change.is_finite() || !scale.is_finite() {
        return Err(Error::NonFiniteInput);
    }
    if change == 0.0 {
        return Ok(0.0);
    }
    // Starting from an all-zero estimate has no meaningful scale of its own.
    Ok(if scale > 0.0 {
        (change / scale).sqrt()
    } else {
        1.0
    })
}

#[cfg(test)]
mod tests {
    use super::{add_scaled, dot, peak, relative_change, sum};

    #[test]
    fn signed_reductions_retain_the_small_term() {
        let small = 2.0_f32.powi(-54);
        let x = [1., small, -1.];
        assert_eq!(sum(&x), f64::from(small));
        assert_eq!(dot(&x, &[1.; 3]), f64::from(small));
    }

    #[test]
    fn scaled_updates_round_only_the_result() {
        let big = 2.0_f32.powi(127);
        let mut x = [-big];
        add_scaled(&mut x, 2., &[big]);
        assert_eq!(x, [big]);
        let mut x = [-1.];
        add_scaled(&mut x, 1. + f32::EPSILON, &[1. - f32::EPSILON]);
        assert_eq!(x, [-f32::EPSILON.powi(2)]);
        let mut x = [f32::from_bits(1)];
        let tiny = 2.0_f32.powi(-75);
        add_scaled(&mut x, tiny, &[tiny]);
        assert_eq!(x, [f32::from_bits(2)]);
    }

    #[test]
    fn invalid_peaks_are_visible() {
        assert!(peak(&[f32::NAN, 1.]).is_nan());
        assert!(peak(&[f32::NAN]).is_nan());
        assert_eq!(peak(&[-2., 1.]), 2.);
    }

    #[test]
    fn sums_do_not_saturate_on_large_inputs() {
        // At 2^24 a single-precision accumulator stops registering unit increments.
        let values = [16_777_216.0, 1.0, 1.0];
        assert_eq!(sum(&values), 16_777_218.0);
    }

    #[test]
    fn relative_change_is_scale_free() {
        let previous = [1.0e-9_f32, 2.0e-9];
        let next = [1.1e-9_f32, 2.2e-9];
        let small = relative_change(&next, &previous).unwrap();
        assert!((small - 0.1).abs() < 1e-3);
        assert_eq!(relative_change(&previous, &previous).unwrap(), 0.0);
    }

    #[test]
    fn relative_change_reports_overflow() {
        assert!(relative_change(&[f32::INFINITY], &[1.0]).is_err());
    }
}
