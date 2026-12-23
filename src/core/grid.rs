//! Shared handling of 1D, 2D, and 3D shapes as `[depth, height, width]`.

use crate::{Boundary, Error, Result};

/// Row-major extents, padded with leading ones for 2D data.
pub(crate) type Dims = [usize; 3];

/// Convert an ndarray shape into [`Dims`].
pub(crate) fn dims3(shape: &[usize]) -> Result<Dims> {
    let dims = match *shape {
        [width] => [1, 1, width],
        [height, width] => [1, height, width],
        [depth, height, width] => [depth, height, width],
        _ => return Err(Error::DimensionMismatch),
    };
    volume(dims)?;
    Ok(dims)
}

/// Number of elements in a non-empty grid that fits in a working buffer.
pub(crate) fn volume(dims: Dims) -> Result<usize> {
    if dims.contains(&0) {
        return Err(Error::EmptyImage);
    }
    let len = dims[0]
        .checked_mul(dims[1])
        .and_then(|value| value.checked_mul(dims[2]))
        .ok_or(Error::InvalidParameter)?;
    // One compensated sum or double-precision FFT sample occupies 16 bytes. Vec
    // requires the complete allocation to fit in an isize, even on 32-bit hosts.
    if len > isize::MAX as usize / size_of::<num_complex::Complex64>() {
        return Err(Error::InvalidParameter);
    }
    Ok(len)
}

/// Axes that have more than one sample, as `(length, stride)` pairs.
pub(crate) fn active_axes(dims: Dims) -> impl Iterator<Item = (usize, usize)> {
    let strides = [dims[1] * dims[2], dims[2], 1];
    dims.into_iter()
        .zip(strides)
        .filter(|(length, _)| *length > 1)
}

/// Map an out-of-range coordinate back into `0..len`.
///
/// Returns `None` for an empty axis or a zero-padded sample outside the image.
pub(crate) fn map_index(index: i64, len: usize, boundary: Boundary) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let size = len as i64;
    if (0..size).contains(&index) {
        return Some(index as usize);
    }
    let mapped = match boundary {
        Boundary::Zero => return None,
        Boundary::Replicate => index.clamp(0, size - 1),
        Boundary::Periodic => index.rem_euclid(size),
        Boundary::Reflect if len == 1 => 0,
        Boundary::Reflect => {
            let period = 2 * (size - 1);
            let folded = index.rem_euclid(period);
            folded.min(period - folded)
        }
        Boundary::Symmetric => {
            let period = 2 * size;
            let folded = index.rem_euclid(period);
            folded.min(period - 1 - folded)
        }
    };
    Some(mapped as usize)
}

/// Smallest 2, 3, 5-smooth length that covers a validated grid axis.
pub(crate) fn next_fast_len(target: usize) -> usize {
    if is_fast_len(target) {
        return target;
    }
    // Enumerate odd factors and round the remaining factor up to a power of
    // two. Scanning every integer in a gap can take a long time on large axes.
    let mut best = target.next_power_of_two();
    let mut fives = 1usize;
    while fives < best {
        let mut odd = fives;
        while odd < best {
            let twos = target.div_ceil(odd).next_power_of_two();
            best = best.min(odd * twos);
            odd = odd.saturating_mul(3);
        }
        fives = fives.saturating_mul(5);
    }
    best
}

/// Whether a nonzero length factors entirely into 2, 3, and 5.
pub(crate) fn is_fast_len(mut value: usize) -> bool {
    if value == 0 {
        return false;
    }
    for prime in [2, 3, 5] {
        while value.is_multiple_of(prime) {
            value /= prime;
        }
    }
    value == 1
}

#[cfg(test)]
mod tests {
    use super::{active_axes, dims3, is_fast_len, map_index, next_fast_len, volume};
    use crate::{Boundary, Error};

    #[test]
    fn boundary_extension_matches_reference_sequences() {
        let extend = |boundary| -> Vec<i64> {
            (-4..8)
                .map(|index| map_index(index, 4, boundary).map_or(-1, |value| value as i64))
                .collect()
        };
        assert_eq!(
            extend(Boundary::Zero),
            [-1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1]
        );
        assert_eq!(
            extend(Boundary::Replicate),
            [0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3]
        );
        assert_eq!(
            extend(Boundary::Reflect),
            [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]
        );
        assert_eq!(
            extend(Boundary::Symmetric),
            [3, 2, 1, 0, 0, 1, 2, 3, 3, 2, 1, 0]
        );
        assert_eq!(
            extend(Boundary::Periodic),
            [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
        );
    }

    #[test]
    fn single_sample_axes_extend_without_panicking() {
        for boundary in [
            Boundary::Replicate,
            Boundary::Reflect,
            Boundary::Symmetric,
            Boundary::Periodic,
        ] {
            assert_eq!(map_index(-3, 1, boundary), Some(0));
            assert_eq!(map_index(5, 1, boundary), Some(0));
        }
    }

    #[test]
    fn next_fast_len_returns_235_smooth_size() {
        assert_eq!(next_fast_len(0), 1);
        assert_eq!(next_fast_len(7), 8);
        assert_eq!(next_fast_len(17), 18);
        assert_eq!(next_fast_len(10007), 10125);
        for len in 1..=512 {
            assert_eq!(
                next_fast_len(len),
                (len..).find(|&n| is_fast_len(n)).unwrap()
            );
        }
    }

    #[test]
    fn invalid_grids_are_rejected_before_allocation() {
        assert_eq!(dims3(&[1, 2, 3, 4]), Err(Error::DimensionMismatch));
        assert_eq!(dims3(&[2, 0]), Err(Error::EmptyImage));
        assert_eq!(volume([2, usize::MAX, 1]), Err(Error::InvalidParameter));
        let too_long = isize::MAX as usize / size_of::<num_complex::Complex64>() + 1;
        assert_eq!(volume([1, 1, too_long]), Err(Error::InvalidParameter));
        assert_eq!(map_index(0, 0, Boundary::Periodic), None);
    }

    #[test]
    fn active_axes_skip_singletons() {
        let axes: Vec<_> = active_axes([1, 4, 5]).collect();
        assert_eq!(axes, [(4, 5), (5, 1)]);
    }
}
