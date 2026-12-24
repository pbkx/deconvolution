//! Padding, filtering, and cropping shared by the frequency-domain methods.

use ndarray::{Array, Array3, ArrayViewMut3, AxisDescription, Dimension, Slice, Zip};
use num_complex::Complex64;

use crate::core::conv::periodic_transfer;
use crate::core::fft::{FftWorkspace, RealFft};
use crate::core::grid::{Dims, dims3, map_index, next_fast_len, volume};
use crate::core::ops::{Accumulator, compensated_sum, sum};
use crate::core::parallel::for_chunks;
use crate::solvers::setup::{normalization_divisor, psf_support};
use crate::{Boundary, Error, Padding, Result, SolveReport, StopReason};

/// Limit on the passes that estimate the light around the frame.
const MAX_FILL_PASSES: usize = 30;
/// Samples per task when multiplying spectra.
const PRODUCT_CHUNK: usize = 1 << 12;
/// Change per pass, relative to the image contrast, at which the estimate is final.
const FILL_TOLERANCE: f64 = 1e-3;

/// Finite, non-cancelling PSF with its original tap precision.
///
/// Dividing the spectrum by the sum avoids rounding each normalized tap
/// separately. That rounding can turn a transfer zero into a spurious signal.
pub(crate) struct SpectralPsf<'a> {
    /// Original kernel in row-major order.
    pub(crate) values: &'a [f32],
    /// Tap extents in depth, height, width order.
    pub(crate) dims: Dims,
    /// Extents after dropping only outer zeros that preserve every tap lag.
    pub(crate) active: Dims,
    /// Signed DC gain before normalization.
    pub(crate) gain: f64,
}

impl<'a> SpectralPsf<'a> {
    /// Check the same gain requirements as the spatial solvers.
    pub(crate) fn new<D: Dimension>(kernel: &'a Array<f32, D>) -> Result<Self> {
        let values = kernel.as_slice().ok_or(Error::InvalidPsf)?;
        normalization_divisor(values)?;
        let dims = dims3(kernel.shape())?;
        let support = psf_support(values, dims)?;
        Ok(Self {
            values,
            dims,
            active: dims3(support.shape())?,
            gain: sum(values),
        })
    }

    /// Size the default extension from the active blur and regularizer.
    /// A penalty can couple neighbors even where the blur is an identity.
    pub(crate) fn support(&self, image: Dims, penalty: Dims) -> Dims {
        [0, 1, 2].map(|axis| {
            let len = self.active[axis];
            if image[axis] == 1 {
                len
            } else {
                len.max(penalty[axis])
            }
        })
    }
}

/// Periodic grid that holds a boundary-extended image.
///
/// Spectra are packed by [`RealFft`]. Samples stay in double precision until the
/// result has been clipped to the output range.
pub(crate) struct SpectralGrid {
    /// Observed frame before extension.
    image: Dims,
    /// Extents including the padding.
    pub(crate) dims: Dims,
    /// Known boundary, or missing samples to estimate.
    boundary: Option<Boundary>,
    /// One transform plan shared by the PSF, filters and all channels.
    pub(crate) plan: RealFft,
}

impl SpectralGrid {
    /// Resolve padding and validate the grid before planning transforms.
    pub(crate) fn new(
        image: Dims,
        support: Dims,
        padding: Padding,
        boundary: Option<Boundary>,
    ) -> Result<Self> {
        volume(image)?;
        let extend = |halo: fn(usize) -> usize, round: fn(usize) -> usize| -> Result<Dims> {
            let mut dims = image;
            for (len, kernel) in dims.iter_mut().zip(support) {
                // Leave uncoupled axes on their native grid.
                if kernel > 1 {
                    *len = round(
                        len.checked_add(halo(kernel))
                            .ok_or(Error::InvalidParameter)?,
                    );
                }
            }
            Ok(dims)
        };
        let dims = match padding {
            Padding::None => image,
            Padding::Same => extend(|kernel| 2 * (kernel - 1), next_fast_len)?,
            Padding::Minimal => extend(|kernel| kernel - 1, |len| len)?,
            Padding::NextFastLen => extend(|kernel| kernel - 1, next_fast_len)?,
            Padding::Explicit2(height, width) => [1, height, width],
            Padding::Explicit3(depth, height, width) => [depth, height, width],
        };
        volume(dims).map_err(|_| Error::InvalidParameter)?;
        if dims.iter().zip(image).any(|(grid, len)| *grid < len) {
            return Err(Error::DimensionMismatch);
        }
        Ok(Self {
            image,
            dims,
            boundary,
            plan: RealFft::new(dims)?,
        })
    }

    /// Build a packed filter and, when estimating borders, its reblurred response.
    pub(crate) fn design(
        &self,
        psf: &SpectralPsf<'_>,
        response: impl Fn(usize, Complex64) -> Result<Complex64>,
    ) -> Result<SpectralFilter> {
        let mut transfer = periodic_transfer(&self.plan, psf.values, psf.dims);
        // At a true transfer zero the FFT can leave a residual of a few ulps
        // per stage. Bound that error in the original tap units so rescaling
        // a PSF cannot turn the residual into a recoverable frequency.
        let magnitude: f64 = psf.values.iter().map(|&v| f64::from(v).abs()).sum();
        let stages = self.dims.iter().product::<usize>().ilog2() + 1;
        let roundoff = 8.0 * f64::EPSILON * f64::from(stages) * magnitude;
        let mut filter = Vec::with_capacity(transfer.len());
        for (index, value) in transfer.iter_mut().enumerate() {
            let h = if value.norm() <= roundoff {
                Complex64::default()
            } else {
                *value / psf.gain
            };
            let gain = response(index, h)?;
            filter.push(gain);
            *value = gain * h;
        }
        let gain = filter[0];
        if gain.im == 0.0 && filter.iter().all(|&h| h == gain) {
            return Ok(SpectralFilter::Uniform {
                signal: gain.re,
                mean: 1.0 - gain.re,
                lag: [0; 3],
            });
        }
        let prediction = (self.boundary.is_none() && self.dims != self.image).then_some(transfer);
        Ok(SpectralFilter::Spectrum {
            response: filter,
            prediction,
            add_input: false,
            lag: [0; 3],
        })
    }

    /// A point blur only shifts the observation. Regularize its deviations
    /// from the mean, then undo the shift by indexing the padded grid.
    pub(crate) fn regularized_point(&self, lag: Dims, penalties: &mut [f64]) -> SpectralFilter {
        // Without padding, the centered observation has exactly zero DC.
        // A custom DC penalty must not affect any nonzero frequency.
        if self.image == self.dims && penalties.len() > 1 {
            penalties[0] = penalties[1];
        }
        let estimate = self.boundary.is_none() && self.dims != self.image;
        if penalties.iter().all(|&p| p == penalties[0])
            && (lag == [0; 3] || !estimate || penalties[0] == 0.0)
        {
            return SpectralFilter::point(lag, penalties[0]);
        }

        // When the correction is the smaller term at every frequency, apply
        // -p/(1+p) to the deviations and add the observation in sample space.
        // For strong suppression compute the retained signal directly instead.
        let add_input = penalties.iter().all(|&p| p <= 1.0);
        let gain = |&p: &f64| Complex64::from(1.0 / (1.0 + p));
        let prediction = estimate.then(|| penalties.iter().map(gain).collect());
        let response = if add_input {
            penalties
                .iter()
                .map(|&p| Complex64::from(-p / (1.0 + p)))
                .collect()
        } else {
            penalties.iter().map(gain).collect()
        };
        SpectralFilter::Spectrum {
            response,
            prediction,
            add_input,
            lag,
        }
    }

    /// Multiply the spectrum of the extended image by `response`, and crop.
    ///
    /// The mean bypasses the filter. Noise models describe deviations from it, and
    /// regularizing it would only darken the image.
    ///
    /// Without a boundary model, the samples around the frame count as missing
    /// data. They start as a smooth transition between opposite borders and then
    /// repeatedly take the values that the restored scene predicts for them.
    pub(crate) fn filter(&self, values: &[f32], filter: &SpectralFilter) -> Result<Vec<f64>> {
        let mean = sum(values) / values.len() as f64;
        let (response, prediction, add_input, lag) = match filter {
            SpectralFilter::Uniform {
                signal,
                mean: weight,
                lag,
            } => {
                let offset = weight * mean;
                if *lag != [0; 3] && self.dims == self.image {
                    let [_, height, width] = self.image;
                    return Ok(self
                        .shifted(*lag)
                        .map(|[z, y, x]| {
                            signal.mul_add(f64::from(values[(z * height + y) * width + x]), offset)
                        })
                        .collect());
                }
                if *lag != [0; 3] {
                    let padded = self.padded(values);
                    return Ok(self
                        .shifted(*lag)
                        .map(|pos| signal.mul_add(padded[pos], offset))
                        .collect());
                }
                return Ok(values
                    .iter()
                    .map(|&v| signal.mul_add(f64::from(v), offset))
                    .collect());
            }
            SpectralFilter::Spectrum {
                response,
                prediction,
                add_input,
                lag,
            } => (response, prediction, *add_input, *lag),
        };
        let mut padded = self.padded(values);
        // Keep the original samples when adding a correction. Subtracting and
        // then restoring a bright mean can erase a much fainter neighbor.
        let shifted = (lag != [0; 3] && add_input)
            .then(|| self.shifted(lag).map(|pos| padded[pos]).collect::<Vec<_>>());
        padded -= mean;
        let mut workspace = FftWorkspace::default();
        if let Some(prediction) = prediction {
            self.fill_surroundings(&mut padded, prediction, &mut workspace)?;
        }
        let filtered = self.multiply(&padded, response, &mut workspace)?;
        if lag != [0; 3] {
            let front = self.front();
            let outside =
                |pos: Dims| (0..3).any(|a| !(front[a]..front[a] + self.image[a]).contains(&pos[a]));
            let mut frame = shifted.unwrap_or_else(|| vec![mean; values.len()]);
            for (sample, pos) in frame.iter_mut().zip(self.shifted(lag)) {
                // Only missing samples have changed since the initial extension.
                if add_input && prediction.is_some() && outside(pos) {
                    *sample = padded[pos] + mean;
                }
                *sample += filtered[pos];
            }
            return Ok(frame);
        }
        Ok(filtered
            .slice_each_axis(|axis| self.window(axis))
            .iter()
            .zip(values)
            .map(|(value, &input)| value + if add_input { f64::from(input) } else { mean })
            .collect())
    }

    /// Start with a known extension or a smooth interpolation of missing data.
    fn padded(&self, values: &[f32]) -> Array3<f64> {
        match self.boundary {
            Some(boundary) => self.extend(values, boundary),
            None => self.blend(values),
        }
    }

    /// Source coordinates for a frame shifted on the periodic transform grid.
    fn shifted(&self, lag: Dims) -> impl Iterator<Item = Dims> {
        let front = self.front();
        ndarray::indices(self.image)
            .into_iter()
            .map(move |(z, y, x)| {
                [0, 1, 2].map(|a| ([z, y, x][a] + front[a] + lag[a]) % self.dims[a])
            })
    }

    /// Multiply the spectrum of `input` by `factor`.
    fn multiply<'a>(
        &self,
        input: &Array3<f64>,
        factor: &[Complex64],
        workspace: &'a mut FftWorkspace,
    ) -> Result<ArrayViewMut3<'a, f64>> {
        workspace.real.clear();
        workspace.real.extend(input);
        self.plan.forward(workspace);
        for_chunks(
            &mut workspace.spectrum,
            PRODUCT_CHUNK,
            || (),
            |(), chunk, values| {
                for (value, factor) in values.iter_mut().zip(&factor[chunk * PRODUCT_CHUNK..]) {
                    *value *= factor;
                }
            },
        );
        self.plan.inverse(workspace);
        ArrayViewMut3::from_shape(self.dims, &mut workspace.real)
            .map_err(|_| Error::DimensionMismatch)
    }

    /// Padding in front of the frame, about half on each side.
    fn front(&self) -> Dims {
        [0, 1, 2].map(|axis| (self.dims[axis] - self.image[axis]) / 2)
    }

    /// Extent of the frame along one axis.
    fn window(&self, axis: AxisDescription) -> Slice {
        let index = axis.axis.index();
        let start = self.front()[index];
        Slice::from(start..start + self.image[index])
    }

    /// Extend each spatial axis with the specified boundary rule.
    fn extend(&self, values: &[f32], boundary: Boundary) -> Array3<f64> {
        let front = self.front();
        let sources = [0, 1, 2].map(|axis| -> Vec<Option<usize>> {
            (0..self.dims[axis])
                .map(|index| {
                    let position = index as i64 - front[axis] as i64;
                    map_index(position, self.image[axis], boundary)
                })
                .collect()
        });
        Array3::from_shape_fn(self.dims, |(z, y, x)| {
            match (sources[0][z], sources[1][y], sources[2][x]) {
                (Some(z), Some(y), Some(x)) => {
                    f64::from(values[(z * self.image[1] + y) * self.image[2] + x])
                }
                _ => 0.0,
            }
        })
    }

    /// Fade from each border to the opposite one, which leaves no seam.
    fn blend(&self, values: &[f32]) -> Array3<f64> {
        let front = self.front();
        // Position, neighboring frame coordinates, and weight of the second one.
        let sources = [0, 1, 2].map(|axis| -> Vec<(usize, usize, f64)> {
            let (period, len) = (self.dims[axis], self.image[axis]);
            (0..period)
                .map(|index| {
                    let position = (index + period - front[axis]) % period;
                    if position < len {
                        return (position, position, 0.0);
                    }
                    let progress = (position - len + 1) as f64 / (period - len + 1) as f64;
                    let weight = 0.5 - 0.5 * (std::f64::consts::PI * progress).cos();
                    (len - 1, 0, weight)
                })
                .collect()
        });
        Array3::from_shape_fn(self.dims, |(z, y, x)| {
            let (za, zb, zw) = sources[0][z];
            let (ya, yb, yw) = sources[1][y];
            let (xa, xb, xw) = sources[2][x];
            let line = |z: usize, y: usize| {
                let row = (z * self.image[1] + y) * self.image[2];
                (1.0 - xw) * f64::from(values[row + xa]) + xw * f64::from(values[row + xb])
            };
            let plane = |z: usize| (1.0 - yw) * line(z, ya) + yw * line(z, yb);
            (1.0 - zw) * plane(za) + zw * plane(zb)
        })
    }

    /// Accelerated expectation maximization for the samples outside the frame.
    fn fill_surroundings(
        &self,
        padded: &mut Array3<f64>,
        prediction: &[Complex64],
        workspace: &mut FftWorkspace,
    ) -> Result<()> {
        let contrast = compensated_sum(
            padded
                .slice_each_axis(|axis| self.window(axis))
                .iter()
                .map(|value| value * value),
        );
        if contrast == 0.0 {
            padded.fill(0.0);
            return Ok(());
        }
        let mut previous = padded.clone();
        let mut factor = 1.0_f64;
        for _ in 0..MAX_FILL_PASSES {
            let mut predicted = self.multiply(padded, prediction, workspace)?;
            // Every iterate agrees with the original observation inside the frame.
            predicted
                .slice_each_axis_mut(|axis| self.window(axis))
                .assign(&previous.slice_each_axis(|axis| self.window(axis)));
            let next = 0.5 * (1.0 + (1.0 + 4.0 * factor * factor).sqrt());
            let momentum = (factor - 1.0) / next;
            let mut change = Accumulator::default();
            Zip::from(&mut *padded)
                .and(&predicted)
                .and(&mut previous)
                .for_each(|value, &new, old| {
                    let delta = new - *old;
                    change.add(delta * delta);
                    *value = new + momentum * delta;
                    *old = new;
                });
            factor = next;
            if change.total() <= FILL_TOLERANCE * FILL_TOLERANCE * contrast {
                break;
            }
        }
        *padded = previous;
        Ok(())
    }
}

/// Restoration filter together with the blurred scene it predicts.
pub(crate) enum SpectralFilter {
    /// Frequency-independent response applied without mixing bright and faint pixels.
    Uniform {
        /// Weight applied directly to each sample.
        signal: f64,
        /// Weight applied to the frame mean.
        mean: f64,
        /// Offset of a point blur in periodic grid coordinates.
        lag: Dims,
    },
    /// Packed response for a frequency-dependent gain.
    Spectrum {
        /// Gain applied to the centered observation.
        response: Vec<Complex64>,
        /// Gain followed by the blur, needed only for missing exterior samples.
        prediction: Option<Vec<Complex64>>,
        /// Add the original sample when the response represents a correction.
        add_input: bool,
        /// Offset applied after filtering a point blur.
        lag: Dims,
    },
}

impl SpectralFilter {
    /// Shrink deviations from the mean for an identity blur. Computing both
    /// weights directly retains a very small penalty even if 1 + penalty rounds to 1.
    pub(crate) fn identity_blur(penalty: f64) -> Self {
        Self::point([0; 3], penalty)
    }

    /// Apply a uniform penalty after undoing a cyclic translation.
    pub(crate) fn point(lag: Dims, penalty: f64) -> Self {
        let denominator = 1.0 + penalty;
        Self::Uniform {
            lag,
            signal: 1.0 / denominator,
            mean: penalty / denominator,
        }
    }
}

/// Report for closed-form methods, which do not iterate.
pub(crate) fn closed_form_report() -> SolveReport {
    SolveReport {
        iterations: 1,
        stop_reason: StopReason::RelativeUpdate,
        objective_history: Vec::new(),
        residual_history: Vec::new(),
        estimated_nsr: None,
    }
}

#[cfg(test)]
mod tests {
    use super::SpectralGrid;
    use crate::{Error, Padding};

    #[test]
    fn padding_policies_resolve_to_documented_sizes() {
        let dims = |padding| {
            SpectralGrid::new([1, 50, 61], [1, 9, 5], padding, None).map(|grid| grid.dims)
        };
        assert_eq!(dims(Padding::None).unwrap(), [1, 50, 61]);
        assert_eq!(dims(Padding::Minimal).unwrap(), [1, 58, 65]);
        assert_eq!(dims(Padding::NextFastLen).unwrap(), [1, 60, 72]);
        assert_eq!(dims(Padding::Same).unwrap(), [1, 72, 72]);
        assert_eq!(dims(Padding::Explicit2(64, 64)).unwrap(), [1, 64, 64]);
        assert_eq!(
            dims(Padding::Explicit2(49, 64)).unwrap_err(),
            Error::DimensionMismatch
        );
    }
}
