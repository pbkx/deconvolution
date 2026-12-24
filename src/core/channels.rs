//! Runs a single-channel solver over images and arrays.
//!
//! Channel modes, alpha handling, and output ranges are independent of the
//! single-channel solver. Alpha is copied unchanged when rebuilding an image.

use std::borrow::Cow;

use image::DynamicImage;
use ndarray::{Array, Dimension};

use super::convert::{Planar, read_planar, write_planar};
use super::diagnostics::{SolveReport, merge_reports};
use super::grid::{Dims, dims3};
use super::ops::compensated_sum;
use super::validate::{finite, from_buffer};
use crate::{ChannelMode, Error, RangePolicy, Result};

/// Rec. 709 luminance weights.
const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// One image plane handed to a solver.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Channel<'a> {
    /// Row-major samples in native units.
    pub(crate) values: &'a [f32],
    /// Observed frame dimensions.
    pub(crate) dims: Dims,
    /// Largest representable sample for integer images.
    pub(crate) sample_max: Option<f32>,
}

/// How solver output is mapped to final samples.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Output {
    /// How to derive the input planes for the solver.
    pub(crate) channel_mode: ChannelMode,
    /// How to clamp samples before conversion back to the image type.
    pub(crate) range_policy: RangePolicy,
    /// Hard bounds that hold after range handling.
    pub(crate) bounds: (f32, f32),
}

impl Output {
    /// Apply the requested image policies without additional constraints.
    pub(crate) fn new(channel_mode: ChannelMode, range_policy: RangePolicy) -> Self {
        Self {
            channel_mode,
            range_policy,
            bounds: (f32::NEG_INFINITY, f32::INFINITY),
        }
    }

    /// Apply a solver's positivity constraint after recombining channels.
    pub(crate) fn nonnegative(mut self, enabled: bool) -> Self {
        if enabled && self.bounds.0 < 0.0 {
            self.bounds.0 = 0.0;
        }
        self
    }

    /// Resolve the output range once, in native units. Hard constraints take
    /// precedence and must contain at least one representable output sample.
    fn range(self, sample_max: Option<f32>) -> Result<SampleRange> {
        let (mut min, mut max) = self.bounds;
        if min.is_nan() || max.is_nan() || min == f32::INFINITY || max == f32::NEG_INFINITY {
            return Err(Error::InvalidParameter);
        }
        if let Some(white) = sample_max {
            min = min.ceil().max(0.0);
            max = max.floor().min(white);
        }
        if min > max {
            return Err(Error::InvalidParameter);
        }
        let white = sample_max.unwrap_or(1.0);
        let (low, high) = match self.range_policy {
            RangePolicy::PreserveInput | RangePolicy::Unbounded => (min, max),
            RangePolicy::Clamp01 => (0.0, white),
            RangePolicy::ClampNegPos1 => (-white, white),
        };
        Ok(SampleRange {
            min: f64::from(low.clamp(min, max)),
            max: f64::from(high.clamp(min, max)),
        })
    }
}

/// Final bounds for one image, applied before narrowing recombined colors.
#[derive(Clone, Copy)]
struct SampleRange {
    /// Lowest allowed sample in native units.
    min: f64,
    /// Highest allowed sample in native units.
    max: f64,
}

impl SampleRange {
    /// Narrow a finite sample after clipping it in working precision.
    fn clip(self, value: f64) -> f32 {
        value.clamp(self.min, self.max) as f32
    }

    /// Clip validated solver samples in working precision before narrowing.
    fn apply(self, values: Vec<impl Into<f64>>) -> Vec<f32> {
        values.into_iter().map(|v| self.clip(v.into())).collect()
    }
}

/// Luminance in native image units, rounded after summing all three colors.
fn luminance(red: &[f32], green: &[f32], blue: &[f32]) -> Vec<f32> {
    red.iter()
        .zip(green)
        .zip(blue)
        .map(|((&r, &g), &b)| {
            compensated_sum([
                LUMA[0] * f64::from(r),
                LUMA[1] * f64::from(g),
                LUMA[2] * f64::from(b),
            ]) as f32
        })
        .collect()
}

/// Scale straight color by opacity for a premultiplied solve.
fn premultiply(plane: &[f32], alpha: &[f32]) -> Vec<f32> {
    plane.iter().zip(alpha).map(|(v, a)| v * a).collect()
}

/// Planes seen by the solver when estimating one spectrum for the whole image.
/// This keeps hidden colors and discarded chroma out of the fit.
pub(crate) fn analysis_planes(planar: &Planar, mode: ChannelMode) -> Cow<'_, [Vec<f32>]> {
    match (mode, &planar.alpha, planar.color.as_slice()) {
        (ChannelMode::LumaOnly, _, [r, g, b]) => Cow::Owned(vec![luminance(r, g, b)]),
        (ChannelMode::PremultipliedAlpha, Some(alpha), planes) => Cow::Owned(
            planes
                .iter()
                .map(|plane| premultiply(plane, alpha))
                .collect(),
        ),
        (_, _, planes) => Cow::Borrowed(planes),
    }
}

/// Restore every color channel of an image according to its channel mode.
pub(crate) fn restore_image<S, T>(
    image: &DynamicImage,
    output: Output,
    solve: S,
) -> Result<(DynamicImage, SolveReport)>
where
    T: Copy + Into<f64>,
    S: FnMut(Channel<'_>) -> Result<(Vec<T>, SolveReport)>,
{
    restore_planar(image, &read_planar(image)?, output, solve)
}

/// Restore an image using the same samples that supplied its noise estimate.
pub(crate) fn restore_planar<S, T>(
    image: &DynamicImage,
    planar: &Planar,
    output: Output,
    mut solve: S,
) -> Result<(DynamicImage, SolveReport)>
where
    T: Copy + Into<f64>,
    S: FnMut(Channel<'_>) -> Result<(Vec<T>, SolveReport)>,
{
    let dims = [1, planar.height, planar.width];
    let range = output.range(planar.sample_max)?;
    let mut run = |values: &[f32]| {
        let (restored, report) = solve(Channel {
            values,
            dims,
            sample_max: planar.sample_max,
        })?;
        if restored.len() != values.len() {
            return Err(Error::DimensionMismatch);
        }
        finite(&restored)?;
        Ok((restored, report))
    };

    let mut reports = Vec::new();
    let mut color = Vec::with_capacity(planar.color.len());
    match (output.channel_mode, &planar.alpha, planar.color.as_slice()) {
        (ChannelMode::LumaOnly, _, [red, green, blue]) => {
            let luma = luminance(red, green, blue);
            let (restored, report) = run(&luma)?;
            reports.push(report);
            for plane in &planar.color {
                color.push(
                    plane
                        .iter()
                        .zip(restored.iter().zip(&luma))
                        .map(|(&value, (&after, &before))| {
                            range.clip(compensated_sum([
                                f64::from(value),
                                after.into(),
                                -f64::from(before),
                            ]))
                        })
                        .collect(),
                );
            }
        }
        (ChannelMode::PremultipliedAlpha, Some(alpha), planes) => {
            for plane in planes {
                let weighted = premultiply(plane, alpha);
                let (restored, report) = run(&weighted)?;
                reports.push(report);
                let straight = restored
                    .into_iter()
                    .zip(alpha)
                    .zip(plane)
                    .zip(&weighted)
                    .map(|(((value, &a), &original), &before)| {
                        // An unchanged premultiplied sample may have lost bits at
                        // tiny opacity. Keep its original straight color exactly.
                        let value = value.into();
                        let sample = if a == 0.0 || value == f64::from(before) {
                            f64::from(original)
                        } else {
                            value / f64::from(a)
                        };
                        range.clip(sample)
                    })
                    .collect();
                color.push(straight);
            }
        }
        (_, _, planes) => {
            for plane in planes {
                let (restored, report) = run(plane)?;
                reports.push(report);
                color.push(range.apply(restored));
            }
        }
    }

    Ok((write_planar(image, &color)?, merge_reports(&reports)))
}

/// Restore a single-channel image or volume.
pub(crate) fn restore_array<D, S, T>(
    image: &Array<f32, D>,
    output: Output,
    mut solve: S,
) -> Result<(Array<f32, D>, SolveReport)>
where
    D: Dimension,
    T: Copy + Into<f64>,
    S: FnMut(Channel<'_>) -> Result<(Vec<T>, SolveReport)>,
{
    let dims = dims3(image.shape())?;
    // Borrow contiguous observations, including already converted volumes.
    let standard = image.as_standard_layout();
    let values = standard.as_slice().ok_or(Error::DimensionMismatch)?;
    finite(values)?;
    let range = output.range(None)?;
    let (restored, report) = solve(Channel {
        values,
        dims,
        sample_max: None,
    })?;
    finite(&restored)?;
    Ok((from_buffer(image, range.apply(restored))?, report))
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, ImageBuffer, LumaA, Rgb, Rgba};
    use ndarray::array;

    use super::{Output, restore_array, restore_image};
    use crate::{ChannelMode, Error, RangePolicy, SolveReport, StopReason};

    fn report() -> SolveReport {
        SolveReport {
            iterations: 1,
            stop_reason: StopReason::MaxIterations,
            objective_history: Vec::new(),
            residual_history: Vec::new(),
            estimated_nsr: None,
        }
    }

    #[test]
    fn integer_clamps_use_native_white_and_keep_alpha() {
        let image =
            DynamicImage::ImageRgba8(ImageBuffer::from_pixel(1, 1, Rgba([20, 40, 225, 72])));
        let output = Output::new(ChannelMode::Independent, RangePolicy::Clamp01);
        let (result, merged) = restore_image(&image, output, |channel| {
            assert_eq!(channel.sample_max, Some(255.0));
            assert_eq!(channel.dims, [1, 1, 1]);
            Ok((vec![channel.values[0] + 40.0], report()))
        })
        .unwrap();
        assert_eq!(result.to_rgba8().into_raw(), [60, 80, 255, 72]);
        assert_eq!(merged, report());
    }

    #[test]
    fn premultiplied_alpha_weights_the_input_and_preserves_transparent_color() {
        let image = DynamicImage::ImageLumaA16(ImageBuffer::from_fn(2, 1, |x, _| {
            if x == 0 {
                LumaA([700, 0])
            } else {
                LumaA([900, 21845])
            }
        }));
        let output = Output::new(ChannelMode::PremultipliedAlpha, RangePolicy::Clamp01);
        let (result, _) = restore_image(&image, output, |channel| {
            assert_eq!(channel.sample_max, Some(65_535.0));
            assert_eq!(channel.values, [0.0, 300.0]);
            Ok((vec![10.0, 400.0], report()))
        })
        .unwrap();
        assert_eq!(result.to_luma_alpha16().into_raw(), [700, 0, 1200, 21845]);
    }

    #[test]
    fn luminance_solve_preserves_color_differences() {
        let image =
            DynamicImage::ImageRgb32F(ImageBuffer::from_pixel(1, 1, Rgb([1e-12, 0.5, 1.0])));
        let output = Output::new(ChannelMode::LumaOnly, RangePolicy::PreserveInput);
        let mut calls = 0;
        let (result, _) = restore_image(&image, output, |channel| {
            calls += 1;
            assert!((channel.values[0] - 0.4298).abs() < 1e-6);
            Ok((channel.values.to_vec(), report()))
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(result, image);
        let (result, _) = restore_image(&image, output, |channel| {
            Ok((vec![channel.values[0] + 0.25], report()))
        })
        .unwrap();
        for (value, expected) in result.to_rgb32f().into_raw().iter().zip([0.25, 0.75, 1.25]) {
            assert!((value - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn luminance_preserves_a_tiny_restored_level_and_clips_before_narrowing() {
        let output = Output::new(ChannelMode::LumaOnly, RangePolicy::Clamp01);
        let tiny = 2.0_f32.powi(-60);
        for (color, level, expected) in [([1.; 3], tiny, tiny), ([f32::MAX, 0., 0.], f32::MAX, 1.)]
        {
            let image = DynamicImage::ImageRgb32F(ImageBuffer::from_pixel(1, 1, Rgb(color)));
            let (out, _) = restore_image(&image, output, |_| Ok((vec![level], report()))).unwrap();
            assert_eq!(out.to_rgb32f().into_raw(), [expected; 3]);
        }
    }

    #[test]
    fn premultiplied_colors_preserve_identity_and_clip_before_narrowing() {
        let output = Output::new(ChannelMode::PremultipliedAlpha, RangePolicy::Clamp01);
        for alpha in [f32::from_bits(1), f32::from_bits(2), 0.5] {
            let image = DynamicImage::ImageRgba32F(ImageBuffer::from_pixel(
                1,
                1,
                Rgba([0.25, 0.5, 0.75, alpha]),
            ));
            let (same, _) =
                restore_image(&image, output, |c| Ok((c.values.to_vec(), report()))).unwrap();
            assert_eq!(same, image);
            let (out, _) =
                restore_image(&image, output, |_| Ok((vec![f32::MAX], report()))).unwrap();
            assert_eq!(out.to_rgba32f().into_raw(), [1., 1., 1., alpha]);
        }
    }

    #[test]
    fn hard_bounds_hold_after_integer_conversion() {
        let mut output = Output::new(ChannelMode::Independent, RangePolicy::PreserveInput);
        output.bounds = (1.25, 7.75);
        let image = DynamicImage::new_luma8(2, 1);
        let (out, _) = restore_image(&image, output.nonnegative(true), |_| {
            Ok((vec![0., 10.], report()))
        })
        .unwrap();
        assert_eq!(out.to_luma8().into_raw(), [2, 7]);
        output.bounds = (0.25, 0.75);
        let err = restore_image::<_, f32>(&image, output, |_| unreachable!()).unwrap_err();
        assert_eq!(err, Error::InvalidParameter);
    }

    #[test]
    fn contiguous_array_views_use_only_the_visible_samples() {
        // The owned slice starts after a non-finite sample in the same allocation.
        let mut input = array![[f32::NAN, 0.0], [1.0, 2.0]];
        input.slice_axis_inplace(ndarray::Axis(0), ndarray::Slice::from(1..));
        let output = Output::new(ChannelMode::Independent, RangePolicy::PreserveInput);
        let (result, _) = restore_array(&input, output, |channel| {
            assert_eq!(channel.values.as_ptr(), input.as_ptr());
            assert_eq!(channel.values, [1.0, 2.0]);
            Ok((channel.values.to_vec(), report()))
        })
        .unwrap();
        assert_eq!(result, input);
    }

    #[test]
    fn array_uses_logical_order_and_enforces_final_bounds() {
        let input = array![[-2.0, 0.25, 0.0], [2.0, 0.5, -0.75]].reversed_axes();
        let output =
            Output::new(ChannelMode::Independent, RangePolicy::ClampNegPos1).nonnegative(true);
        let (result, _) = restore_array(&input, output, |channel| {
            assert_eq!(channel.dims, [1, 3, 2]);
            assert_eq!(channel.sample_max, None);
            assert_eq!(channel.values, [-2.0, 2.0, 0.25, 0.5, 0.0, -0.75]);
            Ok((channel.values.to_vec(), report()))
        })
        .unwrap();
        assert_eq!(result, array![[0.0, 1.0], [0.25, 0.5], [0.0, 0.0]]);
    }

    #[test]
    fn malformed_solver_results_are_rejected_before_clamping() {
        let image = DynamicImage::new_rgb8(1, 1);
        let mut output = Output::new(ChannelMode::LumaOnly, RangePolicy::Clamp01);
        for values in [vec![], vec![0.0, 0.0]] {
            let error =
                restore_image(&image, output, |_| Ok((values.clone(), report()))).unwrap_err();
            assert_eq!(error, Error::DimensionMismatch);
        }
        let error =
            restore_image(&image, output, |_| Ok((vec![f32::INFINITY], report()))).unwrap_err();
        assert_eq!(error, Error::NonFiniteInput);
        output.bounds = (2.0, 1.0);
        let error = restore_array(&array![1.0], output, |_| Ok((vec![1.0], report()))).unwrap_err();
        assert_eq!(error, Error::InvalidParameter);
    }
}
