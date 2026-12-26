//! Shared configuration enums used across image and ndarray solvers.
//!
//! Use these options with builders such as [`crate::spectral::Wiener`] and
//! [`crate::iterative::RichardsonLucy`] to control boundaries, padding,
//! channels, and output ranges.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Boundary extension used when an algorithm samples outside the image.
pub enum Boundary {
    /// Treat samples outside the image as `0`.
    Zero,
    /// Repeat the nearest edge sample.
    Replicate,
    /// Mirror across the edge without repeating the edge sample.
    Reflect,
    /// Mirror across the edge and repeat the edge sample.
    Symmetric,
    /// Wrap coordinates modulo the image dimensions.
    Periodic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// FFT padding policy for spectral deconvolution.
///
/// The restored frame always has the input dimensions. With no padding
/// policy supplied, filters size the extension from the nonzero PSF support
/// and the spatial extent of the regularizer or fitted spectrum. Selecting a
/// policy explicitly uses the supplied PSF dimensions and leaves single-tap
/// axes unchanged unless an explicit size extends them. Explicit sizes
/// must contain the entire input frame.
pub enum Padding {
    /// Keep the input grid. The transform wraps around and ignores the boundary rule.
    None,
    /// Add twice the kernel length minus two, then round up to a fast FFT length.
    Same,
    /// Pad to the linear-convolution extent, `input + kernel - 1`.
    Minimal,
    /// Round each extended axis up from the minimal extent to a fast FFT length.
    NextFastLen,
    /// Pad a 2D operation to `(height, width)`.
    Explicit2(usize, usize),
    /// Pad a 3D operation to `(depth, height, width)`.
    Explicit3(usize, usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Channel handling for `image::DynamicImage` restoration.
pub enum ChannelMode {
    /// Restore each color channel independently.
    Independent,
    /// Restore only luminance and rebuild an image like the input.
    LumaOnly,
    /// Restore color channels while copying alpha unchanged.
    IgnoreAlpha,
    /// Restore premultiplied color and retain the original alpha channel.
    PremultipliedAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Output range policy applied after restoration.
pub enum RangePolicy {
    /// Preserve the numeric range chosen by the solver.
    PreserveInput,
    /// Clamp output samples to the range from zero to the sample type's white level.
    ///
    /// The white level is `255` for `u8`, `65_535` for `u16`, and `1.0` for
    /// floating-point samples.
    Clamp01,
    /// Clamp floating-point samples to `[-1, 1]`. Unsigned images use the
    /// same range as [`Self::Clamp01`].
    ClampNegPos1,
    /// Do not clamp output samples.
    Unbounded,
}

/// Starting estimate for multiplicative Poisson solvers.
///
/// The choices below use the nonnegative signal after background subtraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialEstimate {
    /// Correlate the signal with the PSF and divide by the local exposure.
    ///
    /// This default lets a dark sample recover light spread into its neighbors.
    Backprojection,
    /// Start with the observed signal, keeping a positive fraction of the
    /// backprojection wherever it suggests light could have originated.
    Observed,
    /// Use the mean of the signal throughout the scene.
    Flat,
}
