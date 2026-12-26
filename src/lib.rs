#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]
#![warn(rustdoc::bare_urls)]
#![warn(clippy::missing_errors_doc)]
#![warn(clippy::missing_panics_doc)]
#![warn(clippy::missing_safety_doc)]

//! Rust image deconvolution and restoration library.
//!
//! Recovering images from blur depends on a point-spread function, stable
//! frequency-domain utilities, and careful regularization. `deconvolution`
//! provides known-PSF restoration, blind workflows, PSF/OTF conversion,
//! preprocessing helpers, simulation fixtures, and ndarray APIs.
//!
//! ## Overview
//!
//! - **Image API**: Top-level functions use [`image::DynamicImage`] and return
//!   images ready to save.
//! - **Known PSF methods**: Inverse filters, Wiener, Richardson-Lucy,
//!   constrained, proximal, Krylov, and MLE-style restoration.
//! - **Blind methods**: Blind Richardson-Lucy, blind maximum likelihood, and
//!   parametric PSF estimation.
//! - **PSF and OTF types**: [`Kernel2D`], [`Kernel3D`], [`Transfer2D`],
//!   [`Transfer3D`], and [`psf::Blur2D`]/[`psf::Blur3D`].
//! - **PSF tools**: Gaussian, motion, defocus, microscopy models, support
//!   utilities, and PSF/OTF conversion.
//! - **Preprocessing**: Edge tapering, apodization, range normalization, and
//!   estimation of noise levels and noise-to-signal ratios.
//! - **Simulation**: Deterministic blur, noise, and synthetic fixture generation.
//! - **ndarray support**: 2D image arrays and 3D volume workflows.
//! - **Feature flags**: `rayon` by default; optional `f16` support.
//!
//! ## Quick Start
//!
//! This example uses the [sample image](https://github.com/pbkx/deconvolution/blob/main/before_deconvolution.png)
//! from the repository. It specifies a fixed noise-to-signal power ratio.
//! Use [`wiener`] without a configuration to fit the spectra from the image.
//!
//! ```no_run
//! use deconvolution::psf::basic::gaussian2d;
//! use deconvolution::spectral::{wiener_with, Wiener};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let input = image::open("before_deconvolution.png")?;
//!     let psf = gaussian2d((15, 15), 2.15)?;
//!
//!     let restored = wiener_with(&input, &psf, &Wiener::new().nsr(1e-3))?;
//!     restored.save("after_deconvolution.png")?;
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Known PSF Methods
//!
//! For stars and other small bright sources, try [`richardson_lucy`] with at
//! least 20 iterations. More iterations can also amplify noise. If faint
//! objects in a clean volume still look blurred and you trust the PSF, try
//! increasing the count.
//!
//! LS denotes a least-squares fit. Update counts are default limits. FFT filters can
//! take several passes to estimate the borders.
//!
//! | Method | Key parameters | Cost (defaults) | Use case | Noise model |
//! | --- | --- | --- | --- | --- |
//! | [Wiener](spectral::wiener) | `nsr` | Fit + filter | First try for a photograph or a microscopy stack | Additive |
//! | [Unsupervised Wiener](spectral::unsupervised_wiener) | `min_nsr`, `max_iterations` | Fit + filter | Inspect the fitted noise level or limit the gain | Additive |
//! | [Regularized inverse](spectral::regularized_inverse_filter) | `lambda`, `regularizer` | FFT filter | Smooth with a Laplacian penalty or a custom kernel | Additive (LS) |
//! | [Tikhonov inverse](spectral::tikhonov_inverse_filter) | `lambda` | FFT filter | Limit departures from the mean intensity | Additive (LS) |
//! | [Stabilized inverse](spectral::inverse_filter) | `stabilization_floor` | Single pass | Limit amplification where the transfer is weak | Low noise |
//! | [Truncated inverse](spectral::truncated_inverse_filter) | `truncation_cutoff` | Single pass | Discard frequencies the optics barely transmit | Low noise |
//! | [Naive inverse](spectral::naive_inverse_filter) | `padding` | Single pass | Check an invertible blur on synthetic data | Noise-free |
//! | [Richardson-Lucy](iterative::richardson_lucy) | `iterations`, `background` | ≤ 100 updates | Stars and other small bright sources | Poisson |
//! | [Damped Richardson-Lucy](iterative::damped_richardson_lucy) | `damping` | ≤ 100 updates | Suppress updates from small residuals in flat areas | Poisson |
//! | [Richardson-Lucy TV](iterative::richardson_lucy_tv) | `tv_weight` | ≤ 100 updates | Suppress noise within regions while preserving edges | Poisson |
//! | [CMLE](optimization::cmle) | `snr`, `iterations` | ≤ 100 updates | Nonnegative reconstruction from photon counts | Poisson |
//! | [GMLE](optimization::gmle) | `roughness`, `snr` | 20 (2D), 100 (3D) | Smooth noisy counts with Good's roughness penalty | Poisson |
//! | [QMLE](optimization::qmle) | `snr`, `acuity` | ≤ 10 updates | Accelerate CMLE with extrapolation | Poisson |
//! | [NNLS](optimization::nnls) | `noise_sigma` | ≤ 100 updates | Enforce a nonnegative result | Additive (LS) |
//! | [BVLS](optimization::bvls) | `lower_bound`, `upper_bound` | ≤ 100 updates | Keep samples within known bounds | Additive (LS) |
//! | [Landweber](iterative::landweber) | `step_size`, `positivity` | ≤ 100 updates | Control the gradient step directly | Additive (LS) |
//! | [Van Cittert](iterative::van_cittert) | `step_size`, `iterations` | ≤ 10 updates | Mild blur on clean data. Noise grows quickly | Additive |
//! | [Tikhonov-Miller](iterative::tikhonov_miller) | `lambda` | ≤ 40 updates | Penalize the Laplacian with an iterative solve | Additive (LS) |
//! | [ICTM](iterative::ictm) | `lambda` | ≤ 40 updates | Tikhonov-Miller with nonnegative intensities | Additive (LS) |
//! | [ISTA](optimization::ista) | `lambda`, `basis` | ≤ 40 updates | Sparse pixels or Haar coefficients | Additive (LS) |
//! | [FISTA](optimization::fista) | `lambda`, `basis` | ≤ 40 updates | Accelerate the same sparse reconstruction as ISTA | Additive (LS) |
//! | [MRNSD](optimization::mrnsd) | `step_size` | ≤ 40 updates | Scale each step by the current nonnegative estimate | Additive (LS) |
//! | [CGLS](optimization::cgls) | `iterations`, `positivity` | ≤ 40 updates | Solve by conjugate gradients without a penalty | Additive (LS) |
//! | [WPL](optimization::wpl) | `precondition_epsilon` | ≤ 40 updates | Compensate for uneven exposure near the frame edges | Additive (LS) |
//! | [HyBR](optimization::hybr) | `lambda` | Fit + ≤ 40 updates | Estimate a Tikhonov weight from the spectrum | Additive (LS) |
//!
//! [`iterative::Landweber`] and [`optimization::Fista`] accept the same
//! settings for images and arrays. Use [`spectral::InverseFilter`] to
//! configure any of the three direct inverse filters.
//!
//! ### Defaults and Stopping
//!
//! Most iterative solvers stop when the residual reaches the estimated noise
//! level. [`SolveReport::stop_reason`] can be [`StopReason::NoiseLevel`] with
//! zero updates if the initial estimate already meets that target.
//!
//! - An explicit `iterations(n)` disables the automatic noise stop. An explicit
//!   relative update tolerance can still stop a run early.
//! - For least squares, `noise_sigma(Some(s))` sets a standard deviation in
//!   sample units. If you also set an iteration count, it becomes an upper
//!   limit. `noise_sigma(None)` disables the noise stop.
//! - [`optimization::Cmle`] and [`optimization::Qmle`] use a supplied `snr` in
//!   the same way, expressed as the peak signal-to-noise ratio. [`optimization::Gmle`]
//!   uses the SNR to scale Good's roughness penalty and has no noise stop.
//!
//! On 8-bit images the automatic stopping rule allows for noise hidden by
//! compression or denoising.
//!
//! ### Boundaries
//!
//! A source just outside the frame can still light up pixels inside it. Most
//! solvers estimate this light. When the surroundings are known, set a
//! [`Boundary`] to match them. [`Boundary::Zero`] suits an isolated source on
//! black. [`Boundary::Periodic`] matches [`simulate::blur::blur`].
//!
//! [`iterative::VanCittert`] defaults to [`Boundary::Replicate`] and can amplify
//! noise rapidly. Direct inverse filters use [`Padding::None`] by default.
//! With this setting the FFT wraps around and ignores the boundary rule.
//! See [`Padding`] for the FFT sizes used by the other policies.
//!
//! ## Image API
//!
//! Known-PSF methods preserve the input pixel format. For floating-point
//! grayscale images, use [`nd::known_psf`].
//!
//! Supported [`image::DynamicImage`] variants:
//!
//! - `ImageLuma8`
//! - `ImageLumaA8`
//! - `ImageRgb8`
//! - `ImageRgba8`
//! - `ImageLuma16`
//! - `ImageLumaA16`
//! - `ImageRgb16`
//! - `ImageRgba16`
//! - `ImageRgb32F`
//! - `ImageRgba32F`
//!
//! Configuration enums are shared across algorithm families:
//!
//! - [`Boundary`]: `Zero`, `Replicate`, `Reflect`, `Symmetric`, `Periodic`
//! - [`Padding`]: `None`, `Same`, `Minimal`, `NextFastLen`, `Explicit2`,
//!   `Explicit3`
//! - [`ChannelMode`]: `Independent`, `LumaOnly`, `IgnoreAlpha`,
//!   `PremultipliedAlpha`
//! - [`RangePolicy`]: `PreserveInput`, `Clamp01`, `ClampNegPos1`, `Unbounded`
//!
//! Use [`ChannelMode::Independent`] for per-channel color restoration,
//! [`ChannelMode::LumaOnly`] when the blur should primarily affect luminance,
//! and [`RangePolicy::PreserveInput`] when working in normal image sample
//! ranges.
//!
//! [`ChannelMode::IgnoreAlpha`] preserves alpha, and
//! [`ChannelMode::PremultipliedAlpha`] weights colors by opacity before restoration.
//!
//! [`RangePolicy`] controls clipping. [`RangePolicy::PreserveInput`] keeps the
//! solver's bounds. [`RangePolicy::Clamp01`]
//! uses the white level of the sample type, e.g. `0..=255` for `u8` and
//! `0.0..=1.0` for floating-point samples. [`RangePolicy::Unbounded`] still
//! respects the pixel format and any constraints imposed by the solver.
//!
//! ## PSF and OTF API
//!
//! The [PSF origin](psf) is at zero-based index `len / 2` on each axis.
//! To preserve the mean under periodic blur, use [`Kernel2D::normalized`]
//! or [`Kernel3D::normalized`] for spatial kernels and
//! [`Transfer2D::with_unit_dc`] or [`Transfer3D::with_unit_dc`] for OTFs.
//!
//! To convert a [`Kernel2D`] or [`Kernel3D`] to an optical transfer function
//! (OTF), the conversion routines shift the PSF origin to zero before taking
//! the Fourier transform. The result is a [`Transfer2D`] or [`Transfer3D`].
//! [`psf::Blur2D`] and [`psf::Blur3D`] can each hold either representation.
//!
//! Kernel and transfer types:
//!
//! - [`Kernel2D`], [`Kernel3D`]
//! - [`Transfer2D`], [`Transfer3D`]
//! - [`psf::Blur2D`], [`psf::Blur3D`]
//!
//! Basic PSF generators:
//!
//! - [`psf::basic::delta2d`], [`psf::basic::delta3d`]
//! - [`psf::basic::gaussian2d`], [`psf::basic::gaussian3d`]
//! - [`psf::basic::motion_linear`]
//! - [`psf::basic::disk`], [`psf::basic::pillbox`],
//!   [`psf::basic::defocus`]
//! - [`psf::basic::box2d`], [`psf::basic::box3d`]
//! - [`psf::basic::oriented_gaussian`]
//!
//! [`psf::basic::gaussian2d`] and [`psf::basic::gaussian3d`] take a standard
//! deviation in pixels. [`psf::basic::motion_linear`] and
//! [`psf::basic::oriented_gaussian`] measure
//! angles clockwise on screen from the positive x-axis.
//!
//! Blind initialization helpers:
//!
//! - [`psf::init::uniform`]
//! - [`psf::init::gaussian_guess`]
//! - [`psf::init::motion_guess`]
//! - [`psf::init::from_support`]
//!
//! Support utilities:
//!
//! - [`psf::support::normalize`], [`psf::support::normalize_3d`]
//! - [`psf::support::center`], [`psf::support::center_3d`]
//! - [`psf::support::pad_to`], [`psf::support::pad_to_3d`]
//! - [`psf::support::crop_to`], [`psf::support::crop_to_3d`]
//! - [`psf::support::flip`], [`psf::support::flip_3d`]
//! - [`psf::support::validate`], [`psf::support::validate_3d`]
//! - [`psf::support::support_mask`], [`psf::support::support_mask_3d`]
//!
//! Transfer conversion utilities:
//!
//! - [`otf::convert::psf2otf`]
//! - [`otf::convert::psf2otf_3d`]
//! - [`otf::convert::otf2psf`]
//! - [`otf::convert::otf2psf_3d`]
//!
//! Optical and microscopy models:
//!
//! - [`psf::microscopy::BornWolfParams`] / [`psf::microscopy::born_wolf`]
//! - [`psf::microscopy::GibsonLanniParams`] /
//!   [`psf::microscopy::gibson_lanni`]
//! - [`psf::microscopy::VariableRiGibsonLanniParams`] /
//!   [`psf::microscopy::variable_ri_gibson_lanni`]
//! - [`psf::microscopy::RichardsWolfParams`] /
//!   [`psf::microscopy::richards_wolf`]
//! - [`psf::microscopy::lorentz2d`]
//! - [`psf::microscopy::astigmatic`]
//! - [`psf::microscopy::double_helix`]
//! - [`otf::spectra::koehler_otf`]
//! - [`otf::spectra::defocus_otf`]
//!
//! Set `lateral_step_um` to the pixel spacing at the specimen plane and
//! `axial_step_um` to the slice spacing. Both are in micrometers.
//! See [`psf::microscopy`] for a Gibson-Lanni example.
//!
//! The empirical shapes [`psf::microscopy::lorentz2d`], [`psf::microscopy::astigmatic`]
//! and [`psf::microscopy::double_helix`] use pixel units.
//!
//! ## Algorithm Families
//!
//! Spectral and inverse filters
//!
//! [`spectral::wiener`] estimates the noise and image spectrum by default.
//! Set [`spectral::Wiener::nsr`] for a fixed ratio. These filters normalize
//! the PSF to unit sum and regularize deviations from the mean.
//! Wiener and regularized inverse filters estimate the surroundings of the
//! frame unless you specify a boundary. Use [`Padding::None`] for periodic data.
//!
//! [`spectral::unsupervised_wiener`] returns the fitted noise-to-signal power
//! ratio in [`SolveReport::estimated_nsr`].
//!
//! - [`spectral::naive_inverse_filter`]
//! - [`spectral::inverse_filter`]
//! - [`spectral::truncated_inverse_filter`]
//! - [`spectral::regularized_inverse_filter`]
//! - [`spectral::tikhonov_inverse_filter`]
//! - [`spectral::wiener`]
//! - [`spectral::unsupervised_wiener`]
//!
//! Richardson-Lucy and iterative restoration
//!
//! [`RichardsonLucy`] starts with an exposure-corrected backprojection.
//! It estimates light outside the frame unless a [`Boundary`] is supplied.
//! Use [`InitialEstimate`] to choose a different start. Known-PSF Poisson
//! solvers require a nonnegative PSF and treat negative observations as zero.
//!
//! The PSF must have a positive sum. [`RichardsonLucy::background`] accounts
//! for a constant offset. [`RichardsonLucy::readout_noise`] takes the variance
//! in squared sample units.
//!
//! - [`iterative::richardson_lucy`]
//! - [`iterative::damped_richardson_lucy`]
//! - [`iterative::richardson_lucy_tv`]
//! - [`iterative::landweber`]
//! - [`iterative::van_cittert`]
//! - [`iterative::tikhonov_miller`]
//! - [`iterative::ictm`]
//!
//! Constrained, proximal, Krylov, and MLE-style solvers:
//! Bound-aware, sparse, scientific-imaging, and microscopy-oriented
//! restoration.
//!
//! - [`optimization::nnls`], [`optimization::bvls`]
//! - [`optimization::ista`], [`optimization::fista`]
//! - [`optimization::mrnsd`], [`optimization::cgls`]
//! - [`optimization::wpl`], [`optimization::hybr`]
//! - [`optimization::cmle`], [`optimization::gmle`],
//!   [`optimization::qmle`]
//!
//! Custom configs: Use `_with` variants and configuration types such as
//! [`Wiener`], [`RichardsonLucy`], [`spectral::InverseFilter`],
//! [`iterative::Landweber`], [`optimization::Fista`], or
//! [`optimization::Qmle`].
//!
//! ## Blind Deconvolution
//!
//! | Method | Key parameters | Cost (defaults) | Use case | Noise model |
//! | --- | --- | --- | --- | --- |
//! | [Parametric](blind::parametric) | `iterations`, `image_iterations` | PSF fit + 18 RL updates | Motion, defocus or Gaussian blur of unknown size | White noise, then Poisson |
//! | [Blind Richardson-Lucy](blind::richardson_lucy) | `iterations`, `support_mask` | 10 rounds | Refine a measured kernel within a known support | Poisson |
//! | [Blind maximum likelihood](blind::maximum_likelihood) | `iterations`, `psf_constraints` | 10 rounds | Same solver as blind Richardson-Lucy | Poisson |
//!
//! Prefer [`blind::parametric`] when you know the blur family. It fits a PSF
//! from the image spectrum, then restores the image once. To choose your own
//! restoration method, call [`blind::estimate_parametric_psf`] on an
//! `Array2<f32>` for the model, kernel and estimated noise level.
//!
//! The [`blind::ParametricEstimate`] also includes a [`blind::BlindReport`].
//! With [`blind::BlindParametric`], `iterations` limits each refinement to 24
//! steps by default. `image_iterations` controls the final Richardson-Lucy (RL)
//! restoration. Strongly periodic textures can mislead the fit.
//!
//! [`blind::richardson_lucy`] and [`blind::maximum_likelihood`] share a
//! free-form Poisson solver. Start with a close estimate of the kernel.
//! A uniform guess can make the image worse even after a few iterations.
//! Image entry points accept Gray and GrayAlpha [`image::DynamicImage`]
//! variants for u8 and u16 samples.
//!
//! Each round updates the PSF five times and the image once. Restrict the
//! support with [`psf::PsfConstraint`] if possible.
//!
//! [`blind::BlindOutput`] contains the restored image, the PSF and a report.
//!
//! Configuration and output types:
//!
//! - [`blind::BlindRichardsonLucy`]
//! - [`blind::BlindMaximumLikelihood`]
//! - [`blind::BlindParametric`]
//! - [`blind::BlindOutput`]
//! - [`blind::BlindReport`]
//! - [`blind::ParametricPsf`]
//! - [`blind::ParametricEstimate`]
//! - [`psf::PsfConstraint`]
//!
//! Parametric PSF families:
//!
//! - `Gaussian { sigma }`
//! - `MotionLinear { length, angle_deg }`
//! - `Defocus { radius }`
//! - `OrientedGaussian { sigma_major, sigma_minor, angle_deg }`
//!
//! ## ndarray Workflows
//!
//! The array solvers accept `f32` and `f64`, plus `half::f16` with the optional
//! `f16` feature. Use the same sample type for the data and PSF. Restored arrays
//! keep that type and shape. Inputs and results have at most `f32` precision.
//! Use a suffix such as `1.0_f32` in array literals to select single precision.
//!
//! Tiny `f64` samples, such as the tails of a Gaussian PSF, can round to zero.
//! If a nonzero sample rounds to zero and no value in that array rounds to a
//! normal `f32`, the solver returns [`Error::NonFiniteInput`]. Non-finite samples
//! and overflow return the same error.
//!
//! Use [`nd::known_psf`] for images in `(height, width)` order and [`nd::microscopy`]
//! for volumes in `(depth, height, width)` order. Both modules provide the same
//! methods and an explicit `_with` variant for each.
//!
//! - [`nd::known_psf::wiener`], [`nd::known_psf::unsupervised_wiener`]
//! - [`nd::known_psf::regularized_inverse_filter`],
//!   [`nd::known_psf::tikhonov_inverse_filter`]
//! - [`nd::known_psf::richardson_lucy`], [`nd::known_psf::damped_richardson_lucy`],
//!   [`nd::known_psf::richardson_lucy_tv`]
//! - [`nd::known_psf::cmle`], [`nd::known_psf::gmle`], [`nd::known_psf::qmle`]
//! - [`nd::known_psf::landweber`], [`nd::known_psf::van_cittert`],
//!   [`nd::known_psf::tikhonov_miller`], [`nd::known_psf::ictm`]
//! - [`nd::known_psf::nnls`], [`nd::known_psf::bvls`], [`nd::known_psf::ista`],
//!   [`nd::known_psf::fista`]
//! - [`nd::known_psf::mrnsd`], [`nd::known_psf::cgls`], [`nd::known_psf::wpl`],
//!   [`nd::known_psf::hybr`]
//!
//! Only the three direct inverse filters require a [`DynamicImage`](image::DynamicImage).
//!
//! Start with [`nd::microscopy::wiener`] for a stack, or [`nd::microscopy::cmle`]
//! for nonnegative photon counts. [`nd::microscopy::richardson_lucy_tv`],
//! [`nd::microscopy::gmle`] and the regularized inverse filters use weaker
//! penalties for volumes to preserve small objects.
//!
//! A one-slice volume uses image defaults. Use the correct array rank for
//! explicit padding and custom regularizers even with one slice.
//!
//! For blind restoration of a 2D array, use [`nd::blind::richardson_lucy`] or
//! [`nd::blind::maximum_likelihood`]. The estimated PSF has `f32` taps.
//!
//! When the PSF approaches the size of the volume, estimating the borders
//! can greatly increase time and memory use. Set a known [`Boundary`] or crop
//! negligible PSF tails with [`psf::support::crop_to_3d`]. In one test a
//! 64 × 256 × 256 `f32` volume with a 31 × 31 × 31 PSF used about 476 MiB at
//! peak with Richardson-Lucy.
//!
//! ## Preprocessing
//!
//! Preprocessing utilities help reduce ringing and prepare numerical inputs.
//!
//! - [`preprocess::apodize()`]
//! - [`preprocess::apodize::window_edges`]
//! - [`preprocess::edgetaper()`]
//! - [`preprocess::estimate_noise_sigma`]
//! - [`preprocess::estimate_nsr`]
//! - [`preprocess::normalize_range`]
//!
//! Use [`preprocess::edgetaper()`] or apodization with [`Padding::None`] if
//! differences between opposite edges cause ringing. The default [`wiener`]
//! already estimates the borders, and tapering first can make the result worse.
//!
//! ## Simulation and Fixtures
//!
//! Deterministic: Same input and seed produce the same simulated output.
//!
//! Fixtures: Synthetic images and volumes for tests, examples, and benchmarks.
//!
//! Spatial blur defaults to periodic boundaries. Use the `_with` variants to
//! choose a different [`Boundary`].
//!
//! To simulate a camera crop, blur a larger scene and crop it afterwards.
//!
//! [`simulate::blur::degrade`] combines blur and noise. With an OTF, use
//! [`simulate::blur::blur_otf`] or [`simulate::blur::blur_otf_3d`]. Both are periodic.
//!
//! - [`simulate::blur::blur`]
//! - [`simulate::blur::blur_with`]
//! - [`simulate::blur::blur_otf`]
//! - [`simulate::blur::blur_3d`]
//! - [`simulate::blur::blur_3d_with`]
//! - [`simulate::blur::blur_otf_3d`]
//! - [`simulate::blur::degrade`]
//! - [`simulate::noise::add_gaussian_noise`]
//! - [`simulate::noise::add_poisson_noise`]
//! - [`simulate::noise::add_readout_noise`]
//! - [`simulate::phantom::checkerboard_2d`]
//! - [`simulate::phantom::gaussian_blob_2d`]
//! - [`simulate::phantom::rgb_edges_2d`]
//! - [`simulate::phantom::phantom_3d`]
//!
//! ## Optional rayon Integration
//!
//! `rayon` is enabled by default. The optional `f16` feature adds `half::f16`
//! input and output support for both 2D and 3D array solvers.
//!
//! `rayon` enables parallel convolutions and FFTs.
//!
//! ```toml
//! [features]
//! default = ["rayon"]
//! rayon = ["dep:rayon", "ndarray/rayon", "image/rayon"]
//! f16 = ["dep:half"]
//! ```
//!
//! Disable default features for serial builds:
//!
//! ```bash
//! cargo test --no-default-features
//! ```
//!
//! ## Reports, Errors, and Prelude
//!
//! Error handling:
//!
//! - [`Error`]
//! - [`Result`]
//!
//! Solver reports:
//!
//! - [`SolveReport`]
//! - [`StopReason`]
//!
//! [`SolveReport`] records the iteration count and [`StopReason`]. Enable
//! `collect_history` to retain objective values and relative update norms.
//!
//! Prelude:
//!
//! - [`prelude`]
//!
//! ```
//! use deconvolution::prelude::*;
//!
//! let config = RichardsonLucy::new()
//!     .initial_estimate(InitialEstimate::Flat)
//!     .boundary(Boundary::Zero)
//!     .iterations(20);
//! # let _ = config;
//! ```
//!
//! Runnable examples: See `examples/` and the repository README.

mod algorithms;
mod core;
mod solvers;

pub mod blind;
pub mod error;
pub mod iterative;
pub mod nd;
pub mod optimization;
pub mod otf;
pub mod prelude;
pub mod preprocess;
pub mod psf;
pub mod simulate;
pub mod spectral;
pub mod traits;

pub use crate::core::diagnostics::SolveReport;
pub use crate::core::stopping::StopReason;
pub use crate::error::{Error, Result};
pub use crate::iterative::{RichardsonLucy, richardson_lucy};
pub use crate::otf::{Transfer2D, Transfer3D};
pub use crate::psf::{Kernel2D, Kernel3D};
pub use crate::spectral::{Wiener, wiener};
pub use crate::traits::{Boundary, ChannelMode, InitialEstimate, Padding, RangePolicy};
