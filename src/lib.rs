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
//! ```no_run
//! use deconvolution::psf::basic::gaussian2d;
//! use deconvolution::spectral::{wiener_with, Wiener};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let input = image::open("before_deconvolution.png")?;
//!     let psf = gaussian2d((15, 15), 2.15)?;
//!
//!     let restored = wiener_with(&input, &psf, &Wiener::new().nsr(2.5e-4))?;
//!     restored.save("after_deconvolution.png")?;
//!
//!     Ok(())
//! }
//! ```
//!
//! ## Image API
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
//! ## PSF and OTF API
//!
//! The [PSF origin](psf) is at zero-based index `len / 2` on each axis.
//! To preserve the mean under periodic blur, use [`Kernel2D::normalized`]
//! or [`Kernel3D::normalized`] for spatial kernels and
//! [`Transfer2D::with_unit_dc`] or [`Transfer3D::with_unit_dc`] for OTFs.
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
//! Prefer [`blind::parametric`] when you know the blur family. It fits a PSF
//! from the image spectrum, then restores the image once. To choose your own
//! restoration method, call [`blind::estimate_parametric_psf`] on an
//! `Array2<f32>` for the model, kernel and estimated noise level.
//!
//! [`blind::richardson_lucy`] and [`blind::maximum_likelihood`] share a
//! free-form Poisson solver. Start with a close estimate of the kernel.
//! A uniform guess can make the image worse even after a few iterations.
//! Image entry points accept Gray and GrayAlpha [`image::DynamicImage`]
//! variants for u8 and u16 samples.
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
//! Non-finite samples, overflow, and nonzero `f64` inputs that round to zero
//! return [`Error::NonFiniteInput`].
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
//! A one-slice volume uses image defaults. Use the correct array rank for
//! explicit padding and custom regularizers even with one slice.
//!
//! For blind restoration of a 2D array, use [`nd::blind::richardson_lucy`] or
//! [`nd::blind::maximum_likelihood`]. The estimated PSF has `f32` taps.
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
//! Use [`preprocess::edgetaper()`] or apodization before frequency-domain
//! deconvolution when strong edge discontinuities create ringing artifacts.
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
//! Prelude:
//!
//! - [`prelude`]
//!
//! Runnable examples: See `examples/` and the repository README.

mod algorithms;
// Keep the existing solvers on legacy until each family moves to the shared core.
#[allow(dead_code)]
mod core;
mod legacy;
// Solver families will adopt the common setup as they move off the legacy core.
#[allow(dead_code)]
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
