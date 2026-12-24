//! Blind deconvolution solvers that estimate both the latent image and PSF.
//!
//! Prefer [`parametric`] when a [`ParametricPsf`] describes the blur. Use
//! [`estimate_parametric_psf`] on a 2D array to obtain the model, kernel and
//! noise estimate separately and choose your own known-PSF solver.
//!
//! [`richardson_lucy`] and [`maximum_likelihood`] alternate between updating the
//! image and a free-form kernel. A uniform starting kernel can degrade the image.
//! Supply a close initial estimate and constrain its support when possible.
//!
//! Image entry points accept 8-bit and 16-bit grayscale with optional alpha.
//! The free-form array entry points live in [`crate::nd::blind`].

mod ml;
mod output;
mod parametric;
mod rl;

pub use ml::{BlindMaximumLikelihood, maximum_likelihood, maximum_likelihood_with};
pub use output::{BlindOutput, BlindReport};
pub use parametric::{
    BlindParametric, ParametricEstimate, ParametricPsf, estimate_parametric_psf, parametric,
    parametric_with,
};
pub use rl::{BlindRichardsonLucy, richardson_lucy, richardson_lucy_with};

pub(crate) use ml::maximum_likelihood_array2_with;
pub(crate) use rl::richardson_lucy_array2_with;
