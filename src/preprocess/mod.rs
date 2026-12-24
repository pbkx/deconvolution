//! Image preprocessing helpers used before restoration.
//!
//! Use [`normalize_range`] to rescale the input and [`edgetaper()`] to reduce
//! boundary ringing. [`estimate_noise_sigma`] measures noise in image sample
//! units, while [`estimate_nsr`] uses that measurement to estimate
//! a scalar noise-to-signal ratio.

pub mod apodize;
mod boundary;
pub mod edgetaper;
pub mod estimate;
pub mod normalize;
mod padding;

pub use apodize::apodize;
pub use edgetaper::edgetaper;
pub use estimate::{estimate_noise_sigma, estimate_nsr};
pub use normalize::normalize_range;
pub(crate) use normalize::normalize_range_3d;
