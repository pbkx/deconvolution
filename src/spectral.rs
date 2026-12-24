//! Frequency-domain deconvolution algorithms.
//!
//! Use [`Wiener`] for configurable Wiener filtering, [`wiener`] for the default
//! path, and inverse-filter builders when you need direct spectral division.
//!
//! Filters normalize the blur PSF to unit sum. A custom regularization kernel
//! retains its original gain and may sum to zero. The inverse filters evaluate
//! penalties on the periodic FFT grid. The standalone [`RegOperator2D::apply`]
//! and [`RegOperator3D::apply`] methods describe their own boundary rules.
//!
//! # Examples
//!
//! With a measured noise level, use the same ratio for every exposure.
//!
//! ```
//! use deconvolution::{Padding, Result, nd::known_psf, spectral::Wiener};
//! use ndarray::array;
//!
//! # fn main() -> Result<()> {
//! let image = array![[1.0_f32, 3.0]];
//! let config = Wiener::new().nsr(1.0).padding(Padding::None);
//! let output = known_psf::wiener_with(&image, &array![[1.0]], &config)?;
//! // The mean stays at two and the contrast is halved.
//! assert_eq!(output, array![[1.5, 2.5]]);
//! # Ok(())
//! # }
//! ```

pub use crate::algorithms::{
    InverseFilter, RegularizedInverseFilter, TikhonovInverseFilter, UnsupervisedWiener, Wiener,
    inverse_filter, inverse_filter_with, naive_inverse_filter, naive_inverse_filter_with,
    regularized_inverse_filter, regularized_inverse_filter_with, tikhonov_inverse_filter,
    tikhonov_inverse_filter_with, truncated_inverse_filter, truncated_inverse_filter_with,
    unsupervised_wiener, unsupervised_wiener_with, wiener, wiener_with,
};
pub use crate::core::regularizer::{RegOperator2D, RegOperator3D};
