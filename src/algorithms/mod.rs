//! Image-facing algorithms and array entry points for known PSFs.

mod constrained;
mod inverse;
mod iterative;
mod known_psf;
mod krylov;
mod mle;
mod proximal;
mod rl;
mod spectral_grid;
mod wiener;

pub use constrained::{Bvls, Nnls, bvls, bvls_with, nnls, nnls_with};
pub use inverse::{
    InverseFilter, RegularizedInverseFilter, TikhonovInverseFilter, inverse_filter,
    inverse_filter_with, naive_inverse_filter, naive_inverse_filter_with,
    regularized_inverse_filter, regularized_inverse_filter_with, tikhonov_inverse_filter,
    tikhonov_inverse_filter_with, truncated_inverse_filter, truncated_inverse_filter_with,
};
pub use iterative::{
    Ictm, Landweber, TikhonovMiller, VanCittert, ictm, ictm_with, landweber, landweber_with,
    tikhonov_miller, tikhonov_miller_with, van_cittert, van_cittert_with,
};
pub use krylov::{
    Cgls, Hybr, Mrnsd, Wpl, cgls, cgls_with, hybr, hybr_with, mrnsd, mrnsd_with, wpl, wpl_with,
};
pub use mle::{Cmle, Gmle, Qmle, cmle, cmle_with, gmle, gmle_with, qmle, qmle_with};
pub use proximal::{Fista, Ista, SparseBasis, fista, fista_with, ista, ista_with};
pub use rl::{
    RichardsonLucy, RichardsonLucyTv, damped_richardson_lucy, damped_richardson_lucy_with,
    richardson_lucy, richardson_lucy_tv, richardson_lucy_tv_with, richardson_lucy_with,
};
pub use wiener::{
    UnsupervisedWiener, Wiener, unsupervised_wiener, unsupervised_wiener_with, wiener, wiener_with,
};
pub(crate) use wiener::{unsupervised_wiener_array, wiener_array};

/// Array entry points for `nd` until it calls `known_psf::run_array` itself.
macro_rules! array_entry_points {
    ($($name:ident: $array:ident, $kernel:ident, $config:ident;)*) => {$(
        /// Restore a single array with the configuration for this method.
        pub(crate) fn $name(
            image: &ndarray::$array<f32>,
            psf: &crate::$kernel,
            config: &$config,
        ) -> crate::Result<(ndarray::$array<f32>, crate::SolveReport)> {
            known_psf::run_array(image, psf.as_array(), config)
        }
    )*};
}

array_entry_points! {
    landweber_array2_with: Array2, Kernel2D, Landweber;
    van_cittert_array2_with: Array2, Kernel2D, VanCittert;
    tikhonov_miller_array2_with: Array2, Kernel2D, TikhonovMiller;
    ictm_array2_with: Array2, Kernel2D, Ictm;
    nnls_array2_with: Array2, Kernel2D, Nnls;
    bvls_array2_with: Array2, Kernel2D, Bvls;
    ista_array2_with: Array2, Kernel2D, Ista;
    fista_array2_with: Array2, Kernel2D, Fista;
    mrnsd_array2_with: Array2, Kernel2D, Mrnsd;
    cgls_array2_with: Array2, Kernel2D, Cgls;
    wpl_array2_with: Array2, Kernel2D, Wpl;
    hybr_array2_with: Array2, Kernel2D, Hybr;
    richardson_lucy_array2_with: Array2, Kernel2D, RichardsonLucy;
    richardson_lucy_array3_with: Array3, Kernel3D, RichardsonLucy;
    richardson_lucy_tv_array2_with: Array2, Kernel2D, RichardsonLucyTv;
    richardson_lucy_tv_array3_with: Array3, Kernel3D, RichardsonLucyTv;
    cmle_array3_with: Array3, Kernel3D, Cmle;
    gmle_array3_with: Array3, Kernel3D, Gmle;
    qmle_array3_with: Array3, Kernel3D, Qmle;
}

/// Wiener filtering for a validated 2D kernel.
pub(crate) fn wiener_array2_with(
    image: &ndarray::Array2<f32>,
    psf: &crate::Kernel2D,
    config: &Wiener,
) -> crate::Result<ndarray::Array2<f32>> {
    wiener_array(image, psf.as_array(), config)
}

/// Wiener filtering for a validated 3D kernel.
pub(crate) fn wiener_array3_with(
    volume: &ndarray::Array3<f32>,
    psf: &crate::Kernel3D,
    config: &Wiener,
) -> crate::Result<ndarray::Array3<f32>> {
    wiener_array(volume, psf.as_array(), config)
}

/// Fit the spectrum and filter a 2D array with diagnostics.
pub(crate) fn unsupervised_wiener_array2_with(
    image: &ndarray::Array2<f32>,
    psf: &crate::Kernel2D,
    config: &UnsupervisedWiener,
) -> crate::Result<(ndarray::Array2<f32>, crate::SolveReport)> {
    unsupervised_wiener_array(image, psf.as_array(), config)
}
