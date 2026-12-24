//! Deconvolution of single-channel `ndarray` images and microscopy volumes.
//!
//! [`known_psf`] takes images in `(height, width)` order and [`microscopy`]
//! takes volumes in `(depth, height, width)` order. Each accepts the same
//! fixed-PSF solvers. [`blind`] estimates a PSF together with a 2D image.
//!
//! Use the same [`NdSample`] type for the data and kernel. The restored
//! array has the input shape and sample type. Solver inputs and results
//! have `f32` precision even when stored as `f64`. The optional `f16`
//! feature also accepts `half::f16` in either dimension.
//!
//! ```
//! use deconvolution::nd::microscopy;
//! use ndarray::Array3;
//!
//! let volume = Array3::from_elem((3, 8, 8), 0.5_f64);
//! let psf = Array3::from_elem((1, 1, 1), 1.0_f64);
//! let (restored, report) = microscopy::cgls(&volume, &psf)?;
//! assert_eq!(restored, volume);
//! # Ok::<(), deconvolution::Error>(())
//! ```

/// Generate default and configured functions from one list for both array ranks.
macro_rules! iterative_solvers {
    ($array:ident, $input:ident) => {
        iterative_solvers! {
            $array, $input;
            richardson_lucy, richardson_lucy_with, RichardsonLucy => "Richardson-Lucy deconvolution";
            richardson_lucy_tv, richardson_lucy_tv_with, RichardsonLucyTv => "Richardson-Lucy and total variation";
            landweber, landweber_with, Landweber => "Landweber iteration";
            van_cittert, van_cittert_with, VanCittert => "Van Cittert iteration";
            tikhonov_miller, tikhonov_miller_with, TikhonovMiller => "Tikhonov-Miller regularization";
            ictm, ictm_with, Ictm => "constrained Tikhonov-Miller iteration";
            nnls, nnls_with, Nnls => "non-negative least squares";
            bvls, bvls_with, Bvls => "bounded-variable least squares";
            ista, ista_with, Ista => "iterative shrinkage-thresholding";
            fista, fista_with, Fista => "accelerated shrinkage-thresholding";
            mrnsd, mrnsd_with, Mrnsd => "modified residual norm steepest descent";
            cgls, cgls_with, Cgls => "conjugate-gradient least squares";
            wpl, wpl_with, Wpl => "weighted preconditioned Landweber iteration";
            hybr, hybr_with, Hybr => "hybrid Krylov-Tikhonov regularization";
            cmle, cmle_with, Cmle => "classical maximum-likelihood estimation";
            gmle, gmle_with, Gmle => "Good's roughness maximum-likelihood estimation";
            qmle, qmle_with, Qmle => "quick maximum-likelihood estimation";
        }
    };
    ($array:ident, $input:ident; $($name:ident, $with:ident, $config:ident => $method:literal;)*) => {$(
        #[doc = concat!("Restore an array with ", $method, " using the defaults of [`", stringify!($config), "`].")]
        ///
        /// # Errors
        ///
        /// Returns an error for empty or non-finite input, an invalid PSF,
        /// failed sample conversion, or non-finite updates.
        pub fn $name<T: NdSample>(
            $input: &$array<T>,
            psf: &$array<T>,
        ) -> Result<($array<T>, SolveReport)> {
            $with($input, psf, &$config::new())
        }

        #[doc = concat!("Restore an array with ", $method, " and explicit [`", stringify!($config), "`] settings.")]
        ///
        /// # Errors
        ///
        /// Returns an error for empty or non-finite input, an invalid PSF,
        /// invalid settings, failed sample conversion, or non-finite updates.
        pub fn $with<T: NdSample>(
            $input: &$array<T>,
            psf: &$array<T>,
            config: &$config,
        ) -> Result<($array<T>, SolveReport)> {
            restore($input, psf, |data, taps| {
                algorithms::run_array(data, taps, config)
            })
        }
    )*};
}

pub mod blind;
mod convert;
pub mod known_psf;
pub mod microscopy;

pub use convert::NdSample;
