# deconvolution

[![crates.io](https://img.shields.io/crates/v/deconvolution.svg)](https://crates.io/crates/deconvolution) [![docs.rs](https://docs.rs/deconvolution/badge.svg)](https://docs.rs/deconvolution) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

| Blurred | Deconvolved |
| --- | --- |
| <img src="before_deconvolution.png" alt="Before deconvolution" width="400"> | <img src="after_deconvolution.png" alt="After deconvolution" width="400"> |

_The photo on the left has a 15 × 15 Gaussian blur (σ = 2.15 pixels).
The [Quick Start](#quick-start) example restores it with `wiener_with`._

Rust image deconvolution and restoration library.

Recovering images from blur depends on a point-spread function, stable
frequency-domain utilities, and careful regularization. `deconvolution`
provides known-PSF restoration, blind workflows, PSF/OTF conversion,
preprocessing helpers, simulation fixtures, and ndarray APIs.

### Overview

- **Image API**: Top-level functions use `image::DynamicImage` and return images
  ready to save.
- **Known PSF methods**: Inverse filters, Wiener, Richardson-Lucy, constrained,
  proximal, Krylov, and MLE-style restoration.
- **Blind methods**: Blind Richardson-Lucy, blind maximum likelihood, and
  parametric PSF estimation.
- **PSF and OTF types**: `Kernel2D`, `Kernel3D`, `Transfer2D`, `Transfer3D`,
  and `Blur2D`/`Blur3D`.
- **PSF tools**: Gaussian, motion, defocus, microscopy models, support utilities,
  and PSF/OTF conversion.
- **Preprocessing**: Edge tapering, apodization, range normalization, and NSR
  estimation.
- **Simulation**: Deterministic blur, noise, and synthetic fixture generation.
- **ndarray support**: 2D image arrays and 3D volume workflows.
- **Feature flags**: `rayon` by default; optional `f16` support.

### Installation

```bash
cargo add deconvolution
```

```toml
[dependencies]
deconvolution = "0.2.1"
```

Image loading: Add `image` when your application opens or saves image files.

```bash
cargo add image
```

Serial build: Disable default features to turn off `rayon`.

```toml
[dependencies]
deconvolution = { version = "0.2.1", default-features = false }
```

### Quick Start

Run this from the directory containing
[`before_deconvolution.png`](before_deconvolution.png). To reproduce the
image above, use the source and sample from the same checkout.
The sample uses a fixed noise-to-signal power ratio (NSR). For an image with
unknown noise, `deconvolution::wiener(&input, &psf)?` estimates the signal
and noise spectra.

```rust
use deconvolution::psf::basic::gaussian2d;
use deconvolution::spectral::{wiener_with, Wiener};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("before_deconvolution.png")?;
    let psf = gaussian2d((15, 15), 2.15)?;

    let restored = wiener_with(&input, &psf, &Wiener::new().nsr(1e-3))?;
    restored.save("after_deconvolution.png")?;

    Ok(())
}
```

### Deconvolution Methods

#### Known PSF

Start with `wiener` for a photograph. For stars and other small bright
sources, try `richardson_lucy` with 20 iterations or more. Check the dark
areas between sources as you increase the count. Noise there can sharpen
along with the stars.

LS denotes a least-squares fit. Update counts are default limits. FFT filters
can take several passes to estimate the borders.

| Method | Key parameters | Cost (defaults) | Use case | Noise model |
| --- | --- | --- | --- | --- |
| [Wiener](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.wiener.html) | `nsr` | Fit + filter | First try for a photograph or a microscopy stack | Additive |
| [Unsupervised Wiener](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.unsupervised_wiener.html) | `min_nsr`, `max_iterations` | Fit + filter | Inspect the fitted noise level or limit the gain | Additive |
| [Regularized inverse](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.regularized_inverse_filter.html) | `lambda`, `regularizer` | FFT filter | Smooth with a Laplacian penalty or a custom kernel | Additive (LS) |
| [Tikhonov inverse](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.tikhonov_inverse_filter.html) | `lambda` | FFT filter | Limit departures from the mean intensity | Additive (LS) |
| [Stabilized inverse](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.inverse_filter.html) | `stabilization_floor` | Single pass | Limit amplification where the transfer is weak | Low noise |
| [Truncated inverse](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.truncated_inverse_filter.html) | `truncation_cutoff` | Single pass | Discard frequencies the optics barely transmit | Low noise |
| [Naive inverse](https://docs.rs/deconvolution/latest/deconvolution/spectral/fn.naive_inverse_filter.html) | `padding` | Single pass | Check an invertible blur on synthetic data | Noise-free |
| [Richardson-Lucy](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.richardson_lucy.html) | `iterations`, `background` | ≤ 100 updates | Stars and other small bright sources | Poisson |
| [Damped Richardson-Lucy](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.damped_richardson_lucy.html) | `damping` | ≤ 100 updates | Suppress updates from small residuals in flat areas | Poisson |
| [Richardson-Lucy TV](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.richardson_lucy_tv.html) | `tv_weight` | ≤ 100 updates | Suppress noise within regions while preserving edges | Poisson |
| [CMLE](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.cmle.html) | `snr`, `iterations` | ≤ 100 updates | Nonnegative reconstruction from photon counts | Poisson |
| [GMLE](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.gmle.html) | `roughness`, `snr` | 20 (2D), 100 (3D) | Smooth noisy counts with Good's roughness penalty | Poisson |
| [QMLE](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.qmle.html) | `snr`, `acuity` | ≤ 10 updates | Accelerate CMLE with extrapolation | Poisson |
| [NNLS](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.nnls.html) | `noise_sigma` | ≤ 100 updates | Enforce a nonnegative result | Additive (LS) |
| [BVLS](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.bvls.html) | `lower_bound`, `upper_bound` | ≤ 100 updates | Keep samples within known bounds | Additive (LS) |
| [Landweber](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.landweber.html) | `step_size`, `positivity` | ≤ 100 updates | Control the gradient step directly | Additive (LS) |
| [Van Cittert](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.van_cittert.html) | `step_size`, `iterations` | ≤ 10 updates | Mild blur on clean data. Noise grows quickly | Additive |
| [Tikhonov-Miller](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.tikhonov_miller.html) | `lambda` | ≤ 40 updates | Penalize the Laplacian with an iterative solve | Additive (LS) |
| [ICTM](https://docs.rs/deconvolution/latest/deconvolution/iterative/fn.ictm.html) | `lambda` | ≤ 40 updates | Tikhonov-Miller with nonnegative intensities | Additive (LS) |
| [ISTA](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.ista.html) | `lambda`, `basis` | ≤ 40 updates | Sparse pixels or Haar coefficients | Additive (LS) |
| [FISTA](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.fista.html) | `lambda`, `basis` | ≤ 40 updates | Accelerate the same sparse reconstruction as ISTA | Additive (LS) |
| [MRNSD](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.mrnsd.html) | `step_size` | ≤ 40 updates | Scale each step by the current nonnegative estimate | Additive (LS) |
| [CGLS](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.cgls.html) | `iterations`, `positivity` | ≤ 40 updates | Solve by conjugate gradients without a penalty | Additive (LS) |
| [WPL](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.wpl.html) | `precondition_epsilon` | ≤ 40 updates | Compensate for uneven exposure near the frame edges | Additive (LS) |
| [HyBR](https://docs.rs/deconvolution/latest/deconvolution/optimization/fn.hybr.html) | `lambda` | Fit + ≤ 40 updates | Estimate a Tikhonov weight from the spectrum | Additive (LS) |

#### Blind Methods

| Method | Key parameters | Cost (defaults) | Use case | Noise model |
| --- | --- | --- | --- | --- |
| [Parametric](https://docs.rs/deconvolution/latest/deconvolution/blind/fn.parametric.html) | `iterations`, `image_iterations` | PSF fit + 18 RL updates | Motion, defocus or Gaussian blur of unknown size | White noise, then Poisson |
| [Blind Richardson-Lucy](https://docs.rs/deconvolution/latest/deconvolution/blind/fn.richardson_lucy.html) | `iterations`, `support_mask` | 10 rounds | Refine a measured kernel within a known support | Poisson |
| [Blind maximum likelihood](https://docs.rs/deconvolution/latest/deconvolution/blind/fn.maximum_likelihood.html) | `iterations`, `psf_constraints` | 10 rounds | Same solver as blind Richardson-Lucy | Poisson |

See [Blind Deconvolution](#blind-deconvolution) for initial guesses and PSF constraints.

### Defaults

Most solvers estimate the noise level and the light outside the frame.
If you know either, supply it explicitly. For example, a fixed NSR lets
you apply the same Wiener filter to a series of exposures with the same PSF.

`SolveReport::stop_reason` records why a run ended. `StopReason::NoiseLevel`
with zero iterations means the starting estimate already met the target.
For 8-bit images, the automatic stopping rule allows for noise hidden
by compression or denoising.

### Boundaries

Light just outside a crop can still contribute to pixels inside it.
If you know what lies outside the frame, set `boundary` explicitly.

- For `Boundary::Zero`, see the [Richardson-Lucy example](#richardson-lucy-and-regularized-rl).
- `Boundary::Periodic` matches `simulate::blur::blur` and `blur_3d`, which
  wrap around at the edges.
- `Boundary::Replicate` extends the last pixel. `Reflect` mirrors the image
  without repeating that pixel. `Symmetric` includes it twice.

With `Padding::None`, the FFT wraps around and ignores the boundary setting.

For a realistic test, blur a larger scene and take a crop afterwards.
If you generate the blur with `blur_with`, pass the same boundary to the
solver.

### Image API

The image functions for a known PSF take an `image::DynamicImage` and a `Kernel2D`.
The result has the same dimensions and pixel format as the input.
For floating-point grayscale data, see [ndarray Workflows](#ndarray-workflows).

Supported `DynamicImage` variants:

- `ImageLuma8`
- `ImageLumaA8`
- `ImageRgb8`
- `ImageRgba8`
- `ImageLuma16`
- `ImageLumaA16`
- `ImageRgb16`
- `ImageRgba16`
- `ImageRgb32F`
- `ImageRgba32F`

Configuration enums are shared across algorithm families:

- **`Boundary`**: `Zero`, `Replicate`, `Reflect`, `Symmetric`, `Periodic`
- **`Padding`**: `None`, `Same`, `Minimal`, `NextFastLen`, `Explicit2`,
  `Explicit3`
- **`ChannelMode`**: `Independent`, `LumaOnly`, `IgnoreAlpha`,
  `PremultipliedAlpha`
- **`RangePolicy`**: `PreserveInput`, `Clamp01`, `ClampNegPos1`, `Unbounded`

Use `ChannelMode::Independent` for per-channel color restoration,
`ChannelMode::LumaOnly` when the blur should primarily affect luminance, and
`RangePolicy::PreserveInput` when working in normal image sample ranges.

`LumaOnly` keeps the original chroma. `IgnoreAlpha` copies alpha unchanged.
`PremultipliedAlpha` weights colors by opacity before restoration.

`RangePolicy::PreserveInput` leaves the solver's bounds in place. `Clamp01`
uses the sample's white level, so the range is `0..=255` for `u8` and
`0.0..=1.0` for floating-point samples. `ClampNegPos1` also permits negative
values on signed data. `Unbounded` still respects the pixel format and
constraints such as nonnegativity.

### PSF and OTF API

A point-spread function (PSF) describes how a single point of light spreads
across the image. The optical transfer function (OTF) is the Fourier transform
of the PSF with its origin shifted to zero.

The PSF origin is at zero-based index `len / 2` on each axis. For example, a
`6 × 7` PSF places zero displacement at `(3, 3)`. Padding and cropping preserve
that point. Choose odd sizes when you need equal support on both sides.

Periodic blur preserves the supplied gain. To keep the image mean unchanged,
use `Kernel2D::normalized()` or `Kernel3D::normalized()` for a spatial PSF and
`Transfer2D::with_unit_dc()` or `Transfer3D::with_unit_dc()` for an OTF.
The transfer methods `normalize()` and `normalized()` divide by the sum of all
frequency samples.

Basic PSF generators:

- `delta2d`, `delta3d`
- `gaussian2d`, `gaussian3d`
- `motion_linear`
- `disk`, `pillbox`, `defocus`
- `box2d`, `box3d`
- `oriented_gaussian`

For `motion_linear` and `oriented_gaussian`, positive angles run clockwise
on screen, from the positive x-axis toward increasing row numbers.
`delta2d` and `delta3d` leave the image unchanged. `box2d` and `box3d`
average over a rectangular region.

Blind initialization helpers:

- `psf::init::uniform`
- `psf::init::gaussian_guess`
- `psf::init::motion_guess`
- `psf::init::from_support`

Support utilities:

- `normalize`, `normalize_3d`
- `center`, `center_3d`
- `pad_to`, `pad_to_3d`
- `crop_to`, `crop_to_3d`
- `flip`, `flip_3d`
- `validate`, `validate_3d`
- `support_mask`, `support_mask_3d`

Use `psf::support::support_mask` to select taps by a fraction of the peak
magnitude.

Transfer conversion utilities:

- `otf::convert::psf2otf`
- `otf::convert::psf2otf_3d`
- `otf::convert::otf2psf`
- `otf::convert::otf2psf_3d`

`Blur2D` and `Blur3D` can hold either a spatial kernel or a transfer function.

Optical and microscopy models:

- `BornWolfParams` / `born_wolf`
- `GibsonLanniParams` / `gibson_lanni`
- `VariableRiGibsonLanniParams` / `variable_ri_gibson_lanni`
- `RichardsWolfParams` / `richards_wolf`
- `lorentz2d`
- `astigmatic`
- `double_helix`
- `otf::spectra::koehler_otf`
- `otf::spectra::defocus_otf`

### Microscopy

The diffraction models in `psf::microscopy` evaluate the PSF on the
microscope's sampling grid. Set `lateral_step_um` to the pixel spacing in
the specimen plane (camera pixel pitch divided by magnification) and
`axial_step_um` to the distance between slices. All lengths are in
micrometers, including the vacuum wavelength.

```rust
use deconvolution::psf::microscopy::{gibson_lanni, GibsonLanniParams};

let psf = gibson_lanni(
    &GibsonLanniParams::new()
        .dims((41, 65, 65))
        .wavelength_um(0.52)
        .numerical_aperture(1.4)
        .immersion_index(1.515)
        .specimen_index(1.38)
        .particle_depth_um(5.0)
        .lateral_step_um(0.065)
        .axial_step_um(0.2),
)?;
```

The empirical shapes `lorentz2d`, `astigmatic` and `double_helix` use pixel units.

### Known PSF Methods

#### Spectral and inverse filters

By default, `wiener` estimates the noise and image spectrum. Set
`Wiener::nsr` to use a fixed ratio. The filters normalize the PSF to unit
sum and leave the image mean out of the penalty.

Wiener and regularized inverse filters estimate the surroundings of the
frame unless you specify a boundary. Use `Padding::None` for periodic data.
Direct inverse filters use that grid by default.

`unsupervised_wiener` uses the same fit as the default `wiener` and returns
the estimated ratio in `SolveReport::estimated_nsr`.

For a custom penalty, use `RegularizedInverseFilter::regularizer` for a 2D
kernel or `regularizer_3d` for a volume. The [custom regularizer example](examples/custom_regularizer.rs)
uses a discrete Laplacian.

Direct inversion can amplify noise wherever the optical transfer
function (OTF) is small. `naive_inverse_filter` returns
`Error::ConvergenceFailure` if it encounters a frequency it cannot invert.

- `naive_inverse_filter`
- `inverse_filter`
- `truncated_inverse_filter`
- `regularized_inverse_filter`
- `tikhonov_inverse_filter`
- `wiener`
- `unsupervised_wiener`

Configuration types:

- `InverseFilter`
- `RegularizedInverseFilter`
- `TikhonovInverseFilter`
- `Wiener`
- `UnsupervisedWiener`

Custom configs: Use `_with` variants.

#### Richardson-Lucy and regularized RL

Richardson-Lucy starts with an exposure-corrected backprojection and
estimates the light outside the frame. Set `boundary` to match a known
surround, such as `Boundary::Zero` for a black background or
`Boundary::Periodic` for the default simulated blur. Use `initial_estimate`
to choose a different starting point.

The default stops at the estimated noise level or after 100 iterations.
Setting `iterations(n)` disables automatic noise stopping. Use `background`
for a known additive signal and `readout_noise` for readout variance.
The known-PSF Poisson solvers require nonnegative PSFs and treat negative
observations as zero.

The PSF must have a positive sum. The other starting estimates are
`InitialEstimate::Observed` and `InitialEstimate::Flat`.

- `richardson_lucy`
- `damped_richardson_lucy`
- `richardson_lucy_tv`

Configuration types:

- `RichardsonLucy`
- `RichardsonLucyTv`

Here `input` and `psf` have the same types as in
[Quick Start](#quick-start).

```rust
use deconvolution::Boundary;
use deconvolution::iterative::{richardson_lucy_with, RichardsonLucy};

let config = RichardsonLucy::new().boundary(Boundary::Zero).iterations(20);
let (restored, report) = richardson_lucy_with(&input, &psf, &config)?;
```

- `background(value)` accounts for a constant offset and removes it from the result.
- `readout_noise(variance)` takes the readout variance in squared sample units.
- `damping(Some(0.1))` ignores differences smaller than 10% of the prediction.
- `weights(mask)` sets per-pixel update weights. A zero keeps the clipped,
  background-subtracted observation. Volumes reuse the mask on every slice.
- `accelerate(true)` enables Biggs-Andrews extrapolation. Check the result
  after fewer iterations as noise can also build up faster.

#### Iterative least-squares methods

The least-squares solvers below accept `boundary` and `noise_sigma` in
their configurations. By default they estimate the surrounding scene and
stop when the residual reaches the level predicted by the noise model.
Setting `iterations(n)` disables automatic noise stopping. A supplied noise
level, in sample units, or a relative update tolerance can still stop a run
early. A starting estimate that meets the noise target takes zero updates.

`noise_sigma(Some(s))` sets the noise standard deviation in sample units.
`noise_sigma(None)` disables the noise test.

Landweber, NNLS and BVLS allow 100 updates by default. The other methods
allow 40, except Van Cittert, which uses replicated borders, the measured
noise level and a limit of 10 because it can strongly amplify noise.
Tikhonov-Miller and ICTM use conjugate gradients with a squared Laplacian
penalty. Setting their step size selects fixed-step gradient descent.

- `landweber`
- `van_cittert`
- `tikhonov_miller`
- `ictm`

Configuration types:

- `Landweber`
- `VanCittert`
- `TikhonovMiller`
- `Ictm`

#### Constrained solvers

NNLS enforces nonnegative samples. BVLS also limits integer images to
their white level by default. Floating-point data has no default upper bound.

- `nnls`
- `bvls`

Configuration types:

- `Nnls`
- `Bvls`

#### Sparse and proximal methods

ISTA and FISTA use a default sparsity weight of `0.1 / 255` times the
integer white level or the peak magnitude of floating-point samples. In
the Haar basis, an unpaired sample remains an average along its axis.

`SparseBasis::Pixel` penalizes individual pixels. `SparseBasis::Haar`
penalizes detail coefficients.

- `ista`
- `fista`

Configuration and model types:

- `Ista`
- `Fista`
- `SparseBasis`

#### Krylov and advanced iterative methods

MRNSD and WPL require nonnegative PSFs. HyBR fits a Tikhonov weight
to the spectrum and reports it in `SolveReport::estimated_nsr`. Use
`lambda` to supply the weight or `automatic_lambda` to restore the default.

- `mrnsd`
- `cgls`
- `wpl`
- `hybr`

Configuration types:

- `Mrnsd`
- `Cgls`
- `Wpl`
- `Hybr`

#### Maximum-likelihood family

These solvers share the Richardson-Lucy observation model. An explicit
`snr` sets the peak signal-to-noise ratio.

- `cmle` runs classical expectation maximization.
- `gmle` penalizes Good's roughness. It defaults to 20 iterations for images
  and 100 for volumes, without a noise stop.
- `qmle` accelerates the classical updates using Biggs-Andrews extrapolation.

For `cmle` and `qmle`, setting both `snr` and `iterations` uses the count as an
upper limit. An explicit relative update tolerance can stop any solver early.

`Gmle` uses the SNR to scale its roughness penalty.

Configuration types:

- `Cmle`
- `Gmle`
- `Qmle`

### Blind Deconvolution

Prefer `blind::parametric` when you know the blur family. It fits a PSF from
the image spectrum, then restores the image once. To choose your own restoration
method, call `blind::estimate_parametric_psf` on an `Array2<f32>` for the model,
kernel and estimated noise level.

`ParametricEstimate` also includes a `BlindReport`. For motion blur, supply
a rough length and angle. Repeating textures such as fences can mislead the fit.

By default, each refinement takes up to 24 iterations. The final restoration
uses Richardson-Lucy (RL) with the fitted PSF. To try this on the
sample photo, use `input` from [Quick Start](#quick-start) and give the
solver a rough guess for the Gaussian width.

```rust
use deconvolution::blind::{parametric, ParametricPsf};

let gray = image::DynamicImage::ImageLuma8(input.to_luma8());
let start = ParametricPsf::Gaussian { sigma: 1.5 };
let output = parametric(&gray, start, (15, 15))?;
```

The dimensions specify the kernel's support in `(height, width)` order.

`blind::richardson_lucy` and `blind::maximum_likelihood` share a free-form
Poisson solver. Both default to ten alternating updates. Start with a close
estimate of the kernel. A uniform guess can make the image worse even after a
few iterations. Image entry points accept 8-bit and 16-bit grayscale with
optional alpha.

Each round updates the PSF five times and the image once. Keep the support
small and use `PsfConstraint::SupportMask` to exclude taps you know are zero.
The default constraints are `Nonnegative` and `NormalizeSum`.

Configuration and output types:

- `BlindRichardsonLucy`
- `BlindMaximumLikelihood`
- `BlindParametric`
- `BlindOutput<I>`
- `BlindReport`
- `ParametricPsf`
- `ParametricEstimate`
- `PsfConstraint`

PSF constraints:

- `Nonnegative`
- `NormalizeSum`
- `SupportMask(...)`

Parametric PSF families:

- `Gaussian { sigma }`
- `MotionLinear { length, angle_deg }`
- `Defocus { radius }`
- `OrientedGaussian { sigma_major, sigma_minor, angle_deg }`

### ndarray Workflows

The array solvers accept `f32` and `f64`, plus `half::f16` with the optional
`f16` feature. Use the same sample type for the data and PSF. Restored arrays
keep that type and shape. Inputs and results have at most `f32` precision.
Use a suffix such as `1.0_f32` in array literals to select single precision.

Tiny `f64` samples, such as the tails of a Gaussian PSF, can round to zero.
If a nonzero sample rounds to zero and no value in that array rounds to a
normal `f32`, the solver returns `Error::NonFiniteInput`. Non-finite samples
and overflow return the same error.

Use `nd::known_psf` for images in `(height, width)` order and `nd::microscopy`
for volumes in `(depth, height, width)` order. Both modules provide the same
methods and an explicit `_with` variant for each.

- `wiener`, `unsupervised_wiener`
- `regularized_inverse_filter`, `tikhonov_inverse_filter`
- `richardson_lucy`, `damped_richardson_lucy`, `richardson_lucy_tv`
- `cmle`, `gmle`, `qmle`
- `landweber`, `van_cittert`, `tikhonov_miller`, `ictm`
- `nnls`, `bvls`, `ista`, `fista`
- `mrnsd`, `cgls`, `wpl`, `hybr`

Start with `nd::microscopy::wiener` for a general restoration or `cmle` for
nonnegative photon counts. The [microscopy example](examples/microscopy_volume.rs)
simulates a stack with a Gibson-Lanni PSF and restores it with `qmle_with`.

A one-slice volume uses image defaults. Use the correct array rank for
explicit padding and custom regularizers even with one slice.

For blind restoration of a 2D array, use `nd::blind::richardson_lucy` or
`nd::blind::maximum_likelihood`. The estimated PSF has `f32` taps.

#### Volume Defaults and Memory Use

The image defaults can smooth away small objects in a stack. These weights
apply when you leave the corresponding parameter unset.

| Parameter | 2D image | 3D volume |
| --- | ---: | ---: |
| `RichardsonLucyTv::tv_weight` | 0.01 | 0.0003 |
| `Gmle::roughness` | 1.0 | 0.1 |
| `RegularizedInverseFilter::lambda` (Laplacian) | 0.1 | 0.001 |
| `TikhonovInverseFilter::lambda` | 0.1 | 0.003 |

For a clean stack with a measured PSF, try a higher `iterations` setting if
automatic stopping leaves faint structures blurred. A poor PSF can make
the result worse as the count increases.

A 64 × 256 × 256 `f32` stack occupies 16 MiB. In a test with a 31 × 31 × 31
Gaussian PSF, Richardson-Lucy used about 476 MiB at peak. The solvers tested
used roughly 28 to 45 times the input size. The ratio depends on the PSF
and the solver.

When the PSF is nearly as large as the volume, estimating the borders
can dominate the run time. If the PSF has faint tails, `psf::support::crop_to_3d`
can trim them. Check how much of the PSF's total intensity the crop removes.
If you know the surroundings, set `boundary` to skip the estimate.

### Preprocessing

Preprocessing utilities help reduce ringing and prepare numerical inputs.

- `preprocess::apodize`
- `preprocess::apodize::window_edges`
- `preprocess::edgetaper`
- `preprocess::estimate_noise_sigma`
- `preprocess::estimate_nsr`
- `preprocess::normalize_range`

Use `edgetaper` or apodization with `Padding::None` if differences between
opposite edges cause ringing. The default `wiener` already estimates the
borders, and tapering first can make the result worse.

`preprocess::estimate_noise_sigma` measures the standard deviation of additive
noise. `preprocess::estimate_nsr` estimates the noise-to-signal power ratio.
Use `preprocess::normalize_range` to clip samples to a chosen range.

### Simulation and Fixtures

Deterministic: Same input and seed produce the same simulated output.

Fixtures: Synthetic images and volumes for tests, examples, and benchmarks.

Spatial blur defaults to periodic boundaries. Use `blur_with` or
`blur_3d_with` to choose a different `Boundary`.

With an OTF, use `blur_otf` or `blur_otf_3d`. `simulate::blur::degrade`
combines blur and noise.

- `simulate::blur::blur`
- `simulate::blur::blur_with`
- `simulate::blur::blur_otf`
- `simulate::blur::blur_3d`
- `simulate::blur::blur_3d_with`
- `simulate::blur::blur_otf_3d`
- `simulate::blur::degrade`

Noise models:

- `simulate::noise::add_gaussian_noise`
- `simulate::noise::add_poisson_noise`
- `simulate::noise::add_readout_noise`

Synthetic fixtures:

- `simulate::phantom::checkerboard_2d`
- `simulate::phantom::gaussian_blob_2d`
- `simulate::phantom::rgb_edges_2d`
- `simulate::phantom::phantom_3d`

### Optional rayon Integration

`rayon` is enabled by default. The optional `f16` feature adds `half::f16`
input and output support for both 2D and 3D array solvers.

`rayon` enables parallel convolutions and FFTs.

```toml
[features]
default = ["rayon"]
rayon = ["dep:rayon", "ndarray/rayon", "image/rayon"]
f16 = ["dep:half"]
```

Disable default features for serial builds:

```bash
cargo test --no-default-features
```

### Example Programs

Image-facing workflows:

```bash
cargo run --example wiener -- input.png output.png
cargo run --example richardson_lucy
cargo run --example blind_motion
cargo run --example edgetaper
cargo run --example custom_regularizer
```

The Wiener example takes input and output filenames. Run it without arguments
for a synthetic image. For files, it uses the [Quick Start](#quick-start) PSF
and estimates the noise level. Adjust the PSF to match your image.

Volume workflow:

```bash
cargo run --example microscopy_volume
```

### Benchmarks and Development

Benchmarks: Criterion benchmark families.

- `spectral`
- `rl`
- `blind`
- `volume`

```bash
cargo bench --no-run
cargo bench --bench spectral
cargo bench --bench rl
cargo bench --bench blind
cargo bench --bench volume
```

Checks:

```bash
cargo fmt --all -- --check
cargo clippy --all-features --all-targets -- -D warnings
cargo check --all-features
cargo test --all-features
cargo test --doc --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps
cargo package --allow-dirty
```

### Limitations and Scope

- Known-PSF image-facing algorithms support u8/u16 Gray, GrayAlpha, Rgb, and Rgba
  `DynamicImage` variants, plus 32-bit float Rgb and Rgba images.
- Blind image-facing algorithms support u8/u16 Gray and GrayAlpha
  `DynamicImage` variants.
- Blind restoration supports 2D images only. All volume solvers require a
  known PSF.
- The direct inverse filters `naive_inverse_filter`, `inverse_filter`, and
  `truncated_inverse_filter` accept only `DynamicImage` inputs.
- Each solver uses one PSF across the frame. If the blur changes with
  position, restore overlapping regions with a local PSF for each.

## License

deconvolution is licensed under the [MIT License](LICENSE), copyright (c) 2026 pbkx.
