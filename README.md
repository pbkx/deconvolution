# deconvolution

[![crates.io](https://img.shields.io/crates/v/deconvolution.svg)](https://crates.io/crates/deconvolution) [![docs.rs](https://docs.rs/deconvolution/badge.svg)](https://docs.rs/deconvolution) [![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

| Original | Deconvolved |
| --- | --- |
| <img src="before_deconvolution.png" alt="Before deconvolution" width="400"> | <img src="after_deconvolution.png" alt="After deconvolution" width="400"> |

_Before (left) is the motion-blurred sample; after (right) is restored using `wiener_with`._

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

```rust
use deconvolution::psf::basic::gaussian2d;
use deconvolution::spectral::{wiener_with, Wiener};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("before_deconvolution.png")?;
    let psf = gaussian2d((15, 15), 2.15)?;

    let restored = wiener_with(&input, &psf, &Wiener::new().nsr(2.5e-4))?;
    restored.save("after_deconvolution.png")?;

    Ok(())
}
```

### Image API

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

### PSF and OTF API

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

Transfer conversion utilities:

- `otf::convert::psf2otf`
- `otf::convert::psf2otf_3d`
- `otf::convert::otf2psf`
- `otf::convert::otf2psf_3d`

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

### Known PSF Methods

#### Spectral and inverse filters

By default, `wiener` estimates the noise and image spectrum. Set
`Wiener::nsr` to use a fixed ratio. The filters normalize the PSF to unit
sum and leave the image mean out of the penalty.

Wiener and regularized inverse filters estimate the surroundings of the
frame unless you specify a boundary. Use `Padding::None` for periodic data.
Direct inverse filters use that grid by default.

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

- `richardson_lucy`
- `damped_richardson_lucy`
- `richardson_lucy_tv`

Configuration types:

- `RichardsonLucy`
- `RichardsonLucyTv`

#### Iterative least-squares methods

The least-squares solvers below accept `boundary` and `noise_sigma` in
their configurations. By default they estimate the surrounding scene and
stop when the residual reaches the level predicted by the noise model.
Setting `iterations(n)` disables automatic noise stopping. A supplied noise
level, in sample units, or a relative update tolerance can still stop a run
early. A starting estimate that meets the noise target takes zero updates.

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

Configuration types:

- `Cmle`
- `Gmle`
- `Qmle`

### Blind Deconvolution

Prefer `blind::parametric` when you know the blur family. It fits a PSF from
the image spectrum, then restores the image once. To choose your own restoration
method, call `blind::estimate_parametric_psf` on an `Array2<f32>` for the model,
kernel and estimated noise level.

`blind::richardson_lucy` and `blind::maximum_likelihood` share a free-form
Poisson solver. Both default to ten alternating updates. Start with a close
estimate of the kernel. A uniform guess can make the image worse even after a
few iterations. Image entry points accept 8-bit and 16-bit grayscale with
optional alpha.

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

A one-slice volume uses image defaults. Use the correct array rank for
explicit padding and custom regularizers even with one slice.

For blind restoration of a 2D array, use `nd::blind::richardson_lucy` or
`nd::blind::maximum_likelihood`. The estimated PSF has `f32` taps.

### Preprocessing

Preprocessing utilities help reduce ringing and prepare numerical inputs.

- `preprocess::apodize`
- `preprocess::apodize::window_edges`
- `preprocess::edgetaper`
- `preprocess::estimate_noise_sigma`
- `preprocess::estimate_nsr`
- `preprocess::normalize_range`

Use `edgetaper` or apodization before frequency-domain deconvolution when
strong edge discontinuities create ringing artifacts.

### Simulation and Fixtures

Deterministic: Same input and seed produce the same simulated output.

Fixtures: Synthetic images and volumes for tests, examples, and benchmarks.

Spatial blur defaults to periodic boundaries. Use `blur_with` or
`blur_3d_with` to choose a different `Boundary`.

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

## License

deconvolution is licensed under the [MIT License](LICENSE), copyright (c) 2026 pbkx.
