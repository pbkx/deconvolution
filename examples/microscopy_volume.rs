use deconvolution::Boundary;
use deconvolution::nd::microscopy::qmle_with;
use deconvolution::optimization::Qmle;
use deconvolution::psf::microscopy::{GibsonLanniParams, gibson_lanni};
use deconvolution::simulate::blur::blur_3d_with;
use deconvolution::simulate::phantom::phantom_3d;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let sharp = phantom_3d((16, 48, 48))?;
    let psf = gibson_lanni(
        &GibsonLanniParams::new()
            .dims((15, 15, 15))
            .wavelength_um(0.52)
            .numerical_aperture(1.2)
            .immersion_index(1.33)
            .specimen_index(1.33)
            .lateral_step_um(0.1)
            .axial_step_um(0.25),
    )?;

    // The phantom is surrounded by empty space on all three axes.
    let boundary = Boundary::Zero;
    let blurred = blur_3d_with(&sharp, &psf, boundary)?;
    let (restored, report) = qmle_with(
        &blurred,
        psf.as_array(),
        &Qmle::new().iterations(9).snr(60.0).boundary(boundary),
    )?;

    println!(
        "microscopy volume output: {}x{}x{}, iterations={}",
        restored.dim().2,
        restored.dim().1,
        restored.dim().0,
        report.iterations
    );
    Ok(())
}
