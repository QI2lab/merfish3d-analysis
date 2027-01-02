"""Bead-image calibration through the package's OME-TIFF reader."""

import numpy as np
import pandas as pd
import pytest
from tifffile import imwrite

from ist3d.utils.chromatic import load_bead_channel_stack


@pytest.mark.unit
@pytest.mark.parametrize("axes", ["CZYX", "ZCYX"])
@pytest.mark.parametrize("unit, multiplier", [("µm", 1), ("nm", 1000)])
def test_bead_stack_preserves_ome_pixels_channel_order_and_units(
    tmp_path, axes, unit, multiplier
):
    """Preserve OME bead-stack pixels, channel order, and calibration units.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    axes : str
        Axis order recorded in the OME-TIFF.
    unit : str
        OME physical-length unit.
    multiplier : int
        Conversion factor from micrometers to the recorded unit.
    """
    stack = np.arange(3 * 5 * 8 * 9, dtype=np.uint16).reshape(3, 5, 8, 9)
    pixels = stack if axes == "CZYX" else stack.transpose(1, 0, 2, 3)
    path = tmp_path / "beads.ome.tiff"
    names = ["01", "02", "reference"]
    wavelengths = np.array([0.52, 0.59, 0.67])
    imwrite(
        path,
        pixels,
        kind="ome",
        photometric="minisblack",
        metadata={
            "axes": axes,
            "PhysicalSizeZ": 0.315 * multiplier,
            "PhysicalSizeZUnit": unit,
            "PhysicalSizeY": 0.081 * multiplier,
            "PhysicalSizeYUnit": unit,
            "PhysicalSizeX": 0.081 * multiplier,
            "PhysicalSizeXUnit": unit,
            "Channel": {
                "Name": names,
                "EmissionWavelength": (wavelengths * multiplier).tolist(),
                "EmissionWavelengthUnit": [unit] * 3,
            },
        },
    )

    observed, metadata = load_bead_channel_stack(path)
    np.testing.assert_array_equal(observed, stack)
    np.testing.assert_allclose(metadata["voxel_size_zyx_um"], [0.315, 0.081, 0.081])
    np.testing.assert_allclose(metadata["wavelengths_um"], wavelengths)
    assert metadata["channel_names"] == names


@pytest.mark.unit
def test_bead_stack_accepts_explicit_calibration_for_plain_tiff(tmp_path):
    """Accept explicit bead-stack calibration for plain TIFF.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    stack = np.arange(2 * 5 * 8 * 9, dtype=np.uint16).reshape(2, 5, 8, 9)
    path = tmp_path / "beads.tiff"
    imwrite(
        path, stack, kind="shaped", photometric="minisblack", metadata={"axes": "CZYX"}
    )

    observed, metadata = load_bead_channel_stack(
        path, voxel_size_zyx_um=(0.315, 0.081, 0.081), wavelengths_um=(0.52, 0.67)
    )
    np.testing.assert_array_equal(observed, stack)
    np.testing.assert_allclose(metadata["voxel_size_zyx_um"], [0.315, 0.081, 0.081])
    np.testing.assert_allclose(metadata["wavelengths_um"], [0.52, 0.67])


@pytest.mark.integration
@pytest.mark.gpu
def test_calibrate_shifted_beads_on_a_registered_grid(tmp_path, image_datastore):
    """Estimate and persist a moving-to-reference shift from a two-color stack.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Bead images and calibration output directory.
    image_datastore : istDatastore
        Acquisition with two readout wavelengths.
    """
    import json

    from scipy.ndimage import gaussian_filter
    from typer.testing import CliRunner

    from ist3d import istDatastore
    from ist3d.cli.chromatic_calibration import app

    spacing = np.array([0.25, 0.1, 0.1])
    image = np.zeros((15, 96, 96), np.float32)
    for i, y in enumerate(range(15, 90, 20)):
        for j, x in enumerate(range(15, 90, 20)):
            image[4 + 2 * ((i + j) % 4), y, x] = 100_000
    reference = gaussian_filter(image, (1.4, 1, 1))
    moving = np.roll(reference, (2, -2), axis=(1, 2))
    beads = tmp_path / "beads.tif"
    output = tmp_path / "calibration.json"
    imwrite(beads, np.stack([reference, moving]), photometric="minisblack")
    result = CliRunner().invoke(
        app,
        [
            str(beads),
            "--axes",
            "CZYX",
            "--output",
            str(output),
            "--datastore",
            str(image_datastore.datastore_path),
            "--voxel-size-zyx",
            *map(str, spacing),
            "--wavelengths-um",
            "0.58",
            "--wavelengths-um",
            "0.67",
            "--psf-nx",
            "21",
            "--min-intensity-quantile",
            "0",
            "--max-beads",
            "16",
            "--save-intermediates",
        ],
    )
    assert result.exit_code == 0, result.output or result.exception
    registered = istDatastore(image_datastore.datastore_path)
    fitted = registered.load_chromatic_affine_transforms_zyx_um()
    assert fitted["channels"] == json.loads(output.read_text())["channels"]
    channel = fitted["channels"]["channel001"]
    assert channel["diagnostics"]["used_beads"] >= 4
    shift = np.asarray(channel["affine_zyx_um"])[:3, 3]
    np.testing.assert_allclose(shift, [0, -0.2, 0.2], atol=0.08)


@pytest.mark.unit
def test_bead_pairs_require_mutual_support():
    """Reject ambiguous and distant matches and keep unsupported channels unchanged."""
    from ist3d.utils.chromatic import estimate_chromatic_affines

    xyz = ["z", "y", "x"]
    ref = pd.DataFrame(
        [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2]], columns=xyz
    )
    shifted = ref.add([0.1, 0.2, 0.0])
    shifted.loc[5] = [0.3, 0.3, 0.3]
    shifted.loc[6] = [9, 9, 9]
    calibrated = estimate_chromatic_affines(
        [shifted, ref, ref.iloc[:0], ref.iloc[:2]],
        voxel_size_zyx_um=(1, 1, 1),
        wavelengths_um=(0.6, 0.52, 0.67, 0.7),
    )
    assert calibrated["reference_channel_index"] == 1
    channels = calibrated["channels"]
    assert channels["channel000"]["diagnostics"]["used_beads"] == 5
    expected = np.eye(4)
    expected[:3, 3] = [-0.1, -0.2, 0.0]
    np.testing.assert_allclose(
        channels["channel000"]["affine_zyx_um"], expected, atol=1e-6
    )
    for key in ["channel002", "channel003"]:
        assert channels[key]["status"] == "identity_fallback"
        np.testing.assert_array_equal(channels[key]["affine_zyx_um"], np.eye(4))


@pytest.mark.unit
@pytest.mark.parametrize(
    "options, message",
    [
        ({"patch_radius_xy": 0}, "support"),
        ({"min_pairs": 2}, "sample"),
        ({"ransac_max_iterations": 1}, "iteration limits"),
        ({"scale_regularization": -1}, "penalties"),
    ],
)
def test_chromatic_fit_limits(options, message):
    """Require positive centroid support and enough pairs to fit a transform.

    Parameters
    ----------
    options : dict
        Invalid centroid or consensus settings.
    message : str
        Constraint that prevents calibration.
    """
    from ist3d.utils.chromatic import ChromaticAffineEstimationConfig

    with pytest.raises(ValueError, match=message):
        ChromaticAffineEstimationConfig(**options)


@pytest.mark.unit
def test_bead_plane_axes_and_channel_metadata(tmp_path):
    """Normalize a single-timepoint CYX stack and check channel metadata.

    Parameters
    ----------
    tmp_path : Path
        Directory for a multichannel TIFF lacking calibration metadata.
    """
    path = tmp_path / "planes.tif"
    planes = np.arange(2 * 8 * 9, dtype=np.uint16).reshape(1, 2, 8, 9)
    imwrite(
        path, planes, kind="shaped", photometric="minisblack", metadata={"axes": "TCYX"}
    )
    channels = (0.52, 0.67)
    stack, metadata = load_bead_channel_stack(path, wavelengths_um=channels)
    np.testing.assert_array_equal(stack, planes.transpose(1, 0, 2, 3))
    assert metadata["channel_names"] == ["channel000", "channel001"]
    for arguments, reason in [
        ({}, "wavelengths are required"),
        ({"wavelengths_um": [0.52]}, "Expected 2 wavelengths"),
        ({"voxel_size_zyx_um": (1, 1)}, "three values"),
        ({"channel_axis": "CYX"}, "dimensions"),
        ({"channel_axis": "CTYX"}, "non-singleton"),
        ({"channel_axis": "TZYX"}, "channel axis"),
        ({"channel_axis": "TCZX"}, "Y and X"),
    ]:
        with pytest.raises(ValueError, match=reason):
            load_bead_channel_stack(path, **arguments)


@pytest.mark.unit
def test_bead_affine_rejects_outlying_pair():
    """Fit a translation after removing one spurious localization."""
    from ist3d.utils.chromatic import fit_affine_source_to_reference

    source = np.indices((3, 3, 3)).reshape(3, -1).T
    target = source + np.array([0.2, 0.1, -0.2])
    target[13, 0] += 2
    affine, diagnostics = fit_affine_source_to_reference(
        source, target, outlier_threshold_um=0.25
    )
    assert diagnostics["used_beads"] == 26
    np.testing.assert_allclose(affine[:3, 3], [0.2, 0.1, -0.2])


@pytest.mark.unit
@pytest.mark.gpu
def test_shared_lateral_psf():
    """Deconvolve two single-plane channels with one normalized PSF."""
    from scipy.ndimage import convolve

    from ist3d.utils.chromatic import deconvolve_channels, generate_channel_psfs

    stack = np.zeros((2, 1, 64, 64), np.float32)
    stack[0, 0, 12, 20] = 1000
    stack[1, 0, 31, 42] = 2000
    psf = generate_channel_psfs(
        num_z=1, voxel_size_zyx_um=(0.3, 0.1, 0.1), wavelengths_um=[0.52], psf_nx=15
    )
    measured = convolve(stack + 4, psf[0][None])
    output = deconvolve_channels(measured, psf, crop_yx=64)
    assert output.shape == stack.shape
    for observed, source in zip(output, stack, strict=True):
        assert observed.argmax() == source.argmax()
    with pytest.raises(ValueError, match="one shared PSF"):
        deconvolve_channels(stack, [])
    with pytest.raises(ValueError, match="three values"):
        generate_channel_psfs(
            num_z=1, voxel_size_zyx_um=(0.1, 0.1), wavelengths_um=[0.52]
        )


@pytest.mark.unit
@pytest.mark.gpu
def test_bead_detection_without_signal():
    """Return no bead localizations from a dark camera field."""
    from ist3d.utils.chromatic import detect_bead_centroids

    spots = detect_bead_centroids(np.zeros((5, 64, 64), dtype=np.float32))
    assert spots.empty
