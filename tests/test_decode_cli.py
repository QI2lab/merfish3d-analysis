"""Decode command inputs and simulation sampling presets."""

import numpy as np
import pytest
from typer.testing import CliRunner

from ist3d.cli.decode import app
from ist3d.cli.statphysbio_simulation.decode import app as simulation


@pytest.mark.unit
@pytest.mark.parametrize(
    "options, message",
    [
        (["--decoder", "cosid", "--magnitude-threshold", "1", "2"], "CoSiD"),
        (["--decoder", "cosid", "--optimization-exclusions-file", "list"], "iterative"),
        (["--optimization-exclusions-file", "absent"], "Could not read"),
        (["--optimization-exclusions-file", "unknown"], "case-sensitive"),
    ],
)
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_invalid_fit_inputs(image_datastore, options, message):
    """Report incompatible thresholds and codeword exclusions before fitting.

    Parameters
    ----------
    image_datastore : istDatastore
        Six-bit acquisition with known targets.
    options : list of str
        Mutually incompatible or unavailable inputs.
    message : str
        Relevant part of the diagnostic for the user.
    """
    root = image_datastore.datastore_path
    (root / "unknown").write_text("a\n")
    result = CliRunner().invoke(app, [str(root), *options])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("method", ["iterative", "cosid"])
def test_simulation_recovers_dim_emitters_at_coarse_sampling(image_datastore, method):
    """Decode a dim emitter at 1.5 µm using the simulation thresholds.

    Parameters
    ----------
    image_datastore : istDatastore
        Registered field with a six-bit codebook.
    method : str
        Simulation normalization method.
    """
    ds = image_datastore
    ds.voxel_size_zyx_um = [1.5, 0.1, 0.1]
    ds.microscope_type = "2D"
    shape = (2, 24, 24)
    field = np.zeros(shape, dtype=np.uint16)
    field[1, 10:13, 7:10] = 20
    ds.save_local_corrected_image(field, tile=0, round=0)
    ds.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=0)
    for r in ds.round_ids[1:]:
        ds.save_local_round_transform_zyx_um(np.eye(4), tile=0, round=r)
    for bit, on in enumerate(ds.codebook.iloc[0, 1:]):
        ds.save_local_corrected_image(field * on, tile=0, bit=bit)
        ds.save_local_feature_predictor_image(
            np.ones(shape, np.float32), tile=0, bit=bit
        )
    # Four active readouts at 0.2 each have magnitude 0.4.
    scale = np.full(6, 100.0)
    offset = np.ones(6) if method == "cosid" else np.zeros(6)
    ds.save_decode_normalization_vectors(None, method, scale, offset)
    args = [str(ds.datastore_path), "--decoder", method, "--skip-optimization"]
    if method == "iterative":
        ds.save_decode_normalization_vectors(None, "global", scale, offset)
        args.extend(["--lowpass-sigma", "0", "0", "0"])
    result = CliRunner().invoke(simulation, args)
    assert result.exit_code == 0, result.output or result.exception
    calls = ds.load_global_filtered_decoded_spots()
    assert calls.gene_id.tolist() == ["A"]
    np.testing.assert_allclose(calls[["z", "y", "x"]], [[1, 11, 8]])
