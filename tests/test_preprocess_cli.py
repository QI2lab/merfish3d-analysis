from pathlib import Path

import numpy as np
import pytest
import typer
from typer.testing import CliRunner

from ist3d import istDatastore
from ist3d.cli.qi2lab_microscopes import preprocess


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
def test_fiducial_decon_only_predicts_on_corrected_readouts(
    cuda, single_round_acquisition
):
    """Restrict deconvolution to the fiducial and fuse its restored image.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    single_round_acquisition : istDatastore
        Calibrated fiducial and barcode images on the same grid.
    """
    store = single_round_acquisition
    result = CliRunner().invoke(
        preprocess.app, [str(store.datastore_path), "--fiducial-decon-only"]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    store = istDatastore(store.datastore_path)
    restored = store.load_local_deconvolved_image(0, round=0, return_future=False)
    product = store.load_global_fused_image(return_future=False)
    assert product is not None
    np.testing.assert_array_equal(product[0], restored)
    assert store.local_image_path(0, "decon_data", bit=0) is None
    metadata = store.load_local_image_metadata(
        0, bit=0, image_name="feature_predictor_data"
    )
    assert metadata["source_image"] == "corrected_data"

    # Both fiducial sources now exist. Re-fuse from the original acquisition.
    result = CliRunner().invoke(
        preprocess.app,
        [str(store.datastore_path), "--global-fusion-only", "--no-decon"],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    corrected = store.load_local_corrected_image(0, round=0, return_future=False)
    assert isinstance(corrected, np.ndarray) and isinstance(restored, np.ndarray)
    assert not np.array_equal(corrected, restored)
    product = store.load_global_fused_image(return_future=False)
    assert product is not None
    np.testing.assert_array_equal(product[0], corrected)


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
@pytest.mark.parametrize(
    "mode",
    [
        "--global-registration-only",
        "--global-fusion-only",
        "--fiducial-registration-only",
    ],
)
def test_fiducial_modes_leave_readouts_unprocessed(single_round_acquisition, mode):
    """Fuse corrected fiducials and fit a local transform only when requested.

    Parameters
    ----------
    single_round_acquisition : istDatastore
        Corrected fiducial and barcode without prior registration.
    mode : str
        Registration or fusion option passed to the command.
    """
    store = single_round_acquisition
    result = CliRunner().invoke(
        preprocess.app, [str(store.datastore_path), mode, "--no-decon"]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    store = istDatastore(store.datastore_path)
    local = store.load_local_round_transform_zyx_um(0, 0)
    if mode == "--fiducial-registration-only":
        np.testing.assert_array_equal(local, np.eye(4))
    else:
        assert local is None
    assert not store.datastore_state["LocalRegistered"]
    assert store.load_local_feature_predictor_image(0, 0) is None
    product = store.load_global_fused_image(return_future=False)
    assert product is not None
    np.testing.assert_array_equal(
        product[0], store.load_local_corrected_image(0, round=0, return_future=False)
    )


@pytest.mark.integration
def test_global_fusion_only_reuses_stored_tile_transforms(image_datastore):
    """Global fusion only reuses stored tile transforms.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [1, 1, 1]
    expected = []
    for tile, (stage, correction, bead, intensity) in enumerate(
        [
            ([10, 20, 30], [0, 0, 0], [2, 6, 4], 10000),
            ([10, 20, 43], [0, 2, 4], [2, 8, 13], 20000),
        ]
    ):
        image = np.zeros((5, 14, 18), dtype=np.uint16)
        z, y, x = bead
        image[z - 1 : z + 2, y - 1 : y + 2, x - 1 : x + 2] = intensity
        affine = np.eye(4)
        affine[:3, 3] = correction
        datastore.save_local_stage_position_zyx_um(stage, np.eye(4), tile=tile, round=0)
        datastore.save_global_coord_xforms_um(affine, stage, [1, 1, 1], tile=tile)
        datastore.save_local_corrected_image(image, tile=tile, round=0)
        expected.append(
            (affine, stage, np.add(np.add(stage, correction), bead), intensity)
        )

    result = CliRunner().invoke(
        preprocess.app, [str(datastore.datastore_path), "--global-fusion-only"]
    )
    assert result.exit_code == 0, (result.output, result.exception)

    reopened = istDatastore(datastore.datastore_path)
    product = reopened.load_global_fused_image(return_future=False)
    projection = reopened.load_global_fiducial_projection(False)
    assert product is not None and projection is not None
    fused, attrs = product
    assert isinstance(fused, np.ndarray)
    np.testing.assert_array_equal(attrs["affine_zyx_um"], np.eye(4))
    np.testing.assert_array_equal(attrs["spacing_zyx_um"], [1, 1, 1])
    np.testing.assert_array_equal(projection[0], fused.max(axis=0))
    for tile, (expected_affine, stage, bead_world, intensity) in enumerate(expected):
        stored_affine, stored_origin, stored_spacing = (
            reopened.load_global_coord_xforms_um(tile)
        )
        np.testing.assert_array_equal(stored_affine, expected_affine)
        np.testing.assert_array_equal(stored_origin, stage)
        np.testing.assert_array_equal(stored_spacing, [1, 1, 1])
        bead_index = np.rint(
            (bead_world - attrs["origin_zyx_um"]) / attrs["spacing_zyx_um"]
        ).astype(int)
        assert fused[tuple(bead_index)] == intensity


@pytest.mark.unit
@pytest.mark.parametrize(
    "selected_modes",
    [
        {"global_registration_only": True, "global_fusion_only": True},
        {"global_registration_only": True, "fiducial_registration_only": True},
        {"global_fusion_only": True, "fiducial_registration_only": True},
        {"decon": False, "fiducial_decon_only": True},
    ],
)
def test_preprocessing_modes_are_mutually_exclusive(
    selected_modes: dict[str, bool],
) -> None:
    """Reject conflicting preprocessing options.

    Parameters
    ----------
    selected_modes : dict of str to bool
        Mutually exclusive options passed to the preprocessing command.
    """
    with pytest.raises(typer.BadParameter):
        preprocess.local_register_data(
            root_path=Path("/unused/experiment"),
            **selected_modes,
        )
