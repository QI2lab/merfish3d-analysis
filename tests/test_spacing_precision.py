"""Pixel-size precision across datastore, global fusion, and OME metadata."""

import json

import numpy as np
import pytest

from ist3d import istDatastore
from ist3d.DataRegistration import (
    DataRegistration,
    GlobalRegistrationConfig,
)
from ist3d.utils.spacing import round_pixel_size_um, round_spacing_um


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spacing_rounding_and_serialization_do_not_leak_float32_digits(dtype):
    """Spacing rounding and serialization do not leak float32 digits.

    Parameters
    ----------
    dtype : type
        Floating-point dtype used for input spacing.
    """
    spacing = np.array([0.31561, 0.107999995, 0.107999995], dtype=dtype)
    rounded = round_spacing_um(spacing)
    assert rounded.tolist() == [0.316, 0.108, 0.108]
    assert json.dumps(rounded.tolist()) == "[0.316, 0.108, 0.108]"
    assert round_pixel_size_um(spacing[1]) == 0.108
    np.testing.assert_array_equal(round_spacing_um(rounded), rounded)


@pytest.mark.unit
def test_chromatic_calibration_preserves_rounded_spacing(image_datastore):
    """Read the stored chromatic calibration after reopening the datastore.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    calibration = {"voxel_size_zyx_um": [0.31561, 0.107999995, 0.107999995]}
    datastore.save_chromatic_affine_transforms_zyx_um(calibration)
    reopened = istDatastore(datastore.datastore_path)
    assert reopened.load_chromatic_affine_transforms_zyx_um() == {
        "voxel_size_zyx_um": [0.316, 0.108, 0.108]
    }


@pytest.mark.unit
def test_global_transform_metadata_rounds_spacing_only(image_datastore):
    """Global transform metadata rounds spacing only.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    spacing = np.array([0.31561, 0.107999995, 0.107999995], dtype=np.float32)
    affine = np.eye(4, dtype=np.float32)
    affine[1, 2] = 0.123456
    origin = np.array([1.23456, -2.34567, 3.45678], dtype=np.float32)
    datastore.save_global_coord_xforms_um(affine, origin, spacing, tile=0)
    loaded_affine, loaded_origin, loaded_spacing = (
        datastore.load_global_coord_xforms_um(0)
    )
    assert loaded_spacing.tolist() == [0.316, 0.108, 0.108]
    np.testing.assert_array_equal(loaded_affine, affine)
    np.testing.assert_array_equal(loaded_origin, origin)


@pytest.mark.integration
@pytest.mark.parametrize("create_tiff", [False, True])
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_global_fusion_receives_rounded_downsampled_spacing(
    image_datastore, create_tiff
):
    """Global fusion receives rounded downsampled spacing.

    Parameters
    ----------
    image_datastore : istDatastore
        Calibrated single-tile acquisition.
    create_tiff : bool
        Export the maximum projection in addition to its NGFF image.
    """
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.31561, 0.107999995, 0.107999995]
    datastore.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), tile=0, round=0)
    datastore.save_local_corrected_image(
        np.arange(4 * 24 * 24, dtype=np.uint16).reshape(4, 24, 24),
        tile=0,
        round=0,
    )
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )
    registration.fuse_global_registered(create_max_proj_tiff=create_tiff)
    assert datastore.datastore_state["Fused"] is True
    assert datastore.fiducial_projection_tiff_path().is_file() == create_tiff
    _, attrs = datastore.load_global_fused_image(return_future=False)
    np.testing.assert_array_equal(attrs["spacing_zyx_um"], [0.316, 0.313, 0.313])
