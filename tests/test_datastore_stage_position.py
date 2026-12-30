"""Stage and camera transforms persist as NGFF Scene relationships."""

import numpy as np
import pytest
from yaozarrs import open_group, v06

from ist3d import istDatastore
from ist3d.storage._scene_update import read_scene


@pytest.mark.unit
@pytest.mark.parametrize(
    "position, expected",
    [
        ([125.5, -34.25], [0, 125.5, -34.25]),
        ([7.5, 125.5, -34.25], [7.5, 125.5, -34.25]),
    ],
)
def test_stage_and_camera_roundtrip_through_scene(
    image_datastore: istDatastore, position: list[float], expected: list[float]
) -> None:
    """Stage and camera roundtrip through scene.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    position : list
        Stage position in micrometers, in YX or ZYX order.
    expected : list[float]
        Expected ZYX stage origin in micrometers.
    """
    camera = np.eye(4, dtype=np.float32)
    camera[1, 1] = -1
    camera[2, 3] = 12.5
    assert image_datastore.load_local_stage_position_zyx_um(tile=0, round=0) is None
    image_datastore.save_local_stage_position_zyx_um(position, camera, tile=0, round=0)

    reopened = istDatastore(image_datastore.datastore_path)
    saved = reopened.load_local_stage_position_zyx_um(tile=0, round=0)
    assert saved is not None
    stage, actual_camera = saved
    np.testing.assert_array_equal(stage, expected)
    np.testing.assert_array_equal(actual_camera, camera)
    open_group(reopened.tile_scene_path).validate(strict=True)
    transforms = read_scene(reopened.tile_scene_path).transforms
    stage_link = transforms["tile0000/round001/stage"]
    camera_link = transforms["tile0000/round001/camera"]
    assert isinstance(stage_link, v06.TranslationTransformation)
    assert stage_link.translation == expected
    assert isinstance(camera_link, v06.AffineTransformation)
    np.testing.assert_array_equal(camera_link.affine, camera[:3])
    assert isinstance(transforms["tile0000/round002/stage"], v06.IdentityTransformation)
    assert isinstance(transforms["tile0001/round001/stage"], v06.IdentityTransformation)


@pytest.mark.unit
def test_global_transform_metadata_rounds_spacing_only(
    image_datastore: istDatastore,
) -> None:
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
    reopened = istDatastore(datastore.datastore_path)
    assert reopened.load_global_coord_xforms_um(1) == (None, None, None)
    loaded_affine, loaded_origin, loaded_spacing = reopened.load_global_coord_xforms_um(
        0
    )
    assert loaded_spacing is not None
    assert loaded_spacing.tolist() == [0.316, 0.108, 0.108]
    np.testing.assert_array_equal(loaded_affine, affine)
    np.testing.assert_array_equal(loaded_origin, origin)
