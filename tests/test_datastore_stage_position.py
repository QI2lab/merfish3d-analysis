"""Stage and camera transforms persist as NGFF Scene relationships."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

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
def test_stage_and_camera_roundtrip_through_scene(image_datastore, position, expected):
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
    stage, actual_camera = reopened.load_local_stage_position_zyx_um(tile=0, round=0)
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
def test_disjoint_worker_transform_updates_survive_reopen(image_datastore):
    """Disjoint worker transform updates survive reopen.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    path = image_datastore.tile_scene_path
    before = read_scene(path).transforms
    alias = image_datastore.datastore_path.parent / "scene-alias"
    alias.symlink_to(image_datastore.datastore_path, target_is_directory=True)
    alias_datastore = istDatastore(alias)

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(
                datastore.save_local_stage_position_zyx_um,
                [tile + 1, -2, 3],
                np.eye(4),
                tile=tile,
                round=0,
            )
            for tile, datastore in enumerate((image_datastore, alias_datastore))
        ]
        for future in futures:
            future.result()

    open_group(path).validate(strict=True)
    after = read_scene(path).transforms
    names = [f"{tile}/round001/stage" for tile in image_datastore.tile_ids]
    cameras = [f"{tile}/round001/camera" for tile in image_datastore.tile_ids]
    for tile, name in enumerate(names):
        assert isinstance(after[name], v06.TranslationTransformation)
        assert after[name].translation == [tile + 1, -2, 3]
    assert all(
        after[name] == before[name] for name in before.keys() - set(names + cameras)
    )
    assert all(isinstance(after[name], v06.AffineTransformation) for name in cameras)
    reopened = istDatastore(image_datastore.datastore_path)
    for tile in range(2):
        stage, camera = reopened.load_local_stage_position_zyx_um(tile=tile, round=0)
        np.testing.assert_array_equal(stage, [tile + 1, -2, 3])
        np.testing.assert_array_equal(camera, np.eye(4))
