"""Scene initialization for the NGFF 0.6 storage boundary."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pytest
from tensorstore import TensorStore
from yaozarrs import open_group, v06

from ist3d import __version__, istDatastore
from ist3d.storage._scene_update import read_scene
from ist3d.storage.ome import initialize_scene


@pytest.mark.unit
def test_new_scene_is_valid_and_has_no_measured_position(tmp_path):
    """New scene is valid and has no measured position.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """

    datastore = istDatastore(tmp_path / "istdatastore")
    assert datastore.tile_scene_path == datastore.datastore_path / "tiles.ome.zarr"
    assert not (datastore.datastore_path / "zarr.json").exists()
    group = open_group(datastore.tile_scene_path).validate(strict=True)
    assert datastore.datastore_state["Version"] == __version__
    scene = group.ome_metadata(strict=True)
    assert isinstance(scene, v06.Scene)
    assert scene.version == "0.6"
    assert len(scene.scene.coordinateSystems) == 1
    system = scene.scene.coordinateSystems[0]
    assert [axis.name for axis in system.axes] == ["z", "y", "x"]
    assert [axis.unit for axis in system.axes] == ["micrometer"] * 3
    assert len(scene.scene.coordinateTransformations) == 1
    transform = scene.scene.coordinateTransformations[0]
    assert isinstance(transform, v06.IdentityTransformation)
    assert transform.input.name == transform.output.name == system.name


@pytest.mark.unit
def test_previous_root_scene_requires_regenerating_datastore(tmp_path):
    """Previous root scene requires regenerating datastore.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """

    path = tmp_path / "istdatastore"
    initialize_scene(path)
    with pytest.raises(ValueError, match="regenerate"):
        istDatastore(path)


@pytest.mark.unit
def test_scene_initialization_cannot_replace_existing_data(tmp_path):
    """Scene initialization cannot replace existing data.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    path = tmp_path / "istdatastore"
    initialize_scene(path)
    marker = path / "existing-data"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        initialize_scene(path)

    assert marker.read_text(encoding="utf-8") == "keep"
    assert isinstance(open_group(path).validate(strict=True).ome_metadata(), v06.Scene)


@pytest.mark.unit
def test_pending_scene_covers_every_tile_round_and_readout(image_datastore):
    """Pending scene covers every tile round and readout.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    open_group(datastore.tile_scene_path).validate(strict=True)
    transforms = read_scene(datastore.tile_scene_path).transforms
    for tile in datastore.tile_ids:
        for step in ("global", "decoder_origin", "decoder_spacing"):
            assert f"{tile}/{step}" in transforms
        for r, bits in enumerate(datastore.experiment_order.to_numpy()[:, 1:]):
            prefix = f"{tile}/{datastore.round_ids[r]}"
            for step in ("stage", "camera", "deformable", "local"):
                assert f"{prefix}/{step}" in transforms
            assert datastore.load_local_bit_linker(tile, r) == bits.tolist()
            for bit in bits:
                if bit:
                    bit_id = datastore.bit_ids[bit - 1]
                    assert datastore.load_local_round_linker(tile, bit_id) == r + 1
                    assert f"{prefix}/{bit_id}/chromatic" in transforms
    assert all(isinstance(t, v06.IdentityTransformation) for t in transforms.values())

    # The reference pixel-to-world chain adds stage before camera and global.
    stage = transforms["tile0000/round001/stage"]
    camera = transforms["tile0000/round001/camera"]
    global_transform = transforms["tile0000/global"]
    assert stage.output == camera.input
    assert camera.output == global_transform.input

    # Native readouts pass through chromatic and local registration toward round 0.
    deformation = transforms["tile0000/round002/deformable"]
    local = transforms["tile0000/round002/local"]
    chromatic = transforms["tile0000/round002/bit002/chromatic"]
    assert chromatic.output == local.input
    assert local.output == deformation.output


@pytest.mark.unit
def test_public_local_registration_updates_scene_transform(image_datastore):
    """Public local registration updates scene transform.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    transform = np.array([[1, 0, 0, 2], [0, 0, -1, 3], [0, 1, 0, 4], [0, 0, 0, 1]])
    image_datastore.save_local_round_transform_zyx_um(transform, tile=0, round=1)

    open_group(image_datastore.tile_scene_path).validate(strict=True)
    transforms = read_scene(image_datastore.tile_scene_path).transforms
    saved = transforms["tile0000/round002/local"]
    assert isinstance(saved, v06.AffineTransformation)
    forward = np.linalg.inv(transform)
    np.testing.assert_array_equal(saved.affine, forward[:3])
    moving_landmark = transform @ np.array([1, 2, 3, 1])
    np.testing.assert_array_equal(forward @ moving_landmark, [1, 2, 3, 1])
    np.testing.assert_array_equal(
        image_datastore.load_local_round_transform_zyx_um(tile=0, round=1), transform
    )
    assert isinstance(transforms["tile0001/round002/local"], v06.IdentityTransformation)


@pytest.mark.unit
def test_concurrent_tile_metadata_updates_survive_reopen(image_datastore):
    """Concurrent tile metadata updates survive reopen.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(
                image_datastore.save_local_wavelengths_um, (0.63, 0.68), tile=0, bit=1
            ),
            pool.submit(
                image_datastore.save_local_wavelengths_um,
                (0.53, 0.61),
                tile=0,
                round=1,
            ),
        ]
        for future in futures:
            future.result()

    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    image_datastore.save_local_corrected_image(pixels, tile=0, round=1)
    reopened = istDatastore(image_datastore.datastore_path)
    assert reopened.load_local_wavelengths_um(tile=0, bit=1) == (0.63, 0.68)
    np.testing.assert_allclose(
        reopened.load_local_wavelengths_um(tile=0, round=1), (0.53, 0.61)
    )
    assert reopened.load_local_round_linker(tile=0, bit=1) == 2
    np.testing.assert_array_equal(
        reopened.load_local_corrected_image(tile=0, round=1, return_future=False),
        pixels,
    )
    assert not (reopened.tile_scene_path / "fiducial").exists()
    assert not (reopened.tile_scene_path / "readouts").exists()
    open_group(reopened.tile_scene_path).validate(strict=True)


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["zero_slot"], indirect=True)
def test_scene_preserves_empty_channel_slots(image_datastore):
    """Read the original channel order, including the empty optical slot.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    datastore.save_local_corrected_image(pixels, tile=0, round=0)

    reopened = istDatastore(datastore.datastore_path)
    assert reopened.datastore_state["Version"] == __version__
    pd.testing.assert_frame_equal(reopened.experiment_order, datastore.experiment_order)
    assert reopened.channels_in_data == datastore.channels_in_data
    assert reopened.num_rounds == 2
    assert reopened.num_bits == 3
    assert reopened.load_local_bit_linker(tile=0, round=0) == [1, 0]
    np.testing.assert_array_equal(
        reopened.load_local_corrected_image(tile=0, round=0, return_future=False),
        pixels,
    )


@pytest.mark.unit
def test_calculated_identity_is_distinct_from_pending_identity(image_datastore):
    """Calculated identity is distinct from pending identity.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    store = image_datastore
    assert store.load_local_round_transform_zyx_um(0, 0) is None
    store.save_local_round_transform_zyx_um(np.eye(4), 0, 0)
    np.testing.assert_array_equal(
        store.load_local_round_transform_zyx_um(0, 0), np.eye(4)
    )
    assert store.load_local_round_transform_zyx_um(1, 0) is None

    open_group(store.tile_scene_path).validate(strict=True)
    calculated = read_scene(store.tile_scene_path).transforms["tile0000/round001/local"]
    assert isinstance(calculated, v06.AffineTransformation)


@pytest.mark.unit
def test_transform_publication_preserves_existing_image_pixels(image_datastore):
    """Transform publication preserves existing image pixels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    image_datastore.save_local_corrected_image(pixels, tile=0, round=0)
    path = image_datastore.tile_scene_path
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    image_datastore.save_local_round_transform_zyx_um(transform, tile=0, round=1)

    open_group(path).validate(strict=True)
    actual = image_datastore.load_local_corrected_image(
        tile=0, round=0, return_future=False
    )
    np.testing.assert_array_equal(actual, pixels)


@pytest.mark.unit
@pytest.mark.parametrize("shards", [None, (4, 32, 32)])
def test_native_image_supports_lazy_reads_and_overwrite(image_datastore, shards):
    """Read a region across chunk boundaries before and after replacing pixels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    shards : tuple of int or None
        ZYX shard shape or None for unsharded storage.
    """
    pixels = np.arange(4 * 64 * 64, dtype=np.uint16).reshape(4, 64, 64)
    region = np.s_[1:3, 24:40, 24:40]
    for image in (pixels, pixels + 1):
        image_datastore.save_local_corrected_image(
            image, tile=0, bit=1, chunks=(2, 16, 16), shards=shards
        )
        lazy = image_datastore.load_local_corrected_image(0, bit=1, return_future=None)
        assert isinstance(lazy, TensorStore)
        np.testing.assert_array_equal(lazy[region].read().result(), image[region])

    metadata = image_datastore.load_local_image_metadata(0, bit=1)
    shaded = pixels * 2
    image_datastore.save_local_shaded_image(shaded, tile=0, round=1, channel=1)
    updated = image_datastore.load_local_corrected_image(0, bit=1, return_future=None)
    assert updated.chunk_layout == lazy.chunk_layout
    np.testing.assert_array_equal(updated[region].read().result(), shaded[region])
    assert image_datastore.load_local_image_metadata(0, bit=1) == {
        **metadata,
        "shading_correction": True,
    }

    open_group(image_datastore.tile_scene_path).validate(strict=True)


@pytest.mark.unit
def test_sofima_field_uses_xyz_pixels_and_patch_centered_lattice(image_datastore):
    """Publish and reopen a named SOFIMA field on its native lattice.

    Parameters
    ----------
    image_datastore : istDatastore
        Datastore fixture with a reference and moving fiducial round.
    """
    image_datastore.voxel_size_zyx_um = (2, 1, 1)
    image_datastore.save_local_corrected_image(
        np.zeros((8, 10, 12), dtype=np.uint16), tile=0, round=0
    )
    path = image_datastore.tile_scene_path
    name = "tile0000/round002/deformable"
    original = read_scene(path).transforms[name]
    flow = np.empty((3, 2, 3, 3), dtype=np.float32)
    flow[0] = [1, 3, 5]
    flow[1] = -1
    flow[2] = 0.5

    image_datastore.save_local_sofima_flow_field(
        flow,
        tile=0,
        round=1,
        map_stride_zyx_px=(2, 2, 4),
        map_box_start_xyz_px=(2, 1, 1),
        map_box_size_xyz_px=(8, 4, 2),
        reference_shape_zyx_px=(8, 10, 12),
        moving_shape_zyx_px=(8, 10, 12),
    )

    reopened = open_group(path).validate(strict=True)
    scene = read_scene(path)
    transforms = scene.transforms
    deformation = transforms[name]
    assert isinstance(deformation, v06.DisplacementsTransformation)
    assert [axis.name for axis in scene.systems[deformation.output.name].axes] == list(
        "xyz"
    )
    assert deformation.path == "coordinateTransformations/field_tile0000_round002"
    field = reopened[deformation.path]
    multiscale = field.ome_metadata(strict=True).multiscales[0]
    assert [axis.type for axis in multiscale.axes] == [
        "displacement",
        "space",
        "space",
        "space",
    ]
    assert multiscale.axes[0].discrete is True
    assert [axis.name for axis in multiscale.axes] == ["d", "z", "y", "x"]
    assert multiscale.coordinateTransformations[0].mapAxis == [0, 3, 2, 1]
    dataset = multiscale.datasets[0]
    assert dataset.scale_transform.scale == [1, 2, 2, 4]
    assert dataset.translation_transform.translation == [0, 1, 1, 2]
    restored, metadata = image_datastore.load_local_sofima_flow_field(tile=0, round=1)
    actual = restored.result()
    np.testing.assert_array_equal(actual, flow)
    to_pixels = transforms[f"{original.name}/to_pixels"].transformations
    to_physical = transforms[f"{original.name}/to_physical"].transformations
    point_zyx_um = np.array([2, 1, 2], dtype=float)
    point_xyz_px = point_zyx_um[to_pixels[0].mapAxis] * to_pixels[1].scale
    np.testing.assert_array_equal(point_xyz_px, [2, 1, 1])
    displaced_xyz_px = point_xyz_px + actual[:, 0, 0, 0]
    displaced_xyz_um = displaced_xyz_px * to_physical[0].scale
    np.testing.assert_array_equal(displaced_xyz_um[to_physical[1].mapAxis], [3, 0, 3])
    np.testing.assert_array_equal(metadata["map_stride_zyx_px"], [2, 2, 4])
    np.testing.assert_array_equal(metadata["map_box_start_xyz_px"], [2, 1, 1])
    assert metadata["reference_shape_zyx_px"] == [8, 10, 12]

    # Reprocessing updates both the vectors and their sampling lattice.
    replacement = -flow
    image_datastore.save_local_sofima_flow_field(
        replacement,
        tile=0,
        round=1,
        map_stride_zyx_px=(1, 3, 2),
        map_box_start_xyz_px=(4, 3, 2),
        map_box_size_xyz_px=(4, 6, 1),
        reference_shape_zyx_px=(8, 10, 12),
        moving_shape_zyx_px=(8, 10, 12),
    )

    datastore = istDatastore(image_datastore.datastore_path)
    updated, metadata = datastore.load_local_sofima_flow_field(
        tile=0, round=1, return_future=False
    )
    np.testing.assert_array_equal(updated, replacement)
    np.testing.assert_array_equal(metadata["map_stride_zyx_px"], [1, 3, 2])
    np.testing.assert_array_equal(metadata["map_box_start_xyz_px"], [4, 3, 2])

    open_group(path).validate(strict=True)
    transforms = read_scene(path).transforms
    updated_deformation = transforms[name]
    assert updated_deformation.path == deformation.path
    assert transforms[f"{original.name}/to_pixels"].output == updated_deformation.input
    assert (
        updated_deformation.output == transforms[f"{original.name}/to_physical"].input
    )


@pytest.mark.integration
def test_acquisition_products_reopen_with_their_coordinates(image_datastore):
    """Read images, localizations and transforms from the same acquisition.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition initialized through the datastore API.
    """
    datastore = image_datastore
    pixels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    spots = pd.DataFrame({"z": [1], "y": [2], "x": [3]})
    camera = np.diag([1, -1, 1, 1]).astype(np.float32)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = [0.4, 0.2, -0.4]
    path = datastore.tile_scene_path
    datastore.save_local_stage_position_zyx_um([1, 2, 3], camera, 0, 0)
    datastore.save_local_round_transform_zyx_um(transform, 0, 1)
    datastore.save_local_corrected_image(pixels, tile=0, bit=0)
    datastore.save_local_wavelengths_um((0.65, 0.69), tile=0, bit=0)
    datastore.save_local_feature_predictor_image(
        pixels.astype(np.float32), tile=0, bit=0, source_image="corrected_data"
    )
    datastore.save_local_feature_predictor_spots(spots, tile=0, bit=0)
    open_group(path).validate(strict=True)
    reopened = istDatastore(datastore.datastore_path)
    origin, affine = reopened.load_local_stage_position_zyx_um(0, 0)
    np.testing.assert_array_equal(origin, [1, 2, 3])
    np.testing.assert_array_equal(affine, camera)
    np.testing.assert_allclose(
        reopened.load_local_round_transform_zyx_um(0, 1), transform
    )
    assert reopened.load_local_wavelengths_um(0, bit=0) == (0.65, 0.69)
    np.testing.assert_array_equal(
        reopened.load_local_feature_predictor_image(0, 0, return_future=False),
        pixels,
    )
    pd.testing.assert_frame_equal(
        reopened.load_local_feature_predictor_spots(0, 0), spots
    )


@pytest.mark.integration
def test_workers_save_images_for_different_tiles(image_datastore):
    """Read images saved by separate tile workers.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition initialized through the datastore API.
    """
    datastore = image_datastore
    pixels = np.ones((2, 3, 4), dtype=np.uint16)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        writes = [
            pool.submit(
                datastore.save_local_corrected_image,
                pixels * (tile + 1),
                tile=tile,
                bit=0,
            )
            for tile in range(2)
        ]
        for write in writes:
            write.result()
    for tile in range(2):
        np.testing.assert_array_equal(
            datastore.load_local_corrected_image(tile, bit=0, return_future=False),
            pixels * (tile + 1),
        )
    open_group(datastore.tile_scene_path).validate(strict=True)
