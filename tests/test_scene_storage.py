"""Scene initialization for the NGFF 0.6 storage boundary."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest
from tensorstore import Future, TensorStore
from yaozarrs import open_group, v06

from ist3d import __version__, istDatastore
from ist3d.storage._scene_update import read_scene
from ist3d.storage.ome import initialize_scene


@pytest.mark.unit
def test_new_scene_is_valid_and_has_no_measured_position(tmp_path: Path) -> None:
    """Open a new acquisition before camera and stage measurements are available.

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
    assert scene.scene.coordinateSystems
    (system,) = scene.scene.coordinateSystems
    assert [axis.name for axis in system.axes] == ["z", "y", "x"]
    assert [axis.unit for axis in system.axes] == ["micrometer"] * 3
    (transform,) = scene.scene.coordinateTransformations
    assert isinstance(transform, v06.IdentityTransformation)
    assert (
        transform.input == transform.output == v06.CoordinateSystemRef(name=system.name)
    )

    datastore.num_tiles = 1
    datastore.channels_in_data = ["fiducial", "readout"]
    datastore.experiment_order = [[1, 1]]
    datastore.initialize_acquisition()
    reopened = istDatastore(datastore.datastore_path)
    assert reopened.camera_model is None
    assert reopened.e_per_ADU is None
    assert reopened.load_local_stage_position_zyx_um(0, 0) is None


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
def test_pending_scene_covers_every_tile_round_and_readout(
    image_datastore: istDatastore,
) -> None:
    """Connect each readout to its own round, tile reference and shared world.

    Parameters
    ----------
    image_datastore : istDatastore
        Two tiles with interleaved readouts across two rounds.
    """
    path = image_datastore.tile_scene_path
    open_group(path).validate(strict=True)
    transforms = read_scene(path).transforms
    assert all(isinstance(t, v06.IdentityTransformation) for t in transforms.values())

    rounds = {"round001": ("bit001", "bit003"), "round002": ("bit002", "bit004")}
    for tile in ("tile0000", "tile0001"):
        reference = v06.CoordinateSystemRef(name=f"{tile}/reference")
        camera = transforms[f"{tile}/round001/camera"]
        placement = transforms[f"{tile}/global"]
        assert camera.output == placement.input
        assert placement.output == v06.CoordinateSystemRef(name="world")
        origin = transforms[f"{tile}/decoder_origin"]
        assert transforms[f"{tile}/decoder_spacing"].output == origin.input
        assert origin.output == camera.input

        for round_id, bits in rounds.items():
            prefix = f"{tile}/{round_id}"
            stage = transforms[f"{prefix}/stage"]
            local = transforms[f"{prefix}/local"]
            deformation = transforms[f"{prefix}/deformable"]
            assert stage.input == (reference if round_id == "round001" else local.input)
            assert stage.output == transforms[f"{prefix}/camera"].input
            assert deformation.input == reference
            assert deformation.output == local.output
            for bit in bits:
                assert image_datastore.channel_rounds[bit] == round_id
                chromatic = transforms[f"{prefix}/{bit}/chromatic"]
                assert chromatic.input == v06.CoordinateSystemRef(
                    name=f"{prefix}/{bit}/native"
                )
                assert chromatic.output == local.input


@pytest.mark.unit
def test_public_local_registration_updates_scene_transform(
    image_datastore: istDatastore,
) -> None:
    """Verify the Scene maps moving coordinates back to the reference round.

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
    # The sampling transform runs from reference to moving, opposite the Scene.
    np.testing.assert_array_equal(np.asarray(saved.affine) @ transform, np.eye(4)[:3])
    np.testing.assert_array_equal(
        image_datastore.load_local_round_transform_zyx_um(tile=0, round=1), transform
    )
    assert isinstance(transforms["tile0001/round002/local"], v06.IdentityTransformation)


@pytest.mark.integration
def test_workers_save_tile_images_and_coordinates(
    image_datastore: istDatastore,
) -> None:
    """Reopen a Scene updated by workers using two paths to the same store.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with two tiles sharing one Scene.
    """
    alias = image_datastore.datastore_path.parent / "scene-alias"
    alias.symlink_to(image_datastore.datastore_path, target_is_directory=True)
    stores = (image_datastore, istDatastore(alias))
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    before = read_scene(image_datastore.tile_scene_path).transforms

    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        writes = [
            pool.submit(
                stores[0].save_local_wavelengths_um, (0.63, 0.68), tile=0, bit=0
            ),
            pool.submit(
                stores[1].save_local_wavelengths_um, (0.53, 0.61), tile=0, round=0
            ),
        ]
        for tile, store in enumerate(stores):
            writes.append(
                pool.submit(
                    store.save_local_stage_position_zyx_um,
                    [tile + 1, -2, 3],
                    np.eye(4),
                    tile,
                    0,
                )
            )
            writes.append(
                pool.submit(
                    store.save_local_corrected_image, pixels + tile, tile=tile, bit=0
                )
            )
        for write in writes:
            write.result()

    reopened = istDatastore(image_datastore.datastore_path)
    open_group(reopened.tile_scene_path).validate(strict=True)
    assert reopened.load_local_wavelengths_um(tile=0, bit=0) == (0.63, 0.68)
    assert reopened.load_local_wavelengths_um(tile=0, round=0) == (0.53, 0.61)
    for tile in range(reopened.num_tiles):
        position = reopened.load_local_stage_position_zyx_um(tile, 0)
        assert position is not None
        stage, camera = position
        np.testing.assert_array_equal(stage, [tile + 1, -2, 3])
        np.testing.assert_array_equal(camera, np.eye(4))
        np.testing.assert_array_equal(
            reopened.load_local_corrected_image(tile, bit=0, return_future=False),
            pixels + tile,
        )

    after = read_scene(reopened.tile_scene_path).transforms
    for name, transform in before.items():
        if not name.endswith(("/round001/stage", "/round001/camera")):
            assert after[name] == transform


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["zero_slot"], indirect=True)
def test_scene_preserves_empty_channel_slots(image_datastore: istDatastore) -> None:
    """Resolve a barcode by optical channel after an empty first-round slot.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    datastore.save_local_corrected_image(pixels, tile=0, bit="bit003")

    reopened = istDatastore(datastore.datastore_path)
    order = reopened.experiment_order
    assert order is not None
    np.testing.assert_array_equal(order, [[1, 1, 0], [2, 2, 3]])
    assert reopened.channels_in_data == ["fiducial", "readout1", "readout2"]
    assert reopened.num_rounds == 2
    assert reopened.num_bits == 3
    assert reopened.load_local_corrected_image(0, round=0, channel=2) is None
    np.testing.assert_array_equal(
        reopened.load_local_corrected_image(0, round=1, channel=2, return_future=False),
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
@pytest.mark.parametrize("shards", [None, (4, 32, 32)])
def test_native_image_supports_lazy_reads_and_overwrite(
    image_datastore: istDatastore, shards: tuple[int, int, int] | None
) -> None:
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
            image,
            tile=0,
            bit=1,
            psf_idx=1,
            hotpixel_correction=False,
            chunks=(2, 16, 16),
            shards=shards,
        )
        lazy = image_datastore.load_local_corrected_image(0, bit=1, return_future=None)
        assert isinstance(lazy, TensorStore)
        np.testing.assert_array_equal(lazy[region].read().result(), image[region])

    metadata = {
        "excitation_um": 0.63,
        "emission_um": 0.67,
        "psf_idx": 1,
        "gain_correction": True,
        "hotpixel_correction": False,
        "shading_correction": False,
    }
    assert image_datastore.load_local_image_metadata(0, bit=1) == metadata
    shaded = pixels * 2
    image_datastore.save_local_shaded_image(shaded, tile=0, round=1, channel=1)
    reopened = istDatastore(image_datastore.datastore_path)
    updated = reopened.load_local_corrected_image(0, bit=1, return_future=None)
    assert isinstance(updated, TensorStore)
    assert updated.chunk_layout == lazy.chunk_layout
    np.testing.assert_array_equal(updated[region].read().result(), shaded[region])
    assert reopened.load_local_image_metadata(0, bit=1) == {
        **metadata,
        "shading_correction": True,
    }

    open_group(image_datastore.tile_scene_path).validate(strict=True)


@pytest.mark.unit
def test_sofima_field_uses_xyz_pixels_and_patch_centered_lattice(
    image_datastore: istDatastore,
) -> None:
    """Publish and reopen a named SOFIMA field on its native lattice.

    Parameters
    ----------
    image_datastore : istDatastore
        Datastore fixture with a reference and moving fiducial round.
    """
    image_datastore.voxel_size_zyx_um = (2, 1, 1)
    assert image_datastore.load_local_sofima_flow_field(tile=0, round=1) is None
    image_datastore.save_local_corrected_image(
        np.zeros((8, 10, 12), dtype=np.uint16), tile=0, round=0
    )
    path = image_datastore.tile_scene_path
    name = "tile0000/round002/deformable"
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
        valid_flow_vectors=18,
    )

    open_group(path).validate(strict=True)
    scene = read_scene(path)
    transforms = scene.transforms
    deformation = transforms[name]
    assert isinstance(deformation, v06.DisplacementsTransformation)
    assert deformation.output and deformation.output.name
    output = scene.systems[deformation.output.name]
    assert [axis.name for axis in output.axes] == list("xyz")
    image = open_group(path / deformation.path).ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    lattice = image.multiscales[0]
    axes = lattice.intrinsic_coordinate_system.axes
    assert axes[0] == v06.Axis(name="d", type="displacement", discrete=True)
    assert [axis.name for axis in axes[1:]] == list("zyx")
    assert all(axis.type == "space" for axis in axes[1:])
    assert lattice.coordinateTransformations
    (mapping,) = lattice.coordinateTransformations
    assert isinstance(mapping, v06.MapAxisTransformation)
    assert mapping.mapAxis == [0, 3, 2, 1]
    dataset = lattice.datasets[0]
    assert dataset.scale_transform == v06.ScaleTransformation(scale=[1, 2, 2, 4])
    assert dataset.translation_transform == v06.TranslationTransformation(
        translation=[0, 1, 1, 2]
    )
    result = image_datastore.load_local_sofima_flow_field(tile=0, round=1)
    assert result is not None
    restored, metadata = result
    assert isinstance(restored, Future)
    actual = restored.result()
    np.testing.assert_array_equal(actual, flow)
    to_pixels = transforms[f"{name}/to_pixels"]
    to_physical = transforms[f"{name}/to_physical"]
    assert isinstance(to_pixels, v06.SequenceTransformation)
    assert isinstance(to_physical, v06.SequenceTransformation)
    assert to_pixels.input == transforms["tile0000/round001/stage"].input
    assert to_pixels.output == deformation.input
    assert to_physical.input == deformation.output
    assert to_physical.output == transforms["tile0000/round002/local"].output
    xyz, pixel_scale = to_pixels.transformations
    physical_scale, zyx = to_physical.transformations
    assert isinstance(xyz, v06.MapAxisTransformation)
    assert isinstance(zyx, v06.MapAxisTransformation)
    assert isinstance(pixel_scale, v06.ScaleTransformation)
    assert isinstance(physical_scale, v06.ScaleTransformation)
    point_zyx_um = np.array([2, 1, 2], dtype=float)
    point_xyz_px = point_zyx_um[xyz.mapAxis] * pixel_scale.scale
    np.testing.assert_array_equal(point_xyz_px, [2, 1, 1])
    displaced_xyz_um = (point_xyz_px + actual[:, 0, 0, 0]) * physical_scale.scale
    np.testing.assert_array_equal(displaced_xyz_um[zyx.mapAxis], [3, 0, 3])
    np.testing.assert_array_equal(metadata["map_stride_zyx_px"], [2, 2, 4])
    np.testing.assert_array_equal(metadata["map_box_start_xyz_px"], [2, 1, 1])
    assert metadata["map_box_size_xyz_px"] == [8, 4, 2]
    assert metadata["reference_shape_zyx_px"] == [8, 10, 12]
    assert metadata["moving_shape_zyx_px"] == [8, 10, 12]
    assert metadata["flow_spatial_order"] == "zyx"
    assert metadata["flow_channel_order"] == "xyz"
    assert metadata["valid_flow_vectors"] == 18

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
    result = datastore.load_local_sofima_flow_field(
        tile=0, round=1, return_future=False
    )
    assert result is not None
    updated, metadata = result
    np.testing.assert_array_equal(updated, replacement)
    np.testing.assert_array_equal(metadata["map_stride_zyx_px"], [1, 3, 2])
    np.testing.assert_array_equal(metadata["map_box_start_xyz_px"], [4, 3, 2])
    assert metadata["map_box_size_xyz_px"] == [4, 6, 1]

    open_group(path).validate(strict=True)
    transforms = read_scene(path).transforms
    assert transforms[name] == deformation
    assert transforms[f"{name}/to_pixels"] == to_pixels
    assert transforms[f"{name}/to_physical"] == to_physical
