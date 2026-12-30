"""Datastore image coordinates and Zarr v3 persistence contracts."""

from typing import Literal

import numpy as np
import pytest
from tensorstore import Future, TensorStore
from tifffile import imread
from yaozarrs import open_group, v06
from zarr.core.sync import sync

from ist3d import istDatastore


@pytest.mark.unit
def test_fused_image_writer_uses_caller_spacing_without_resampling(
    image_datastore: istDatastore,
) -> None:
    """Preserve the supplied fusion grid in the image and Scene.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with an initialized tile.
    """
    datastore = image_datastore
    assert datastore.fused_image_path() is None
    spacing = [0.316, 0.313, 0.313]
    origin = [10.0, -3.5, 24.0]
    pixels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    datastore.save_global_fused_image(
        pixels,
        affine_zyx_um=np.eye(4),
        origin_zyx_um=np.array(origin),
        spacing_zyx_um=np.array([0.31561, 0.3132, 0.3132], dtype=np.float32),
    )
    datastore = istDatastore(datastore.datastore_path)
    scene = (
        open_group(datastore.fused_scene_path()).validate(strict=True).ome_metadata()
    )
    assert isinstance(scene, v06.Scene)
    (link,) = scene.scene.coordinateTransformations
    assert link.name == "fused/fiducial"
    assert link.output == v06.CoordinateSystemRef(name="world")
    assert link.input is not None and link.input.path is not None
    path = datastore.fused_scene_path() / link.input.path
    assert path == datastore.fused_image_path()
    image = open_group(path).ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    grid = image.multiscales[0].datasets[0]
    assert grid.scale_transform == v06.ScaleTransformation(scale=spacing)
    assert grid.translation_transform == v06.TranslationTransformation(
        translation=origin
    )
    loaded = datastore.load_global_fused_image()
    assert loaded is not None
    future, attrs = loaded
    assert isinstance(future, Future)
    np.testing.assert_array_equal(future.result(), pixels)
    np.testing.assert_array_equal(attrs["spacing_zyx_um"], spacing)
    np.testing.assert_array_equal(attrs["origin_zyx_um"], origin)
    lazy = datastore.load_global_fused_image(return_future=None)
    assert lazy is not None
    volume, _ = lazy
    assert isinstance(volume, TensorStore)
    output = datastore.fused_tiff_path / "fiducial.ome.tiff"
    datastore.save_calibrated_tiff(volume, output, pixel_size_um=spacing[-1])
    np.testing.assert_array_equal(imread(output), pixels, strict=True)


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["segmentation_fiducial"], indirect=True)
def test_prepare_cell_fusion_on_the_fiducial_grid(
    image_datastore: istDatastore,
) -> None:
    """Publish a cell image for MVS when the fiducial is the nuclear stain.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition using the first fiducial and a dedicated cell stain.
    """
    store = image_datastore
    assert store.load_global_fused_image("nucleus") is None
    store.save_global_fused_image(
        np.ones((3, 8, 8), dtype=np.uint16), np.eye(4), [1, 2, 3], [0.4, 0.2, 0.2]
    )
    fiducial = store.fused_image_path()
    assert fiducial is not None
    assert store.fused_image_path("nucleus") == fiducial
    image = open_group(fiducial).ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    grid = store.load_image_metadata(fiducial)
    path = store.add_fused_image(
        "cell", image, scene_affine=np.eye(4), extra_attributes=grid
    )
    reopened = istDatastore(store.datastore_path)
    assert reopened.fused_image_path("cell") == path != fiducial
    assert open_group(path).ome_metadata(strict=True) == image
    assert reopened.load_image_metadata(path) == grid


@pytest.mark.unit
def test_fusion_reads_mixed_layouts_lazily_in_bit_order(
    image_datastore: istDatastore,
) -> None:
    """Read a sharded fiducial and unsharded readouts through the MVS views.

    Parameters
    ----------
    image_datastore : istDatastore
        Two rounds with interleaved readouts in acquisition order.
    """
    pixels = np.arange(5 * 3 * 7 * 9, dtype=np.uint16).reshape(5, 3, 7, 9)
    image_datastore.save_local_corrected_image(
        pixels[0], tile=0, round=0, chunks=(2, 4, 4), shards=(4, 8, 8)
    )
    # A fiducial alone cannot supply the full barcode stack.
    with pytest.raises(FileNotFoundError, match="tile0000/bit001"):
        image_datastore.load_local_fusion_image(0)
    for round_index, bits in enumerate(((1, 3), (2, 4))):
        for channel, bit in enumerate(bits, start=1):
            image_datastore.save_local_corrected_image(
                pixels[bit],
                tile=0,
                round=round_index,
                channel=channel,
                chunks=(1, 4, 6),
            )

    store = istDatastore(image_datastore.datastore_path)
    fiducial = store.load_local_fusion_image(0, round=0)
    stack = store.load_local_fusion_image(0)
    # Both views must read the corrected pixels on demand, including edge chunks.
    pixels[0] += 1
    store.save_local_shaded_image(pixels[0], tile=0, round=0, channel=0)
    np.testing.assert_array_equal(fiducial[1:], pixels[0, 1:], strict=True)
    np.testing.assert_array_equal(
        stack[:, 1:, 2:, 2:], pixels[:, 1:, 2:, 2:], strict=True
    )


@pytest.mark.unit
def test_fusion_views_distinguish_tiles_and_exclude_shard_padding(
    image_datastore: istDatastore,
) -> None:
    """Expose distinct Zarr stores and only the chunks inside each tile.

    Parameters
    ----------
    image_datastore : istDatastore
        Two tiles acquired on the same sampling grid.
    """
    for tile in range(2):
        image_datastore.save_local_corrected_image(
            np.full((3, 5, 9), tile + 1, dtype=np.uint16),
            tile=tile,
            round=0,
            chunks=(2, 4, 4),
            shards=(4, 8, 8),
        )
    first = image_datastore.load_local_fusion_image(0, round=0)
    second = image_datastore.load_local_fusion_image(1, round=0)
    assert first.store_path != second.store_path
    assert first[-1, -1, -1] == 1
    assert second[-1, -1, -1] == 2

    # The second X shard holds one pixel in its first chunk and no second chunk.
    key = first.metadata.encode_chunk_key
    edge = first.store_path / key((1, 1, 2))
    padding = first.store_path / key((1, 1, 3))
    assert sync((first.store_path / "zarr.json").exists())
    assert sync(edge.exists())
    assert sync(padding.get()) is None
    assert not sync(padding.exists())


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["round", "bit"])
def test_local_image_path_accepts_first_and_last_indices(
    image_datastore: istDatastore, kind: Literal["round", "bit"]
) -> None:
    """Resolve the first and last native images by index and identifier.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    kind : {"round", "bit"}
        Fiducial round or barcode bit selector.
    """
    datastore = image_datastore
    ids = datastore.round_ids if kind == "round" else datastore.bit_ids
    for tile, index in [(0, 0), (datastore.num_tiles - 1, len(ids) - 1)]:
        pixels = np.full((2, 3, 4), index + 1, dtype=np.uint16)
        selection = {kind: index}
        assert datastore.local_image_path(tile, "corrected_data", **selection) is None
        datastore.save_local_corrected_image(pixels, tile, **selection)
        path = datastore.local_image_path(tile, "corrected_data", **selection)
        named = {kind: ids[index]}
        tile_id = datastore.tile_ids[tile]
        assert path == datastore.local_image_path(tile_id, "corrected_data", **named)
        np.testing.assert_array_equal(
            datastore.load_local_corrected_image(tile_id, **named, return_future=False),
            pixels,
        )
