"""Datastore image coordinates and Zarr v3 persistence contracts."""

from typing import Literal

import numpy as np
import pytest
from tensorstore import Future, TensorStore
from yaozarrs import open_group, v06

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
    pixels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    datastore.save_global_fused_image(
        pixels,
        affine_zyx_um=np.eye(4),
        origin_zyx_um=np.zeros(3),
        spacing_zyx_um=np.array([0.31561, 0.3132, 0.3132], dtype=np.float32),
    )
    group = open_group(datastore.fused_image_path())
    image = group.ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    scale = image.multiscales[0].datasets[0].scale_transform
    assert scale is not None and scale.scale == spacing
    loaded = datastore.load_global_fused_image()
    assert loaded is not None
    future, attrs = loaded
    assert isinstance(future, Future)
    np.testing.assert_array_equal(future.result(), pixels)
    np.testing.assert_array_equal(attrs["spacing_zyx_um"], spacing)
    lazy = datastore.load_global_fused_image(return_future=None)
    assert lazy is not None
    volume, _ = lazy
    assert isinstance(volume, TensorStore)
    np.testing.assert_array_equal(volume[0].read().result(), pixels[0])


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
