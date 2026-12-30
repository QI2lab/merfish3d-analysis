"""Fusion compression and pyramid behavior through the datastore API."""

from functools import partial

import numpy as np
import pytest
from skimage.transform import downscale_local_mean
from yaozarrs import open_group, v06
from yaozarrs._zarr import ZarrArray

from ist3d.cli.qi2lab_microscopes.fuseall import fuse_all_channels
from ist3d.storage.ome import read_array


@pytest.mark.integration
@pytest.mark.parametrize(
    "compression, level, workers",
    [("blosc-zstd", 1, 1), ("blosc-lz4", 2, 1), ("zstd", 7, 2)],
)
def test_multichannel_fusion_pyramid_preserves_pixels_and_codec(
    image_datastore, compression, level, workers
):
    """Multichannel fusion pyramid preserves pixels and codec.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    compression : str
        Fusion compression codec.
    level : int
        Compression level.
    workers : int
        Number of parallel workers.
    """
    datastore = image_datastore
    pixels = np.random.default_rng(7).integers(0, 20000, (3, 20, 210), dtype=np.uint16)
    pixels[:, :2, :] = pixels[:, -2:, :] = 0
    pixels[:, :, :2] = pixels[:, :, -2:] = 0
    for tile in range(2):
        datastore.save_local_stage_position_zyx_um(
            [0, 0, 0], np.eye(4), tile=tile, round=0
        )
        datastore.save_global_coord_xforms_um(
            np.eye(4), [0, 0, 0], datastore.voxel_size_zyx_um, tile=tile
        )
        for round_index in range(2):
            datastore.save_local_round_transform_zyx_um(
                np.eye(4), tile=tile, round=round_index
            )
        datastore.save_local_corrected_image(pixels, tile=tile, round=0)
        for bit in range(4):
            datastore.save_local_corrected_image(pixels + bit, tile=tile, bit=bit)

    fuse = partial(
        fuse_all_channels,
        datastore.datastore_path,
        output_chunk_zyx=(3, 16, 64),
        compression=compression,
        compression_level=level,
    )
    fuse(fusion_workers=workers)

    fused_scene = datastore.fused_scene_path("all_channels")
    assert fused_scene == datastore.datastore_path / "fused.ome.zarr"
    assert isinstance(
        open_group(fused_scene).validate(strict=True).ome_metadata(), v06.Scene
    )
    assert not datastore.fused_scene_path().exists()
    path = datastore.fused_image_path("all_channels")
    assert path.is_relative_to(fused_scene)
    group = open_group(path).validate(strict=True)
    model = group.ome_metadata(strict=True)
    assert isinstance(model, v06.Image)
    datasets = model.multiscales[0].datasets
    native, pyramid = (group[dataset.path] for dataset in datasets)
    assert isinstance(native, ZarrArray) and isinstance(pyramid, ZarrArray)
    full, _ = datastore.load_global_fused_image("all_channels", return_future=False)
    reduced = read_array(pyramid, return_future=False)
    assert isinstance(reduced, np.ndarray)
    np.testing.assert_allclose(full[0, 0, :, 2:-2, 2:-2], pixels[:, 2:-2, 2:-2], atol=1)
    trimmed = full[..., : reduced.shape[-1] * 2]
    expected = downscale_local_mean(trimmed, (1, 1, 1, 1, 2))
    np.testing.assert_array_equal(reduced, expected.astype(full.dtype))
    for array in (native, pyramid):
        metadata = array.metadata.model_dump()
        assert metadata["chunk_grid"]["configuration"]["chunk_shape"] == [
            1,
            1,
            3,
            16,
            64,
        ]
        compressor = metadata["codecs"][-1]
        if compression == "zstd":
            assert compressor["name"] == "zstd"
            assert compressor["configuration"]["level"] == level
            assert compressor["configuration"]["checksum"] is False
        else:
            assert compressor["name"] == "blosc"
            assert compressor["configuration"]["cname"] == compression.removeprefix(
                "blosc-"
            )
            assert compressor["configuration"]["clevel"] == level
            assert compressor["configuration"]["shuffle"] == "bitshuffle"
            assert compressor["configuration"]["typesize"] == full.dtype.itemsize
            assert compressor["configuration"]["blocksize"] == 0

    if workers > 1:
        fuse(fusion_workers=1)
        serial, _ = datastore.load_global_fused_image(
            "all_channels", return_future=False
        )
        np.testing.assert_array_equal(full, serial)
        serial_group = open_group(datastore.fused_image_path("all_channels"))
        serial_pyramid = serial_group[datasets[1].path]
        assert isinstance(serial_pyramid, ZarrArray)
        np.testing.assert_array_equal(
            reduced, read_array(serial_pyramid, return_future=False)
        )
