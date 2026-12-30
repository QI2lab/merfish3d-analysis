from pathlib import Path

import numpy as np
import pytest
from tifffile import TiffFile, imread

from ist3d.DataRegistration import (
    _read_fiducial_sim,
    max_projection_from_fused_array,
)


@pytest.mark.unit
@pytest.mark.parametrize("shards", [None, (2, 4, 6)])
def test_fiducial_view_preserves_generated_pixels_and_physical_coordinates(
    image_datastore, shards
):
    """Fiducial view preserves generated pixels and physical coordinates.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    shards : tuple of int or None
        ZYX shard size or None for a plain Zarr array.
    """
    from multiview_stitcher import spatial_image_utils as si_utils

    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    image_datastore.save_local_corrected_image(
        pixels, tile=0, round=0, chunks=(1, 2, 3), shards=shards
    )
    array = image_datastore.load_local_fusion_image(0, round=0)
    affine = np.diag([1.0, -1.0, 1.0, 1.0])
    affine[2, 3] = 7
    sim = _read_fiducial_sim(
        array=array,
        scale={"z": 2.0, "y": 0.5, "x": 0.5},
        translation={"z": 3.0, "y": 4.0, "x": 5.0},
        affine_zyx_px=affine,
        transform_key="stage_metadata",
    )
    np.testing.assert_array_equal(
        sim.transpose("t", "c", "z", "y", "x"), pixels[None, None]
    )
    np.testing.assert_allclose(sim.z, [3.0, 5.0])
    np.testing.assert_allclose(sim.y, [4.0, 4.5, 5.0])
    np.testing.assert_allclose(sim.x, [5.0, 5.5, 6.0, 6.5])
    stored_affine = si_utils.get_affine_from_sim(sim, "stage_metadata").values.squeeze()
    np.testing.assert_allclose(
        stored_affine @ [5.0, 4.5, 6.0, 1.0], [5.0, -4.5, 13.0, 1.0]
    )
    # Reading must leave the source axes and bytes unchanged.
    assert array.metadata.dimension_names == tuple("zyx")
    np.testing.assert_array_equal(
        image_datastore.load_local_corrected_image(0, round=0, return_future=False),
        pixels,
    )


@pytest.mark.unit
def test_fused_projection_and_tiff_preserve_pixels_and_spacing(
    image_datastore,
    tmp_path: Path,
) -> None:
    """Write the maximum projection with its calibrated pixel size.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    tmp_path : Path
        Temporary directory for test data.
    """
    expected = np.arange(19 * 21, dtype=np.uint16).reshape(19, 21) + 10
    data = np.zeros((1, 1, 5, 19, 21), dtype=np.uint16)
    yy, xx = np.indices(expected.shape)
    data[0, 0, (yy + xx) % 5, yy, xx] = expected
    image_datastore.save_global_fused_image(
        data, np.eye(4), [0, 0, 0], [0.32, 0.098, 0.098]
    )
    array, _ = image_datastore.load_global_fused_image(return_future=None)
    output_path = tmp_path / "projection.ome.tiff"

    projection = max_projection_from_fused_array(array)
    np.testing.assert_array_equal(projection, expected)
    image_datastore.save_calibrated_tiff(
        projection,
        output_path,
        pixel_size_um=0.098,
        tile_shape_yx=(16, 16),
    )

    np.testing.assert_array_equal(imread(output_path), expected)
    with TiffFile(output_path) as tiff:
        from xml.etree import ElementTree

        pixels = ElementTree.fromstring(tiff.ome_metadata).find(".//{*}Pixels")
        assert pixels.attrib["PhysicalSizeX"] == "0.098"
        assert pixels.attrib["PhysicalSizeY"] == "0.098"
        assert pixels.attrib["PhysicalSizeXUnit"] == "µm"
        assert pixels.attrib["PhysicalSizeYUnit"] == "µm"
