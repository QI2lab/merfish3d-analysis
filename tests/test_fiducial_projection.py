import numpy as np
import pytest

from ist3d.preprocess import max_projection_from_fused_array


@pytest.mark.unit
@pytest.mark.parametrize("shards", [None, (2, 4, 6)])
def test_fiducial_view_preserves_generated_pixels_and_physical_coordinates(
    preprocessor, shards
):
    """Apply the saved tile correction after the camera's Y reflection.

    Parameters
    ----------
    preprocessor : istPreprocess
        Preprocessor for the selected acquisition.
    shards : tuple of int or None
        ZYX shard size or None for a plain Zarr array.
    """
    from multiview_stitcher import msi_utils
    from multiview_stitcher import spatial_image_utils as si_utils

    datastore = preprocessor.datastore
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    datastore.voxel_size_zyx_um = [2, 0.5, 0.5]
    affine = np.diag([1.0, -1.0, 1.0, 1.0])
    affine[2, 3] = 7
    for tile, x in enumerate((5.0, 6.5)):
        datastore.save_local_corrected_image(
            pixels + tile, tile=tile, round=0, chunks=(1, 2, 3), shards=shards
        )
        stage = [3, 4, x]
        datastore.save_local_stage_position_zyx_um(stage, affine, tile, 0)
        correction = np.eye(4)
        correction[1, 3] = tile * 0.5
        datastore.save_global_coord_xforms_um(
            correction, stage, datastore.voxel_size_zyx_um, tile
        )
    view, neighbor = preprocessor.load_global_fiducial_views(
        use_stored_global_transforms=True
    )
    sim = msi_utils.get_sim_from_msim(view)
    assert si_utils.is_xarray_zarr_backed(sim)
    assert sim.dims == tuple("tczyx")
    np.testing.assert_array_equal(sim, pixels[None, None])
    np.testing.assert_allclose(sim.z, [3.0, 5.0])
    np.testing.assert_allclose(sim.y, [4.0, 4.5, 5.0])
    np.testing.assert_allclose(sim.x, [5.0, 5.5, 6.0, 6.5])
    stored_affine = si_utils.get_affine_from_sim(sim, "stage_metadata").values.squeeze()
    np.testing.assert_allclose(
        stored_affine @ [5.0, 4.5, 6.0, 1.0], [5.0, -4.5, 13.0, 1.0]
    )
    placed = msi_utils.get_sim_from_msim(neighbor)
    registered = si_utils.get_affine_from_sim(
        placed, "global_registered"
    ).values.squeeze()
    np.testing.assert_allclose(registered @ [5, 4.5, 7.5, 1], [5, -4, 14.5, 1])
    # Reading must leave the source axes and bytes unchanged.
    array = datastore.load_local_fusion_image(0, round=0)
    assert array.metadata.dimension_names == tuple("zyx")
    np.testing.assert_array_equal(
        datastore.load_local_corrected_image(0, round=0, return_future=False),
        pixels,
    )


@pytest.mark.unit
def test_projection_spans_full_and_partial_blocks(image_datastore):
    """Recover peaks from different planes across the 1024-pixel block boundary.

    Parameters
    ----------
    image_datastore : istDatastore
        Datastore for the lazy ZYX fiducial volume.
    """
    data = np.random.default_rng(12).integers(
        0, 65536, (5, 1027, 1031), dtype=np.uint16
    )
    image_datastore.save_global_fused_image(
        data, np.eye(4), [0, 0, 0], [0.32, 0.32, 0.32]
    )
    array, _ = image_datastore.load_global_fused_image(return_future=None)
    np.testing.assert_array_equal(
        max_projection_from_fused_array(array), data.max(axis=0)
    )
