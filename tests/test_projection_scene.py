"""Projection and Cellpose labels share a separate NGFF 0.6 Scene."""

import numpy as np
import pytest
from tensorstore import Future, TensorStore
from yaozarrs import open_group, v06

from ist3d import istDatastore


@pytest.mark.unit
def test_projection_scene_reopens_with_cellpose_labels(
    image_datastore: istDatastore,
) -> None:
    """Keep Cellpose labels on the projection grid when replacing masks.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """

    datastore = image_datastore
    projection = np.arange(80, dtype=np.uint16).reshape(8, 10)
    masks = np.zeros(projection.shape, dtype=np.uint32)
    masks[1:5, 2:7] = 1
    masks[5:7, 6:9] = 2
    affine = np.eye(4, dtype=np.float32)
    origin = np.array([12, 21, 34], dtype=np.float32)
    spacing = np.array([0.315, 0.316, 0.316])

    assert datastore.load_global_fiducial_projection() is None
    assert datastore.load_global_cellpose_segmentation_image() is None
    datastore.save_global_fiducial_projection(
        projection,
        affine_zyx_um=affine,
        origin_zyx_um=origin,
        spacing_zyx_um=spacing,
    )
    assert datastore.load_global_cellpose_segmentation_image() is None
    datastore.save_global_cellpose_segmentation_image(masks)

    reopened = istDatastore(datastore.datastore_path)
    product = reopened.load_global_fiducial_projection(return_future=False)
    assert product is not None
    loaded_projection, loaded_affine, loaded_origin, loaded_spacing = product
    np.testing.assert_array_equal(loaded_projection, projection)
    np.testing.assert_allclose(loaded_affine, affine)
    np.testing.assert_allclose(loaded_origin, origin)
    np.testing.assert_allclose(loaded_spacing, spacing)
    lazy_masks = reopened.load_global_cellpose_segmentation_image(return_future=None)
    assert isinstance(lazy_masks, TensorStore)
    np.testing.assert_array_equal(lazy_masks.read().result(), masks)

    future = reopened.load_global_cellpose_segmentation_image()
    assert isinstance(future, Future)
    np.testing.assert_array_equal(future.result(), masks, strict=True)
    replacement = masks.copy()
    replacement[0, 0] = 3
    reopened.save_global_cellpose_segmentation_image(replacement)
    np.testing.assert_array_equal(
        reopened.load_global_cellpose_segmentation_image(return_future=False),
        replacement,
        strict=True,
    )

    scene = (
        open_group(reopened.fiducial_projection_path)
        .validate(strict=True)
        .ome_metadata()
    )
    assert isinstance(scene, v06.Scene)
    (link,) = scene.scene.coordinateTransformations
    assert isinstance(link, v06.SequenceTransformation)
    assert link.output == v06.CoordinateSystemRef(name="world")
    # ROI export places the YX projection at pixel Z=10 on the fused grid.
    axes, z_offset, world = link.transformations
    assert axes == v06.ProjectAxisTransformation(createdOutputs=[0])
    assert isinstance(z_offset, v06.TranslationTransformation)
    np.testing.assert_allclose(z_offset.translation, [15.15, 0, 0])
    assert world == v06.AffineTransformation(affine=affine[:3].tolist())

    path = reopened.fiducial_projection_image_path()
    image = open_group(path).ome_metadata(strict=True)
    labels = open_group(path / "labels").ome_metadata(strict=True)
    mask = open_group(path / "labels" / "cellpose").ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    assert labels == v06.LabelsGroup(labels=["cellpose"])
    assert isinstance(mask, v06.LabelImage)
    assert mask.image_label.source == v06.LabelSource(image="../../")
    assert mask.multiscales == image.multiscales
    grid = image.multiscales[0]
    assert [axis.name for axis in grid.axes] == ["y", "x"]
    assert all(axis.unit == "micrometer" for axis in grid.axes)
    dataset = grid.datasets[0]
    assert dataset.scale_transform == v06.ScaleTransformation(scale=[0.316, 0.316])
    assert dataset.translation_transform == v06.TranslationTransformation(
        translation=[21, 34]
    )


@pytest.mark.integration
@pytest.mark.gpu
def test_real_cellpose_segments_fused_projection_scene(
    image_datastore: istDatastore,
) -> None:
    """Segment a registered projection and reopen masks and world ROIs.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    import torch
    from roifile import roiread
    from scipy.ndimage import gaussian_filter
    from skimage import data

    from ist3d.cli.qi2lab_microscopes.segment_fiducial import run_cellpose
    from ist3d.DataRegistration import (
        DataRegistration,
        GlobalRegistrationConfig,
    )

    if not torch.cuda.is_available():
        pytest.skip("Cellpose integration requires CUDA")
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.107, 0.107, 0.107]
    cell = data.cell().astype(np.float32)
    texture = gaussian_filter(
        np.random.default_rng(41).random((54, *cell.shape), dtype=np.float32),
        sigma=(1, 2, 2),
    )
    texture -= texture.min()
    texture /= texture.max()
    volume = (200 * cell[None, :, :] + 7000 * texture).astype(np.uint16)
    # Tile 1 starts 166 pixels into the specimen, but its measured stage
    # position is 12 pixels short. Its first plane is also shifted by 3.
    for tile, (z_start, x_start, stage_x_px) in enumerate([(0, 0, 0), (3, 166, 154)]):
        image = volume[z_start : z_start + 48, :, x_start : x_start + 384]
        datastore.save_local_corrected_image(image, tile=tile, round=0)
        datastore.save_local_stage_position_zyx_um(
            [10, 20, 30 + stage_x_px * 0.107], np.eye(4), tile=tile, round=0
        )
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(
            registration_binning_zyx=(1, 2, 2), fusion_workers=1
        ),
    )
    registration.global_register(create_max_proj_tiff=True)
    affine, _, _ = datastore.load_global_coord_xforms_um(tile=1)
    assert affine is not None
    np.testing.assert_allclose(affine[:3, 3], np.array([3, 0, 12]) * 0.107, atol=0.22)
    run_cellpose(datastore.datastore_path, use_gpu=True, roi_multiprocessing=False)

    reopened = istDatastore(datastore.datastore_path)
    product = reopened.load_global_fiducial_projection(return_future=False)
    assert product is not None
    projection, affine, origin, spacing = product
    masks = reopened.load_global_cellpose_segmentation_image(return_future=False)
    assert isinstance(masks, np.ndarray) and isinstance(projection, np.ndarray)
    assert masks.shape == projection.shape
    assert np.count_nonzero(masks) > 0
    open_group(reopened.fiducial_projection_path).validate(strict=True)
    pixel_rois = roiread(reopened.cellpose_pixel_rois_path)
    world_rois = reopened.load_global_cellpose_roi_zip()
    assert isinstance(pixel_rois, list) and world_rois
    assert len(pixel_rois) == len(world_rois)
    np.testing.assert_allclose(affine, np.eye(4))
    assert np.all(np.abs(origin[1:]) > 1)
    for pixel_roi, world_xy in zip(pixel_rois, world_rois.values(), strict=True):
        expected_xy = (
            np.asarray(pixel_roi.coordinates()) * spacing[[2, 1]] + origin[[2, 1]]
        )
        np.testing.assert_allclose(world_xy, expected_xy, rtol=0, atol=0.011)

    # Run the full segmentation again on a freshly fused projection.
    registration.fuse_global_registered(create_max_proj_tiff=False)
    run_cellpose(datastore.datastore_path, use_gpu=True, roi_multiprocessing=False)
    reopened = istDatastore(datastore.datastore_path)
    assert reopened.datastore_state["SegmentedCells"]
    regenerated_masks = reopened.load_global_cellpose_segmentation_image(False)
    assert isinstance(regenerated_masks, np.ndarray)
    assert regenerated_masks.shape == projection.shape
    assert np.any(regenerated_masks)
    assert reopened.load_global_cellpose_roi_zip()
