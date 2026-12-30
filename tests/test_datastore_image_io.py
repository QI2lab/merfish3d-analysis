"""Datastore image coordinates and Zarr v3 persistence contracts."""

import json
import os

import numpy as np
import pytest
from yaozarrs import open_group

from ist3d import istDatastore


@pytest.mark.unit
@pytest.mark.parametrize(
    "values, ndim, fill, expected",
    [
        ([0.4, 0.2, 0.3], 2, 1, [0.2, 0.3]),
        ([12, 100, 200], 2, 0, [100, 200]),
        ([0.4, 0.2, 0.3], 3, 1, [0.4, 0.2, 0.3]),
        ([0.4, 0.2, 0.3], 5, 1, [1, 1, 0.4, 0.2, 0.3]),
        ([12, 100, 200], 5, 0, [0, 0, 12, 100, 200]),
        (None, 2, 1, [1, 1]),
    ],
)
def test_spatial_transform_matches_image_axes(values, ndim, fill, expected):
    """Spatial transform matches image axes.

    Parameters
    ----------
    values : array-like or None
        Transform components to normalize.
    ndim : int
        Dimensionality of the target image.
    fill : int
        Identity component for nonspatial axes.
    expected : list[float]
        Expected transform components for the target axes.
    """
    assert istDatastore._normalize_transform(values, ndim, fill) == expected


@pytest.mark.unit
@pytest.mark.parametrize("values", [[1], [1, 2], [1, 2, 3, 4]])
def test_incompatible_transform_is_rejected(values):
    """Incompatible transform is rejected.

    Parameters
    ----------
    values : array-like or None
        Transform components to normalize.
    """
    with pytest.raises(ValueError, match="transform"):
        istDatastore._normalize_transform(values, 3, 1)


@pytest.mark.unit
def test_failed_image_write_propagates_before_success_metadata(image_datastore):
    """Failed image write propagates before success metadata.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    scene = image_datastore.tile_scene_path
    scene.chmod(0o555)
    try:
        if os.access(scene, os.W_OK):
            pytest.skip("read-only permissions are not enforced for this user")
        with pytest.raises(OSError):
            image_datastore.save_local_corrected_image(
                np.ones((3, 4), dtype=np.uint16), tile=0, round=0
            )
    finally:
        scene.chmod(0o755)
    assert image_datastore.load_local_corrected_image(0, round=0) is None


@pytest.mark.unit
@pytest.mark.parametrize("spacing", [[0.315, 0.081, 0.081], [0.4, 0.2, 0.3]])
def test_ome_zarr_v3_write_and_all_read_modes(image_datastore, spacing):
    """Preserve OME-Zarr v3 pixels and calibration in every read mode.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with an initialized tile.
    spacing : list[float]
        ZYX voxel spacing in micrometers.
    """
    pixels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    image_datastore.voxel_size_zyx_um = spacing
    image_datastore.save_local_corrected_image(pixels, tile=0, round=0)
    path = image_datastore.local_image_path(0, "corrected_data", round=0)
    group = open_group(path)
    assert group.zarr_format == 3
    model = group.ome_metadata(strict=True)
    assert model.version == "0.6"
    multiscale = model.multiscales[0]
    assert [axis.name for axis in multiscale.axes] == list("zyx")
    assert all(axis.unit == "micrometer" for axis in multiscale.axes)
    assert multiscale.datasets[0].transform.scale == spacing
    assert not (path / ".zattrs").exists()
    for mode in (False, True, None):
        loaded = image_datastore.load_local_corrected_image(
            0, round=0, return_future=mode
        )
        if mode is True:
            loaded = loaded.result()
        elif mode is None:
            loaded = loaded[1:].read().result()
        np.testing.assert_array_equal(loaded, pixels[1:] if mode is None else pixels)


@pytest.mark.unit
@pytest.mark.parametrize(
    "native_spacing, downsampling, expected_spacing",
    [
        ([0.4, 0.2, 0.3], [1, 1, 1], [0.4, 0.2, 0.3]),
        ([0.4, 0.2, 0.3], [2, 2.5, 3], [0.8, 0.5, 0.9]),
        ([0.8, 0.25, 0.5], [1, 3, 2.5], [0.8, 0.75, 1.25]),
    ],
)
def test_mask_ome_spacing_matches_saved_downsampling(
    image_datastore, native_spacing, downsampling, expected_spacing
):
    """Mask OME spacing matches saved downsampling.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    native_spacing : list[float]
        Native ZYX voxel spacing in micrometers.
    downsampling : list[float]
        ZYX label downsampling factors.
    expected_spacing : list[float]
        Expected output ZYX spacing in micrometers.
    """
    from yaozarrs import v06

    datastore = image_datastore
    datastore.voxel_size_zyx_um = native_spacing
    masks = np.arange(48, dtype=np.uint32).reshape(6, 8)
    datastore.save_global_fiducial_projection(
        np.zeros_like(masks), np.eye(4), [0, 0, 0], expected_spacing
    )
    datastore.save_global_cellpose_segmentation_image(masks, downsampling)
    scene = open_group(datastore.fiducial_projection_path()).validate(strict=True)
    image_path = next(
        t.input.path
        for t in scene.ome_metadata().scene.coordinateTransformations
        if t.input.path is not None
    )
    labels = scene[image_path]["labels"]
    labels_model = labels.ome_metadata(strict=True)
    assert isinstance(labels_model, v06.LabelsGroup)
    model = labels[labels_model.labels[0]].ome_metadata(strict=True)
    assert isinstance(model, v06.LabelImage)
    multiscale = model.multiscales[0]
    assert [axis.name for axis in multiscale.axes] == list("yx")
    assert all(axis.unit == "micrometer" for axis in multiscale.axes)
    assert multiscale.datasets[0].transform.scale == expected_spacing[1:]
    np.testing.assert_array_equal(
        datastore.load_global_cellpose_segmentation_image(False), masks
    )


@pytest.mark.unit
@pytest.mark.parametrize("spacing", [[0.4, 0.2, 0.3], [0.8, 0.75, 1.25]])
def test_fused_image_writer_uses_caller_spacing_without_resampling(tmp_path, spacing):
    """Fused image writer uses caller spacing without resampling.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with an initialized tile.
    spacing : list[float]
        ZYX voxel spacing in micrometers.
    """
    datastore = istDatastore(tmp_path / "istdatastore")
    datastore.voxel_size_zyx_um = [0.4, 0.2, 0.3]
    pixels = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    datastore.save_global_fiducial_image(
        pixels,
        affine_zyx_um=np.eye(4),
        origin_zyx_um=np.zeros(3),
        spacing_zyx_um=spacing,
    )
    group = open_group(datastore.fused_image_path())
    multiscale = group.ome_metadata(strict=True).multiscales[0]
    assert multiscale.datasets[0].transform.scale == spacing
    assert list(group.attrs["spacing_zyx_um"]) == spacing
    loaded, _, _, loaded_spacing = datastore.load_global_fiducial_image(
        return_future=False
    )
    np.testing.assert_array_equal(loaded, pixels)
    np.testing.assert_array_equal(loaded_spacing, spacing)


@pytest.mark.unit
@pytest.mark.parametrize("factors", [[1, 2], [1, 0, 2], [1, -2, 2], [1, np.nan, 2]])
def test_invalid_mask_downsampling_is_rejected_before_writing(image_datastore, factors):
    """Invalid mask downsampling is rejected before writing.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    factors : list[float]
        Invalid ZYX downsampling factors.
    """
    datastore = image_datastore
    with pytest.raises(ValueError, match="Downsampling"):
        datastore.save_global_cellpose_segmentation_image(np.ones((3, 4)), factors)
    assert not datastore.fiducial_projection_path().exists()


@pytest.mark.unit
def test_missing_optional_json_is_distinct_from_corrupt_json(tmp_path):
    """Missing optional JSON is distinct from corrupt JSON.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    path = tmp_path / "attributes.json"
    assert istDatastore._load_from_json(path) == {}
    path.write_text('{"incomplete":')
    with pytest.raises(json.JSONDecodeError):
        istDatastore._load_from_json(path)


@pytest.mark.unit
def test_invalid_metadata_is_rejected_before_opening_output(tmp_path):
    """Invalid metadata is rejected before opening output.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    path = tmp_path / "attributes.json"
    with pytest.raises(TypeError):
        istDatastore._save_to_json({"invalid": object()}, path)
    assert not path.exists()


@pytest.mark.unit
@pytest.mark.parametrize("tile, round_index", [(-1, 0), (2, 0), (0, -1), (0, 2)])
def test_invalid_tile_or_round_index_returns_none(image_datastore, tile, round_index):
    """Invalid tile or round index returns None.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    tile : int
        Zero-based tile index.
    round_index : int
        Zero-based round index.
    """
    assert image_datastore.load_local_bit_linker(tile, round_index) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("masks", "error"),
    [
        (np.ones((1, 3, 4), dtype=np.uint16), "projection grid"),
        (np.ones((3, 4), dtype=float), "integer"),
    ],
)
def test_invalid_mask_does_not_publish_labels(image_datastore, masks, error):
    """Invalid mask does not publish labels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    masks : ndarray
        Invalid segmentation shape or dtype.
    error : str
        Expected grid or dtype validation message.
    """
    datastore = image_datastore
    datastore.save_global_fiducial_projection(
        np.zeros((3, 4), dtype=np.uint16),
        np.eye(4),
        [0, 0, 0],
        datastore.voxel_size_zyx_um,
    )
    with pytest.raises(ValueError, match=error):
        datastore.save_global_cellpose_segmentation_image(masks, [1, 1, 1])
    assert datastore.load_global_cellpose_segmentation_image(False) is None


@pytest.mark.unit
@pytest.mark.parametrize("tile, selection", [(-1, 0), (2, 0), (0, -1), (0, 2)])
@pytest.mark.parametrize("kind", ["round", "bit"])
def test_local_image_path_rejects_out_of_range_indices(
    image_datastore, tile, selection, kind
):
    """Reject out-of-range image selectors.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    tile : int
        Zero-based tile index.
    selection : int
        Round or bit index to test.
    kind : str
        Fiducial round or barcode bit selector.
    """
    datastore = image_datastore
    if kind == "bit" and selection == 2:
        selection = len(datastore.bit_ids)
    with pytest.raises(ValueError, match="Invalid"):
        datastore.local_image_path(tile, "corrected_data", **{kind: selection})


@pytest.mark.unit
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("kind", ["round", "bit"])
def test_local_image_path_accepts_first_and_last_indices(image_datastore, index, kind):
    """Local image path accepts first and last indices.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    index : int
        Zero-based tile and round or bit index.
    kind : str
        Fiducial round or barcode bit selector.
    """
    datastore = image_datastore
    pixels = np.full((2, 3, 4), index + 1, dtype=np.uint16)
    datastore.save_local_corrected_image(pixels, tile=index, **{kind: index})
    path = datastore.local_image_path(index, "corrected_data", **{kind: index})
    named_path = datastore.local_image_path(
        f"tile{index:04}", "corrected_data", **{kind: f"{kind}{index + 1:03}"}
    )
    assert path == named_path
    group = open_group(path)
    dataset = group.ome_metadata(strict=True).multiscales[0].datasets[0]
    np.testing.assert_array_equal(
        group[dataset.path].to_tensorstore().read().result(), pixels
    )
