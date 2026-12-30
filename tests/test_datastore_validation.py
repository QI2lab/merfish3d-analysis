"""Calibration and metadata errors fail at their responsible datastore boundary."""

import json
import os

import numpy as np
import pytest

from ist3d import __version__, istDatastore


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [
        0.4,
        [],
        [0.4, 0.2],
        [[0.4, 0.2, 0.2]],
        [0.4, 0, 0.2],
        [0.4, -1, 0.2],
        [0.4, np.nan, 0.2],
        [0.4, np.inf, 0.2],
        [0.4, 0.0001, 0.2],
    ],
)
def test_invalid_voxel_calibration_does_not_replace_valid_calibration(tmp_path, value):
    """Invalid voxel calibration does not replace valid calibration.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    value : float or array-like
        Invalid ZYX voxel spacing in micrometers.
    """
    datastore = istDatastore(tmp_path / "store")
    datastore.voxel_size_zyx_um = [0.4, 0.2, 0.2]
    path = (
        datastore.datastore_path / "acquisition/acquisition_metadata/acquisition.json"
    )
    before = path.read_bytes()
    with pytest.raises(ValueError, match="voxel"):
        datastore.voxel_size_zyx_um = value
    assert datastore.voxel_size_zyx_um == [0.4, 0.2, 0.2]
    assert path.read_bytes() == before


@pytest.mark.unit
@pytest.mark.parametrize("value", [0.4, [0.4, np.nan, 0.2], [0.4, 0, 0.2]])
def test_invalid_stored_voxel_calibration_is_not_exposed_as_usable(
    image_datastore, value
):
    """Invalid stored voxel calibration is not exposed as usable.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    value : float or array-like
        Invalid persisted ZYX voxel spacing.
    """
    path = (
        image_datastore.datastore_path
        / "acquisition/acquisition_metadata/acquisition.json"
    )
    metadata = json.loads(path.read_text())
    metadata["voxel_size_zyx_um"] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="voxel"):
        istDatastore(image_datastore.datastore_path)


@pytest.mark.unit
def test_missing_required_calibration_metadata_is_not_optional(tmp_path):
    """Missing required calibration metadata is not optional.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    datastore = istDatastore(tmp_path / "store")
    (
        datastore.datastore_path / "acquisition/acquisition_metadata/acquisition.json"
    ).unlink()
    datastore.datastore_state = {"Calibrations": True}
    with pytest.raises(FileNotFoundError, match="Calibration"):
        istDatastore(datastore.datastore_path, validate=False)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name, cache_name, value, image_path",
    [
        ("noise_map", "_noise_map", np.ones((3, 4)), "camera/camera_noise.ome.zarr"),
        (
            "channel_shading_maps",
            "_shading_maps",
            np.ones((1, 3, 4)),
            "shading/shading_maps.ome.zarr",
        ),
        ("channel_psfs", "_psfs", [np.ones((2, 3, 4))], "psfs/images/psf_000.ome.zarr"),
    ],
)
def test_failed_calibration_image_write_does_not_update_cache(
    image_datastore, name, cache_name, value, image_path
):
    """Failed calibration image write does not update cache.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    name : str
        Calibration property to update.
    cache_name : str
        Attribute holding the cached calibration image.
    value : ndarray or list[ndarray]
        Replacement calibration image or PSF list.
    image_path : str
        Calibration image path relative to the datastore.
    """
    datastore = image_datastore
    original = [np.zeros((2, 3, 4))] if name == "channel_psfs" else np.zeros((1, 3, 4))
    setattr(datastore, name, original)
    previous = getattr(datastore, cache_name)
    state = dict(datastore.datastore_state)
    path = datastore.datastore_path / image_path
    path.rename(path.with_name(path.name + ".backup"))
    path.write_text("not a directory")
    with pytest.raises(OSError):
        setattr(datastore, name, value)
    assert getattr(datastore, cache_name) is previous
    assert datastore.datastore_state == state


@pytest.mark.unit
def test_processing_flags_cannot_change_datastore_version(image_datastore):
    """Reject a version change without altering the cache or stored state.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    state = image_datastore.datastore_state
    state["Version"] = "0.0.0"
    with pytest.raises(ValueError, match="version"):
        image_datastore.datastore_state = state
    assert image_datastore.datastore_state["Version"] == __version__
    reopened = istDatastore(image_datastore.datastore_path)
    assert reopened.datastore_state == image_datastore.datastore_state


@pytest.mark.unit
def test_failed_state_write_does_not_change_cached_success_flags(image_datastore):
    """Failed state write does not change cached success flags.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    previous = dict(datastore.datastore_state)
    state_dir = datastore.datastore_path / "datastore_state"
    state_dir.rename(state_dir.with_name("unavailable_state"))
    with pytest.raises(FileNotFoundError):
        datastore.datastore_state = {"Fused": True}
    assert datastore.datastore_state == previous


@pytest.mark.unit
def test_failed_voxel_metadata_write_preserves_cached_calibration(image_datastore):
    """Failed voxel metadata write preserves cached calibration.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.4, 0.2, 0.2]
    path = (
        datastore.datastore_path / "acquisition/acquisition_metadata/acquisition.json"
    )
    path.chmod(0o444)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("read-only permissions are not enforced for this user")
        with pytest.raises(PermissionError):
            datastore.voxel_size_zyx_um = [0.8, 0.4, 0.4]
    finally:
        path.chmod(0o644)
    assert datastore.voxel_size_zyx_um == [0.4, 0.2, 0.2]


@pytest.mark.unit
def test_native_products_cannot_replace_a_shared_grid(image_datastore):
    """Reject a mismatched derived image or a change to its source grid.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition with readout bits.
    """
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    image_datastore.save_local_corrected_image(pixels, tile=0, bit=0)
    with pytest.raises(ValueError, match="shape mismatch"):
        image_datastore.save_local_deconvolved_image(pixels[0], tile=0, bit=0)
    image_datastore.save_local_feature_predictor_image(
        pixels.astype(np.float32), tile=0, bit=0
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        image_datastore.save_local_corrected_image(pixels[0], tile=0, bit=0)
    reopened = istDatastore(image_datastore.datastore_path)
    np.testing.assert_array_equal(
        reopened.load_local_corrected_image(0, bit=0, return_future=False), pixels
    )
    assert reopened.load_local_deconvolved_image(0, bit=0) is None


@pytest.mark.unit
@pytest.mark.parametrize("metadata_file", ["zarr.json", "0/zarr.json"])
def test_corrupt_image_metadata_is_not_reported_as_a_valid_shape(
    image_datastore, metadata_file
):
    """Corrupt image metadata is not reported as a valid shape.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with an initialized tile.
    metadata_file : str
        Relative metadata file path to corrupt.
    """
    pixels = np.ones((2, 3, 4), dtype=np.uint16)
    image_datastore.save_local_corrected_image(pixels, tile=0, round=0)
    path = image_datastore.local_image_path(0, "corrected_data", round=0)
    (path / metadata_file).write_text('{"broken":')
    with pytest.raises(ValueError):
        istDatastore.image_shape(path)


@pytest.mark.unit
def test_fused_state_requires_projection_scene_when_reopening(image_datastore):
    """Fused state requires projection scene when reopening.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    datastore.save_global_fiducial_image(
        np.ones((2, 3, 4), dtype=np.uint16),
        affine_zyx_um=np.eye(4),
        origin_zyx_um=[0, 0, 0],
        spacing_zyx_um=datastore.voxel_size_zyx_um,
    )
    datastore.datastore_state = {"Fused": True}
    assert not datastore.fiducial_projection_path().exists()

    with pytest.raises(FileNotFoundError, match=r"[Pp]rojection"):
        istDatastore(datastore.datastore_path, validate=True)


@pytest.mark.unit
def test_segmented_state_requires_cellpose_labels_when_reopening(image_datastore):
    """Segmented state requires Cellpose labels when reopening.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from roifile import roiwrite

    datastore = image_datastore
    datastore.save_global_fiducial_projection(
        np.ones((3, 4), dtype=np.uint16),
        affine_zyx_um=np.eye(4),
        origin_zyx_um=[0, 0, 0],
        spacing_zyx_um=datastore.voxel_size_zyx_um,
    )
    roi_path = datastore.cellpose_global_rois_path()
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(roi_path, [], mode="w")
    datastore.datastore_state = {"SegmentedCells": True}
    assert datastore.load_global_cellpose_segmentation_image(False) is None

    with pytest.raises(FileNotFoundError, match="Cellpose"):
        istDatastore(datastore.datastore_path, validate=True)
