"""Calibration and metadata errors fail at their responsible datastore boundary."""

import os

import numpy as np
import pytest

from ist3d import istDatastore


@pytest.mark.unit
@pytest.mark.parametrize("value", [[0.4, 0, 0.2], [0.4, np.nan, 0.2]])
def test_invalid_voxel_calibration_does_not_replace_valid_calibration(tmp_path, value):
    """Invalid voxel calibration does not replace valid calibration.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    value : list of float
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
