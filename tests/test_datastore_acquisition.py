"""Acquisition metadata used for decoding and flatfield estimation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ist3d import istDatastore


@pytest.mark.unit
def test_reopen_acquisition_metadata(
    tmp_path: Path, six_bit_codewords: np.ndarray
) -> None:
    """Preserve the microscope settings and codebook of a three-round acquisition.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the new acquisition.
    six_bit_codewords : numpy.ndarray
        Binary readouts in bit order before writing the acquisition.
    """
    acquisition = istDatastore(tmp_path / "istdatastore")
    acquisition.microscope_type = "3D"
    acquisition.camera_model = "orcav3"
    acquisition.binning = 2
    acquisition.e_per_ADU = 0.46
    acquisition.na = 1.4
    acquisition.ri = 1.51
    acquisition.voxel_size_zyx_um = [0.4, 0.216, 0.216]
    acquisition.tile_overlap = 0.15
    acquisition.num_tiles = 2
    acquisition.channels_in_data = ["alexa488", "atto565", "alexa647"]
    acquisition.experiment_order = [[1, 1, 2], [2, 3, 4], [3, 5, 6]]
    acquisition.segmentation_sources = {"nucleus": (0, 0)}
    genes = ["A", "B", "C"]
    acquisition.codebook = pd.DataFrame(six_bit_codewords, index=genes).reset_index()
    acquisition.initialize_acquisition()

    store = istDatastore(acquisition.datastore_path)
    assert store.microscope_type == "3D"
    assert store.camera_model == "orcav3"
    assert store.binning == 2
    assert store.e_per_ADU == 0.46
    assert store.na == 1.4
    assert store.ri == 1.51
    assert store.tile_overlap == 0.15
    assert store.channels_in_data == ["alexa488", "atto565", "alexa647"]
    assert store.segmentation_sources == {"nucleus": (0, 0)}
    codebook = store.codebook
    assert codebook is not None and codebook.equals(acquisition.codebook)
    assert codebook["gene_id"].tolist() == genes
    np.testing.assert_array_equal(codebook.iloc[:, 1:], six_bit_codewords)
    assert store.bit_ids == ["bit001", "bit002", "bit003", "bit004", "bit005", "bit006"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "image_datastore,expected",
    [
        ("zero_slot", [([0], [0, 1]), ([0, 1], [0, 1]), ([1], [1])]),
        ("segmentation", [([0], [0, 1, 2]), ([0, 1], [0, 1, 2]), ([0, 1], [0, 1, 2])]),
    ],
    indirect=["image_datastore"],
)
def test_flatfield_rounds_by_channel(
    image_datastore: istDatastore, expected: list[tuple[list[int], list[int]]]
) -> None:
    """Fit on barcoded rounds and correct dedicated stains on the same channel.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with empty or stain-only slots.
    expected : list of pairs of lists of int
        Zero-based fit and correction rounds per channel.
    """
    tile = image_datastore.num_tiles - 1
    image_datastore.flatfield_tile_ids = [tile]
    reopened = istDatastore(image_datastore.datastore_path)
    assert reopened.flatfield_tile_ids == [reopened.tile_ids[tile]]
    assert reopened.flatfield_rounds == expected
