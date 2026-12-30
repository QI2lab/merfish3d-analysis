"""Acquisition metadata used for decoding and flatfield estimation."""

import numpy as np
import pytest

from ist3d import istDatastore


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_reopen_codebook_in_bit_order(
    image_datastore: istDatastore,
    six_bit_codewords: np.ndarray,
) -> None:
    """Keep gene IDs associated with the acquired bits across rounds.

    Parameters
    ----------
    image_datastore : istDatastore
        Two genes measured in three rounds.
    six_bit_codewords : numpy.ndarray
        Binary readouts in bit order before writing the acquisition.
    """
    store = istDatastore(image_datastore.datastore_path)
    codebook = store.codebook
    assert codebook is not None and codebook.equals(image_datastore.codebook)
    assert codebook["gene_id"].tolist() == ["A", "B"]
    np.testing.assert_array_equal(codebook.iloc[:, 1:], six_bit_codewords[:2])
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
