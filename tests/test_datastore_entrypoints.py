"""Viewer entry point opens acquisition metadata and images from real stores."""

import numpy as np
import pytest

from ist3d import istDatastore
from ist3d.viewer.datastore import load_datastore_for_viewer


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_viewer_opens_renamed_datastore(image_datastore: istDatastore) -> None:
    """Read selector metadata and a tile after moving the datastore.

    Parameters
    ----------
    image_datastore : istDatastore
        Two genes with distinct four-bit patterns across three rounds.
    """
    image = np.arange(4 * 8 * 8, dtype=np.uint16).reshape(4, 8, 8)
    image_datastore.save_local_corrected_image(image, tile=0, round=0)
    path = image_datastore.datastore_path
    renamed = path.rename(path.with_name("custom_store"))

    result = load_datastore_for_viewer(renamed)
    assert result.datastore_path == renamed
    codebook = result.datastore.codebook
    order = result.datastore.experiment_order
    assert codebook is not None and codebook.equals(image_datastore.codebook)
    assert order is not None and order.equals(image_datastore.experiment_order)
    assert result.options.tile_ids == tuple(image_datastore.tile_ids)
    assert result.options.round_ids == tuple(image_datastore.round_ids)
    assert result.options.bit_ids == tuple(image_datastore.bit_ids)
    assert result.options.transcript_gene_to_bits == {
        "A": ["bit001", "bit002", "bit003", "bit004"],
        "B": ["bit001", "bit002", "bit005", "bit006"],
    }
    assert result.options.components["Calibrations"]
    np.testing.assert_array_equal(
        result.datastore.load_local_corrected_image(
            tile=0, round=0, return_future=False
        ),
        image,
    )
