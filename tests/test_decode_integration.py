"""Decode, filter and assign transcripts in on-disk acquisitions."""

import pandas as pd
import pytest
from roifile import ImagejRoi, roiwrite

from ist3d import istDatastore, istDecode


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_filter_and_assign_world_coordinates(image_datastore):
    """Merge overlapping tiles before assigning strict Cellpose interiors.

    Parameters
    ----------
    image_datastore : istDatastore
        Two tiles with a shared six-bit codebook.
    """
    ds = image_datastore
    for tile, xs in enumerate(([1, 2, 3], [3.25, 6, 8])):
        ds.save_local_decoded_spots(
            pd.DataFrame(
                {
                    "tile_idx": tile,
                    "global_x": xs,
                    "global_y": 12.0,
                    "global_z": 0.5,
                    "gene_id": "A",
                    "area": 9,
                    "magnitude_mean": 1.5,
                    "distance_min": 0.1 + tile * 0.1,
                }
            ),
            tile=tile,
            decode_run_key="cells",
        )
    outlines = ds.cellpose_global_rois_path
    outlines.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(
        outlines,
        [
            ImagejRoi.frompoints([[1, 10], [4, 10], [4, 14], [1, 14]]),
            ImagejRoi.frompoints([[2, 11], [7, 11], [7, 13], [2, 13]]),
        ],
    )
    decoder = istDecode(ds, merfish_bits=6, decoder="cosid", decode_run_key="cells")
    decoder.optimize_filtering()
    reopened = istDatastore(ds.datastore_path)
    calls = reopened.load_global_filtered_decoded_spots(decode_run_key="cells")
    assert calls.global_x.tolist() == [1, 2, 3, 6, 8]
    assert calls.cell_id.tolist() == [0, 1, 1, 2, 0]
    assert len(reopened.load_local_decoded_spots(tile=1, decode_run_key="cells")) == 3
