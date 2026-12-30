import numpy as np
import pandas as pd
import pytest

from ist3d import istDatastore


@pytest.mark.unit
def test_feature_predictor_spots_preserve_tile_and_bit_on_reopen(
    image_datastore: istDatastore,
) -> None:
    """Feature predictor spots preserve tile and bit on reopen.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    expected = {}
    for tile in range(2):
        for bit in range(2):
            frame = pd.DataFrame(
                {"z": [tile + 0.5], "y": [bit + 1.5], "x": [tile * 10 + bit]}
            )
            image_datastore.save_local_feature_predictor_spots(frame, tile, bit)
            expected[(tile, bit)] = frame

    reopened = istDatastore(image_datastore.datastore_path)
    for (tile, bit), frame in expected.items():
        pd.testing.assert_frame_equal(
            reopened.load_local_feature_predictor_spots(
                reopened.tile_ids[tile], reopened.bit_ids[bit]
            ),
            frame,
        )


@pytest.mark.integration
def test_ufish_image_and_spots_can_be_updated_independently(
    image_datastore: istDatastore,
) -> None:
    """Read each saved U-FISH product before and after replacing it.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    store = image_datastore
    image = np.ones((2, 8, 8), dtype=np.float32)
    spots = pd.DataFrame({"z": [0], "y": [2], "x": [3]})
    store.save_local_corrected_image(image, tile=0, bit=0)
    store.save_local_feature_predictor_image(
        image, tile=0, bit=0, source_image="corrected_data"
    )
    assert store.load_local_feature_predictor_spots(0, 0) is None
    store.save_local_feature_predictor_spots(spots, tile=0, bit=0)

    store.save_local_feature_predictor_image(
        image / 2, tile=0, bit=0, source_image="corrected_data"
    )
    pd.testing.assert_frame_equal(store.load_local_feature_predictor_spots(0, 0), spots)
    updated = spots.assign(y=4, x=5)
    store.save_local_feature_predictor_spots(updated, tile=0, bit=0)
    pd.testing.assert_frame_equal(
        store.load_local_feature_predictor_spots(0, 0), updated
    )
    np.testing.assert_array_equal(
        store.load_local_feature_predictor_image(0, 0, return_future=False), image / 2
    )
