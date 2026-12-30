import numpy as np
import pandas as pd
import pytest
from yaozarrs import open_group

from ist3d import istDatastore
from ist3d.utils.decode_warping import load_bit_round_transform_zyx_um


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
        saved = reopened.load_local_feature_predictor_spots(
            reopened.tile_ids[tile], reopened.bit_ids[bit]
        )
        assert frame.equals(saved)


@pytest.mark.integration
def test_ufish_image_and_spots_can_be_updated_independently(
    image_datastore: istDatastore,
) -> None:
    """Reopen updated U-FISH products and resolve their round for decoding.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    store = image_datastore
    bit = store.bit_ids[1]
    image = np.arange(2 * 8 * 8, dtype=np.uint16).reshape(2, 8, 8)
    scores = image.astype(np.float32) / image.size
    spots = pd.DataFrame({"z": [0], "y": [2], "x": [3]})
    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = [0.4, 0.2, -0.4]
    store.save_local_round_transform_zyx_um(transform, tile=0, round=1)
    store.save_local_corrected_image(image, tile=0, bit=bit)
    store.save_local_feature_predictor_image(
        scores, tile=0, bit=bit, source_image="corrected_data"
    )
    assert store.load_local_feature_predictor_spots(0, bit) is None
    store.save_local_feature_predictor_spots(spots, tile=0, bit=bit)

    store.save_local_feature_predictor_image(
        scores / 2, tile=0, bit=bit, source_image="corrected_data"
    )
    assert spots.equals(store.load_local_feature_predictor_spots(0, bit))
    updated = spots.assign(y=4, x=5)
    store.save_local_feature_predictor_spots(updated, tile=0, bit=bit)

    reopened = istDatastore(store.datastore_path)
    open_group(reopened.tile_scene_path).validate(strict=True)
    round_id, saved = load_bit_round_transform_zyx_um(reopened, tile=0, bit_id=bit)
    assert round_id == reopened.round_ids[1]
    np.testing.assert_array_equal(saved, transform)
    readout, prediction = reopened.load_local_decode_images(0, bit, return_future=False)
    np.testing.assert_array_equal(readout, image, strict=True)
    np.testing.assert_array_equal(prediction, scores / 2, strict=True)
    assert updated.equals(reopened.load_local_feature_predictor_spots(0, bit))
