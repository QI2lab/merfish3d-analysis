from collections.abc import Iterable
from contextlib import nullcontext
from itertools import product

import numpy as np
import pytest
from tensorstore import Future

from ist3d import istDatastore
from ist3d.utils import imageprocessing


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
    assert image_datastore.flatfield_rounds == expected


@pytest.mark.unit
@pytest.mark.parametrize("limit,empty_count", [(1, 0), (2, 0), (2, 1), (2, 2)])
def test_fiducial_sampling_is_capped_but_corrects_every_tile(
    image_datastore: istDatastore,
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
    empty_count: int,
) -> None:
    """Sample distinct signal tiles across rounds and correct every image.

    Parameters
    ----------
    image_datastore : istDatastore
        Two rounds and two tiles with three optical channels.
    monkeypatch : pytest.MonkeyPatch
        Capture the training images selected for each channel.
    limit : int
        Maximum number of flatfield training images.
    empty_count : int
        Number of fiducial tiles containing only background.
    """
    datastore = image_datastore
    pixels = np.empty((2, 2, 3, 3, 32, 48), dtype=np.uint16)
    for r, tile in product(range(2), repeat=2):
        # The background identifies the round and tile selected for fitting.
        pixels[r, tile] = 100 + 10 * r + tile
        for channel in range(3):
            image = pixels[r, tile, channel]
            if channel == 0 and tile >= empty_count:
                image[:, 12:20, 18:26] += 1000
            datastore.save_local_corrected_image(image, tile, round=r, channel=channel)

    samples = []

    def estimate(images: Iterable[Future[np.ndarray]]) -> np.ndarray:
        """Record sampled intensities and return a known flatfield.

        Parameters
        ----------
        images : Iterable[Future]
            Pending reads of selected ZYX flatfield training images.
        """
        samples.append(
            [divmod(int(image.result()[0, 0, 0]) - 100, 10) for image in images]
        )
        return np.full((32, 48), 0.5, dtype=np.float32)

    monkeypatch.setattr(imageprocessing, "estimate_shading", estimate)
    available = 2 - empty_count
    if not available:
        context = pytest.raises(ValueError, match="No fiducial tiles")
    elif available < min(2, limit):
        context = pytest.warns(UserWarning, match="Only")
    else:
        context = nullcontext()
    with context:
        imageprocessing.estimate_and_apply_illumination(datastore, limit)

    datastore = istDatastore(datastore.datastore_path)
    assert datastore.flatfield_tile_ids == [
        datastore.tile_ids[tile] for tile in range(empty_count, 2)
    ]
    if not available:
        assert samples == []
        return
    np.testing.assert_array_equal(
        datastore.channel_shading_maps, np.full((3, 32, 48), 0.5, dtype=np.float32)
    )
    assert len(samples) == 3
    for channel, sampled in enumerate(samples):
        rounds, tiles = zip(*sampled, strict=True)
        assert len(sampled) == len(set(tiles)) == min(available, limit)
        assert set(tiles) <= set(range(empty_count, 2))
        if channel == 0:
            assert set(rounds) == {0}
        else:
            assert len(set(rounds)) == len(sampled)

    for r, tile, channel in product(range(2), range(2), range(3)):
        actual = datastore.load_local_corrected_image(
            tile, round=r, channel=channel, return_future=False
        )
        np.testing.assert_array_equal(actual, 2 * pixels[r, tile, channel])
        metadata = datastore.load_local_image_metadata(tile, round=r, channel=channel)
        assert metadata["shading_correction"]
