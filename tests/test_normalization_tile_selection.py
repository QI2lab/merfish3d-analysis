"""Normalization sampling with stored signal and background-only tiles."""

import numpy as np
import pytest

from ist3d import istDecode

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.parametrize("image_datastore", ["six_tiles"], indirect=True),
]


@pytest.fixture
def fiducial_tiles(image_datastore):
    """Populate tiles with and without fiducial signal.

    Parameters
    ----------
    image_datastore : istDatastore
        Six-tile synthetic acquisition.
    """
    for tile in range(image_datastore.num_tiles):
        image = np.full((3, 32, 48), 100, dtype=np.uint16)
        if tile in (2, 4, 5):
            image[1, 12:20, 18:26] = 1000
        image_datastore.save_local_corrected_image(image, tile=tile, round=0)
    return image_datastore


@pytest.fixture(params=["iterative", "cosid"])
def decoder(fiducial_tiles, request):
    """Set up a decoder for fiducial screening.

    Parameters
    ----------
    fiducial_tiles : istDatastore
        Acquisition with three signal-containing tiles.
    request : pytest.FixtureRequest
        Selected decoder method.
    """
    return istDecode(fiducial_tiles, merfish_bits=4, verbose=0, decoder=request.param)


@pytest.mark.unit
def test_normalization_replaces_empty_tiles_using_only_fiducials(decoder):
    """Normalization replaces empty tiles using only fiducials.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    """
    tiles = decoder._select_normalization_tiles(2)
    assert len(set(tiles)) == 2
    assert set(tiles).issubset({2, 4, 5})


@pytest.mark.unit
def test_normalization_exhausts_candidates_without_replacement(decoder):
    """Normalization exhausts candidates without replacement.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    """
    with pytest.warns(UserWarning, match="Only 3 of 5"):
        assert set(decoder._select_normalization_tiles(5)) == {2, 4, 5}


@pytest.mark.unit
def test_explicit_normalization_candidates_are_restricted_and_deduplicated(decoder):
    """Explicit normalization candidates are restricted and deduplicated.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    """
    assert decoder._select_normalization_tiles(1, [4, 4, 2]) == [4, 2]


@pytest.mark.unit
def test_normalization_rejects_no_signal_and_honors_z_range(fiducial_tiles):
    """Exclude signal outside the selected Z range.

    Parameters
    ----------
    fiducial_tiles : istDatastore
        Acquisition with all signal on the second plane.
    """
    decoder = istDecode(fiducial_tiles, merfish_bits=4, z_range=(0, 1))
    with pytest.raises(ValueError, match="No normalization tiles"):
        decoder._select_normalization_tiles(2)


@pytest.mark.unit
@pytest.mark.parametrize("indices", [[], [-1], [6]])
def test_normalization_rejects_empty_or_invalid_candidate_indices(decoder, indices):
    """Normalization rejects empty or invalid candidate indices.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    indices : list[int]
        Invalid or empty candidate tile indices.
    """
    with pytest.raises(ValueError):
        decoder._select_normalization_tiles(2, indices)


@pytest.mark.unit
@pytest.mark.parametrize("deconvolved", [False, True])
def test_normalization_selects_persisted_fiducial_signal(
    decoder, fiducial_tiles, deconvolved
):
    """Normalization selects persisted fiducial signal.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    fiducial_tiles : istDatastore
        Acquisition containing corrected fiducials.
    deconvolved : bool
        Use a saved deconvolved fiducial for signal screening.
    """
    if deconvolved:
        for tile in range(fiducial_tiles.num_tiles):
            image = fiducial_tiles.load_local_corrected_image(
                tile=tile, round=0, return_future=False
            )
            fiducial_tiles.save_local_deconvolved_image(image, tile=tile, round=0)
    assert decoder._select_normalization_tiles(1)[0] in {2, 4, 5}
