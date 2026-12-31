"""Normalization sampling with stored signal and background-only tiles."""

import numpy as np
import pytest

from ist3d import istDecode

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.parametrize("image_datastore", ["six_tiles"], indirect=True),
]


@pytest.fixture(params=["iterative", "cosid"])
def decoder(image_datastore, request):
    """Populate tiles with and without fiducial signal.

    Parameters
    ----------
    image_datastore : istDatastore
        Six-tile synthetic acquisition.
    request : pytest.FixtureRequest
        Selected decoder method.
    """
    for tile in range(6):
        image = np.full((3, 32, 48), 100, dtype=np.uint16)
        if tile in (2, 4, 5):
            image[1, 12:20, 18:26] = 1000
        image_datastore.save_local_corrected_image(image, tile=tile, round=0)
    return istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=1,
        verbose=0,
        decoder=request.param,
        normalization_features="cells" if request.param == "iterative" else "all",
    )


@pytest.mark.unit
def test_normalization_replaces_empty_tiles_using_only_fiducials(decoder):
    """Normalization replaces empty tiles using only fiducials.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    """
    assert len(set(decoder._select_normalization_tiles(2))) == 2
    assert set(decoder._select_normalization_tiles(2)).issubset({2, 4, 5})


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
def test_normalization_rejects_no_signal_and_honors_z_range(decoder):
    """Normalization rejects no signal and honors z range.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    """
    decoder._z_slice = slice(0, 1)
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
def test_normalization_selects_persisted_fiducial_signal(decoder, deconvolved):
    """Normalization selects persisted fiducial signal.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    deconvolved : bool
        Use a saved deconvolved fiducial for signal screening.
    """
    datastore = decoder._datastore
    if deconvolved:
        for tile in range(datastore.num_tiles):
            image = datastore.load_local_corrected_image(
                tile=tile, round=0, return_future=False
            )
            datastore.save_local_deconvolved_image(image, tile=tile, round=0)
    assert decoder._select_normalization_tiles(1)[0] in {2, 4, 5}


@pytest.mark.unit
@pytest.mark.parametrize("has_cell", [False, True])
def test_normalization_screens_fiducial_signal_inside_cell_mask(decoder, has_cell):
    """Normalization screens fiducial signal inside cell mask.

    Parameters
    ----------
    decoder : istDecode
        Decoder of the synthetic four-bit codebook.
    has_cell : bool
        Include a cell mask enclosing the fiducial signal.
    """
    if decoder.decoder != "iterative":
        pytest.skip("cell-restricted training is ist3d-iterative-only")
    from roifile import ImagejRoi, roiwrite

    roi_path = decoder._datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    # At 0.4 µm per pixel the fiducial spans X 7.2 to 10.0 µm and Y 4.8 to 7.6 µm.
    rois = (
        [ImagejRoi.frompoints([[6, 3], [12, 3], [12, 9], [6, 9]])] if has_cell else []
    )
    roiwrite(roi_path, rois, mode="w")
    if has_cell:
        assert decoder._select_normalization_tiles(1, [4]) == [4]
    else:
        with pytest.raises(ValueError, match="No normalization tiles"):
            decoder._select_normalization_tiles(1, [4])
