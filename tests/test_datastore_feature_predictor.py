import numpy as np
import pandas as pd
import pytest


@pytest.mark.unit
def test_feature_predictor_spot_directory_creation_is_idempotent(image_datastore):
    """Feature predictor spot directory creation is idempotent.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    spot_df = pd.DataFrame({"z": [1], "y": [2], "x": [3]})
    for _ in range(2):
        image_datastore.save_local_feature_predictor_spots(
            spot_df, tile="tile0000", bit="bit001"
        )
    pd.testing.assert_frame_equal(
        image_datastore.load_local_feature_predictor_spots(
            tile="tile0000", bit="bit001"
        ),
        spot_df,
    )


@pytest.mark.unit
def test_feature_predictor_spots_preserve_tile_and_bit_on_reopen(image_datastore):
    """Feature predictor spots preserve tile and bit on reopen.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from ist3d import istDatastore

    expected = {}
    for tile in range(2):
        for bit in range(2):
            frame = pd.DataFrame(
                {"z": [tile + 0.5], "y": [bit + 1.5], "x": [tile * 10 + bit]}
            )
            image_datastore.save_local_feature_predictor_spots(frame, tile, bit)
            expected[(tile, bit)] = frame

    root = image_datastore.datastore_path / "ufish" / "localizations"
    assert (root / "tile0000" / "bit001.parquet").is_file()
    assert (root / "tile0001" / "bit002.parquet").is_file()
    reopened = istDatastore(image_datastore.datastore_path)
    for (tile, bit), frame in expected.items():
        tile_id = f"tile{tile:04d}"
        bit_id = f"bit{bit + 1:03d}"
        pd.testing.assert_frame_equal(
            reopened.load_local_feature_predictor_spots(tile_id, bit_id), frame
        )


@pytest.mark.integration
def test_ufish_image_and_spots_can_be_updated_independently(image_datastore) -> None:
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


@pytest.mark.integration
def test_resume_requires_both_ufish_outputs(image_datastore) -> None:
    """A complete readout has a prediction image and a spot table.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from ist3d.DataRegistration import DataRegistration

    store = image_datastore
    registration = DataRegistration(store, decon_readout=False, verbose=0)
    image = np.ones((2, 8, 8), dtype=np.float32)
    spots = pd.DataFrame({"z": [0], "y": [2], "x": [3]})
    store.save_local_corrected_image(image, tile=0, bit=0)
    store.save_local_feature_predictor_spots(spots, tile=0, bit=0)
    assert not registration._has_valid_feature_predictor_outputs("tile0000", "bit001")
    store.save_local_feature_predictor_image(
        image, tile=0, bit=0, source_image="corrected_data"
    )
    assert registration._has_valid_feature_predictor_outputs("tile0000", "bit001")


@pytest.mark.integration
def test_failed_spot_write_preserves_previous_table(image_datastore) -> None:
    """A failed Parquet write leaves the previous spot table readable.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    import os
    import subprocess
    import sys

    if os.name != "posix":
        pytest.skip("File size limits require POSIX")
    datastore = image_datastore
    spots = pd.DataFrame({"z": [0], "y": [2], "x": [3]})
    datastore.save_local_feature_predictor_spots(spots, tile=0, bit=0)
    script = """
import errno
import resource
import sys
import pandas as pd
from ist3d import istDatastore

datastore = istDatastore(sys.argv[1])
_, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
resource.setrlimit(resource.RLIMIT_FSIZE, (0, hard_limit))
try:
    datastore.save_local_feature_predictor_spots(
        pd.DataFrame({'z': [0], 'y': [4], 'x': [5]}), tile=0, bit=0
    )
except OSError as exc:
    assert exc.errno == errno.EFBIG
else:
    raise AssertionError('expected a file-size limit error')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(datastore.datastore_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    pd.testing.assert_frame_equal(
        datastore.load_local_feature_predictor_spots(0, 0), spots
    )
