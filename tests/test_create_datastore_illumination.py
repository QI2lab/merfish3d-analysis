from collections.abc import Iterable
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ndstorage import NDTiffDataset
from tensorstore import Future

from ist3d import istDatastore
from ist3d.cli.qi2lab_microscopes import create_datastore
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int, empty_count: int
) -> None:
    """Sample distinct signal tiles across rounds and correct every image.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    monkeypatch : pytest.MonkeyPatch
        Capture the training images selected for each channel.
    limit : int
        Maximum number of flatfield training images.
    empty_count : int
        Number of fiducial tiles containing only background.
    """
    metadata = {
        "Camera-CameraName": "C13440-20CU",
        "Camera-CONVERSION FACTOR COEFF": 1.0,
        "Camera-CONVERSION FACTOR OFFSET": 0.0,
        "PixelSizeUm": 0.2,
        "PixelSizeAffine": "0.2;0;0;0;0.2;0",
        "YPosition_um_Intended": 0.0,
        "XYStage-TransposeMirrorX": "0",
        "XYStage-TransposeMirrorY": "0",
    }
    channels = ("F-Blue", "F-Yellow", "F-Red")
    for r, tile in product(range(2), repeat=2):
        base = f"acquisition_r{r + 1:04d}_tile{tile:04d}"
        raw_path = tmp_path / f"{base}_1"
        acquisition = NDTiffDataset(str(raw_path), summary_metadata={}, writable=True)
        for z in range(3):
            for channel in channels:
                # The background identifies the source round and tile in the fit.
                pixels = np.full((32, 48), 100 + 10 * r + tile, dtype=np.uint16)
                if channel == "F-Blue" and tile >= empty_count:
                    pixels[12:20, 18:26] += 1000
                acquisition.put_image(
                    {"z": z, "channel": channel},
                    pixels,
                    {
                        **metadata,
                        "XPosition_um_Intended": tile * 8.0,
                        "ZPosition_um_Intended": float(z),
                    },
                )
        acquisition.finish()
        (raw_path / f"{base}_NDTiffStack.tif").symlink_to("NDTiffStack.tif")
    (tmp_path / "scan_metadata.csv").write_text(
        "root_name,num_r,num_xyz,num_ch,blue_active,yellow_active,red_active,"
        "channels_reversed,z_step_um,yx_pixel_um,binning\n"
        "acquisition,2,2,3,True,True,True,False,1.0,0.2,1\n"
    )
    pd.DataFrame({"round": [1, 2], "bit01": [1, 3], "bit02": [2, 4]}).to_csv(
        tmp_path / "bit_order.csv", index=False
    )
    pd.DataFrame(
        {"gene_id": ["gene"], **{f"bit{i:02d}": [1] for i in range(1, 5)}}
    ).to_csv(tmp_path / "codebook.csv", index=False)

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
        create_datastore.convert_data(
            tmp_path,
            save_illuminations=False,
            max_flatfield_images=limit,
            noise_map_shape_yx=(32, 48),
        )

    datastore = istDatastore(tmp_path / "istdatastore")
    assert datastore.flatfield_tile_ids == [
        datastore.tile_ids[tile] for tile in range(empty_count, 2)
    ]
    if not available:
        assert samples == []
        return
    assert not (tmp_path / "illuminations.ome.tif").exists()
    np.testing.assert_array_equal(
        datastore.channel_shading_maps, np.full((3, 32, 48), 0.5, dtype=np.float32)
    )
    assert len(samples) == len(channels)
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
        expected = np.full((3, 32, 48), 2 * (100 + 10 * r + tile), dtype=np.uint16)
        if channel == 0 and tile >= empty_count:
            expected[:, 12:20, 18:26] += 2000
        np.testing.assert_array_equal(actual, expected)
        metadata = datastore.load_local_image_metadata(tile, round=r, channel=channel)
        assert metadata["shading_correction"]
