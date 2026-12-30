"""Zhuang illumination correction with generated images and real persistence."""

import runpy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from tifffile import TiffFile, imread, imwrite

from ist3d import istDatastore


@pytest.fixture
def zhuang_conversion(tmp_path):
    """Create a two-tile Zhuang acquisition and return its converter.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    example = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "examples/paper/zhuang_lab/01_convert_to_datastore.py"
        )
    )
    convert = example["convert_data"]
    codebook = pd.DataFrame(
        {"id": [1], "name": ["gene1"], **{f"RS{i}": [1] for i in range(38)}}
    )
    additional = tmp_path / "additional_files"
    positions = additional / "fov_positions"
    positions.mkdir(parents=True)
    codebook.to_csv(additional / "codebook.csv", index=False)
    pd.DataFrame([[0, 1, 2], [3, 4, 5]]).to_csv(
        positions / "mouse1_sample1.txt", index=False, header=False
    )
    # Raw CZYX is transposed on conversion. After offset/gain correction,
    # channels alternate 46/92 electrons on tile 0 and 92/184 on tile 1.
    raw = np.full((39, 2, 3, 4), 200, dtype=np.uint16)
    raw[1:38:2] = 300
    raw[:, :, 0, 0] = 50  # below camera offset
    raw[:, :, 2, 3] = 65535  # exercises saturation after shading correction
    second = raw.copy()
    second[raw == 200] = 300
    second[raw == 300] = 500
    images = tmp_path / "mouse1_sample1_raw"
    images.mkdir()
    imwrite(images / "tile0.tif", raw, photometric="minisblack")
    imwrite(images / "tile1.tif", second, photometric="minisblack")
    return convert


@pytest.mark.integration
@pytest.mark.gpu
def test_zhuang_conversion_estimates_and_applies_real_flatfields(
    cuda, zhuang_conversion, tmp_path, capsys
):
    """Autotune and fit BaSiCPy for every channel of a TIFF acquisition.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    zhuang_conversion : Callable
        Zhuang TIFF conversion function.
    tmp_path : Path
        Temporary directory for test data.
    capsys : pytest.CaptureFixture[str]
        Reports of the smoothness selected by BaSiCPy for each channel.
    """
    pytest.importorskip("basicpy")

    signal_tiles = 6
    num_tiles = signal_tiles + 1
    positions = np.column_stack(
        (np.arange(num_tiles) * 10, np.arange(num_tiles) * 20, np.zeros(num_tiles))
    )
    pd.DataFrame(positions).to_csv(
        tmp_path / "additional_files/fov_positions/mouse1_sample1.txt",
        index=False,
        header=False,
    )
    y, x = np.mgrid[-1:1:64j, -1:1:96j]
    expected_flatfields = np.stack(
        [1 - (0.16 + 0.02 * channel) * y**2 - 0.12 * x**2 for channel in range(3)]
    )
    expected_flatfields /= expected_flatfields.max(axis=(1, 2), keepdims=True)
    raw_dir = tmp_path / "mouse1_sample1_raw"
    for tile in range(num_tiles):
        raw = np.empty((39, 2, 64, 96), dtype=np.uint16)
        spot = np.exp(
            -((y - (-0.45 + 0.15 * tile)) ** 2 + (x - (0.35 - 0.1 * tile)) ** 2)
            / (2 * 0.045**2)
        )
        for channel in range(39):
            color = 0 if channel == 38 else 1 + channel % 2
            intensity = 800 + 90 * tile + 15 * (channel % 5)
            image = intensity * expected_flatfields[color] + 1500 * spot
            if channel == 38 and tile == signal_tiles:
                image = np.full((64, 96), intensity)
            raw[channel, 0] = 100 + 0.7 * image / 0.46
            raw[channel, 1] = 100 + image / 0.46
        imwrite(raw_dir / f"tile{tile}.tif", raw, photometric="minisblack")

    output = tmp_path / "istdatastore"
    with pytest.warns(UserWarning, match="fiducial tiles contain signal"):
        zhuang_conversion(tmp_path, output_path=output)

    assert capsys.readouterr().out.count("Best smoothness_flatfield") == len(
        expected_flatfields
    )
    datastore = istDatastore(output)
    assert datastore.datastore_state["Corrected"] is True
    assert datastore.flatfield_tile_ids == datastore.tile_ids[:signal_tiles]
    with TiffFile(tmp_path / "illuminations.ome.tif") as tif:
        flatfields = tif.asarray()
        assert tif.series[0].axes == "CYX"
    np.testing.assert_array_equal(datastore.channel_shading_maps, flatfields)
    assert flatfields.shape == (3, 96, 64)
    assert np.all(np.isfinite(flatfields)) and np.all(flatfields > 0)
    np.testing.assert_allclose(
        flatfields, expected_flatfields.transpose(0, 2, 1), rtol=0, atol=0.12
    )

    for tile in (0, signal_tiles):
        raw = imread(raw_dir / f"tile{tile}.tif")
        origin, camera = datastore.load_local_stage_position_zyx_um(tile, 0)
        np.testing.assert_array_equal(origin, positions[tile])
        np.testing.assert_array_equal(camera, np.eye(4))
        for kind, index, raw_channel, color in (
            ("round", 0, 38, 0),
            ("round", 18, 38, 0),
            ("bit", 0, 0, 1),
            ("bit", 1, 1, 2),
            ("bit", 37, 37, 2),
        ):
            selection = {kind: index}
            camera_corrected = (
                np.maximum(raw[raw_channel].astype(np.float32) - 100, 0) * 0.46
            ).astype(np.uint16)
            expected = (
                (camera_corrected.swapaxes(1, 2).astype(np.float32) / flatfields[color])
                .clip(0, 65535)
                .astype(np.uint16)
            )
            actual = datastore.load_local_corrected_image(
                tile=tile, return_future=False, **selection
            )
            np.testing.assert_array_equal(actual, expected)
            path = datastore.local_image_path(tile, "corrected_data", **selection)
            metadata = datastore.load_image_metadata(path)
            assert metadata["gain_correction"] and metadata["shading_correction"]
            assert metadata["psf_idx"] == color


@pytest.mark.unit
def test_zhuang_failed_estimation_does_not_mark_conversion_complete(
    zhuang_conversion, tmp_path, monkeypatch
):
    """Leave conversion incomplete after a failed flatfield estimate.

    Parameters
    ----------
    zhuang_conversion : Callable
        Zhuang TIFF conversion function.
    tmp_path : Path
        Temporary directory for test data.
    monkeypatch : pytest.MonkeyPatch
        Scoped replacement of dependencies or environment settings.
    """
    from ist3d.utils import imageprocessing

    raw_dir = tmp_path / "mouse1_sample1_raw"
    for tile in range(2):
        raw = np.full((39, 2, 32, 48), 200, dtype=np.uint16)
        raw[:, :, 10:20, 15:25] += 1000
        imwrite(raw_dir / f"tile{tile}.tif", raw, photometric="minisblack")
    monkeypatch.setattr(
        imageprocessing,
        "estimate_shading",
        Mock(
            side_effect=[
                np.ones((48, 32), dtype=np.float32),
                np.ones((48, 32), dtype=np.float32),
                RuntimeError("estimation failed"),
            ]
        ),
    )
    output = tmp_path / "istdatastore"
    with pytest.raises(RuntimeError, match="estimation failed"):
        zhuang_conversion(tmp_path, output_path=output)
    datastore = istDatastore(output)
    assert datastore.datastore_state["Corrected"] is False


@pytest.mark.unit
def test_zhuang_no_signal_stops_before_flatfield_fitting(zhuang_conversion, tmp_path):
    """Stop before fitting flatfields when no tile contains signal.

    Parameters
    ----------
    zhuang_conversion : Callable
        Zhuang TIFF conversion function.
    tmp_path : Path
        Temporary directory for test data.
    """
    for tile in range(2):
        imwrite(
            tmp_path / "mouse1_sample1_raw" / f"tile{tile}.tif",
            np.full((39, 2, 3, 4), 200, dtype=np.uint16),
            photometric="minisblack",
        )
    output = tmp_path / "istdatastore"
    with pytest.raises(ValueError, match="No fiducial tiles"):
        zhuang_conversion(tmp_path, output_path=output, max_flatfield_images=1)
    datastore = istDatastore(output)
    assert datastore.flatfield_tile_ids == []
    assert datastore.datastore_state["Corrected"] is False


@pytest.mark.integration
@pytest.mark.gpu
def test_aligned_zhuang_readouts(cuda, tmp_path):
    """Read the 22-bit release in codebook order with the acquired YX orientation.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device for illumination estimation.
    tmp_path : Path
        Temporary BIL acquisition and datastore directory.
    """
    pytest.importorskip("basicpy")
    convert = runpy.run_path(
        str(
            Path(__file__).resolve().parents[1]
            / "examples/paper/zhuang_lab/01_convert_to_datastore.py"
        )
    )["convert_data"]
    metadata = tmp_path / "additional_files"
    (metadata / "fov_positions").mkdir(parents=True)
    positions = np.array([[200, 400], [400, 400], [400, 600], [200, 600]])
    np.savetxt(metadata / "fov_positions/mouse1_sample1.txt", positions, delimiter=",")
    (metadata / "microscope.json").write_text('{"microns_per_pixel": 0.1085}')
    names = [f"RS{i}" for i in range(22)]
    pd.DataFrame(
        [[1, "1-Mar", *([1] * 4 + [0] * 18)]], columns=["id", "name", *names]
    ).to_csv(metadata / "codebook.csv", index=False)
    # Two dye orders and a gap before the polyT channel.
    colors = [750, 650, *([650, 750] * 10), 488]
    starts = [7, 0, *range(14, 154, 7), 266]
    pd.DataFrame(
        {
            "readoutName": [*names, "polyT"],
            "color (nm)": colors,
            "frames": [f"[{i}:{i + 6}]" for i in starts],
        }
    ).to_csv(metadata / "data_organization_raw.csv", index=False)
    images = tmp_path / "mouse1_sample1_raw"
    images.mkdir()
    y, x = np.mgrid[-1:1:64j, -1:1:96j]
    for tile in range(len(positions)):
        spot = np.exp(-((y - 0.12 * tile) ** 2 + x**2) / 0.005)
        data = (800 + 3 * np.arange(280)[:, None, None]) * (
            1 - 0.15 * x**2
        ) + 1200 * spot
        imwrite(
            images / f"aligned_images{tile}.tif",
            data.astype(np.uint16),
            photometric="minisblack",
        )
    path = tmp_path / "istdatastore"
    convert(tmp_path, output_path=path)
    ds = istDatastore(path)
    assert (ds.num_bits, ds.num_rounds) == (22, 11)
    assert ds.codebook["gene_id"].iloc[0] == "March1"
    origin, camera = ds.load_local_stage_position_zyx_um(0, 0)
    np.testing.assert_allclose(camera[:3, :3] @ origin, [0, 400, 200], atol=0.01)
    np.testing.assert_allclose(camera[1, 1] * ds.voxel_size_zyx_um[1], 0.1085)
    pages = imread(images / "aligned_images0.tif")
    for bit, color, start in [
        (0, 2, 7),
        (1, 1, 0),
        (2, 1, 14),
        (21, 2, 147),
        (None, 0, 266),
    ]:
        key = {"bit": bit} if bit is not None else {"round": 10}
        native = ((pages[start : start + 7].astype(np.float32) - 100) * 0.46).astype(
            np.uint16
        )
        expected = (
            (native.astype(np.float32) / ds.channel_shading_maps[color])
            .clip(0, 65535)
            .astype(np.uint16)
        )
        actual = ds.load_local_corrected_image(0, return_future=False, **key)
        np.testing.assert_array_equal(actual, expected)
