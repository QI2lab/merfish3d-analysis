"""Create an IST acquisition from the files written by the microscope."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ndstorage import NDTiffDataset
from tifffile import imread, imwrite
from yaozarrs import open_group

from ist3d import istDatastore
from ist3d.cli.qi2lab_microscopes.create_datastore import convert_data
from ist3d.utils.dataio import resolve_datastore_path


@pytest.mark.integration
@pytest.mark.parametrize(
    "reversed_channels, supplied",
    [(False, True), (True, True), pytest.param(False, False, marks=pytest.mark.gpu)],
    ids=["forward", "reversed", "estimate-flatfields"],
)
def test_create_datastore_from_ndtiff(
    tmp_path: Path,
    six_bit_codewords: np.ndarray,
    reversed_channels: bool,
    supplied: bool,
) -> None:
    """Convert a tiled acquisition with three barcode rounds and a final stain round.

    Parameters
    ----------
    tmp_path : Path
        Experiment directory for NDTiff stacks and acquisition tables.
    six_bit_codewords : numpy.ndarray
        Binary readouts for the gene codebook.
    reversed_channels : bool
        Acquire red first instead of blue first.
    supplied : bool
        Provide measured flatfields or run the default BaSiCPy fit.
    """
    tiles = 2 if supplied else 8
    (tmp_path / "scan_metadata.csv").write_text(
        "root_name,num_r,num_xyz,num_ch,blue_active,yellow_active,red_active,"
        "channels_reversed,z_step_um,yx_pixel_um,binning,tile_overlap\n"
        f"M1,4,{tiles},3,True,True,True,{reversed_channels},0.4,0.2,1,0.2\n"
    )
    order = [[1, 1, 4], [2, 2, 5], [3, 3, 6], [4, 0, 0]]
    pd.DataFrame(order, columns=["round", "yellow", "red"]).to_csv(
        tmp_path / "bit_order.csv", index=False
    )
    codebook = pd.DataFrame(
        six_bit_codewords[:2], columns=[f"bit{i:02d}" for i in range(1, 7)]
    )
    codebook.insert(0, "gene_id", ["A", "B"])
    codebook.to_csv(tmp_path / "codebook.csv", index=False)

    channels = ("F-Blue", "F-Yellow", "F-Red")
    wavelengths = ((0.488, 0.520), (0.561, 0.580), (0.635, 0.670))
    flatfields = np.broadcast_to(
        np.array([1.0, 0.5, 0.25], dtype=np.float32)[:, None, None], (3, 32, 50)
    )
    flatfield_path = tmp_path / "illuminations.ome.tif"
    if supplied:
        imwrite(flatfield_path, flatfields, metadata={"axes": "CYX"})
    metadata = {
        "Camera-CameraName": "C13440-20CU",
        "Camera-CONVERSION FACTOR COEFF": 0.5,
        "Camera-CONVERSION FACTOR OFFSET": 100.0,
        "PixelSizeUm": 0.2,
        "PixelSizeAffine": "0.2;0;0;0;0.2;0",
        "XYStage-TransposeMirrorX": "0",
        "XYStage-TransposeMirrorY": "0",
    }
    # Encode a distinct known signal on each tile, round, channel and plane.
    # Multiples of four give whole detector counts at every flatfield level.
    t, r, c, z, y, x = np.indices((tiles, 4, 3, 5, 32, 50), dtype=np.uint16)
    signal = 4 * (200 + 300 * t + 400 * r + 200 * c + 50 * z + 2 * y + x)
    # Bright regions at different positions let the fitter separate tissue from illumination.
    for tile in range(tiles):
        signal[tile, ..., 12:20, 4 * tile : 4 * tile + 8] += 3000
    counts = (signal * flatfields[:, None]).astype(np.uint16)
    raw = 100 + 2 * counts
    acquisition_order = (2, 1, 0) if reversed_channels else (0, 1, 2)
    for tile, r in product(range(tiles), range(4)):
        dataset = NDTiffDataset(
            str(tmp_path),
            name=f"M1_r{r + 1:04d}_tile{tile:04d}",
            summary_metadata={},
            writable=True,
        )
        for z, channel in product(range(5), acquisition_order):
            dataset.put_image(
                {"z": z, "channel": channels[channel]},
                raw[tile, r, channel, z],
                {
                    **metadata,
                    "XPosition_um_Intended": 30.0 + 8 * tile,
                    "YPosition_um_Intended": 20.0 + 0.25 * r,
                    "ZPosition_um_Intended": 10.0 + 0.4 * z,
                },
            )
        dataset.finish()

    convert_data(
        tmp_path,
        use_illuminations=supplied,
        noise_map_shape_yx=(32, 50),
        nucleus_source=(3, 1),
        cell_source=(3, 2),
    )
    store = istDatastore(resolve_datastore_path(tmp_path))
    open_group(store.tile_scene_path).validate(strict=True)
    state = store.datastore_state
    assert state["Calibrations"] and state["Corrected"]
    assert not state["LocalRegistered"]
    assert (store.num_tiles, store.num_rounds, store.num_bits) == (tiles, 4, 6)
    assert store.segmentation_sources == {"nucleus": (3, 1), "cell": (3, 2)}
    saved_codebook = store.codebook
    assert saved_codebook is not None and saved_codebook.equals(codebook)
    np.testing.assert_array_equal(store.experiment_order, order)
    assert store.voxel_size_zyx_um == [0.4, 0.2, 0.2]
    assert store.camera_model == "orcav3" and store.e_per_ADU == 0.5
    np.testing.assert_array_equal(
        store.noise_map, np.full((32, 50), 100, dtype=np.float32), strict=True
    )
    maps = store.channel_shading_maps
    assert maps is not None
    if supplied:
        np.testing.assert_array_equal(maps, flatfields, strict=True)
    else:
        assert store.flatfield_tile_ids == store.tile_ids
        np.testing.assert_array_equal(imread(flatfield_path), maps, strict=True)
        np.testing.assert_allclose(maps.max(axis=(1, 2)), 1.0)
    psfs = store.channel_psfs
    assert psfs is not None and len(psfs) == 3
    for psf in psfs:
        assert psf.shape[0] == 5
        np.testing.assert_allclose(psf.sum(), 1.0, rtol=1e-6)

    corrected = np.empty_like(counts)
    for tile, r in product(range(tiles), range(4)):
        position = store.load_local_stage_position_zyx_um(tile, r)
        assert position is not None
        stage, camera = position
        np.testing.assert_array_equal(stage, [10, 20 + 0.25 * r, 30 + 8 * tile])
        np.testing.assert_array_equal(camera, np.eye(4))
        for channel, pair in enumerate(wavelengths):
            pixels = store.load_local_corrected_image(
                tile, round=r, channel=channel, return_future=False
            )
            assert isinstance(pixels, np.ndarray) and pixels.dtype == np.uint16
            # Fitted flatfields can introduce one count of integer rounding.
            np.testing.assert_allclose(
                pixels * maps[channel],
                counts[tile, r, channel],
                atol=0 if supplied else 1,
                rtol=0,
            )
            corrected[tile, r, channel] = pixels
            attrs = store.load_local_image_metadata(tile, round=r, channel=channel)
            assert attrs["psf_idx"] == channel
            assert attrs["shading_correction"] and attrs["gain_correction"]
            assert not attrs["hotpixel_correction"]
            assert (
                store.load_local_wavelengths_um(tile, round=r, channel=channel) == pair
            )

    # Fusion consumes the first fiducial and readouts in bit order, without stains.
    for tile, rounds in enumerate(corrected):
        expected = np.concatenate((rounds[:1, 0], rounds[:3, 1], rounds[:3, 2]))
        np.testing.assert_array_equal(
            store.load_local_fusion_image(tile)[:], expected, strict=True
        )
