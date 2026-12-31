"""Decode, filter and assign transcripts in on-disk acquisitions."""

import numpy as np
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


def _populate_masked_acquisition(datastore, shape=(2, 32, 32)):
    """Populate a real six-bit acquisition with known components.

    Parameters
    ----------
    datastore : istDatastore
        Acquisition initialized by the shared datastore fixture.
    shape : tuple[int, int, int], default (2, 32, 32)
        Readout shape in ZYX order.
    """
    datastore.microscope_type = "2D"
    codebook = datastore.codebook.iloc[:, 1:].to_numpy()
    gains = np.array([80, 100, 120, 160, 200, 240])
    images = np.full((6, *shape), 900, dtype=np.float32)
    predictions = np.zeros_like(images)
    for z, y, x, gene in [(0, 5, 5, 0), (0, 15, 15, 1), (1, 20, 20, 0)]:
        for bit in np.flatnonzero(codebook[gene]):
            images[bit, z, y : y + 3, x : x + 3] = gains[bit]
            predictions[bit, z, y : y + 3, x : x + 3] = 0.2
    fiducial = np.zeros(images.shape[1:], np.uint16)
    fiducial[:, 5:10, 5:10] = 1000
    for tile in range(datastore.num_tiles):
        datastore.save_local_corrected_image(fiducial, tile=tile, round=0)
        for round_id in datastore.round_ids[1:]:
            datastore.save_local_round_transform_zyx_um(
                np.eye(4), tile=tile, round=round_id
            )
        for bit in range(6):
            datastore.save_local_corrected_image(images[bit], tile=tile, bit=bit)
            datastore.save_local_feature_predictor_image(
                predictions[bit], tile=tile, bit=bit
            )
        stage = [0, 0, tile * shape[2] * datastore.voxel_size_zyx_um[2]]
        datastore.save_local_stage_position_zyx_um(stage, np.eye(4), tile=tile, round=0)
    return gains, np.where(predictions > 0.05, images, 0)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_cosine_fit_and_decode_masked_readout_acquisition(image_datastore, gpu_count):
    """Fit and decode masked readouts including blank components.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-tile six-bit acquisition initialized through the datastore API.
    gpu_count : int
        Number of physical GPUs fitting and decoding the tiles.
    """
    import cupy as cp

    datastore = image_datastore
    gains, _ = _populate_masked_acquisition(datastore)
    run = "cosine"
    decoder = istDecode(
        datastore,
        merfish_bits=6,
        num_gpus=gpu_count,
        verbose=0,
        decode_run_key=run,
        decoder="cosid",
    )
    decoder.optimize_normalization_by_decoding(
        tile_indices=list(range(datastore.num_tiles)), n_iterations=3
    )
    assert not hasattr(decoder, "_image_data")
    decoder.decode_one_tile()
    assert isinstance(decoder._image_data, cp.ndarray)
    assert decoder.decoded_barcodes.gene_id.value_counts().to_dict() == {
        "A": 2,
        "Blank1": 1,
    }
    decoder.decode_all_tiles(assign_to_cells=False)
    assert not hasattr(decoder, "_image_data")
    for tile in range(datastore.num_tiles):
        calls = datastore.load_local_decoded_spots(tile, decode_run_key=run)
        assert calls.gene_id.value_counts().to_dict() == {"A": 2, "Blank1": 1}
    histogram, divisors, metadata = datastore.load_decode_normalization_vectors(
        run, "cosid"
    )
    np.testing.assert_array_equal(histogram, gains + 2)
    assert np.all(divisors > 0)
    assert metadata["iterations"][0]["sampled_pixels"] == 27 * datastore.num_tiles

    reopened = istDatastore(datastore.datastore_path)
    decoder = istDecode(
        reopened, merfish_bits=6, verbose=0, decode_run_key=run, decoder="cosid"
    )
    decoder.decode_one_tile()
    barcodes = decoder.decoded_barcodes.sort_values(["z", "y"])
    assert barcodes.gene_id.tolist() == ["A", "Blank1", "A"]
    np.testing.assert_array_equal(barcodes.area, [9, 9, 9])
    np.testing.assert_allclose(
        barcodes[["z", "y", "x"]], [[0, 6, 6], [0, 16, 16], [1, 21, 21]]
    )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_cosine_releases_each_fov_before_loading_the_next(image_datastore):
    """Load only one native registered FOV at a time on the GPU.

    Parameters
    ----------
    image_datastore : istDatastore
        Real two-tile six-bit acquisition.
    """
    from weakref import ref

    import cupy as cp

    gains, expected = _populate_masked_acquisition(image_datastore, (8, 128, 128))
    decoder = istDecode(image_datastore, merfish_bits=6, verbose=0, decoder="cosid")
    decoder._tile_idx = 0
    decoder._load_bit_data()
    assert isinstance(decoder._image_data, cp.ndarray)
    previous = ref(decoder._image_data)
    decoder._tile_idx = 1
    decoder._load_bit_data()
    assert previous() is None
    np.testing.assert_array_equal(cp.asnumpy(decoder._image_data), expected)
    decoder._cleanup()
    assert not hasattr(decoder, "_image_data")
    assert cp.get_default_pinned_memory_pool().n_free_blocks() == 0

    tiles = list(range(image_datastore.num_tiles))
    batches = decoder._run_fit_workers(tiles, "histograms")
    assert list(batches) == tiles
    assert not hasattr(decoder, "_image_data")
    np.testing.assert_array_equal(decoder._fit_histogram_divisors(batches), gains + 2)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize(
    "image_datastore", ["one_tile_with_blank", "with_blank"], indirect=True
)
def test_cosine_falls_back_to_one_host_fov_under_existing_memory_budget(
    image_datastore,
):
    """Decode the correct masked intensities when one FOV exceeds available VRAM.

    Parameters
    ----------
    image_datastore : istDatastore
        Real six-bit acquisition.
    """
    import cupy as cp

    datastore = image_datastore
    gains, expected = _populate_masked_acquisition(datastore, (8, 128, 128))
    decoder = istDecode(datastore, merfish_bits=6, verbose=0, decoder="cosid")
    decoder.optimize_normalization_by_decoding(
        tile_indices=list(range(datastore.num_tiles)), n_iterations=3
    )
    pool = cp.get_default_memory_pool()
    original_limit = pool.get_limit()
    pool.free_all_blocks()
    limit = expected.nbytes - expected[0, 0].nbytes
    pool.set_limit(size=limit)
    try:
        for tile in range(datastore.num_tiles):
            decoder.decode_one_tile(tile_idx=tile)
            assert isinstance(decoder._image_data, np.ndarray)
            np.testing.assert_array_equal(decoder._image_data, expected)
            assert decoder.decoded_barcodes.gene_id.value_counts().to_dict() == {
                "A": 2,
                "Blank1": 1,
            }
            decoder._cleanup()
            assert not hasattr(decoder, "_image_data")
            assert cp.get_default_pinned_memory_pool().n_free_blocks() == 0
            assert pool.n_free_blocks() == 0
        assert pool.get_limit() == limit
    finally:
        pool.set_limit(size=original_limit)
        pool.free_all_blocks()
    histogram, _, _ = datastore.load_decode_normalization_vectors(None, "cosid")
    np.testing.assert_array_equal(histogram, gains + 2)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("method", ["iterative", "cosid"])
def test_decode_command_fits_and_reuses_named_readouts(image_datastore, method):
    """Fit readout gains and decode known transcripts through the installed workflow.

    Parameters
    ----------
    image_datastore : istDatastore
        One field containing two coding targets with unequal readout gains.
    method : str
        Normalization and assignment method.
    """
    from typer.testing import CliRunner

    from ist3d.cli.decode import app

    ds = image_datastore
    _populate_masked_acquisition(ds)
    options = [
        "--decoder",
        method,
        "--decode-run-key",
        method,
        "--normalization-iterations",
        "1",
        "--normalization-tiles",
        "1",
        "--target-gross-misid-rate",
        "0.05",
    ]
    fit = []
    if method == "iterative":
        options += ["--lowpass-sigma", "0", "0", "0"]
        exclusions = ds.datastore_path / "exclude.txt"
        exclusions.write_text("B\n")
        fit = ["--optimization-exclusions-file", exclusions.name]

    runner = CliRunner()
    result = runner.invoke(app, [str(ds.datastore_path.parent), *options, *fit])
    assert result.exit_code == 0, result.output or result.exception
    reopened = istDatastore(ds.datastore_path)
    scale, _, metadata = reopened.load_decode_normalization_vectors(method, method)
    assert len(scale) == 6 and np.all(scale > 0)
    if method == "iterative":
        assert metadata["excluded_gene_ids"] == ["B"]
    local = reopened.load_local_decoded_spots(tile=0, decode_run_key=method)
    assert local.gene_id.value_counts().to_dict() == {"A": 2, "B": 1}

    result = runner.invoke(
        app, [str(ds.datastore_path), *options, "--skip-optimization"]
    )
    assert result.exit_code == 0, result.output or result.exception
    result = runner.invoke(
        app, [str(ds.datastore_path), *options, "--reprocess-existing"]
    )
    assert result.exit_code == 0, result.output or result.exception
    calls = reopened.load_global_filtered_decoded_spots(decode_run_key=method)
    calls = calls.sort_values(["z", "y"])
    assert calls.gene_id.tolist() == ["A", "B", "A"]
    np.testing.assert_allclose(
        calls[["z", "y", "x"]], [[0, 6, 6], [0, 16, 16], [1, 21, 21]]
    )
    assert reopened.load_global_filtered_decoded_spots() is None


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("method", ["iterative", "cosid"])
def test_decode_cropped_field_in_source_coordinates(image_datastore, method):
    """Decode the last acquired plane and retain its original Z coordinate.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-plane acquisition with one coding target in the upper plane.
    method : str
        Decoder applied to the cropped readout volume.
    """
    ds = image_datastore
    gains, _ = _populate_masked_acquisition(ds)
    decoder = istDecode(
        ds,
        decoder=method,
        merfish_bits=6,
        decode_mode="2d",
        z_range=(1, 2),
    )
    if method == "iterative":
        ds.save_decode_normalization_vectors(
            None, "iterative", gains * 0.2, np.zeros(6)
        )
        options = {"lowpass_sigma": None}
    else:
        ds.save_decode_normalization_vectors(None, "cosid", gains, np.ones(6))
        options = {}
    decoder.decode_all_tiles(**options)
    calls = ds.load_global_filtered_decoded_spots()
    assert calls.gene_id.tolist() == ["A"]
    np.testing.assert_allclose(calls[["z", "y", "x"]], [[1, 21, 21]])
    np.testing.assert_allclose(calls.global_z, [ds.voxel_size_zyx_um[0]])
