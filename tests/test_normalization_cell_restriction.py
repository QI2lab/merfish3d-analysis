import numpy as np
import pytest

from ist3d import istDecode


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("normalization_method", ["global", "iterative"])
def test_named_run_workers_share_one_normalization_cache(
    image_datastore, normalization_method, gpu_count
):
    """Share fitted normalization vectors across tiles in a named run.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-tile acquisition populated with corrected readouts.
    normalization_method : str
        Global or iterative normalization source.
    gpu_count : int
        Number of physical GPUs decoding the two tiles.
    """
    datastore = image_datastore
    rng = np.random.default_rng(52)
    shape = (4, 24, 24)
    prediction = np.zeros(shape, dtype=np.float32)
    prediction[1:3, 9:14, 8:13] = 1
    foreground = prediction > 0
    traces = np.empty((2, foreground.sum(), 4), dtype=np.float32)
    for tile in range(2):
        stage = [0, 0, tile * 4]
        datastore.save_local_stage_position_zyx_um(stage, np.eye(4), tile=tile, round=0)
        datastore.save_global_coord_xforms_um(
            np.eye(4), stage, datastore.voxel_size_zyx_um, tile=tile
        )
        datastore.save_local_round_transform_zyx_um(np.eye(4), tile=tile, round=1)
        fiducial = rng.poisson(50, shape).astype(np.uint16)
        fiducial[1:3, 9:14, 8:13] += 400
        datastore.save_local_corrected_image(fiducial, tile=tile, round=0)
        for bit in range(4):
            image = rng.poisson(30, shape).astype(np.uint16)
            image[1:3, 9:14, 8:13] += 200 + 5 * bit
            traces[tile, :, bit] = image[foreground]
            datastore.save_local_corrected_image(image, tile=tile, bit=bit)
            datastore.save_local_feature_predictor_image(prediction, tile=tile, bit=bit)

    run = f"parallel_{normalization_method}"
    if normalization_method == "global":
        datastore.save_decode_normalization_vectors(
            run,
            "iterative",
            np.ones(4),
            np.zeros(4),
            decode_mode="3d",
            metadata={"normalization_features": "cells"},
        )
    decoder = istDecode(
        datastore,
        merfish_bits=4,
        num_gpus=gpu_count,
        verbose=1,
        decode_mode="3d",
        decode_run_key=run,
        normalization_features="all",
    )
    if normalization_method == "iterative":
        decoder.optimize_normalization_by_decoding(
            n_random_tiles=2,
            n_iterations=2,
            minimum_pixels=1,
            maximum_pixels=50,
            magnitude_threshold=(0.1, 20),
        )
    expected_norm, expected_background, expected_metadata = (
        datastore.load_decode_normalization_vectors(run, "iterative")
    )
    assert np.all(np.isfinite(expected_norm) & (expected_norm > 0))
    assert np.all(np.isfinite(expected_background))
    options = {
        "assign_to_cells": False,
        "magnitude_threshold": (0.1, 20),
        "minimum_pixels": 1,
        "normalization_method": normalization_method,
    }
    decoder.decode_all_tiles(**options)
    iterative_norm, iterative_background, stored = (
        datastore.load_decode_normalization_vectors(run, "iterative")
    )
    np.testing.assert_array_equal(iterative_norm, expected_norm)
    np.testing.assert_array_equal(iterative_background, expected_background)
    assert stored == expected_metadata
    normalization, background, _ = datastore.load_decode_normalization_vectors(
        run, "global"
    )
    assert normalization is not None and background is not None
    assert datastore.load_decode_normalization_vectors(None, "global") == (
        None,
        None,
        None,
    )
    cache = (
        datastore.datastore_path
        / "codewords"
        / "normalization"
        / "runs"
        / f"{run}.json"
    )
    before, timestamp = cache.read_bytes(), cache.stat().st_mtime_ns

    decoder.decode_all_tiles(**options)
    assert cache.read_bytes() == before
    assert cache.stat().st_mtime_ns == timestamp
    if normalization_method == "iterative":
        normalization, background = iterative_norm, iterative_background
    for tile in range(2):
        calls = datastore.load_local_decoded_spots(tile, decode_run_key=run)
        assert calls is not None and len(calls) == 1
        assert calls.iloc[0]["gene_id"] == "gene"
        assert calls.iloc[0]["area"] == 50
        scaled = np.clip((traces[tile] - background) / normalization, 0, 1)
        center = np.average(
            np.argwhere(foreground), axis=0, weights=np.linalg.norm(scaled, axis=1)
        )
        np.testing.assert_allclose(calls[["z", "y", "x"]], [center])


@pytest.mark.unit
@pytest.mark.gpu
def test_decode_requires_iterative_normalization_for_new_run(image_datastore):
    """Decode requires iterative normalization for new run.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    run = "not_optimized"
    datastore.save_decode_normalization_vectors(
        run,
        "global",
        np.ones(4),
        np.zeros(4),
        decode_mode="3d",
        metadata={"normalization_features": "all"},
    )
    decoder = istDecode(
        datastore,
        merfish_bits=4,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        decode_run_key=run,
        normalization_features="all",
    )
    with pytest.raises(ValueError, match="Run iterative optimization"):
        decoder.decode_all_tiles(normalization_method="iterative")
    assert datastore.load_local_decoded_spots(0, decode_run_key=run) is None


@pytest.fixture
def normalization_cache(image_datastore):
    """Create a decoder for normalization persistence tests.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    return istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features="cells",
        ufish_threshold=0.05,
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["global", "iterative"])
@pytest.mark.parametrize(
    "norm, background",
    [
        ([1, 0, 1, 1], [0, 0, 0, 0]),
        ([1, np.nan, 1, 1], [0, 0, 0, 0]),
        ([1, np.inf, 1, 1], [0, 0, 0, 0]),
        ([1, -1, 1, 1], [0, 0, 0, 0]),
        ([1, 1, 1, 1], [0, np.nan, 0, 0]),
        ([[1, 1, 1, 1]], [0, 0, 0, 0]),
        ([1, 1, 1], [0, 0, 0, 0]),
    ],
)
def test_invalid_cached_normalization_cannot_remain_loaded(
    normalization_cache, kind, norm, background
):
    """Invalid cached normalization cannot remain loaded.

    Parameters
    ----------
    normalization_cache : istDecode
        Decoder used to load stored normalization vectors.
    kind : str
        Global or iterative normalization vectors.
    norm : array-like
        Invalid bit-wise normalization divisor.
    background : array-like
        Bit-wise background vector paired with the invalid divisor.
    """
    decoder = normalization_cache
    decoder._n_merfish_bits = 4
    decoder._datastore.save_decode_normalization_vectors(
        None,
        kind,
        np.asarray(norm),
        np.asarray(background),
        metadata={"normalization_features": "cells"},
    )
    setattr(decoder, f"_{kind}_normalization_loaded", True)

    with pytest.raises(ValueError, match="normalization vectors"):
        getattr(decoder, f"_load_{kind}_normalization_vectors")()

    assert not getattr(decoder, f"_{kind}_normalization_loaded")
