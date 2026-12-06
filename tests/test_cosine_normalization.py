"""Numerical tests of histogram and cosine normalization."""

import cupy as cp
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from ist3d.utils.cosine import (
    CosineOptimizationConfig,
    _bounded_bfgs,
    cosine_loss,
    fit_cosine_divisors,
    histogram_divisors,
    readout_histograms,
)


@pytest.mark.unit
@pytest.mark.gpu
def test_positive_histogram_ignores_masked_background():
    """Positive histogram ignores masked background."""
    images = np.array(
        [
            [0] * 100 + [10] * 9 + [20],
            [0] * 100 + [30] * 9 + [40],
        ]
    ).reshape(2, 1, 1, -1)
    histograms = readout_histograms(images)
    for image, histogram in zip(images, histograms, strict=True):
        np.testing.assert_array_equal(cp.asnumpy(histogram), np.bincount(image.ravel()))
    np.testing.assert_array_equal(cp.asnumpy(histogram_divisors(histograms)), [12, 32])
    with pytest.raises(ValueError, match="no positive histogram bins"):
        histogram_divisors([np.array([100])])


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_derivative_includes_relative_entropy_normalization():
    """Verify the published objective, training-pixel scaling and gradient."""
    rng = np.random.default_rng(4)
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]]) / 2
    traces = [rng.uniform(0.1, 3, (42, 6)), rng.uniform(0.1, 3, (87, 6))]
    assignments = [rng.integers(0, 2, len(batch)) for batch in traces]
    divisors = rng.uniform(0.5, 2, 6)
    args = (traces, assignments, codebook, 2.0, 0.01)
    loss, gradient = cosine_loss(divisors, *args)
    scaled = np.concatenate(traces) / divisors
    unit = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    targets = codebook[np.concatenate(assignments)]
    relative = divisors / divisors.sum()
    expected = -np.sum(unit * targets) + len(unit) * (
        2.0 * np.sum(relative * np.log(relative)) + 0.01 * np.sum((divisors - 1) ** 2)
    )
    np.testing.assert_allclose(float(loss), expected, rtol=1e-12)
    repeated_loss, repeated_gradient = cosine_loss(
        divisors, traces * 2, assignments * 2, codebook, 2.0, 0.01
    )
    np.testing.assert_allclose(float(repeated_loss), 2 * float(loss))
    np.testing.assert_allclose(cp.asnumpy(repeated_gradient), 2 * cp.asnumpy(gradient))
    numerical = approx_fprime(
        divisors, lambda values: float(cosine_loss(values, *args)[0])
    )
    np.testing.assert_allclose(cp.asnumpy(gradient), numerical, rtol=1e-5, atol=2e-6)


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_fit_recovers_relative_readout_gains():
    """Cosine fit recovers relative readout gains."""
    codebook = (
        np.array(
            [
                [1, 1, 1, 1, 0, 0],
                [1, 1, 0, 0, 1, 1],
                [0, 0, 1, 1, 1, 1],
            ]
        )
        / 2
    )
    gains = np.array([0.7, 1.3, 0.9, 1.7, 0.8, 1.1])
    assignments = np.repeat(np.arange(3), 20)
    traces = (
        codebook[assignments] * gains * np.linspace(0.8, 2, len(assignments))[:, None]
    )
    divisors = fit_cosine_divisors(
        np.ones(6),
        [traces],
        [assignments],
        codebook,
        CosineOptimizationConfig(penalty_entropy=0, penalty_l2=0),
    )
    np.testing.assert_allclose(
        cp.asnumpy(divisors / divisors.mean()), gains / gains.mean(), atol=2e-5
    )
    first, _ = cosine_loss(divisors, [traces], [assignments], codebook, 0, 0)
    second, _ = cosine_loss(divisors * 3, [traces], [assignments], codebook, 0, 0)
    assert float(first) == pytest.approx(float(second))


@pytest.mark.unit
@pytest.mark.gpu
def test_bounded_bfgs_solves_quadratic_with_active_bound():
    """Recover the minimum of a positive-constrained quadratic."""
    center = cp.array([-2.0, 1.5, 4.0])
    weights = cp.array([2.0, 4.0, 0.5])

    def objective(values):
        """Evaluate the quadratic and its gradient.

        Parameters
        ----------
        values : cupy.ndarray
            Current parameters.
        """
        delta = values - center
        return cp.sum(weights * delta**2), 2 * weights * delta

    observed = _bounded_bfgs(objective, cp.ones(3))
    np.testing.assert_allclose(cp.asnumpy(observed), [1e-6, 1.5, 4.0], atol=2e-5)


@pytest.mark.unit
@pytest.mark.gpu
def test_bounded_bfgs_resolves_large_curvature():
    """Recover a minimum requiring more than twenty step halvings."""

    def objective(values: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
        """Evaluate the quadratic and its gradient.

        Parameters
        ----------
        values : cupy.ndarray
            Current parameters.
        """
        delta = values - 1
        return 1e9 * cp.dot(delta, delta), 2e9 * delta

    observed = _bounded_bfgs(objective, cp.array([2.0]))
    np.testing.assert_allclose(cp.asnumpy(observed), [1.0], atol=1e-7)


def _populate_masked_acquisition(datastore, shape=(2, 32, 32)):
    """Populate a real six-bit acquisition with known components.

    Parameters
    ----------
    datastore : qi2labDataStore
        Acquisition initialized by the shared datastore fixture.
    shape : tuple[int, int, int], default (2, 32, 32)
        Readout shape in ZYX order.
    """
    import pandas as pd

    datastore.microscope_type = "2D"
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]])
    datastore.codebook = pd.DataFrame(
        {
            "gene_id": ["A", "Blank1"],
            **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)},
        }
    )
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
        for bit in range(6):
            datastore.save_local_round_linker(1, tile=tile, bit=bit)
            datastore.save_local_corrected_image(images[bit], tile=tile, bit=bit)
            datastore.save_local_feature_predictor_image(
                predictions[bit], tile=tile, bit=bit
            )
        stage = [0, 0, tile * shape[2] * datastore.voxel_size_zyx_um[2]]
        datastore.save_local_stage_position_zyx_um(stage, np.eye(4), tile=tile, round=0)
    return gains, np.where(predictions > 0.05, images, 0)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_cosine_fit_and_decode_masked_readout_acquisition(image_datastore, gpu_count):
    """Fit and decode masked readouts including blank components.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Two-tile six-bit acquisition initialized through the datastore API.
    gpu_count : int
        Number of physical GPUs fitting and decoding the tiles.
    """
    from ist3d.PixelDecoder import PixelDecoder
    from ist3d.qi2labDataStore import qi2labDataStore

    datastore = image_datastore
    gains, _ = _populate_masked_acquisition(datastore)
    run = "cosine"
    decoder = PixelDecoder(
        datastore,
        merfish_bits=6,
        num_gpus=gpu_count,
        verbose=0,
        decode_run_key=run,
        decoder="cosid",
    )
    with decoder.gpu_worker_session():
        decoder.optimize_normalization_by_decoding(
            tile_indices=list(range(datastore.num_tiles)), n_iterations=3
        )
        cached = decoder._tile_cache[0].images
        assert isinstance(cached, cp.ndarray)
        decoder.decode_one_tile()
        assert decoder._image_data is cached
        assert isinstance(decoder._scaled_pixel_images, cp.ndarray)
        assert decoder.decoded_barcodes.gene_id.value_counts().to_dict() == {
            "A": 2,
            "Blank1": 1,
        }
        decoder.decode_all_tiles(assign_to_cells=False)
        assert set(decoder._worker_session._workers) == set(range(1, gpu_count))
    assert not decoder._tile_cache
    for tile in range(datastore.num_tiles):
        calls = datastore.load_local_decoded_spots(tile, decode_run_key=run)
        assert calls.gene_id.value_counts().to_dict() == {"A": 2, "Blank1": 1}
    histogram, divisors, metadata = datastore.load_decode_normalization_vectors(
        run, "cosid", include_metadata=True
    )
    np.testing.assert_array_equal(histogram, gains + 2)
    assert np.all(divisors > 0)
    assert metadata["iterations"][0]["sampled_pixels"] == 27 * datastore.num_tiles

    reopened = qi2labDataStore(datastore.datastore_path, validate=False)
    decoder = PixelDecoder(
        reopened, merfish_bits=6, verbose=0, decode_run_key=run, decoder="cosid"
    )
    decoder.decode_one_tile()
    barcodes = decoder.decoded_barcodes.sort_values(["z", "y"])
    assert barcodes.gene_id.tolist() == ["A", "Blank1", "A"]
    np.testing.assert_array_equal(barcodes.area, [9, 9, 9])
    np.testing.assert_allclose(
        barcodes[["z", "y", "x"]], [[0, 6, 6], [0, 16, 16], [1, 21, 21]]
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("cap", [None, 8])
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_training_pixel_selection_uses_area_magnitude_and_blank_codewords(
    image_datastore, cap
):
    """Select fit pixels by component area and magnitude.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Single-tile six-bit acquisition.
    cap : int or None
        Requested maximum number of sampled pixels per plane.
    """
    import pandas as pd

    from ist3d.PixelDecoder import PixelDecoder

    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]])
    image_datastore.codebook = pd.DataFrame(
        {
            "gene_id": ["A", "Blank1"],
            **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)},
        }
    )
    decoder = PixelDecoder(
        image_datastore,
        merfish_bits=6,
        verbose=0,
        cosine_config=CosineOptimizationConfig(max_pixels_per_plane=cap),
        decoder="cosid",
    )
    # Four-, five-, twelve-, and thirteen-pixel components, plus an otherwise
    # eligible component with magnitude below the training cutoff.
    image = np.zeros((6, 1, 30, 40), dtype=np.float32)
    for y, x, width, gene, amplitude in [
        (4, 3, 4, 0, 1.0),
        (8, 3, 5, 0, 1.0),
        (12, 3, 12, 1, 1.0),
        (16, 3, 13, 1, 1.0),
        (20, 3, 6, 0, 0.4),
    ]:
        image[:, 0, y, x : x + width] = codebook[gene, :, None] * amplitude
    image_datastore.save_decode_normalization_vectors(
        None, "cosid", np.ones(6), np.ones(6)
    )
    decoder._load_cosine_normalization_vectors()
    decoder._image_data = image
    decoder._tile_idx = 0
    traces, assignments = decoder._collect_cosine_training_pixels(iteration=0)
    if cap is None:
        np.testing.assert_array_equal(cp.asnumpy(cp.bincount(assignments)), [5, 12])
    else:
        assert len(assignments) == cap
    np.testing.assert_array_equal(cp.asnumpy(traces), codebook[cp.asnumpy(assignments)])


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_stationarity_uses_inner_solver_tolerances():
    """Distinguish an actual fit from negligible further optimization."""
    codebook = cp.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], dtype=cp.float64) / 2
    assignments = cp.repeat(cp.arange(2), 20)
    traces = codebook[assignments] * cp.array([0.7, 1.4, 0.8, 1.2, 1.1, 0.9])
    config = CosineOptimizationConfig(penalty_entropy=0, penalty_l2=0)
    first = {}
    divisors = fit_cosine_divisors(
        cp.ones(6), [traces], [assignments], codebook, config, diagnostics=first
    )
    assert not first["stationary"]
    assert first["final_loss"] < first["initial_loss"]
    second = {}
    fit_cosine_divisors(
        divisors, [traces], [assignments], codebook, config, diagnostics=second
    )
    assert second["stationary"]
    assert second["initial_loss"] >= second["final_loss"]


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_gpu_session_streams_training_set_larger_than_device_budget(image_datastore):
    """Fit histograms without retaining a training set larger than the GPU budget.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Real two-tile six-bit acquisition.
    """
    from ist3d.PixelDecoder import PixelDecoder

    gains, expected = _populate_masked_acquisition(image_datastore, (8, 256, 256))
    decoder = PixelDecoder(image_datastore, merfish_bits=6, verbose=0, decoder="cosid")
    pool = cp.get_default_memory_pool()
    original_limit = pool.get_limit()
    pool.free_all_blocks()
    limit = (expected.nbytes * 7) // 4
    assert expected.nbytes < limit < expected.nbytes * image_datastore.num_tiles
    pool.set_limit(size=limit)
    try:
        with decoder.gpu_worker_session():
            tiles = list(range(image_datastore.num_tiles))
            batches = decoder._worker_session.run(tiles, "histograms")
            assert list(batches) == tiles
            assert not decoder._tile_cache
            np.testing.assert_array_equal(
                decoder._fit_histogram_divisors(batches), gains + 2
            )
        assert pool.get_limit() == limit
    finally:
        pool.set_limit(size=original_limit)
        pool.free_all_blocks()


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize(
    "image_datastore", ["six_bits_one_tile", "six_bits"], indirect=True
)
def test_gpu_session_falls_back_to_host_under_existing_memory_budget(image_datastore):
    """Retain correct masked intensities when full-volume VRAM is insufficient.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Real six-bit acquisition.
    """
    from ist3d.PixelDecoder import PixelDecoder

    datastore = image_datastore
    gains, expected = _populate_masked_acquisition(datastore, (8, 128, 128))
    decoder = PixelDecoder(datastore, merfish_bits=6, verbose=0, decoder="cosid")
    pool = cp.get_default_memory_pool()
    original_limit = pool.get_limit()
    pool.free_all_blocks()
    limit = expected.nbytes - expected[0, 0].nbytes
    pool.set_limit(size=limit)
    try:
        with decoder.gpu_worker_session():
            decoder.optimize_normalization_by_decoding(
                tile_indices=list(range(datastore.num_tiles)), n_iterations=3
            )
            host_tiles = [
                tile.images
                for tile in decoder._tile_cache.values()
                if isinstance(tile.images, np.ndarray)
            ]
            assert len(host_tiles) == 1
            np.testing.assert_array_equal(host_tiles[0], expected)
            del host_tiles
            decoder._worker_session.invalidate_warps()
            assert not decoder._tile_cache
            assert cp.get_default_pinned_memory_pool().n_free_blocks() == 0
            assert pool.n_free_blocks() == 0
        assert pool.get_limit() == limit
    finally:
        pool.set_limit(size=original_limit)
        pool.free_all_blocks()
    histogram, _ = image_datastore.load_decode_normalization_vectors(None, "cosid")
    np.testing.assert_array_equal(histogram, gains + 2)
    decoder.decode_all_tiles(assign_to_cells=False)
    for tile in range(datastore.num_tiles):
        calls = datastore.load_local_decoded_spots(tile)
        assert calls.gene_id.value_counts().to_dict() == {"A": 2, "Blank1": 1}


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_persistent_spawned_worker_fits_multiple_stages(image_datastore, tmp_path):
    """Exercise the real remote-worker protocol on the available CUDA device.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Real six-bit acquisition.
    tmp_path : pathlib.Path
        Temporary exchange directory.
    """
    from ist3d.PixelDecoder import (
        _SPAWN_CONTEXT,
        _join_gpu_workers,
        _start_gpu_worker_process,
    )
    from ist3d.utils.decoder_workers import DecodeStage, _worker_loop

    gains, _ = _populate_masked_acquisition(image_datastore)
    parent, child = _SPAWN_CONTEXT.Pipe()
    process = _start_gpu_worker_process(
        target=_worker_loop,
        args=(
            child,
            image_datastore.datastore_path,
            {
                "merfish_bits": 6,
                "num_gpus": 1,
                "verbose": 0,
                "decode_run_key": "remote",
            },
        ),
        physical_gpu_id=0,
    )
    child.close()
    try:
        parent.send(DecodeStage("histograms", (0,), 0, None, None, output_dir=tmp_path))
        assert parent.recv() is None
        with np.load(tmp_path / "tile_000.npz") as data:
            histogram = cp.asnumpy(
                histogram_divisors([data[key] for key in data.files])
            )
        np.testing.assert_array_equal(histogram, gains + 2)
        for iteration in range(2):
            parent.send(
                DecodeStage(
                    "training",
                    (0,),
                    0,
                    histogram,
                    np.ones(6),
                    iteration=iteration,
                    output_dir=tmp_path,
                )
            )
            assert parent.recv() is None
            with np.load(tmp_path / "tile_000.npz") as data:
                assert len(data["assignments"]) == 27
                if iteration == 0:
                    signature = str(data["signature"])
                else:
                    assert str(data["signature"]) == signature
        parent.send(
            DecodeStage(
                "decode",
                (0,),
                0,
                histogram,
                np.ones(6),
                minimum_pixels=7,
                output_dir=tmp_path,
            )
        )
        assert parent.recv() is None
        parent.send(None)
        _join_gpu_workers([process], "Test decode session")
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        parent.close()
    calls = image_datastore.load_local_decoded_spots(0, decode_run_key="remote")
    assert calls.gene_id.value_counts().to_dict() == {"A": 2, "Blank1": 1}
