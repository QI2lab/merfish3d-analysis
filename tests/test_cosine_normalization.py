"""Numerical tests of histogram and cosine normalization."""

import cupy as cp
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from merfish3danalysis.utils.cosine import (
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
    rng = np.random.default_rng(4)
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]]) / 2
    traces = [rng.uniform(0.1, 3, (42, 6)), rng.uniform(0.1, 3, (87, 6))]
    assignments = [rng.integers(0, 2, len(batch)) for batch in traces]
    divisors = rng.uniform(0.5, 2, 6)
    args = (traces, assignments, codebook, 2.0, 0.01, 2)
    _, gradient = cosine_loss(divisors, *args)
    numerical = approx_fprime(
        divisors, lambda values: float(cosine_loss(values, *args)[0])
    )
    np.testing.assert_allclose(cp.asnumpy(gradient), numerical, rtol=1e-5, atol=2e-6)


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_fit_recovers_relative_readout_gains():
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
    first, _ = cosine_loss(divisors, [traces], [assignments], codebook, 0, 0, 3)
    second, _ = cosine_loss(divisors * 3, [traces], [assignments], codebook, 0, 0, 3)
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


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_cosine_fit_and_decode_masked_readout_acquisition(image_datastore):
    """Fit and decode masked readouts including blank components.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Single-tile six-bit acquisition initialized through the datastore API.
    """
    import pandas as pd

    from merfish3danalysis.PixelDecoder import PixelDecoder
    from merfish3danalysis.qi2labDataStore import qi2labDataStore

    datastore = image_datastore
    datastore.microscope_type = "2D"
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]])
    datastore.codebook = pd.DataFrame(
        {
            "gene_id": ["A", "Blank1"],
            **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)},
        }
    )
    gains = np.array([80, 100, 120, 160, 200, 240])
    images = np.full((6, 2, 32, 32), 900, dtype=np.float32)
    predictions = np.zeros_like(images)
    for z, y, x, gene in [(0, 5, 5, 0), (0, 15, 15, 1), (1, 20, 20, 0)]:
        for bit in np.flatnonzero(codebook[gene]):
            images[bit, z, y : y + 3, x : x + 3] = gains[bit]
            predictions[bit, z, y : y + 3, x : x + 3] = 0.2
    fiducial = np.zeros(images.shape[1:], np.uint16)
    fiducial[:, 5:10, 5:10] = 1000
    datastore.save_local_corrected_image(fiducial, tile=0, round=0)
    for bit in range(6):
        datastore.save_local_round_linker(1, tile=0, bit=bit)
        datastore.save_local_corrected_image(images[bit], tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(predictions[bit], tile=0, bit=bit)
    datastore.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=0)
    run = "cosine"
    decoder = PixelDecoder(datastore, merfish_bits=6, verbose=0, decode_run_key=run)
    decoder.optimize_normalization_by_decoding(n_random_tiles=1, n_iterations=3)
    histogram, divisors, metadata = datastore.load_decode_normalization_vectors(
        run, include_metadata=True
    )
    np.testing.assert_array_equal(histogram, gains + 2)
    assert np.all(divisors > 0)
    assert metadata["iterations"][0]["sampled_pixels"] == 27

    reopened = qi2labDataStore(datastore.datastore_path, validate=False)
    decoder = PixelDecoder(reopened, merfish_bits=6, verbose=0, decode_run_key=run)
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

    from merfish3danalysis.PixelDecoder import PixelDecoder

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
    image_datastore.save_decode_normalization_vectors(None, np.ones(6), np.ones(6))
    decoder._load_cosine_normalization_vectors()
    decoder._image_data = image
    decoder._tile_idx = 0
    traces, assignments = decoder._collect_cosine_training_pixels(iteration=0)
    if cap is None:
        np.testing.assert_array_equal(cp.asnumpy(cp.bincount(assignments)), [5, 12])
    else:
        assert len(assignments) == cap
    np.testing.assert_array_equal(cp.asnumpy(traces), codebook[cp.asnumpy(assignments)])
