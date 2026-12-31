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
def test_cosine_derivative_includes_relative_entropy_normalization(six_bit_codewords):
    """Verify the published objective, training-pixel scaling and gradient.

    Parameters
    ----------
    six_bit_codewords : np.ndarray
        Weight-four MERFISH readout patterns.
    """
    rng = np.random.default_rng(4)
    codebook = six_bit_codewords[:2] / 2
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
def test_cosine_fit_recovers_relative_readout_gains(six_bit_codewords):
    """Cosine fit recovers relative readout gains.

    Parameters
    ----------
    six_bit_codewords : np.ndarray
        Weight-four MERFISH readout patterns.
    """
    codebook = six_bit_codewords / 2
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

    with pytest.raises(RuntimeError, match="iteration limit"):
        _bounded_bfgs(objective, cp.ones(3), max_iterations=1)
    observed, _ = _bounded_bfgs(objective, cp.ones(3))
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

    observed, _ = _bounded_bfgs(objective, cp.array([2.0]))
    np.testing.assert_allclose(cp.asnumpy(observed), [1.0], atol=1e-7)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("cap", [None, 8])
@pytest.mark.parametrize("image_datastore", ["one_tile_with_blank"], indirect=True)
def test_training_pixel_selection_uses_area_magnitude_and_blank_codewords(
    image_datastore, cap
):
    """Select fit pixels by component area and magnitude.

    Parameters
    ----------
    image_datastore : istDatastore
        Single-tile six-bit acquisition.
    cap : int or None
        Requested maximum number of sampled pixels per plane.
    """
    from ist3d import istDecode

    codebook = image_datastore.codebook.iloc[:, 1:].to_numpy()
    decoder = istDecode(
        image_datastore,
        merfish_bits=6,
        verbose=0,
        decode_mode="2d",
        cosine_config=CosineOptimizationConfig(
            min_area=5, max_area=12, magnitude_threshold=1.0, max_pixels_per_plane=cap
        ),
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
    for round_id in image_datastore.round_ids[1:]:
        image_datastore.save_local_round_transform_zyx_um(
            np.eye(4), tile=0, round=round_id
        )
    for bit, readout in enumerate(image):
        image_datastore.save_local_corrected_image(readout, tile=0, bit=bit)
        image_datastore.save_local_feature_predictor_image(
            np.ones_like(readout), tile=0, bit=bit
        )
    image_datastore.save_decode_normalization_vectors(
        None, "cosid", np.ones(6), np.ones(6)
    )
    decoder._prepare_normalization_state("iterative")
    decoder._load_bit_data(0)
    traces, assignments, _ = decoder._collect_cosine_training_pixels(iteration=0)
    if cap is None:
        np.testing.assert_array_equal(np.bincount(assignments), [5, 12])
    else:
        assert len(assignments) == cap
    np.testing.assert_array_equal(traces, codebook[assignments])


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_stationarity_uses_inner_solver_tolerances(six_bit_codewords):
    """Distinguish an actual fit from negligible further optimization.

    Parameters
    ----------
    six_bit_codewords : np.ndarray
        Weight-four MERFISH readout patterns.
    """
    codebook = cp.asarray(six_bit_codewords[:2] / 2)
    assignments = cp.repeat(cp.arange(2), 20)
    traces = codebook[assignments] * cp.array([0.7, 1.4, 0.8, 1.2, 1.1, 0.9])
    config = CosineOptimizationConfig(penalty_entropy=0, penalty_l2=0)
    divisors, stationary = fit_cosine_divisors(
        cp.ones(6), [traces], [assignments], codebook, config, return_stationary=True
    )
    assert not stationary
    _, stationary = fit_cosine_divisors(
        divisors, [traces], [assignments], codebook, config, return_stationary=True
    )
    assert stationary


@pytest.mark.unit
@pytest.mark.gpu
def test_cosine_streams_training_batches(six_bit_codewords):
    """Fit unit gains when only a subset of the batches fit in the device pool.

    Parameters
    ----------
    six_bit_codewords : numpy.ndarray
        Three weight-four targets with equal readout support.
    """
    config = CosineOptimizationConfig()
    codebook = six_bit_codewords / 2
    ids = np.tile(np.arange(3), 4096)
    traces = codebook[ids]
    with pytest.raises(ValueError, match="finite"):
        readout_histograms(np.array([[[[-1.0]]]]))
    with pytest.raises(ValueError, match="No pixels"):
        fit_cosine_divisors(np.ones(6), [traces[:0]], [ids[:0]], codebook, config)
    pool = cp.get_default_memory_pool()
    previous = pool.get_limit()
    pool.free_all_blocks()
    try:
        pool.set_limit(size=pool.used_bytes() + 8 * 1024**2)
        fitted = fit_cosine_divisors(
            np.ones(6),
            [traces[:0], *([traces] * 20)],
            [ids[:0], *([ids] * 20)],
            codebook,
            config,
        )
        np.testing.assert_allclose(cp.asnumpy(fitted), np.ones(6))
    finally:
        pool.set_limit(size=previous)
        pool.free_all_blocks()


@pytest.mark.unit
@pytest.mark.gpu
def test_bounded_bfgs_linear_and_domain_limits():
    """Solve a linear objective at the bound and stop at an infeasible step."""

    def linear(x):
        """Evaluate a linear cost.

        Parameters
        ----------
        x : cupy.ndarray
            Positive parameters.
        """
        return x.sum(), cp.ones_like(x)

    def restricted(x):
        """Evaluate a cost defined only for parameters at or above one.

        Parameters
        ----------
        x : cupy.ndarray
            Trial parameter vector.
        """
        return cp.where(x.min() < 1, cp.inf, x.sum()), cp.ones_like(x)

    values, _ = _bounded_bfgs(linear, cp.array([2.0]), lower_bound=0.5)
    np.testing.assert_allclose(cp.asnumpy(values), [0.5])
    with pytest.raises(RuntimeError, match="line search"):
        _bounded_bfgs(restricted, cp.ones(1))


@pytest.mark.unit
@pytest.mark.gpu
def test_solver_stops_when_descent_underflows():
    """Report an unresolved step when the squared gradient rounds to zero."""

    def objective(x):
        """Evaluate a quadratic near the origin.

        Parameters
        ----------
        x : cupy.ndarray
            Small positive readout scale.
        """
        return cp.dot(x, x) / 2, x

    with pytest.raises(RuntimeError, match="line search"):
        _bounded_bfgs(
            objective, cp.array([1e-180]), lower_bound=0, gradient_tolerance=0
        )
