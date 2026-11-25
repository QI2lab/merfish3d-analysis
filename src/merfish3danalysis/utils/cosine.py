"""Histogram and cosine normalization for pixel-based MERFISH decoding.

The cosine objective and training-region selection follow CoSiD
(Tsui et al., doi:10.1093/bioinformatics/btag707).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

DEFAULT_DECODE_DISTANCE_THRESHOLD = 0.5176
DEFAULT_DECODE_MAGNITUDE_THRESHOLD = 0.75
DEFAULT_UFISH_THRESHOLD = 0.05


@dataclass(frozen=True)
class CosineOptimizationConfig:
    """Parameters for learning readout intensity divisors.

    Parameters
    ----------
    histogram_quantile : float, default 0.9
        Quantile of positive integer intensity bins used for prescaling.
    magnitude_threshold : float, default 1.0
        Minimum L2 magnitude of a normalized training pixel.
    distance_threshold : float, default 0.5176
        Maximum unit-vector distance to the nearest codeword.
    min_area : int, default 5
        Minimum area of an XY training component, in pixels.
    max_area : int, default 12
        Maximum area of an XY training component, in pixels.
    max_pixels_per_plane : int or None, default 100000
        Maximum number of training pixels sampled per Z plane.
    penalty_entropy : float, default 2.0
        Negative-entropy penalty on relative readout divisors.
    penalty_l2 : float, default 0.01
        Squared penalty on readout divisors departing from one.
    random_seed : int, default 0
        Seed for tile selection and training-pixel sampling.
    """

    histogram_quantile: float = 0.9
    magnitude_threshold: float = 1.0
    distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD
    min_area: int = 5
    max_area: int = 12
    max_pixels_per_plane: int | None = 100_000
    penalty_entropy: float = 2.0
    penalty_l2: float = 0.01
    random_seed: int = 0

    def __post_init__(self) -> None:
        """Validate normalization parameters."""
        if not 0 < self.histogram_quantile < 1:
            raise ValueError("histogram_quantile must be between zero and one.")
        validate_decode_thresholds(self.magnitude_threshold, self.distance_threshold)
        if not 1 <= self.min_area <= self.max_area:
            raise ValueError("Training areas must satisfy 1 <= min_area <= max_area.")
        if self.max_pixels_per_plane is not None and self.max_pixels_per_plane < 1:
            raise ValueError("max_pixels_per_plane must be positive or None.")
        penalties = np.asarray([self.penalty_entropy, self.penalty_l2])
        if not np.all(np.isfinite(penalties)) or np.any(penalties < 0):
            raise ValueError("Cosine penalties must be finite and nonnegative.")
        if self.random_seed < 0:
            raise ValueError("random_seed must be nonnegative.")


def validate_decode_thresholds(
    magnitude_threshold: float, distance_threshold: float
) -> None:
    """Validate scalar magnitude and unit-vector distance cutoffs.

    Parameters
    ----------
    magnitude_threshold : float
        Minimum pixel L2 magnitude.
    distance_threshold : float
        Maximum Euclidean distance between unit vectors.
    """
    if not np.isfinite(magnitude_threshold) or magnitude_threshold < 0:
        raise ValueError("magnitude_threshold must be finite and nonnegative.")
    if not 0 <= distance_threshold <= 2:
        raise ValueError("distance_threshold must be between zero and two.")


def readout_histograms(images: np.ndarray) -> list[np.ndarray]:
    """Calculate unit-width histograms of readout intensities.

    Parameters
    ----------
    images : numpy.ndarray
        Nonnegative readout images in BZYX order.

    Returns
    -------
    list of numpy.ndarray
        Integer intensity histogram for each readout, including the zero bin.
    """
    histograms = []
    for image in images:
        if not np.all(np.isfinite(image)) or np.any(image < 0):
            raise ValueError(
                "Cosine decoding requires finite, nonnegative intensities."
            )
        histograms.append(np.bincount(image.ravel().astype(np.int64)))
    return histograms


def histogram_divisors(
    histograms: Sequence[np.ndarray], quantile: float = 0.9
) -> np.ndarray:
    """Calculate readout prescaling divisors from positive intensity bins.

    Parameters
    ----------
    histograms : Sequence[numpy.ndarray]
        Histogram counts at integer intensity bins, starting at zero.
    quantile : float, default 0.9
        Target cumulative fraction after excluding the zero bin.

    Returns
    -------
    numpy.ndarray
        Prescaling divisors in readout order.
    """
    divisors = np.empty(len(histograms), dtype=np.float64)
    for bit, counts in enumerate(histograms):
        cumulative = np.cumsum(counts, dtype=np.float64)
        cumulative -= cumulative[0]
        if cumulative[-1] <= 0:
            raise ValueError(f"Readout {bit + 1} has no positive histogram bins.")
        cumulative /= cumulative[-1]
        # CoSiD uses the MERlin intensity-bin offset.
        divisors[bit] = np.argmin(np.abs(cumulative - quantile)) + 2
    return divisors


def cosine_loss(
    divisors: np.ndarray,
    traces: Sequence[np.ndarray],
    assignments: Sequence[np.ndarray],
    codebook: np.ndarray,
    penalty_entropy: float,
    penalty_l2: float,
    n_targets: int,
) -> tuple[float, np.ndarray]:
    """Calculate the CoSiD objective and its derivative.

    Parameters
    ----------
    divisors : numpy.ndarray
        Current positive per-readout divisors.
    traces : Sequence[numpy.ndarray]
        Batches of histogram-prescaled pixel traces, pixels by readouts.
    assignments : Sequence[numpy.ndarray]
        Zero-based codeword indices for the corresponding traces.
    codebook : numpy.ndarray
        Unit-normalized codebook, codewords by readouts.
    penalty_entropy : float
        Negative-entropy regularization coefficient.
    penalty_l2 : float
        Squared-deviation regularization coefficient.
    n_targets : int
        Number of distinct codewords represented in the training pixels.

    Returns
    -------
    float
        Negative cosine similarity with regularization.
    numpy.ndarray
        Derivative with respect to the readout divisors.
    """
    n_bits = divisors.size
    similarity_sum = 0.0
    gradient = np.zeros(n_bits, dtype=np.float64)
    for pixels, indices in zip(traces, assignments, strict=True):
        if pixels.size == 0:
            continue
        unit = pixels / divisors
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        targets = codebook[indices]
        similarity = np.einsum("ij,ij->i", unit, targets)
        similarity_sum += similarity.sum(dtype=np.float64)
        gradient += np.sum(
            unit * (unit * similarity[:, None] - targets), axis=0, dtype=np.float64
        )

    # Match the CoSiD objective's readout-axis weighting. Its regularization
    # is scaled by the number of bits times the number of represented targets.
    n = n_bits * n_targets
    relative = divisors / divisors.sum()
    log_relative = np.log(relative)
    entropy = np.dot(relative, log_relative)
    delta = divisors - 1
    loss = (
        -similarity_sum / n_bits
        + n * penalty_entropy * entropy
        + n * penalty_l2 * np.dot(delta, delta)
    )
    # Differentiate sum(c/sum(c) * log(c/sum(c))), including its denominator.
    gradient = (
        -gradient / (n_bits * divisors)
        + n * penalty_entropy * (log_relative - entropy) / divisors.sum()
        + 2 * n * penalty_l2 * delta
    )
    return float(loss), gradient


def fit_cosine_divisors(
    divisors: np.ndarray,
    traces: Sequence[np.ndarray],
    assignments: Sequence[np.ndarray],
    codebook: np.ndarray,
    config: CosineOptimizationConfig,
) -> np.ndarray:
    """Optimize readout divisors for the selected training pixels.

    Parameters
    ----------
    divisors : numpy.ndarray
        Initial positive readout divisors.
    traces : Sequence[numpy.ndarray]
        Batches of histogram-prescaled pixel traces, pixels by readouts.
    assignments : Sequence[numpy.ndarray]
        Zero-based codeword assignments for the corresponding traces.
    codebook : numpy.ndarray
        Unit-normalized codebook, codewords by readouts.
    config : CosineOptimizationConfig
        Cosine regularization parameters.

    Returns
    -------
    numpy.ndarray
        Optimized per-readout divisors.
    """
    represented = np.zeros(codebook.shape[0], dtype=bool)
    for ids in assignments:
        represented[ids] = True
    if not represented.any():
        raise ValueError("No pixels met the cosine normalization training criteria.")

    result = minimize(
        cosine_loss,
        np.asarray(divisors, dtype=np.float64),
        args=(
            traces,
            assignments,
            codebook,
            config.penalty_entropy,
            config.penalty_l2,
            int(represented.sum()),
        ),
        jac=True,
        bounds=[(1e-6, None)] * divisors.size,
        method="L-BFGS-B",
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Cosine normalization failed: {result.message}")
    return result.x
