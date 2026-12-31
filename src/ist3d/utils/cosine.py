"""Histogram and cosine normalization for pixel-based MERFISH decoding.

The cosine objective and training-region selection follow CoSiD
(Tsui et al., doi:10.1093/bioinformatics/btag707).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import cupy as cp

DEFAULT_DECODE_DISTANCE_THRESHOLD = 0.5176
DEFAULT_DECODE_MAGNITUDE_THRESHOLD = 0.75
DEFAULT_UFISH_THRESHOLD = 0.05
COSINE_GRADIENT_TOLERANCE = 1e-5
COSINE_LOSS_TOLERANCE = 1e7 * np.finfo(np.float64).eps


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
        if any(
            not isfinite(p) or p < 0 for p in (self.penalty_entropy, self.penalty_l2)
        ):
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
    if not isfinite(magnitude_threshold) or magnitude_threshold < 0:
        raise ValueError("magnitude_threshold must be finite and nonnegative.")
    if not 0 <= distance_threshold <= 2:
        raise ValueError("distance_threshold must be between zero and two.")


def validate_cosine_divisors(divisors: np.ndarray | cp.ndarray, n_bits: int) -> None:
    """Check learned or stored divisors on their current device.

    Parameters
    ----------
    divisors : numpy.ndarray or cupy.ndarray
        Histogram or cosine normalization vector.
    n_bits : int
        Readout count in the active codebook.
    """
    if (
        divisors.shape != (n_bits,)
        or not (np.isfinite(divisors) & (divisors > 0)).all()
    ):
        raise ValueError(
            "Cosine divisors must be finite, positive, and match the codebook."
        )


def readout_histograms(images: np.ndarray | cp.ndarray) -> list[cp.ndarray]:
    """Calculate unit-width histograms of readout intensities.

    Parameters
    ----------
    images : numpy.ndarray or cupy.ndarray
        Nonnegative readout images in BZYX order.

    Returns
    -------
    list of cupy.ndarray
        Integer intensity histogram for each readout, including the zero bin.
    """
    import cupy as cp

    histograms = []
    for image in images:
        image = cp.asarray(image)
        if not cp.all(cp.isfinite(image)) or cp.any(image < 0):
            raise ValueError(
                "Cosine decoding requires finite, nonnegative intensities."
            )
        values = image.ravel().astype(cp.int64)
        positive = values[values > 0]
        counts = cp.bincount(positive, minlength=1)
        # Accumulate masked background separately to avoid contention at bin 0.
        counts[0] = values.size - positive.size
        histograms.append(counts)
        del image, values, positive, counts
    return histograms


def histogram_divisors(
    histograms: Sequence[np.ndarray | cp.ndarray], quantile: float = 0.9
) -> cp.ndarray:
    """Calculate readout prescaling divisors from positive intensity bins.

    Parameters
    ----------
    histograms : Sequence[numpy.ndarray or cupy.ndarray]
        Histogram counts at integer intensity bins, starting at zero.
    quantile : float, default 0.9
        Target cumulative fraction after excluding the zero bin.

    Returns
    -------
    cupy.ndarray
        Prescaling divisors in readout order.
    """
    import cupy as cp

    divisors = cp.empty(len(histograms), dtype=cp.float64)
    for bit, counts in enumerate(histograms):
        cumulative = cp.cumsum(cp.asarray(counts), dtype=cp.float64)
        cumulative -= cumulative[0]
        if cumulative[-1] <= 0:
            raise ValueError(f"Readout {bit + 1} has no positive histogram bins.")
        cumulative /= cumulative[-1]
        # CoSiD uses the MERlin intensity-bin offset.
        divisors[bit] = cp.argmin(cp.abs(cumulative - quantile)) + 2
    return divisors


def cosine_loss(
    divisors: np.ndarray | cp.ndarray,
    traces: Sequence[np.ndarray | cp.ndarray],
    assignments: Sequence[np.ndarray | cp.ndarray],
    codebook: np.ndarray | cp.ndarray,
    penalty_entropy: float,
    penalty_l2: float,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Calculate the negative published CoSiD objective and its derivative.

    Parameters
    ----------
    divisors : numpy.ndarray or cupy.ndarray
        Current positive per-readout divisors.
    traces : Sequence[numpy.ndarray or cupy.ndarray]
        Batches of histogram-prescaled pixel traces, pixels by readouts.
    assignments : Sequence[numpy.ndarray or cupy.ndarray]
        Zero-based codeword indices for the corresponding traces.
    codebook : numpy.ndarray or cupy.ndarray
        Unit-normalized codebook, codewords by readouts.
    penalty_entropy : float
        Negative-entropy regularization coefficient.
    penalty_l2 : float
        Squared-deviation regularization coefficient.

    Returns
    -------
    cupy.ndarray
        Penalized negative sum of cosine similarities.
    cupy.ndarray
        Derivative with respect to the readout divisors.
    """
    import cupy as cp

    divisors = cp.asarray(divisors, dtype=cp.float64)
    codebook = cp.asarray(codebook)
    n_bits = divisors.size
    n_pixels = 0
    similarity_sum = cp.zeros((), dtype=cp.float64)
    gradient = cp.zeros(n_bits, dtype=cp.float64)
    for pixels, indices in zip(traces, assignments, strict=True):
        if pixels.size == 0:
            continue
        n_pixels += pixels.shape[0]
        unit = cp.asarray(pixels) / divisors
        unit /= cp.linalg.norm(unit, axis=1, keepdims=True)
        targets = codebook[cp.asarray(indices)]
        similarity = cp.einsum("ij,ij->i", unit, targets)
        similarity_sum += similarity.sum(dtype=cp.float64)
        gradient += cp.sum(
            unit * (unit * similarity[:, None] - targets), axis=0, dtype=cp.float64
        )

    # The published objective weights both penalties by the training-pixel count.
    relative = divisors / divisors.sum()
    log_relative = cp.log(relative)
    entropy = cp.dot(relative, log_relative)
    delta = divisors - 1
    loss = -similarity_sum + n_pixels * (
        penalty_entropy * entropy + penalty_l2 * cp.dot(delta, delta)
    )
    # Differentiate sum(c/sum(c) * log(c/sum(c))), including its denominator.
    gradient = (
        -gradient / divisors
        + n_pixels * penalty_entropy * (log_relative - entropy) / divisors.sum()
        + 2 * n_pixels * penalty_l2 * delta
    )
    return loss, gradient


def _bounded_bfgs(
    objective: Callable[[cp.ndarray], tuple[cp.ndarray, cp.ndarray]],
    initial: np.ndarray | cp.ndarray,
    lower_bound: float = 1e-6,
    gradient_tolerance: float = COSINE_GRADIENT_TOLERANCE,
    loss_tolerance: float = COSINE_LOSS_TOLERANCE,
    max_iterations: int = 15000,
    max_line_search: int = 20,
    *,
    diagnostics: dict | None = None,
) -> cp.ndarray:
    """Minimize a lower-bounded objective by projected BFGS.

    Parameters
    ----------
    objective : Callable
        GPU objective returning a scalar loss and its gradient.
    initial : numpy.ndarray or cupy.ndarray
        Initial parameter vector.
    lower_bound : float, default 1e-6
        Inclusive lower bound on every parameter.
    gradient_tolerance : float, default 1e-5
        Infinity-norm tolerance for the projected gradient.
    loss_tolerance : float
        Relative loss-decrease tolerance, matching the previous L-BFGS-B fit.
    max_iterations : int, default 15000
        Maximum number of quasi-Newton steps.
    max_line_search : int, default 20
        Maximum backtracking trials for the quasi-Newton direction.
    diagnostics : dict or None, default None
        Optional initial/final objective and convergence measurements.

    Returns
    -------
    cupy.ndarray
        Optimized parameters on the current device.

    Notes
    -----
    The readout vector is small, so a full inverse-Hessian approximation
    is inexpensive. Project each trial onto the feasible set and use the
    Armijo sufficient-decrease condition on the actual displacement. If the
    quasi-Newton search fails, backtrack along the projected gradient until a
    step succeeds or no distinct trial is representable.
    """
    import cupy as cp

    values = cp.maximum(cp.asarray(initial, dtype=cp.float64), lower_bound)
    loss, gradient = objective(values)
    if diagnostics is not None:
        initial_loss = float(loss)
        initial_gradient = float(
            cp.max(cp.abs(values - cp.maximum(lower_bound, values - gradient)))
        )

    def finish(termination: str) -> cp.ndarray:
        """Record the solver's actual termination and return its parameters.

        Parameters
        ----------
        termination : str
            Projected-gradient or relative-loss termination condition.
        """
        if diagnostics is not None:
            final_loss = float(loss)
            relative_decrease = (initial_loss - final_loss) / max(
                1.0, abs(initial_loss), abs(final_loss)
            )
            diagnostics.update(
                initial_loss=initial_loss,
                final_loss=final_loss,
                relative_loss_decrease=relative_decrease,
                initial_projected_gradient=initial_gradient,
                final_projected_gradient=float(
                    cp.max(cp.abs(values - cp.maximum(lower_bound, values - gradient)))
                ),
                termination=termination,
                stationary=(
                    initial_gradient <= gradient_tolerance
                    or 0 <= relative_decrease <= loss_tolerance
                ),
            )
        return values

    identity = cp.eye(values.size, dtype=cp.float64)
    inverse_hessian = identity.copy()
    for _ in range(max_iterations):
        projected = values - cp.maximum(lower_bound, values - gradient)
        if cp.max(cp.abs(projected)) <= gradient_tolerance:
            return finish("projected_gradient")

        active = (values <= lower_bound) & (gradient > 0)
        direction = -(inverse_hessian @ cp.where(active, 0, gradient))
        direction = cp.where(
            active | ((values <= lower_bound) & (direction < 0)), 0, direction
        )
        accepted = False
        # A projected gradient step is a descent fallback when the approximate
        # Hessian or an active bound gives an unsuitable quasi-Newton step.
        for fallback in (False, True):
            if fallback:
                inverse_hessian = identity.copy()
                direction = -cp.where(active, 0, gradient)
            if cp.dot(gradient, direction) >= 0:
                continue
            step = 1.0
            search = 0
            while step > 0 and (fallback or search < max_line_search):
                trial = cp.maximum(lower_bound, values + step * direction)
                displacement = trial - values
                slope = cp.dot(gradient, displacement)
                if slope < 0:
                    trial_loss, trial_gradient = objective(trial)
                    if cp.isfinite(trial_loss) and trial_loss <= loss + 1e-4 * slope:
                        accepted = True
                        break
                elif not cp.any(displacement):
                    break
                step *= 0.5
                search += 1
            if accepted:
                break
        if not accepted:
            raise RuntimeError("Cosine normalization line search failed.")

        change = trial_gradient - gradient
        curvature = cp.dot(change, displacement)
        if curvature > 0:
            update = identity - cp.outer(displacement, change) / curvature
            inverse_hessian = (
                update @ inverse_hessian @ update.T
                + cp.outer(displacement, displacement) / curvature
            )
        else:
            inverse_hessian = identity.copy()
        decrease = loss - trial_loss
        converged = decrease <= loss_tolerance * cp.maximum(
            1.0, cp.maximum(cp.abs(loss), cp.abs(trial_loss))
        )
        values, loss, gradient = trial, trial_loss, trial_gradient
        if converged:
            return finish("relative_loss")
    raise RuntimeError("Cosine normalization exceeded the iteration limit.")


def fit_cosine_divisors(
    divisors: np.ndarray | cp.ndarray,
    traces: Sequence[np.ndarray | cp.ndarray],
    assignments: Sequence[np.ndarray | cp.ndarray],
    codebook: np.ndarray | cp.ndarray,
    config: CosineOptimizationConfig,
    *,
    diagnostics: dict | None = None,
) -> cp.ndarray:
    """Optimize readout divisors for the selected training pixels.

    Parameters
    ----------
    divisors : numpy.ndarray or cupy.ndarray
        Initial positive readout divisors.
    traces : Sequence[numpy.ndarray or cupy.ndarray]
        Batches of histogram-prescaled pixel traces, pixels by readouts.
    assignments : Sequence[numpy.ndarray or cupy.ndarray]
        Zero-based codeword assignments for the corresponding traces.
    codebook : numpy.ndarray or cupy.ndarray
        Unit-normalized codebook, codewords by readouts.
    config : CosineOptimizationConfig
        Cosine regularization parameters.
    diagnostics : dict or None, default None
        Optional convergence measurements for the fixed training assignment.

    Returns
    -------
    cupy.ndarray
        Optimized per-readout divisors.
    """
    import cupy as cp

    codebook = cp.asarray(codebook)
    if not any(len(ids) for ids in assignments):
        raise ValueError("No pixels met the cosine normalization training criteria.")

    def solve(
        batches: Sequence[np.ndarray | cp.ndarray],
        indices: Sequence[np.ndarray | cp.ndarray],
    ) -> cp.ndarray:
        """Fit with resident or streamed training batches.

        Parameters
        ----------
        batches : Sequence[numpy.ndarray or cupy.ndarray]
            Histogram-prescaled training traces.
        indices : Sequence[numpy.ndarray or cupy.ndarray]
            Codeword assignments for the training traces.
        """

        def objective(values: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray]:
            """Evaluate the regularized cosine objective on the current device.

            Parameters
            ----------
            values : cupy.ndarray
                Current per-readout divisors.
            """
            return cosine_loss(
                values,
                batches,
                indices,
                codebook,
                config.penalty_entropy,
                config.penalty_l2,
            )

        return _bounded_bfgs(objective, divisors, diagnostics=diagnostics)

    try:
        # Keep training batches resident for repeated objective evaluations.
        result = solve(
            [cp.asarray(batch) for batch in traces],
            [cp.asarray(ids) for ids in assignments],
        )
    except cp.cuda.memory.OutOfMemoryError:
        result = None
    if result is None:
        # The objective also accepts host batches and transfers one at a time.
        # Retry the same fit without retaining the full training population.
        cp.get_default_memory_pool().free_all_blocks()
        result = solve(traces, assignments)
    validate_cosine_divisors(result, codebook.shape[1])
    return result
