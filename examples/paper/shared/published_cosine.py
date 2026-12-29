"""Published CoSiD normalization with native Serval spot selection and decoding."""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize
from serval.decode.pixel import CosineOptimizedPixelDecoder
from serval.decode.pixel.cosine import grad_obj_func, obj_func


def published_cosine_loss(
    divisors: np.ndarray,
    codebook: np.ndarray,
    traces: Sequence[np.ndarray],
    penalty_l2: float,
    penalty_entropy: float,
) -> tuple[float, np.ndarray]:
    """Calculate the negative CoSiD objective and its full gradient.

    Parameters
    ----------
    divisors : numpy.ndarray
        Positive readout divisors.
    codebook : numpy.ndarray
        L2-normalized codewords, targets by readouts.
    traces : Sequence[numpy.ndarray]
        Histogram-prescaled training pixels for each target, readouts by pixels.
    penalty_l2 : float
        Squared-deviation regularization coefficient.
    penalty_entropy : float
        Negative-entropy regularization coefficient.

    Returns
    -------
    float
        Negative published CoSiD objective.
    numpy.ndarray
        Derivative with respect to the readout divisors.
    """
    n_pixels = sum(pixels.shape[1] for pixels in traces)
    relative = divisors / divisors.sum()
    log_relative = np.log(relative)
    entropy = np.dot(relative, log_relative)
    delta = divisors - 1
    # The pinned native functions divide their cosine sum and gradient by the
    # readout count. Undo this factor to recover the published pixel-wise sum.
    n_bits = divisors.size
    loss = -n_bits * obj_func(divisors, codebook, traces) + n_pixels * (
        penalty_l2 * np.dot(delta, delta) + penalty_entropy * entropy
    )
    gradient = -n_bits * grad_obj_func(divisors, codebook, traces) + n_pixels * (
        2 * penalty_l2 * delta
        + penalty_entropy * (log_relative - entropy) / divisors.sum()
    )
    return loss, gradient


class PublishedCosineOptimizedPixelDecoder(CosineOptimizedPixelDecoder):
    """Fit the published CoSiD objective without changing Serval's decoder."""

    def get_update_params(
        self, local_params: Sequence[Sequence[np.ndarray]]
    ) -> np.ndarray:
        """Optimize divisors for the native selected pixels and assignments.

        Parameters
        ----------
        local_params : Sequence[Sequence[numpy.ndarray]]
            Native per-plane training pixels grouped by target, pixels by readouts.

        Returns
        -------
        numpy.ndarray
            Fitted positive readout divisors.
        """
        n_bits = self.codebook.num_bits
        traces = []
        for target in range(self.codebook.num_targets):
            batches = [
                np.asarray(frame[target])
                for frame in local_params
                if len(frame[target])
            ]
            traces.append(
                np.concatenate(batches, axis=0).T if batches else np.empty((n_bits, 0))
            )
        n_pixels = sum(pixels.shape[1] for pixels in traces)
        if not n_pixels:
            raise ValueError("No pixels met the CoSiD normalization criteria.")
        result = minimize(
            published_cosine_loss,
            self.scaling_factors,
            args=(self.norm_barcodes, traces, self.penalty_l2, self.penalty_entropy),
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-6, None)] * n_bits,
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"CoSiD normalization failed: {result.message}")
        return result.x
