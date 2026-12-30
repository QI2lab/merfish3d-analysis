"""Richardson-Lucy reconstruction with gradient consensus.

The native-grid solver follows Liu and Stallinga (2026),
https://doi.org/10.1364/BOE.597710, and the split-KL implementation in
QI2lab/opm-processing-v2 at 683fc356ed572eab9fade95c84ee042edcc098b5.
The donor is BSD-3-Clause, copyright (c) 2025, QI2 lab.

Equation (4) smooths the product of additive changes from split observations.
Equation (5) applies the full-data RL update where consensus is positive.
KL is evaluated on the acquired pixels. Lateral chunks share the largest
first-local KL rollback iteration, with their Z axis and optical halos intact.
"""

import gc
import logging
import math
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cupy as cp
import numpy as np
from cupy import ElementwiseKernel
from cupyx.scipy.fft import irfftn
from cupyx.scipy.fft import next_fast_len as next_gpu_fft_size
from tqdm import tqdm

filter_update = ElementwiseKernel(
    "float32 recon, float32 HTratio, float32 consensus_map",
    "float32 out",
    "out = consensus_map > 0 ? recon * HTratio : recon",
    "filter_update",
)

GC_UPDATED_FRACTION_LIMIT = 0.001
GC_RELATIVE_CHANGE_LIMIT = 0.001
_Slices = tuple[slice, slice, slice]
_IterationObserver = Callable[[int, cp.ndarray], None]


def clear_rlgc_caches(clear_memory_pool: bool = False) -> None:
    """Clear cached FFT resources used by RLGC helper functions.

    Parameters
    ----------
    clear_memory_pool : bool, default=False
        If True, synchronize the current CUDA stream and release CuPy device
        and pinned memory pools in addition to clearing CuPy FFT plans.
    """
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass
    if clear_memory_pool:
        gc.collect()
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


def _axis_linear_fft_padding(
    length: int,
    psf_support: int,
) -> tuple[int, int]:
    """Calculate symmetric linear-convolution padding for one axis.

    Parameters
    ----------
    length : int
        Input image length along the axis.
    psf_support : int
        PSF support length along the same axis.

    Returns
    -------
    tuple[int, int]
        Padding before and after the axis. The padding includes the PSF halo
        and any extra samples needed to reach an FFT-friendly length.
    """
    halo = psf_support // 2
    length_with_halo = length + 2 * halo
    new_length = next_gpu_fft_size(length_with_halo)
    fft_extra = new_length - length_with_halo
    pad_before = halo + fft_extra // 2
    pad_after = halo + fft_extra - fft_extra // 2
    return pad_before, pad_after


def _linear_fft_pad_width(
    image_shape: tuple[int, int, int],
    psf_shape: tuple[int, int, int],
    pad_yx: bool = True,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Calculate per-axis linear FFT padding without allocating an image.

    Parameters
    ----------
    image_shape : tuple[int, int, int]
        Input image dimensions in Z, Y, X order.
    psf_shape : tuple[int, int, int]
        Point-spread function support dimensions in Z, Y, X order.
    pad_yx : bool
        Pad the lateral axes in addition to Z.

    Returns
    -------
    tuple
        Per-axis reflected boundary and FFT expansion widths.
    """
    pad_z = _axis_linear_fft_padding(image_shape[0], psf_shape[0])
    if pad_yx:
        pad_y = _axis_linear_fft_padding(image_shape[1], psf_shape[1])
        pad_x = _axis_linear_fft_padding(image_shape[2], psf_shape[2])
    else:
        pad_y = (0, 0)
        pad_x = (0, 0)
    return pad_z, pad_y, pad_x


def pad_psf(
    psf_temp: cp.ndarray,
    image_shape: tuple[int, int, int],
    normalize: bool = True,
) -> cp.ndarray:
    """Pad and center a PSF to match the target image shape.

    Parameters
    ----------
    psf_temp : cupy.ndarray
        Original PSF (Z, Y, X).
    image_shape : tuple of int
        Target shape (Z, Y, X).
    normalize : bool, default=True
        If True, normalize the padded PSF to unit sum. Set False only for
        diagnostics that intentionally preserve the input PSF scale.

    Returns
    -------
    cupy.ndarray
        Padded, centered, nonnegative PSF.
    """
    if psf_temp.ndim == 2:
        psf_temp = cp.expand_dims(psf_temp, axis=0)

    psf = cp.zeros(image_shape, dtype=cp.float32)
    psf[: psf_temp.shape[0], : psf_temp.shape[1], : psf_temp.shape[2]] = psf_temp

    psf = cp.roll(psf, tuple(-(size // 2) for size in psf_temp.shape), axis=(0, 1, 2))
    if normalize:
        s = cp.sum(psf)
        psf = psf / (s if s != 0 else 1.0)
    return psf.astype(cp.float32, copy=False)


def fft_conv(
    image: cp.ndarray, H: cp.ndarray, shape: tuple[int, int, int]
) -> cp.ndarray:
    """
    Convolution using the transform output as its frequency workspace.

    This computes ``irfftn(rfftn(image) * H, s=shape)`` without a redundant
    spectrum buffer or copy. No clipping is applied here-this matches the reference
    implementation used to compute predictions, ratios and consensus.

    Parameters
    ----------
    image : cupy.ndarray
        Input array in object space.
    H : cupy.ndarray
        Frequency-domain transfer function (RFFTN of PSF or its conjugate).
    shape : tuple of int
        Target inverse FFT shape (Z, Y, X).

    Returns
    -------
    cupy.ndarray
        Convolved array in object space (float32).
    """
    spectrum = cp.fft.rfftn(image)
    spectrum *= H
    return irfftn(spectrum, s=shape, overwrite_x=True).astype(cp.float32, copy=False)


def _observed_region_slices(
    shape: tuple[int, int, int],
    pad_width: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> tuple[slice, slice, slice]:
    """Return slices selecting the unpadded observed image region.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Full padded image shape.
    pad_width : tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        Per-axis padding widths.

    Returns
    -------
    tuple[slice, slice, slice]
        Slices selecting the original image inside the padded volume.
    """
    slices = []
    for axis, (pad_before, pad_after) in enumerate(pad_width):
        stop = shape[axis] - pad_after if pad_after > 0 else None
        slices.append(slice(pad_before, stop))
    return tuple(slices)


def _read_noise_variance(read_noise: float) -> np.float32:
    """Convert calibrated RMS noise to the shifted-count variance.

    Parameters
    ----------
    read_noise : float
        RMS read noise in calibrated image units.

    Returns
    -------
    float
        Variance used in the shifted-count approximation.

    Raises
    ------
    ValueError
        RMS noise is negative, nonfinite or not representable.
    """
    sigma = float(read_noise)
    if not np.isfinite(sigma) or sigma < 0 or sigma > np.sqrt(np.finfo(np.float32).max):
        raise ValueError("read_noise must be finite, nonnegative and representable")
    return np.float32(sigma * sigma)


@contextmanager
def _gpu_memory_budget(gpu_id: int) -> Generator[None]:
    """Bound default-pool allocations to physical device memory during an attempt.

    Parameters
    ----------
    gpu_id : int
        CUDA device used by the solver.

    Yields
    ------
    None
        Device state and FFT workspaces use the available physical memory,
        including this process's reusable allocations. Respect a caller's tighter
        limit and restore it on success or failure. This makes
        allocation fallback effective on systems that otherwise spill into shared
        GPU memory instead of raising an allocation error.
    """
    with cp.cuda.Device(gpu_id):
        pool = cp.get_default_memory_pool()
        original_limit = pool.get_limit()
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        budget = max(1, min(total_bytes, free_bytes + pool.total_bytes()))
        if original_limit:
            budget = min(budget, original_limit)
        pool.set_limit(size=budget)
        try:
            yield
        finally:
            pool.set_limit(size=original_limit)


def pad_for_linear_fft(
    image: np.ndarray,
    psf_shape: tuple[int, int, int],
    pad_yx: bool = True,
) -> tuple[np.ndarray, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """
    Pad a 3D image for linear FFT convolution with ``ndimage(..., mode="reflect")`` edges.

    Z is always padded by the PSF support. Y/X are padded by the PSF support and
    expanded to FFT-friendly sizes only when ``pad_yx`` is True.

    Parameters
    ----------
    image : numpy.ndarray
        3D input image in Z, Y, X order.
    psf_shape : tuple[int, int, int]
        PSF shape in Z, Y, X order.
    pad_yx : bool, default=True
        If True, pad and FFT-expand Y/X. If False, only pad Z.

    Returns
    -------
    tuple[numpy.ndarray, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]
        Padded image and the per-axis padding widths needed to remove padding
        after deconvolution.
    """
    if image.ndim != 3:
        raise ValueError(f"Expected 3D input, got shape {image.shape!r}")

    pad_width = _linear_fft_pad_width(image.shape, psf_shape, pad_yx)
    padded_image = np.pad(image, pad_width, mode="symmetric")
    return padded_image, pad_width


def remove_padding_zyx(
    padded_image: cp.ndarray | np.ndarray,
    pad_width: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> cp.ndarray | np.ndarray:
    """
    Remove per-axis padding added by :func:`pad_for_linear_fft`.

    Parameters
    ----------
    padded_image : cupy.ndarray or numpy.ndarray
        Padded image in Z, Y, X order.
    pad_width : tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        Per-axis padding widths returned by :func:`pad_for_linear_fft`.

    Returns
    -------
    cupy.ndarray or numpy.ndarray
        View of the input with padding removed.
    """
    return padded_image[_observed_region_slices(padded_image.shape, pad_width)]


def _symmetric_padded_axis_indices(
    length: int,
    pad_before: int,
    pad_after: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return source indices for a symmetric extension of one padded axis.

    Parameters
    ----------
    length : int
        Full padded axis length.
    pad_before : int
        Number of samples padded before the observed region.
    pad_after : int
        Number of samples padded after the observed region.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Source indices for the left and right padded regions.
    """
    observed = np.arange(pad_before, length - pad_after, dtype=np.int64)
    padded = np.pad(observed, (pad_before, pad_after), mode="symmetric")
    return padded[:pad_before], padded[length - pad_after :]


def enforce_symmetric_boundary(
    image: cp.ndarray,
    pad_width: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
) -> None:
    """Constrain padded samples to be a symmetric extension of observed samples.

    Parameters
    ----------
    image : cupy.ndarray
        Padded 3D image in Z, Y, X order. The array is modified in place.
    pad_width : tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
        Per-axis padding widths returned by :func:`pad_for_linear_fft`.
    """
    for axis, (pad_before, pad_after) in enumerate(pad_width):
        if pad_before == 0 and pad_after == 0:
            continue
        left_indices, right_indices = _symmetric_padded_axis_indices(
            image.shape[axis],
            pad_before,
            pad_after,
        )
        if pad_before > 0:
            destination = [slice(None)] * image.ndim
            destination[axis] = slice(0, pad_before)
            image[tuple(destination)] = cp.take(
                image,
                cp.asarray(left_indices),
                axis=axis,
            )
        if pad_after > 0:
            destination = [slice(None)] * image.ndim
            destination[axis] = slice(image.shape[axis] - pad_after, None)
            image[tuple(destination)] = cp.take(
                image,
                cp.asarray(right_indices),
                axis=axis,
            )


def kl_div(p: cp.ndarray, q: cp.ndarray, mask: cp.ndarray | None = None) -> float:
    """
    Compute Kullback-Leibler divergence between two distributions.

    Parameters
    ----------
    p : cupy.ndarray
        First distribution (nonnegative).
    q : cupy.ndarray
        Second distribution (nonnegative).
    mask : cupy.ndarray or None, default=None
        Optional mask selecting the observed image region. Values outside the
        mask are excluded before normalization.

    Returns
    -------
    float
        Sum over all elements of ``p * (log(p) - log(q))``, with NaNs set to 0.
    """
    eps = cp.float32(1e-4)
    if mask is not None:
        p = (p + eps) * mask
        q = (q + eps) * mask
    else:
        p = p + eps
        q = q + eps
    p = p / cp.sum(p)
    q = q / cp.sum(q)
    kldiv = p * (cp.log(p) - cp.log(q))
    kldiv[cp.isnan(kldiv)] = 0
    return float(cp.sum(kldiv))


def _axis_retained_bounds(retained_size: int, image_size: int) -> list[tuple[int, int]]:
    """Return half-open tile bounds covering [0, image_size) without overlap.

    Parameters
    ----------
    retained_size : int
        Number of output samples retained from each tile along the axis.
    image_size : int
        Full image size along the axis.
    """
    if retained_size <= 0:
        raise ValueError("retained_size must be greater than 0.")
    bounds = []
    start = 0
    while start < image_size:
        stop = min(start + retained_size, image_size)
        bounds.append((start, stop))
        start = stop
    return bounds


def _kl_div_into(
    prediction: cp.ndarray, half: cp.ndarray, scratch: cp.ndarray
) -> float:
    """Score prediction-to-half KL on the acquired grid.

    Parameters
    ----------
    prediction : cupy.ndarray
        Nonnegative camera prediction.
    half : cupy.ndarray
        Nonnegative measurements from one random half exposure.
    scratch : cupy.ndarray
        Float32 workspace with the same shape as the acquired grid.
    """
    probability_p = prediction + cp.float32(1e-4)
    probability_q = half + cp.float32(1e-4)
    probability_p /= probability_p.sum()
    probability_q /= probability_q.sum()
    cp.log(probability_p, out=scratch)
    cp.log(probability_q, out=probability_q)
    scratch -= probability_q
    scratch *= probability_p
    return float(scratch.sum())


def _split_counts(
    observed: cp.ndarray, rng: cp.random.Generator, variance: np.float32
) -> tuple[cp.ndarray, cp.ndarray]:
    """Split shifted counts, assigning fractional counts without bias.

    Parameters
    ----------
    observed : cupy.ndarray
        Nonnegative camera-calibrated observations.
    rng : cupy.random.Generator
        Random generator for integer and fractional counts.
    variance : numpy.float32
        Read-noise variance in squared observation units.
    """
    shifted = observed if variance == 0 else observed + variance
    first = rng.binomial(shifted.astype(cp.int64), p=0.5).astype(cp.float32)
    remainder = shifted - cp.floor(shifted)
    if cp.any(remainder):
        first += remainder * (rng.random(remainder.shape, dtype=cp.float32) < 0.5)
    return first, shifted - first


@dataclass
class _Optics:
    """Cache one padded FFT geometry within an image.

    Parameters
    ----------
    shape : tuple of int or None
        Cached ZYX convolution shape.
    otf : cupy.ndarray or None
        Optical transfer function.
    adjoint_otf : cupy.ndarray or None
        Conjugated optical transfer function.
    interaction_otf : cupy.ndarray or None
        Transfer function of the consensus smoothing operator.
    sensitivity : cupy.ndarray or None
        Adjoint of unit observations with uniform detector response.
    """

    shape: tuple[int, int, int] | None = None
    otf: cp.ndarray | None = None
    adjoint_otf: cp.ndarray | None = None
    interaction_otf: cp.ndarray | None = None
    sensitivity: cp.ndarray | None = None

    def prepare(
        self, psf: np.ndarray, shape: tuple[int, int, int], normalize_psf: bool
    ) -> None:
        """Reuse the transfer functions or allocate them for a new padded shape.

        Parameters
        ----------
        psf : numpy.ndarray
            Centered ZYX kernel, constant across chunks of this image.
        shape : tuple of int
            Padded ZYX processing shape.
        normalize_psf : bool
            Normalize the kernel to unit sum before computing the OTF.
        """
        if shape == self.shape:
            return
        if self.shape is not None:
            self.otf = self.adjoint_otf = self.interaction_otf = self.sensitivity = None
            clear_rlgc_caches(clear_memory_pool=True)
        self.shape = shape
        self.otf = cp.fft.rfftn(pad_psf(cp.asarray(psf), shape, normalize_psf))
        self.adjoint_otf = self.otf.conj()
        self.interaction_otf = self.otf * self.adjoint_otf


@dataclass
class _Chunk:
    """Disjoint owned voxels and their processing window.

    Parameters
    ----------
    source : tuple of slice
        Input window including the discarded PSF halos.
    destination : tuple of slice
        Owned ZYX output window in the native volume.
    """

    source: _Slices
    destination: _Slices

    @property
    def shape(self) -> tuple[int, int, int]:
        """Unpadded shape of the source window including halos."""
        return tuple(axis.stop - axis.start for axis in self.source)

    def retained(self, pads: tuple[tuple[int, int], ...]) -> _Slices:
        """Find the owned window in the padded processing grid.

        Parameters
        ----------
        pads : tuple of tuple
            FFT padding widths before and after each ZYX axis.
        """
        return tuple(
            slice(dst.start - src.start + before, dst.stop - src.start + before)
            for src, dst, (before, _) in zip(
                self.source, self.destination, pads, strict=True
            )
        )


@dataclass
class _RlgcCheckpoint:
    """Park a chunk's reconstruction and CuPy random state on the host.

    CuPy 14 has no public Generator serialization. Preserve the actual XORWOW
    and binomial-state bytes so a resumed chunk uses the same random halves.

    Parameters
    ----------
    estimate : numpy.ndarray or None
        Last padded estimate, including any prepared lookahead update.
    rng : cupy.random.Generator or None
        Generator with its device storage detached while parked.
    rng_buffers : tuple of numpy.ndarray or None
        Host copies of the generator and binomial state.
    iterations : int
        Number of completed updates in the parked estimate.
    first_kl_stop : int or None
        First accepted rollback iteration, or None when the cap was reached.
    accepted : numpy.ndarray or None
        Owned rollback voxels from the first KL trigger.
    provisional : numpy.ndarray or None
        Owned voxels one update after the first accepted rollback iteration.
    """

    estimate: np.ndarray | None = None
    rng: cp.random.Generator | None = None
    rng_buffers: tuple[np.ndarray, np.ndarray] | None = None
    iterations: int = 0
    first_kl_stop: int | None = None
    accepted: np.ndarray | None = None
    provisional: np.ndarray | None = None

    def restore(self) -> tuple[cp.ndarray, cp.random.Generator]:
        """Restore the estimate and exact random stream to CUDA."""
        self.rng.bit_generator._state = cp.asarray(self.rng_buffers[0], blocking=True)
        self.rng._binomial_state = cp.asarray(self.rng_buffers[1], blocking=True)
        return cp.asarray(self.estimate, blocking=True), self.rng

    def park(
        self, recon: cp.ndarray, rng: cp.random.Generator, iterations: int
    ) -> None:
        """Release device state after recording a completed update.

        Parameters
        ----------
        recon : cupy.ndarray
            Latest padded estimate.
        rng : cupy.random.Generator
            Generator after drawing the most recent halves.
        iterations : int
            Total completed updates.
        """
        self.iterations = iterations
        self.rng = rng
        self.rng_buffers = (
            cp.asnumpy(rng.bit_generator._state),
            cp.asnumpy(rng._binomial_state),
        )
        rng.bit_generator._state = None
        rng._binomial_state = None
        self.estimate = cp.asnumpy(recon)


def _iterate(
    observed: cp.ndarray,
    region: _Slices,
    retained: _Slices,
    optics: _Optics,
    field: cp.ndarray | None,
    sensitivity: cp.ndarray,
    *,
    normalize_psf: bool,
    max_iterations: int | None,
    limit: float,
    max_delta: float,
    rng_seed: int | None,
    use_kl: bool,
    variance: np.float32,
    checkpoint: _RlgcCheckpoint | None,
    callback: _IterationObserver | None,
    logger: logging.Logger | None,
    log_prefix: str,
) -> np.ndarray | None:
    """Reconstruct one native-grid chunk, optionally parking at the KL trigger.

    Parameters
    ----------
    observed : cupy.ndarray
        Symmetrically padded nonnegative detector counts.
    region : tuple of slice
        Acquired pixels for scoring KL divergence.
    retained : tuple of slice
        Owned output window inside the padded grid.
    optics : _Optics
        Prepared forward, adjoint and consensus transfer functions.
    field : cupy.ndarray or None
        Optional padded detector YX response.
    sensitivity : cupy.ndarray
        Positive adjoint image of unit detector values.
    normalize_psf : bool
        Whether the optical kernel has unit mass.
    max_iterations : int or None
        Optional absolute iteration budget.
    limit : float
        Minimum updated-voxel fraction when KL is disabled.
    max_delta : float
        Minimum maximum-absolute relative update when KL is disabled.
    rng_seed : int or None
        Seed for independent half exposures in this chunk.
    use_kl : bool
        Evaluate the split KL rollback condition.
    variance : numpy.float32
        Read-noise variance in squared observation units.
    checkpoint : _RlgcCheckpoint or None
        Initial state to park or previously parked state to continue.
    callback : callable or None
        Observer of temporary device iterates and their iteration numbers.
    logger : logging.Logger or None
        Optional diagnostic logger.
    log_prefix : str
        Context prepended to convergence diagnostics.
    """

    def forward(estimate: cp.ndarray) -> cp.ndarray:
        """Project the object to measurement space.

        Parameters
        ----------
        estimate : cupy.ndarray
            Padded object estimate.
        """
        prediction = fft_conv(estimate, optics.otf, observed.shape)
        if field is not None:
            prediction *= field
        return prediction

    def adjoint(values: cp.ndarray) -> cp.ndarray:
        """Backproject detector values to the object grid.

        Parameters
        ----------
        values : cupy.ndarray
            Measurement-space array consumed by the optical adjoint.
        """
        if field is not None:
            values *= field
        return fft_conv(values, optics.adjoint_otf, observed.shape)

    resuming = checkpoint is not None and checkpoint.estimate is not None
    if resuming:
        recon, rng = checkpoint.restore()
        completed = checkpoint.iterations
        checkpoint.estimate = checkpoint.rng_buffers = None
        use_kl = False
        limit = max_delta = 0
    else:
        if field is None and normalize_psf:
            level = observed[region].mean()
        else:
            mass = forward(cp.ones_like(observed)).sum(dtype=cp.float64)
            level = observed.sum(dtype=cp.float64) / mass
        recon = cp.full(observed.shape, level, dtype=cp.float32)
        rng = cp.random.default_rng(rng_seed)
        completed = 0

    # Reserve the second iterate before starting so an allocation failure can
    # select a smaller chunk before any completed work.
    scratch = cp.empty(observed[region].shape, dtype=cp.float32) if use_kl else None
    rollback_reserve = cp.empty_like(recon) if use_kl else None
    previous_scores = (np.inf, np.inf)
    previous_recon = None
    pause_after_update = False
    reason = "max_iterations"
    while max_iterations is None or completed < max_iterations:
        prediction = forward(recon)
        split1, split2 = _split_counts(observed, rng, variance)
        if use_kl:
            clipped = cp.maximum(prediction[region], 0)
            scores = tuple(
                _kl_div_into(
                    clipped, cp.maximum(half[region] - 0.5 * variance, 0), scratch
                )
                for half in (split1, split2)
            )
            del clipped
            if scores[0] > previous_scores[0] and scores[1] > previous_scores[1]:
                if checkpoint is None:
                    recon = previous_recon
                    completed -= 1
                    reason = "split_kl"
                    break
                checkpoint.first_kl_stop = completed - 1
                checkpoint.accepted = cp.asnumpy(previous_recon[retained])
                checkpoint.provisional = cp.asnumpy(recon[retained])
                # Complete this prepared update exactly once before parking.
                pause_after_update = True
            previous_scores = scores
            previous_recon = recon

        denominator = prediction
        denominator += variance
        cp.maximum(denominator, cp.float32(1e-12), out=denominator)
        del prediction
        split1 *= 2
        split1 /= denominator
        half1 = adjoint(split1)
        del split1
        half1 /= sensitivity
        split2 *= 2
        split2 /= denominator
        half2 = adjoint(split2)
        del split2
        half2 /= sensitivity
        half1 -= 1
        half1 *= recon
        half2 -= 1
        half2 *= recon
        half1 *= half2
        del half2
        if field is None:
            consensus = fft_conv(half1, optics.interaction_otf, observed.shape)
        else:
            consensus = adjoint(forward(half1))
            consensus /= sensitivity
        del half1

        measured_ratio = (observed + variance) / denominator
        del denominator
        ratio = adjoint(measured_ratio)
        del measured_ratio
        ratio /= sensitivity
        cp.maximum(ratio, 0, out=ratio)
        updated = filter_update(recon, ratio, consensus)
        del ratio

        reason = None
        if not use_kl and (limit > 0 or max_delta > 0):
            fraction = float(cp.count_nonzero(consensus > 0)) / recon.size
            delta = float(
                cp.max(cp.abs(updated - recon)) / cp.maximum(updated.max(), 1e-12)
            )
            if fraction < limit:
                reason = "limit"
            elif delta < max_delta:
                reason = "max_delta"
        del consensus
        recon = updated
        completed += 1
        if rollback_reserve is not None:
            rollback_reserve = None
        if callback is not None:
            callback(completed, recon)
        if pause_after_update or reason is not None:
            break
    else:
        reason = "max_iterations"

    if checkpoint is not None and not resuming:
        checkpoint.park(recon, rng, completed)
        return None

    if logger is not None:
        logger.info("%sstop=%s iterations=%d", log_prefix, reason, completed)
    return cp.asnumpy(recon[retained])


def _solve_chunk(
    image: np.ndarray,
    psf: np.ndarray,
    pads: tuple[tuple[int, int], ...],
    retained: _Slices,
    optics: _Optics,
    *,
    detector_response: np.ndarray | None,
    normalize_psf: bool,
    logger: logging.Logger | None,
    **iteration_options: object,
) -> np.ndarray | None:
    """Prepare the optical model for a native ZYX window.

    Parameters
    ----------
    image : numpy.ndarray
        Calibrated input window before FFT padding.
    psf : numpy.ndarray
        Centered kernel in native ZYX coordinates.
    pads : tuple of tuple
        FFT padding widths before and after each axis.
    retained : tuple of slice
        Owned window on the padded grid.
    optics : _Optics
        Reusable optical buffers for the active FFT shape.
    detector_response : numpy.ndarray or None
        Optional response for this window in YX order.
    normalize_psf : bool
        Normalize the optical kernel to unit sum.
    logger : logging.Logger or None
        Diagnostic logger for the active solve.
    iteration_options : keyword arguments
        Iteration, convergence and checkpoint options for the reconstruction.
    """
    shape = tuple(size + sum(pad) for size, pad in zip(image.shape, pads, strict=True))
    region = _observed_region_slices(shape, pads)
    optics.prepare(psf, shape, normalize_psf)
    observed = cp.asarray(np.pad(image, pads, mode="symmetric"), dtype=cp.float32)
    field = None
    if detector_response is None:
        if optics.sensitivity is None:
            optics.sensitivity = fft_conv(
                cp.ones_like(observed), optics.adjoint_otf, shape
            )
            cp.maximum(optics.sensitivity, cp.float32(1e-12), out=optics.sensitivity)
        sensitivity = optics.sensitivity
    else:
        field = cp.asarray(np.pad(detector_response, pads[-2:], mode="symmetric"))
        sensitivity = fft_conv(cp.broadcast_to(field, shape), optics.adjoint_otf, shape)
        cp.maximum(sensitivity, cp.float32(1e-12), out=sensitivity)

    return _iterate(
        observed,
        region,
        retained,
        optics,
        field,
        sensitivity,
        normalize_psf=normalize_psf,
        logger=logger,
        **iteration_options,
    )


def _chunk_layouts(
    shape: tuple[int, int, int], psf_shape: tuple[int, int, int], crop_yx: int
) -> list[_Chunk]:
    """Lay out disjoint YX cores with one PSF support of discarded halo.

    Parameters
    ----------
    shape : tuple of int
        Input image dimensions in ZYX order.
    psf_shape : tuple of int
        PSF support in ZYX order.
    crop_yx : int
        Maximum retained lateral extent per chunk.
    """
    nz, height, width = shape
    y_bounds = _axis_retained_bounds(crop_yx, height)
    x_bounds = _axis_retained_bounds(crop_yx, width)
    halo_y = psf_shape[1] if len(y_bounds) > 1 else 0
    halo_x = psf_shape[2] if len(x_bounds) > 1 else 0
    return [
        _Chunk(
            (
                slice(0, nz),
                slice(max(0, y0 - halo_y), min(height, y1 + halo_y)),
                slice(max(0, x0 - halo_x), min(width, x1 + halo_x)),
            ),
            (slice(0, nz), slice(y0, y1), slice(x0, x1)),
        )
        for (x0, x1), (y0, y1) in product(x_bounds, y_bounds)
    ]


def _check_staging(
    layouts: list[_Chunk], padded_sizes: list[int], volume_size: int
) -> None:
    """Check RAM for haloed estimates, rollback cores, and workspaces.

    Parameters
    ----------
    layouts : list of _Chunk
        Owned cores and corresponding observation windows.
    padded_sizes : list of int
        Padded voxel counts in chunk order.
    volume_size : int
        Number of voxels in the input and assembled output.
    """
    probe = cp.random.default_rng(0)
    probe.binomial(1, 0.5, size=1)
    random_bytes = probe.bit_generator._state.nbytes + probe._binomial_state.nbytes
    del probe
    required = (sum(padded_sizes) + 3 * volume_size + 3 * max(padded_sizes)) * 4 + len(
        layouts
    ) * random_bytes
    try:
        memory = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return
    for line in memory:
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            if required > 0.8 * available:
                raise MemoryError(
                    f"RLGC chunk checkpoints and workspace need approximately "
                    f"{required / 1024**3:.1f} GiB RAM; "
                    f"{available / 1024**3:.1f} GiB is available."
                )
            return


def _run_chunks(
    image: np.ndarray,
    psf: np.ndarray,
    layouts: list[_Chunk],
    *,
    pad_yx: bool,
    use_kl: bool,
    max_iterations: int | None,
    rng_seed: int | None,
    detector_response: np.ndarray | None,
    callback: _IterationObserver | None,
    logger: logging.Logger | None,
    log_prefix: str,
    verbose: int,
    **solver_options: object,
) -> np.ndarray:
    """Solve one crop geometry with a shared KL budget across nonempty chunks.

    Parameters
    ----------
    image : numpy.ndarray
        Nonnegative calibrated observation volume in ZYX order.
    psf : numpy.ndarray
        Centered ZYX point-spread function.
    layouts : list of _Chunk
        Disjoint output windows with haloed input windows.
    pad_yx : bool
        Include symmetric FFT padding on the lateral axes.
    use_kl : bool
        Choose the shared iteration budget through split KL.
    max_iterations : int or None
        Optional safety cap on the accepted iteration budget.
    rng_seed : int or None
        Base seed, offset by the spatial chunk index.
    detector_response : numpy.ndarray or None
        Optional positive response in YX order.
    callback : callable or None
        Observer called after each completed update.
    logger : logging.Logger or None
        Destination for reconstruction diagnostics.
    log_prefix : str
        Context prepended to chunk diagnostics.
    verbose : int
        Display progress when positive.
    solver_options : keyword arguments
        Optical normalization, variance and optional convergence thresholds.
    """
    optics = _Optics()
    shared = use_kl and len(layouts) > 1
    pads = [_linear_fft_pad_width(chunk.shape, psf.shape, pad_yx) for chunk in layouts]
    sizes = [
        math.prod(n + sum(p) for n, p in zip(chunk.shape, pad, strict=True))
        for chunk, pad in zip(layouts, pads, strict=True)
    ]
    if shared:
        _check_staging(layouts, sizes, image.size)
    order = sorted(range(len(layouts)), key=sizes.__getitem__, reverse=True)
    output = np.zeros(image.shape, dtype=np.float32)
    checkpoints: dict[int, _RlgcCheckpoint] = {}
    common_stop = 0

    def solve(
        index: int, state: _RlgcCheckpoint | None, budget: int | None
    ) -> np.ndarray | None:
        """Visit one chunk with its spatially assigned seed and response.

        Parameters
        ----------
        index : int
            Chunk index in spatial order.
        state : _RlgcCheckpoint or None
            State to park or resume for this chunk.
        budget : int or None
            Maximum number of updates in the call.
        """
        chunk = layouts[index]
        crop = image[chunk.source]
        response = (
            None if detector_response is None else detector_response[chunk.source[-2:]]
        )
        return _solve_chunk(
            crop,
            psf,
            pads[index],
            chunk.retained(pads[index]),
            optics,
            detector_response=response,
            logger=logger,
            log_prefix=f"{log_prefix}chunk={index + 1}/{len(layouts)} ",
            max_iterations=budget,
            use_kl=use_kl,
            checkpoint=state,
            callback=callback,
            rng_seed=None if rng_seed is None else rng_seed + index,
            **solver_options,
        )

    for index in tqdm(
        order, desc="decon", unit="chunk", disable=verbose < 1, leave=False
    ):
        chunk = layouts[index]
        if not np.any(image[chunk.source]):
            continue
        if logger is not None:
            logger.info(
                "%schunk=%d/%d shape=%s",
                log_prefix,
                index + 1,
                len(layouts),
                chunk.shape,
            )
        if not shared:
            output[chunk.destination] = solve(index, None, max_iterations)
            continue
        state = _RlgcCheckpoint()
        solve(index, state, max_iterations)
        checkpoints[index] = state
        accepted = (
            state.iterations if state.first_kl_stop is None else state.first_kl_stop
        )
        common_stop = max(common_stop, accepted)
        if logger is not None:
            logger.info(
                "%schunk=%d first_kl_stop=%s",
                log_prefix,
                index + 1,
                state.first_kl_stop,
            )

    if not checkpoints:
        finish_reason = "empty_observation"
    elif any(state.first_kl_stop is None for state in checkpoints.values()):
        finish_reason = "max_iterations"
    else:
        finish_reason = "shared_split_kl"
    for index in order:
        state = checkpoints.pop(index, None)
        if state is None:
            continue
        chunk = layouts[index]
        if state.first_kl_stop == common_stop:
            result = state.accepted
        elif state.first_kl_stop == common_stop - 1:
            result = state.provisional
        elif state.iterations < common_stop:
            state.accepted = state.provisional = None
            result = solve(index, state, common_stop)
        else:
            result = state.estimate[chunk.retained(pads[index])]
        output[chunk.destination] = result
    if shared and logger is not None:
        logger.info("%sstop=%s iterations=%d", log_prefix, finish_reason, common_stop)
    return output


def _is_gpu_memory_error(exc: BaseException) -> bool:
    """Identify CUDA allocation failures eligible for crop fallback.

    Parameters
    ----------
    exc : BaseException
        Exception raised by an attempted reconstruction.
    """
    return isinstance(exc, cp.cuda.memory.OutOfMemoryError) or any(
        code in str(exc).lower()
        for code in ("out of memory", "out_of_memory", "alloc_failed")
    )


def _prepare_inputs(
    image: np.ndarray, psf: np.ndarray, detector_response: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Prepare calibrated data and the native optical kernel.

    Parameters
    ----------
    image : numpy.ndarray
        Camera-calibrated YX or ZYX image.
    psf : numpy.ndarray
        Centered kernel on the same grid as the image.
    detector_response : numpy.ndarray or None
        Optional positive response broadcastable to YX.
    """
    measured = np.asarray(image, dtype=np.float32)
    psf = np.asarray(psf, dtype=np.float32)
    for name, array in (("image", measured), ("psf", psf)):
        if array.ndim not in (2, 3) or not array.size or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a nonempty finite 2D or 3D array")
    measured = np.maximum(measured, 0)
    if measured.ndim == 2:
        measured = measured[None]
    if psf.ndim == 2:
        psf = psf[None]
    elif measured.shape[0] == 1:
        psf = psf[psf.shape[0] // 2 : psf.shape[0] // 2 + 1]
    if np.any(psf < 0) or psf.sum(dtype=np.float64) <= 0:
        raise ValueError("psf must be nonnegative with positive sum")
    field = None
    if detector_response is not None:
        field = np.asarray(detector_response, dtype=np.float32)
        if field.ndim == 3 and field.shape[0] == 1:
            field = field[0]
        field = np.broadcast_to(field, measured.shape[1:])
        if not np.isfinite(field).all() or np.any(field <= 0):
            raise ValueError("Detector response must be finite and strictly positive")
        if np.all(field == 1):
            field = None
    return measured, psf, field


def _deconvolve(
    image: np.ndarray,
    psf: np.ndarray,
    gpu_id: int,
    *,
    crop_yx: int | None,
    pad_yx: bool,
    use_kl: bool,
    max_iterations: int | None,
    limit: float,
    max_delta: float,
    read_noise: float,
    detector_response: np.ndarray | None,
    release_memory: bool,
    callback: _IterationObserver | None,
    on_successful_crop_yx: Callable[[int], None] | None,
    logger: logging.Logger | None,
    log_prefix: str,
    **solver_options: object,
) -> np.ndarray:
    """Run the calibrated solver, reducing lateral crop on startup allocation errors.

    Parameters
    ----------
    image : numpy.ndarray
        Calibrated observations in YX or ZYX order.
    psf : numpy.ndarray
        Optical kernel sampled on the image grid.
    gpu_id : int
        CUDA device index.
    crop_yx : int or None
        Requested retained YX size. None is full-frame without fallback.
    pad_yx : bool
        Include reflected lateral halos in FFT padding.
    use_kl : bool
        Use split KL rollback to select the iteration budget.
    max_iterations : int or None
        Optional absolute iteration cap.
    limit : float
        Minimum accepted fraction when KL is disabled.
    max_delta : float
        Minimum relative update when KL is disabled.
    read_noise : float
        RMS noise in the calibrated units of the image.
    detector_response : numpy.ndarray or None
        Optional YX sensitivity for input without flat-field division.
    release_memory : bool
        Release cached FFT plans and GPU memory pools at completion.
    callback : callable or None
        Observer receiving the iteration number and temporary device estimate.
    on_successful_crop_yx : callable or None
        Receive the crop size that completed successfully.
    logger : logging.Logger or None
        Optional processing diagnostics.
    log_prefix : str
        Context prepended to diagnostics.
    solver_options : keyword arguments
        Chunk progress, PSF normalization and random seed.
    """
    measured, kernel, field = _prepare_inputs(image, psf, detector_response)
    variance = _read_noise_variance(read_noise)
    if (
        not np.isfinite(limit)
        or not np.isfinite(max_delta)
        or min(limit, max_delta) < 0
    ):
        raise ValueError("Convergence thresholds must be finite and nonnegative")
    for name, value in (("crop_yx", crop_yx), ("max_iterations", max_iterations)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    if not use_kl and max_iterations is None and limit == max_delta == 0:
        raise ValueError("RLGC requires a stopping threshold or iteration cap")
    if not pad_yx and any(
        k > n for k, n in zip(kernel.shape[-2:], measured.shape[-2:], strict=True)
    ):
        raise ValueError("The PSF must fit the image laterally when pad_yx is False")

    # A one-pixel acquisition has zero normalized KL at every iteration.
    if measured.size == 1 and max_iterations is None:
        use_kl = False
        max_iterations = 1
    full_yx = max(measured.shape[-2:])
    attempted_crop = full_yx if crop_yx is None else min(crop_yx, full_yx)
    minimum_crop = min(attempted_crop, max(kernel.shape[-2:]))
    completed = False

    def observe(iteration: int, estimate: cp.ndarray) -> None:
        """Record that updates have begun before forwarding diagnostics.

        Parameters
        ----------
        iteration : int
            Completed iteration number within the active chunk.
        estimate : cupy.ndarray
            Temporary padded reconstruction on the GPU.
        """
        nonlocal completed
        completed = True
        if callback is not None:
            callback(iteration, estimate)

    with cp.cuda.Device(gpu_id):
        while True:
            layouts = _chunk_layouts(measured.shape, kernel.shape, attempted_crop)
            try:
                with _gpu_memory_budget(gpu_id):
                    result = _run_chunks(
                        measured,
                        kernel,
                        layouts,
                        pad_yx=pad_yx,
                        use_kl=use_kl,
                        max_iterations=max_iterations,
                        detector_response=field,
                        variance=variance,
                        callback=observe,
                        logger=logger,
                        limit=limit,
                        max_delta=max_delta,
                        log_prefix=log_prefix,
                        **solver_options,
                    )
                break
            except Exception as exc:
                if not _is_gpu_memory_error(exc):
                    if release_memory:
                        clear_rlgc_caches(clear_memory_pool=True)
                    raise
                if completed and use_kl:
                    if release_memory:
                        clear_rlgc_caches(clear_memory_pool=True)
                    raise RuntimeError(
                        "RLGC exhausted GPU memory after reconstruction updates. "
                        "Use a smaller initial lateral crop."
                    ) from exc
                if crop_yx is None or attempted_crop == minimum_crop:
                    if release_memory:
                        clear_rlgc_caches(clear_memory_pool=True)
                    if crop_yx is None:
                        raise
                    raise RuntimeError(
                        f"RLGC exhausted GPU memory at the minimum lateral "
                        f"crop size of {minimum_crop} pixels."
                    ) from exc
                # Failed frames still own the arrays that exhausted memory.
                exc.__traceback__ = None
                clear_rlgc_caches(clear_memory_pool=True)
                next_crop = max(
                    minimum_crop, attempted_crop - max(1, attempted_crop // 4)
                )
                if logger is not None:
                    logger.warning(
                        "%sretry_after_gpu_oom previous_crop_yx=%d next_crop_yx=%d",
                        log_prefix,
                        attempted_crop,
                        next_crop,
                    )
                attempted_crop = next_crop
        if release_memory:
            clear_rlgc_caches(clear_memory_pool=True)
    if on_successful_crop_yx is not None:
        on_successful_crop_yx(attempted_crop)
    return result


def rlgc(
    image: np.ndarray,
    psf: np.ndarray,
    gpu_id: int = 0,
    *,
    limit: float = GC_UPDATED_FRACTION_LIMIT,
    max_delta: float = GC_RELATIVE_CHANGE_LIMIT,
    pad_yx: bool = True,
    rng_seed: int | None = 42,
    normalize_psf: bool = True,
    release_memory: bool = True,
    logger: logging.Logger | None = None,
    log_prefix: str = "",
    use_kl: bool = True,
    max_iterations: int | None = None,
    read_noise: float = 0.0,
    detector_response: np.ndarray | None = None,
    callback: _IterationObserver | None = None,
) -> np.ndarray:
    """Deconvolve one native image using Richardson-Lucy gradient consensus.

    Parameters
    ----------
    image : numpy.ndarray
        Calibrated detector counts in YX or ZYX order.
    psf : numpy.ndarray
        Centered PSF on the image grid. A planar image uses its central plane.
    gpu_id : int, default=0
        CUDA device index.
    limit : float, default=0.001
        Minimum accepted-update fraction when KL is disabled.
    max_delta : float, default=0.001
        Minimum maximum-absolute change relative to the peak when KL is disabled.
    pad_yx : bool, default=True
        Symmetrically pad YX in addition to Z.
    rng_seed : int or None, default=42
        Random seed for fresh half exposures, or None for nondeterministic splits.
    normalize_psf : bool, default=True
        Normalize the PSF to unit mass.
    release_memory : bool, default=True
        Release CuPy pools and FFT plans after reconstruction.
    logger : logging.Logger or None, default=None
        Optional convergence diagnostics.
    log_prefix : str, default=""
        Context prepended to diagnostic messages.
    use_kl : bool, default=True
        Stop and roll back when both prediction-to-half KL scores increase.
    max_iterations : int or None, default=None
        Optional safety cap on updates.
    read_noise : float, default=0.0
        RMS noise in the calibrated units of the observations.
    detector_response : numpy.ndarray or None, default=None
        Positive response in YX order for inputs without flat-field division.
    callback : callable or None, default=None
        Observe each provisional iteration number and padded CUDA estimate.

    Returns
    -------
    numpy.ndarray
        Float32 ZYX reconstruction. A planar input retains a singleton Z axis.
    """
    return _deconvolve(
        image,
        psf,
        gpu_id,
        crop_yx=None,
        pad_yx=pad_yx,
        use_kl=use_kl,
        max_iterations=max_iterations,
        limit=limit,
        max_delta=max_delta,
        rng_seed=rng_seed,
        normalize_psf=normalize_psf,
        read_noise=read_noise,
        detector_response=detector_response,
        release_memory=release_memory,
        callback=callback,
        logger=logger,
        log_prefix=log_prefix,
        verbose=0,
        on_successful_crop_yx=None,
    )


def chunked_rlgc(
    image: np.ndarray,
    psf: np.ndarray,
    gpu_id: int = 0,
    crop_yx: int = 2048,
    *,
    limit: float = GC_UPDATED_FRACTION_LIMIT,
    max_delta: float = GC_RELATIVE_CHANGE_LIMIT,
    rng_seed: int | None = 42,
    normalize_psf: bool = True,
    verbose: int = 0,
    release_memory: bool = True,
    logger: logging.Logger | None = None,
    log_prefix: str = "",
    on_successful_crop_yx: Callable[[int], None] | None = None,
    use_kl: bool = True,
    max_iterations: int | None = None,
    read_noise: float = 0.0,
    detector_response: np.ndarray | None = None,
    callback: _IterationObserver | None = None,
) -> np.ndarray:
    """Deconvolve lateral chunks with one KL-selected iteration budget.

    The largest first-local accepted KL iteration sets the budget. Chunks with
    fewer updates resume from host checkpoints with the same random state.

    Parameters
    ----------
    image : numpy.ndarray
        Calibrated detector counts in YX or ZYX order.
    psf : numpy.ndarray
        Centered PSF in the image grid. A planar image uses its central plane.
    gpu_id : int, default=0
        CUDA device index.
    crop_yx : int, default=2048
        Maximum retained lateral chunk extent. A startup CUDA allocation failure
        reduces this extent by one quarter and retries.
    limit : float, default=0.001
        Minimum accepted-update fraction when KL is disabled.
    max_delta : float, default=0.001
        Minimum maximum-absolute change relative to the peak when KL is disabled.
    rng_seed : int or None, default=42
        Base random seed, offset by the spatial chunk index.
    normalize_psf : bool, default=True
        Normalize the PSF to unit mass.
    verbose : int, default=0
        If positive, show chunk visits.
    release_memory : bool, default=True
        Release CuPy pools and FFT plans after reconstruction.
    logger : logging.Logger or None, default=None
        Optional chunk, retry and convergence diagnostics.
    log_prefix : str, default=""
        Context prepended to diagnostic messages.
    on_successful_crop_yx : callable or None, default=None
        Receive the retained crop size that completed.
    use_kl : bool, default=True
        Select a shared budget from split KL divergence and rollback.
    max_iterations : int or None, default=None
        Optional safety cap on the accepted iteration budget.
    read_noise : float, default=0.0
        RMS noise in the calibrated units of the observations.
    detector_response : numpy.ndarray or None, default=None
        Positive response in YX order for inputs without flat-field division.
    callback : callable or None, default=None
        Observe provisional iteration numbers and padded CUDA estimates.

    Returns
    -------
    numpy.ndarray
        Float32 reconstruction with the input rank and shape.
    """
    result = _deconvolve(
        image,
        psf,
        gpu_id,
        crop_yx=crop_yx,
        pad_yx=True,
        use_kl=use_kl,
        max_iterations=max_iterations,
        limit=limit,
        max_delta=max_delta,
        rng_seed=rng_seed,
        normalize_psf=normalize_psf,
        read_noise=read_noise,
        detector_response=detector_response,
        release_memory=release_memory,
        callback=callback,
        logger=logger,
        log_prefix=log_prefix,
        verbose=verbose,
        on_successful_crop_yx=on_successful_crop_yx,
    )
    return result[0] if np.ndim(image) == 2 else result


def chunked_rlgc_2d(
    images: np.ndarray,
    psfs: Sequence[np.ndarray],
    gpu_id: int = 0,
    crop_yx: int = 2048,
    *,
    rng_seed: int | None = 42,
    max_iterations: int | None = None,
    release_memory: bool = True,
) -> np.ndarray:
    """Deconvolve each XY plane serially with its channel's in-focus PSF.

    Chunks within each plane share its split-KL iteration budget.

    Parameters
    ----------
    images : numpy.ndarray
        Camera-calibrated detector counts in CZYX order.
    psfs : sequence of numpy.ndarray
        One YX or ZYX kernel per channel. Use the center Z plane of a ZYX kernel.
    gpu_id : int, default=0
        CUDA device index.
    crop_yx : int, default=2048
        Retained lateral extent per chunk, in pixels.
    rng_seed : int or None, default=42
        Base seed for each independent plane, offset by its lateral chunk index.
    max_iterations : int or None, default=None
        Optional safety cap on accepted updates per plane.
    release_memory : bool, default=True
        Release CuPy memory pools and FFT plans after all planes finish.

    Returns
    -------
    numpy.ndarray
        Float32 reconstruction in CZYX order.
    """
    images = np.asarray(images)
    if images.ndim != 4 or not images.size:
        raise ValueError("images must be a nonempty CZYX array")
    if len(psfs) != images.shape[0]:
        raise ValueError("Supply one PSF per optical channel")
    output = np.empty(images.shape, dtype=np.float32)
    with cp.cuda.Device(gpu_id):
        try:
            for channel, psf in enumerate(psfs):
                for z, plane in enumerate(images[channel]):
                    output[channel, z] = chunked_rlgc(
                        plane,
                        psf,
                        gpu_id=gpu_id,
                        crop_yx=crop_yx,
                        rng_seed=rng_seed,
                        max_iterations=max_iterations,
                        release_memory=False,
                    )
        finally:
            if release_memory:
                clear_rlgc_caches(clear_memory_pool=True)
    return output
