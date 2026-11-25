"""RNA-derived chromatic correction using radial-symmetry localization.

Follows the localization and similarity-transform approach used by CoSiD
(doi:10.1093/bioinformatics/btag707), extended to axial translation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import uniform_filter


@dataclass(frozen=True)
class ChromaticAffineEstimationConfig:
    """Parameters for chromatic estimation from decoded RNA.

    Parameters
    ----------
    min_area : int, default 5
        Minimum area of an XY decoded component, in pixels.
    patch_radius_xy : int, default 3
        Localization patch half-width in lateral pixels.
    patch_radius_z : int, default 3
        Localization patch half-width in axial planes.
    border_pixels : int, default 10
        Excluded lateral image margin, in pixels.
    filter_outliers : bool, default True
        Retain offsets within the 1st to 99th percentiles of each axis.
    min_pairs : int, default 2
        Minimum number of correspondences for a chromatic fit.
    """

    min_area: int = 5
    patch_radius_xy: int = 3
    patch_radius_z: int = 3
    border_pixels: int = 10
    filter_outliers: bool = True
    min_pairs: int = 2

    def __post_init__(self) -> None:
        """Validate localization and fitting parameters."""
        if self.min_area < 1 or self.min_pairs < 2:
            raise ValueError(
                "Chromatic estimation requires positive area and at least two pairs."
            )
        if self.patch_radius_xy < 1 or self.patch_radius_z < 1:
            raise ValueError("Chromatic localization patch radii must be positive.")
        if self.border_pixels < self.patch_radius_xy:
            raise ValueError(
                "The chromatic border must contain the lateral patch radius."
            )


def _positive_divide(numerator: cp.ndarray, denominator: cp.ndarray) -> cp.ndarray:
    """Divide where the denominator is positive, returning zero elsewhere.

    Parameters
    ----------
    numerator : cupy.ndarray
        Numerator, broadcastable with the denominator.
    denominator : cupy.ndarray
        Denominator, typically an intensity, energy, or width.
    """
    positive = denominator > 0
    return cp.where(positive, numerator / cp.where(positive, denominator, 1), 0)


def radial_centers(
    patches: np.ndarray | cp.ndarray, spacing: Sequence[float]
) -> cp.ndarray:
    """Localize spots from intensity-gradient radial symmetry.

    Parameters
    ----------
    patches : numpy.ndarray or cupy.ndarray
        Batch of YX or ZYX nonnegative intensity patches.
    spacing : Sequence[float]
        Physical sampling in YX or ZYX order, in microns.

    Returns
    -------
    cupy.ndarray
        Subpixel centers relative to each patch origin, in axis order.
        Unidentifiable centers are NaN.

    Notes
    -----
    Fit the intersection of gradient lines through pixel-cell centers by
    weighted least squares. In 3D, normalize the physical axes by the
    measured spot widths to account for ellipsoidal spot symmetry.
    """
    patches = cp.asarray(patches, dtype=cp.float64)
    spacing = cp.asarray(spacing, dtype=cp.float64)
    ndim = patches.ndim - 1
    shape = patches.shape[1:]
    centers = cp.full((len(patches), ndim), cp.nan)
    if len(patches) == 0 or min(shape) < 2:
        return centers

    cell_shape = tuple(size - 1 for size in shape)
    samples = cp.indices(shape, dtype=cp.float64).reshape(ndim, -1).T
    cells = cp.indices(cell_shape, dtype=cp.float64).reshape(ndim, -1).T + 0.5

    # An anisotropic spot has radial gradients in its width-normalized
    # coordinates. Second moments determine these widths, not the center fit.
    coordinate_scale = cp.broadcast_to(spacing, (len(patches), ndim)).copy()
    valid = cp.all(cp.isfinite(patches.reshape(len(patches), -1)), axis=1)
    if ndim == 3:
        intensities = patches.reshape(len(patches), -1)
        totals = intensities.sum(axis=1)
        weights = _positive_divide(intensities, totals[:, None])
        means = weights @ samples
        variances = weights @ (samples**2) - means**2
        valid &= (totals > 0) & cp.all(variances > 0, axis=1)
        widths = cp.sqrt(cp.maximum(variances, 0)) * spacing
        coordinate_scale = cp.where(
            widths > 0, _positive_divide(coordinate_scale, widths), coordinate_scale
        )

    gradients = []
    for axis in range(ndim):
        gradient = cp.diff(patches, axis=axis + 1)
        for other in range(ndim):
            if other == axis:
                continue
            low = [slice(None)] * patches.ndim
            high = low.copy()
            low[other + 1] = slice(None, -1)
            high[other + 1] = slice(1, None)
            gradient = (gradient[tuple(low)] + gradient[tuple(high)]) / 2
        gradient = uniform_filter(gradient, size=(1, *(3,) * ndim), mode="constant")
        gradients.append(gradient.reshape(len(patches), -1))

    gradients = cp.stack(gradients, axis=-1) / coordinate_scale[:, None, :]
    coords = cells[None, :, :] * coordinate_scale[:, None, :]
    energy = cp.sum(gradients**2, axis=-1)
    total_energy = energy.sum(axis=1)
    valid &= cp.isfinite(total_energy) & (total_energy > 0)
    energy_fraction = _positive_divide(energy, total_energy[:, None])
    reference = cp.einsum("ni,nid->nd", energy_fraction, coords)
    radius = cp.linalg.norm(coords - reference[:, None, :], axis=-1)
    weights = _positive_divide(energy, radius)
    unit = _positive_divide(gradients, cp.sqrt(energy)[:, :, None])

    # A gradient line contributes the orthogonal projection I - gg^T.
    matrix = weights.sum(axis=1)[:, None, None] * cp.eye(ndim) - cp.einsum(
        "ni,nid,nie->nde", weights, unit, unit
    )
    projection = cp.einsum("nid,nid->ni", unit, coords)
    rhs = cp.einsum("ni,nid->nd", weights, coords - projection[:, :, None] * unit)
    indices = cp.flatnonzero(valid & cp.all(cp.isfinite(matrix), axis=(1, 2)))
    if indices.size:
        indices = indices[cp.linalg.matrix_rank(matrix[indices]) == ndim]
    if indices.size:
        fitted = cp.linalg.solve(matrix[indices], rhs[indices, :, None])[..., 0]
        fitted /= coordinate_scale[indices]
        inside = cp.all((fitted >= 0) & (fitted <= cp.asarray(shape) - 1), axis=1)
        centers[indices[inside]] = fitted[inside]
    return centers


def localize_readout_centers(
    image: np.ndarray | cp.ndarray,
    centers_yx: np.ndarray | cp.ndarray,
    z: int,
    spacing: Sequence[float],
    config: ChromaticAffineEstimationConfig,
) -> cp.ndarray:
    """Refine decoded spot positions for one readout and Z plane.

    Parameters
    ----------
    image : numpy.ndarray or cupy.ndarray
        Registered, U-FISH-masked readout in ZYX order.
    centers_yx : numpy.ndarray or cupy.ndarray
        Initial decoded component centers in YX pixels.
    z : int
        Zero-based decoded plane index.
    spacing : Sequence[float]
        Voxel size in ZYX microns.
    config : ChromaticAffineEstimationConfig
        Localization patch parameters.

    Returns
    -------
    cupy.ndarray
        Refined positions in ZYX microns. Z is NaN when axial localization
        is unsupported by the patch.
    """
    from cupy.lib.stride_tricks import sliding_window_view

    centers_yx = cp.asarray(centers_yx)

    positions = cp.full((len(centers_yx), 3), cp.nan)
    if not len(centers_yx):
        return positions
    radius = config.patch_radius_xy
    width = 2 * radius + 1
    starts = cp.rint(centers_yx).astype(int) - radius
    axial_radius = min(config.patch_radius_z, (image.shape[0] - 1) // 2)
    axial = axial_radius > 0 and axial_radius <= z < image.shape[0] - axial_radius

    valid = cp.flatnonzero(
        cp.all((starts >= 0) & (starts + width <= cp.asarray(image.shape[1:])), axis=1)
    )
    if not valid.size:
        return positions
    if axial:
        axial_width = 2 * axial_radius + 1
        slab = cp.asarray(image[z - axial_radius : z + axial_radius + 1])
        lateral_windows = sliding_window_view(slab[axial_radius], (width, width))
        axial_windows = sliding_window_view(slab, (axial_width, width, width))[0]
    else:
        lateral_windows = sliding_window_view(cp.asarray(image[z]), (width, width))

    # Localize in batches to keep the gradient arrays bounded in memory.
    for start in range(0, len(valid), 2048):
        selection = valid[start : start + 2048]
        y, x = starts[selection].T
        patches = lateral_windows[y, x]
        positions[selection, 1:] = (
            radial_centers(patches, spacing[1:]) + starts[selection]
        )
        if axial:
            patches_3d = axial_windows[y, x]
            positions[selection, 0] = (
                radial_centers(patches_3d, spacing)[:, 0] + z - axial_radius
            )
    return positions * cp.asarray(spacing)


def fit_chromatic_residual(
    positions: np.ndarray | cp.ndarray,
    offsets: np.ndarray | cp.ndarray,
    config: ChromaticAffineEstimationConfig,
) -> tuple[cp.ndarray, int, int]:
    """Fit a residual correction from paired on-bit localizations.

    Parameters
    ----------
    positions : numpy.ndarray or cupy.ndarray
        Decoded spot positions in chromatic-corrected native-round ZYX microns.
    offsets : numpy.ndarray or cupy.ndarray
        Alternate-channel center minus reference-channel center, in ZYX
        microns. Z may be NaN when it could not be localized.
    config : ChromaticAffineEstimationConfig
        Correspondence selection parameters.

    Returns
    -------
    cupy.ndarray
        Forward 4x4 residual chromatic correction in native-round ZYX microns.
    int
        Number of correspondences used for the lateral fit.
    int
        Number of correspondences used for axial translation.
    """
    positions = cp.asarray(positions, dtype=cp.float64)
    offsets = cp.asarray(offsets, dtype=cp.float64)
    correction = cp.eye(4, dtype=cp.float64)
    keep = cp.all(cp.isfinite(offsets[:, 1:]), axis=1)
    keep &= cp.all(cp.isfinite(positions[:, 1:]), axis=1)
    if config.filter_outliers and keep.any():
        limits = cp.quantile(offsets[keep, 1:], [0.01, 0.99], axis=0)
        keep &= cp.all(
            (offsets[:, 1:] >= limits[0]) & (offsets[:, 1:] <= limits[1]), axis=1
        )

    n_lateral = int(keep.sum())
    if n_lateral >= config.min_pairs:
        source = positions[keep, 1:]
        destination = source + offsets[keep, 1:]
        source_mean = source.mean(axis=0)
        destination_mean = destination.mean(axis=0)
        source -= source_mean
        destination -= destination_mean
        variance = cp.sum(source**2)
        # The 2D similarity has linear part [[a, -b], [b, a]].
        # Least squares gives its complex coefficient directly in YX order.
        if variance > 0:
            a = cp.sum(source * destination) / variance
            b = (
                cp.sum(
                    source[:, 0] * destination[:, 1] - source[:, 1] * destination[:, 0]
                )
                / variance
            )
            pull = cp.eye(3, dtype=cp.float64)
            pull[0, 0] = pull[1, 1] = a
            pull[0, 1], pull[1, 0] = -b, b
            pull[:2, 2] = destination_mean - pull[:2, :2] @ source_mean
            if cp.all(cp.isfinite(pull)) and cp.linalg.matrix_rank(pull) == 3:
                correction[1:, 1:] = cp.linalg.inv(pull)
            else:
                n_lateral = 0
        else:
            n_lateral = 0
    else:
        n_lateral = 0

    axial_offsets = offsets[keep & cp.isfinite(offsets[:, 0]), 0]
    if config.filter_outliers and axial_offsets.size:
        low, high = cp.quantile(axial_offsets, [0.01, 0.99])
        axial_offsets = axial_offsets[(axial_offsets >= low) & (axial_offsets <= high)]
    n_axial = int(axial_offsets.size) if axial_offsets.size >= config.min_pairs else 0
    if n_axial:
        correction[0, 3] = -axial_offsets.mean()
    return correction, n_lateral, n_axial
