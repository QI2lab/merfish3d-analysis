"""RNA-derived chromatic correction using radial-symmetry localization.

Follows the localization and similarity-transform approach used by CoSiD
(doi:10.1093/bioinformatics/btag707), extended to axial translation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter
from skimage.transform import SimilarityTransform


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


def radial_centers(patches: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Localize spots from intensity-gradient radial symmetry.

    Parameters
    ----------
    patches : numpy.ndarray
        Batch of YX or ZYX nonnegative intensity patches.
    spacing : Sequence[float]
        Physical sampling in YX or ZYX order, in microns.

    Returns
    -------
    numpy.ndarray
        Subpixel centers relative to each patch origin, in axis order.
        Unidentifiable centers are NaN.

    Notes
    -----
    Fit the intersection of gradient lines through pixel-cell centers by
    weighted least squares. In 3D, normalize the physical axes by the
    measured spot widths to account for ellipsoidal spot symmetry.
    """
    patches = np.asarray(patches, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    ndim = patches.ndim - 1
    shape = patches.shape[1:]
    centers = np.full((len(patches), ndim), np.nan)
    if len(patches) == 0 or min(shape) < 2:
        return centers

    cell_shape = tuple(size - 1 for size in shape)
    samples = np.indices(shape, dtype=np.float64).reshape(ndim, -1).T
    cells = np.indices(cell_shape, dtype=np.float64).reshape(ndim, -1).T + 0.5

    # An anisotropic spot has radial gradients in its width-normalized
    # coordinates. Second moments determine these widths, not the center fit.
    coordinate_scale = np.broadcast_to(spacing, (len(patches), ndim)).copy()
    valid = np.all(np.isfinite(patches.reshape(len(patches), -1)), axis=1)
    if ndim == 3:
        intensities = patches.reshape(len(patches), -1)
        totals = intensities.sum(axis=1)
        weights = np.divide(
            intensities,
            totals[:, None],
            out=np.zeros_like(intensities),
            where=totals[:, None] > 0,
        )
        means = weights @ samples
        variances = weights @ (samples**2) - means**2
        valid &= (totals > 0) & np.all(variances > 0, axis=1)
        widths = np.sqrt(np.maximum(variances, 0)) * spacing
        np.divide(coordinate_scale, widths, out=coordinate_scale, where=widths > 0)

    gradients = []
    for axis in range(ndim):
        gradient = np.diff(patches, axis=axis + 1)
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

    gradients = np.stack(gradients, axis=-1) / coordinate_scale[:, None, :]
    coords = cells[None, :, :] * coordinate_scale[:, None, :]
    energy = np.sum(gradients**2, axis=-1)
    total_energy = energy.sum(axis=1)
    valid &= np.isfinite(total_energy) & (total_energy > 0)
    energy_fraction = np.divide(
        energy,
        total_energy[:, None],
        out=np.zeros_like(energy),
        where=total_energy[:, None] > 0,
    )
    reference = np.einsum("ni,nid->nd", energy_fraction, coords)
    radius = np.linalg.norm(coords - reference[:, None, :], axis=-1)
    weights = np.divide(energy, radius, out=np.zeros_like(energy), where=radius > 0)
    unit = np.divide(
        gradients,
        np.sqrt(energy)[:, :, None],
        out=np.zeros_like(gradients),
        where=energy[:, :, None] > 0,
    )

    # A gradient line contributes the orthogonal projection I - gg^T.
    matrix = weights.sum(axis=1)[:, None, None] * np.eye(ndim) - np.einsum(
        "ni,nid,nie->nde", weights, unit, unit
    )
    projection = np.einsum("nid,nid->ni", unit, coords)
    rhs = np.einsum("ni,nid->nd", weights, coords - projection[:, :, None] * unit)
    indices = np.flatnonzero(valid & np.all(np.isfinite(matrix), axis=(1, 2)))
    indices = indices[np.linalg.matrix_rank(matrix[indices]) == ndim]
    if indices.size:
        fitted = np.linalg.solve(matrix[indices], rhs[indices, :, None])[..., 0]
        fitted /= coordinate_scale[indices]
        inside = np.all((fitted >= 0) & (fitted <= np.asarray(shape) - 1), axis=1)
        centers[indices[inside]] = fitted[inside]
    return centers


def localize_readout_centers(
    image: np.ndarray,
    centers_yx: np.ndarray,
    z: int,
    spacing: Sequence[float],
    config: ChromaticAffineEstimationConfig,
) -> np.ndarray:
    """Refine decoded spot positions for one readout and Z plane.

    Parameters
    ----------
    image : numpy.ndarray
        Registered, U-FISH-masked readout in ZYX order.
    centers_yx : numpy.ndarray
        Initial decoded component centers in YX pixels.
    z : int
        Zero-based decoded plane index.
    spacing : Sequence[float]
        Voxel size in ZYX microns.
    config : ChromaticAffineEstimationConfig
        Localization patch parameters.

    Returns
    -------
    numpy.ndarray
        Refined positions in ZYX microns. Z is NaN when axial localization
        is unsupported by the patch.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    positions = np.full((len(centers_yx), 3), np.nan)
    if not len(centers_yx):
        return positions
    radius = config.patch_radius_xy
    width = 2 * radius + 1
    starts = np.rint(centers_yx).astype(int) - radius
    axial_radius = min(config.patch_radius_z, (image.shape[0] - 1) // 2)
    axial = axial_radius > 0 and axial_radius <= z < image.shape[0] - axial_radius

    valid = np.flatnonzero(
        np.all((starts >= 0) & (starts + width <= np.asarray(image.shape[1:])), axis=1)
    )
    if not valid.size:
        return positions
    lateral_windows = sliding_window_view(image[z], (width, width))
    if axial:
        axial_width = 2 * axial_radius + 1
        axial_windows = sliding_window_view(
            image[z - axial_radius : z + axial_radius + 1],
            (axial_width, width, width),
        )[0]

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
    return positions * np.asarray(spacing)


def fit_chromatic_residual(
    positions: np.ndarray,
    offsets: np.ndarray,
    config: ChromaticAffineEstimationConfig,
) -> tuple[np.ndarray, int, int]:
    """Fit a residual correction from paired on-bit localizations.

    Parameters
    ----------
    positions : numpy.ndarray
        Decoded spot positions in chromatic-corrected native-round ZYX microns.
    offsets : numpy.ndarray
        Alternate-channel center minus reference-channel center, in ZYX
        microns. Z may be NaN when it could not be localized.
    config : ChromaticAffineEstimationConfig
        Correspondence selection parameters.

    Returns
    -------
    numpy.ndarray
        Forward 4x4 residual chromatic correction in native-round ZYX microns.
    int
        Number of correspondences used for the lateral fit.
    int
        Number of correspondences used for axial translation.
    """
    correction = np.eye(4, dtype=np.float64)
    keep = np.all(np.isfinite(offsets[:, 1:]), axis=1)
    keep &= np.all(np.isfinite(positions[:, 1:]), axis=1)
    if config.filter_outliers and keep.any():
        limits = np.quantile(offsets[keep, 1:], [0.01, 0.99], axis=0)
        keep &= np.all(
            (offsets[:, 1:] >= limits[0]) & (offsets[:, 1:] <= limits[1]), axis=1
        )

    n_lateral = int(keep.sum())
    if n_lateral >= config.min_pairs:
        source = positions[keep, 1:][:, ::-1]
        destination = source + offsets[keep, 1:][:, ::-1]
        transform = SimilarityTransform.from_estimate(source, destination)
        if (
            transform
            and np.all(np.isfinite(transform.params))
            and np.linalg.matrix_rank(transform.params) == 3
        ):
            # SimilarityTransform uses XY pull coordinates. Publish the
            # inverse as the datastore's forward ZYX physical correction.
            order = [1, 0, 2]
            correction[1:, 1:] = np.linalg.inv(transform.params)[np.ix_(order, order)]
        else:
            n_lateral = 0
    else:
        n_lateral = 0

    axial_offsets = offsets[keep & np.isfinite(offsets[:, 0]), 0]
    if config.filter_outliers and axial_offsets.size:
        low, high = np.quantile(axial_offsets, [0.01, 0.99])
        axial_offsets = axial_offsets[(axial_offsets >= low) & (axial_offsets <= high)]
    n_axial = int(axial_offsets.size) if axial_offsets.size >= config.min_pairs else 0
    if n_axial:
        correction[0, 3] = -axial_offsets.mean()
    return correction, n_lateral, n_axial
