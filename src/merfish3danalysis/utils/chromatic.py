"""Chromatic aberration calibration from multi-channel bead images."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cupy as cp
import numpy as np
import pandas as pd
from ome_types import from_xml
from scipy.spatial import cKDTree
from tifffile import TiffFile, imread

from merfish3danalysis.utils.spacing import round_spacing_um
from merfish3danalysis.utils.ufish import load_ufish_model


@dataclass(frozen=True)
class ChromaticAffineEstimationConfig:
    """Parameters for U-FISH centroid chromatic calibration.

    Parameters
    ----------
    min_area : int, default 5
        Minimum accepted decoded component size for calibration.
    patch_radius_xy : int, default 3
        Matching and centroid support radius in lateral pixels.
    patch_radius_z : int, default 3
        Matching and centroid support radius in axial planes.
    min_pairs : int, default 20
        Minimum paired on-bit localizations for a wavelength fit.
    residual_threshold_um : float, default 0.35
        RANSAC inlier distance in physical microns.
    residual_threshold_z_spacing_fraction : float, default 0.5
        Minimum 3D inlier distance as a fraction of Z sampling.
    max_iterations : int, default 6
        Maximum residual rejection and refit iterations.
    scale_regularization : float, default 0.0
        Nonnegative squared penalty on radial XY scale departing from one.
    robust_z_mad_multiplier : float, default 3.0
        Maximum axial deviation in scaled median absolute deviations.
    robust_z_mad_scale : float, default 1.4826
        Factor converting MAD to a robust standard deviation estimate.
    ransac_seed : int, default 1729
        Seed for RANSAC correspondence sampling.
    ransac_min_iterations : int, default 64
        Minimum number of consensus proposals.
    ransac_max_iterations : int, default 512
        Maximum number of consensus proposals.
    ransac_sample_size : int, default 3
        Correspondence count in each proposal.
    """

    min_area: int = 5
    patch_radius_xy: int = 3
    patch_radius_z: int = 3
    min_pairs: int = 20
    residual_threshold_um: float = 0.35
    residual_threshold_z_spacing_fraction: float = 0.5
    max_iterations: int = 6
    scale_regularization: float = 0.0
    robust_z_mad_multiplier: float = 3.0
    robust_z_mad_scale: float = 1.4826
    ransac_seed: int = 1729
    ransac_min_iterations: int = 64
    ransac_max_iterations: int = 512
    ransac_sample_size: int = 3

    def __post_init__(self) -> None:
        """Validate centroid and consensus support."""
        if min(self.min_area, self.patch_radius_xy, self.patch_radius_z) < 1:
            raise ValueError(
                "Chromatic component and centroid support must be positive."
            )
        if self.ransac_sample_size < 3 or self.min_pairs < self.ransac_sample_size:
            raise ValueError(
                "Chromatic calibration requires at least one complete consensus sample."
            )
        if (
            not 1 <= self.ransac_min_iterations <= self.ransac_max_iterations
            or self.max_iterations < 1
        ):
            raise ValueError("Chromatic iteration limits must be positive and ordered.")
        if (
            self.residual_threshold_um <= 0
            or self.residual_threshold_z_spacing_fraction < 0
            or self.scale_regularization < 0
        ):
            raise ValueError(
                "Chromatic residual tolerance must be positive and penalties nonnegative."
            )


def ufish_weighted_centroids(
    image: np.ndarray | cp.ndarray,
    peaks: cp.ndarray,
    radius_zyx: Sequence[int],
) -> tuple[cp.ndarray, cp.ndarray]:
    """Refine native U-FISH peaks by masked-intensity first moments.

    Parameters
    ----------
    image : numpy.ndarray or cupy.ndarray
        Native, U-FISH-masked ZYX intensity image.
    peaks : cupy.ndarray
        Integer ZYX U-FISH peak positions in pixels.
    radius_zyx : Sequence[int]
        Centroid half-widths in ZYX pixels.

    Returns
    -------
    cupy.ndarray
        Subpixel ZYX centers, or NaN for empty intensity support.
    cupy.ndarray
        Summed masked intensity weights at each center.
    """
    image = cp.asarray(image)
    radius = cp.asarray(radius_zyx, dtype=cp.int64)
    shape = cp.asarray(image.shape)
    grid = (
        cp.indices(tuple(2 * int(r) + 1 for r in radius_zyx)).reshape(3, -1).T - radius
    )
    centers = cp.full(peaks.shape, cp.nan, dtype=cp.float64)
    totals = cp.zeros(len(peaks), dtype=cp.float64)
    for start in range(0, len(peaks), 2048):
        stop = min(start + 2048, len(peaks))
        points = peaks[start:stop, None, :] + grid[None]
        valid = cp.all((points >= 0) & (points < shape), axis=2)
        indices = cp.clip(points, 0, shape - 1)
        weights = cp.where(
            valid, image[indices[..., 0], indices[..., 1], indices[..., 2]], 0
        ).astype(cp.float64)
        sums = weights.sum(axis=1)
        keep = sums > 0
        centers[start:stop][keep] = (weights[keep, :, None] * points[keep]).sum(
            axis=1
        ) / sums[keep, None]
        totals[start:stop] = sums
    return centers, totals


def fit_rna_chromatic_affine(
    source_zyx_um: np.ndarray | cp.ndarray,
    target_zyx_um: np.ndarray | cp.ndarray,
    *,
    weights: np.ndarray | cp.ndarray | None = None,
    min_pairs: int,
    config: ChromaticAffineEstimationConfig,
    residual_threshold_um: float = 0.35,
    estimate_z: bool = True,
) -> tuple[cp.ndarray | None, dict[str, float | int | str | list[float]]]:
    """Fit the native constrained RNA chromatic affine with GPU RANSAC.

    The iterative chromatic estimator uses decoded RNA centroids, not bead
    calibration volumes. These centroids span the lateral field of view
    well, but usually span only a thin axial range. A full 3D affine is
    therefore poorly conditioned and can turn centroid noise into axial
    scale or shear. This fit estimates the chromatic model supported by
    decoded RNA features : one shared radial Y/X scale, Y/X translations,
    and a Z translation, returned as a 4x4 Z, Y, X physical transform.
    Without axial support, exclude Z from both fitting and residual filtering.

    Parameters
    ----------
    source_zyx_um : numpy.ndarray or cupy.ndarray
        Source points in physical Z, Y, X microns.
    target_zyx_um : numpy.ndarray or cupy.ndarray
        Target points in physical Z, Y, X microns.
    weights : numpy.ndarray or cupy.ndarray or None, optional
        Nonnegative per-pair confidence weights. Larger values increase the
        influence of bright, well-supported transcript centroids.
    min_pairs : int
        Minimum number of retained point correspondences.
    config : ChromaticAffineEstimationConfig
        Explicit fitting parameters.
    residual_threshold_um : float, default=0.35
        Residual threshold used for iterative outlier rejection.
    estimate_z : bool, default=True
        Estimate axial translation. If False, fit only lateral coordinates
        and preserve the identity Z axis.

    Returns
    -------
    tuple[cupy.ndarray or None, dict]
        Constrained affine mapping source coordinates to target coordinates
        and fit diagnostics. The affine is None when the point set is not
        sufficient for the lateral affine model.
    """
    source = cp.asarray(source_zyx_um, dtype=cp.float64)
    target = cp.asarray(target_zyx_um, dtype=cp.float64)
    diagnostics: dict[str, float | int | str | list[float]] = {
        "input_pairs": int(source.shape[0]),
        "used_pairs": 0,
        "median_residual_um": float("nan"),
        "p95_residual_um": float("nan"),
        "source_extent_zyx_um": [0.0, 0.0, 0.0],
        "model": "z_translation_yx_radial_scale" if estimate_z else "yx_radial_scale",
        "status": "insufficient_pairs",
    }
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        diagnostics["status"] = "invalid_point_shape"
        return None, diagnostics
    if source.shape[0] < max(config.ransac_sample_size, int(min_pairs)):
        return None, diagnostics
    if not estimate_z:
        source = source.copy()
        target = target.copy()
        source[:, 0] = 0.0
        target[:, 0] = 0.0
    if weights is None:
        weights_arr = cp.ones(source.shape[0], dtype=cp.float64)
    else:
        weights_arr = cp.asarray(weights, dtype=cp.float64)
        if weights_arr.shape != (source.shape[0],):
            diagnostics["status"] = "invalid_weight_shape"
            return None, diagnostics
        weights_arr = cp.nan_to_num(weights_arr, nan=0.0, posinf=0.0, neginf=0.0)
        weights_arr = cp.maximum(weights_arr, 0.0)
        if not cp.any(weights_arr > 0):
            diagnostics["status"] = "invalid_weights"
            return None, diagnostics
        weights_arr = weights_arr / cp.median(weights_arr[weights_arr > 0])

    source_extent = cp.ptp(source, axis=0)
    diagnostics["source_extent_zyx_um"] = cp.asnumpy(source_extent).tolist()
    if cp.linalg.matrix_rank(source[:, 1:3] - cp.mean(source[:, 1:3], axis=0)) < 2:
        diagnostics["status"] = "insufficient_lateral_spatial_rank"
        return None, diagnostics

    def solve_yx_radial_scale(
        source_yx: cp.ndarray,
        target_yx: cp.ndarray,
        fit_weights: cp.ndarray,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Return radial scale, Y translation, and X translation for weighted pairs.

        Parameters
        ----------
        source_yx : cupy.ndarray
            Source Y, X coordinates.
        target_yx : cupy.ndarray
            Target Y, X coordinates.
        fit_weights : cupy.ndarray
            Per-point fit weights.
        """
        weighted = cp.maximum(fit_weights, 1e-12)
        total = weighted.sum()
        source_mean = (source_yx * weighted[:, None]).sum(axis=0) / total
        target_mean = (target_yx * weighted[:, None]).sum(axis=0) / total
        source_centered = source_yx - source_mean
        target_centered = target_yx - target_mean
        penalty = config.scale_regularization
        scale = (
            cp.sum(weighted[:, None] * source_centered * target_centered) + penalty
        ) / (cp.sum(weighted[:, None] * source_centered**2) + penalty)
        translation = target_mean - scale * source_mean
        return scale, translation[0], translation[1]

    def robust_weighted_z_translation(
        z_offsets: cp.ndarray,
        fit_weights: cp.ndarray,
    ) -> float:
        """
        Estimate a robust weighted Z translation.

        Parameters
        ----------
        z_offsets : cupy.ndarray
            Per-point Z offsets.
        fit_weights : cupy.ndarray
            Per-point fit weights.

        Returns
        -------
        float
            Weighted Z translation.
        """
        finite = cp.isfinite(z_offsets) & cp.isfinite(fit_weights)
        finite &= fit_weights > 0
        if not cp.any(finite):
            return 0.0
        offsets = z_offsets[finite]
        local_weights = fit_weights[finite]
        center = float(cp.median(offsets))
        spread = float(cp.median(cp.abs(offsets - center)))
        if spread > 0:
            keep_offsets = (
                cp.abs(offsets - center)
                <= float(config.robust_z_mad_multiplier)
                * float(config.robust_z_mad_scale)
                * spread
            )
            if cp.any(keep_offsets):
                offsets = offsets[keep_offsets]
                local_weights = local_weights[keep_offsets]
        return float(cp.average(offsets, weights=local_weights))

    rng = np.random.default_rng(int(config.ransac_seed))
    keep = cp.ones(source.shape[0], dtype=bool)
    best_keep = None
    best_score = -1
    best_weighted_score = -1.0
    best_median_residual = cp.inf
    max_ransac_iterations = min(
        int(config.ransac_max_iterations),
        max(int(config.ransac_min_iterations), source.shape[0]),
    )
    sample_probability = cp.asnumpy(weights_arr / cp.sum(weights_arr))
    for _iteration in range(max_ransac_iterations):
        sample_indices = cp.asarray(
            rng.choice(
                source.shape[0],
                size=int(config.ransac_sample_size),
                replace=False,
                p=sample_probability,
            )
        )
        sample_source = source[sample_indices]
        if (
            cp.linalg.matrix_rank(
                sample_source[:, 1:3] - cp.mean(sample_source[:, 1:3], axis=0)
            )
            < 2
        ):
            continue

        sample_scale, sample_y_translation, sample_x_translation = (
            solve_yx_radial_scale(
                sample_source[:, 1:3],
                target[sample_indices, 1:3],
                weights_arr[sample_indices],
            )
        )
        sample_affine = cp.eye(4, dtype=cp.float64)
        if estimate_z:
            sample_affine[0, 3] = robust_weighted_z_translation(
                target[sample_indices, 0] - sample_source[:, 0],
                weights_arr[sample_indices],
            )
        sample_affine[1, 1] = sample_scale
        sample_affine[1, 3] = sample_y_translation
        sample_affine[2, 2] = sample_scale
        sample_affine[2, 3] = sample_x_translation

        predicted = (
            cp.concatenate(
                [source, cp.ones((source.shape[0], 1), dtype=cp.float64)],
                axis=1,
            )
            @ sample_affine.T
        )[:, :3]
        residuals = cp.linalg.norm(predicted - target, axis=1)
        sample_keep = residuals <= float(residual_threshold_um)
        sample_score = int(cp.sum(sample_keep))
        if sample_score < max(3, int(min_pairs)):
            continue
        sample_weighted_score = float(cp.sum(weights_arr[sample_keep]))
        sample_median_residual = float(cp.median(residuals[sample_keep]))
        if (
            sample_score > best_score
            or (
                sample_score == best_score
                and sample_weighted_score > best_weighted_score
            )
            or (
                sample_score == best_score
                and cp.isclose(sample_weighted_score, best_weighted_score)
                and sample_median_residual < best_median_residual
            )
        ):
            best_keep = sample_keep
            best_score = sample_score
            best_weighted_score = sample_weighted_score
            best_median_residual = sample_median_residual

    if best_keep is not None:
        keep = best_keep
    affine = cp.eye(4, dtype=cp.float64)
    for _iteration in range(max(1, int(config.max_iterations))):
        scale, y_translation, x_translation = solve_yx_radial_scale(
            source[keep, 1:3],
            target[keep, 1:3],
            weights_arr[keep],
        )
        affine = cp.eye(4, dtype=cp.float64)
        if estimate_z:
            z_offsets = target[keep, 0] - source[keep, 0]
            affine[0, 3] = robust_weighted_z_translation(z_offsets, weights_arr[keep])
        affine[1, 1] = scale
        affine[1, 3] = y_translation
        affine[2, 2] = scale
        affine[2, 3] = x_translation

        predicted = (
            cp.concatenate(
                [source, cp.ones((source.shape[0], 1), dtype=cp.float64)],
                axis=1,
            )
            @ affine.T
        )[:, :3]
        residuals = cp.linalg.norm(predicted - target, axis=1)
        next_keep = residuals <= float(residual_threshold_um)
        if cp.sum(next_keep) < max(3, int(min_pairs)):
            break
        if cp.array_equal(next_keep, keep):
            keep = next_keep
            break
        keep = next_keep

    predicted = (
        cp.concatenate(
            [source, cp.ones((source.shape[0], 1), dtype=cp.float64)],
            axis=1,
        )
        @ affine.T
    )[:, :3]
    residuals = cp.linalg.norm(predicted - target, axis=1)
    kept_residuals = residuals[keep]
    if kept_residuals.size < max(3, int(min_pairs)):
        diagnostics["status"] = "too_few_inliers"
        diagnostics["used_pairs"] = int(kept_residuals.size)
        return None, diagnostics

    diagnostics.update(
        {
            "used_pairs": int(kept_residuals.size),
            "median_residual_um": float(cp.median(kept_residuals)),
            "p95_residual_um": float(cp.percentile(kept_residuals, 95)),
            "status": "ok",
        }
    )
    return affine.astype(cp.float32), diagnostics


def load_bead_channel_stack(
    image_path: Path | str,
    *,
    channel_axis: str | None = None,
    voxel_size_zyx_um: Sequence[float] | None = None,
    wavelengths_um: Sequence[float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load a bead image as a channel stack in C, Z, Y, X order.

    Parameters
    ----------
    image_path : pathlib.Path or str
        Input bead image file. OME-TIFF/TIFF files are supported.
    channel_axis : str or None, default=None
        Optional axis string for the input array. If omitted, tifffile series
        axis metadata are used.
    voxel_size_zyx_um : Sequence[float] or None, default=None
        Optional voxel spacing override in Z, Y, X microns.
    wavelengths_um : Sequence[float] or None, default=None
        Optional channel wavelengths in microns.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, Any]]
        Channel stack in C, Z, Y, X order and metadata.
    """
    image_path = Path(image_path)
    ome_spacing = ome_wavelengths = channel_names = None
    with TiffFile(image_path) as tif:
        axes = channel_axis or tif.series[0].axes
        if tif.ome_metadata:
            pixels = from_xml(tif.ome_metadata).images[0].pixels
            sizes = [
                getattr(pixels, f"physical_size_{axis}_quantity") for axis in "zyx"
            ]
            if voxel_size_zyx_um is None and all(size is not None for size in sizes):
                ome_spacing = [size.to("micrometer").magnitude for size in sizes]
            channel_names = [channel.name or channel.id for channel in pixels.channels]
            wavelengths = [
                channel.emission_wavelength_quantity
                if channel.emission_wavelength is not None
                else channel.excitation_wavelength_quantity
                for channel in pixels.channels
            ]
            if (
                wavelengths_um is None
                and wavelengths
                and all(value is not None for value in wavelengths)
            ):
                ome_wavelengths = [
                    value.to("micrometer").magnitude for value in wavelengths
                ]
    image = np.asarray(imread(image_path))
    axes = str(axes).upper()

    if len(axes) != image.ndim:
        raise ValueError(
            f"Axis string {axes!r} has length {len(axes)} but image has "
            f"{image.ndim} dimensions."
        )
    for axis_index in reversed(range(len(axes))):
        if axes[axis_index] in "CZYX":
            continue
        if image.shape[axis_index] != 1:
            raise ValueError(
                f"Unsupported non-singleton axis {axes[axis_index]!r} in bead image."
            )
        image = np.take(image, 0, axis=axis_index)
        axes = axes[:axis_index] + axes[axis_index + 1 :]

    if "C" not in axes:
        raise ValueError("Bead calibration image must include a channel axis.")
    if "Y" not in axes or "X" not in axes:
        raise ValueError("Bead calibration image must include Y and X axes.")

    if "Z" not in axes:
        image = np.expand_dims(image, axis=0)
        axes = "Z" + axes

    order = [axes.index(axis) for axis in "CZYX"]
    stack = np.transpose(image, order)
    if stack.ndim != 4:
        raise ValueError(
            f"Expected CZYX stack after axis normalization, got {stack.shape}."
        )

    spacing = tuple(
        round_spacing_um(
            voxel_size_zyx_um
            if voxel_size_zyx_um is not None
            else ome_spacing or (1, 1, 1)
        )
    )
    if len(spacing) != 3:
        raise ValueError("voxel_size_zyx_um must contain three values.")

    wavelengths = wavelengths_um or ome_wavelengths
    if wavelengths is None:
        raise ValueError(
            "Channel wavelengths are required to generate PSFs. Provide OME "
            "wavelength metadata or pass wavelengths_um."
        )
    wavelengths = [float(v) for v in wavelengths]
    if len(wavelengths) != stack.shape[0]:
        raise ValueError(
            f"Expected {stack.shape[0]} wavelengths, got {len(wavelengths)}."
        )

    if channel_names is None or len(channel_names) != stack.shape[0]:
        channel_names = [f"channel{i:03d}" for i in range(stack.shape[0])]

    metadata = {
        "axes": "CZYX",
        "voxel_size_zyx_um": spacing,
        "wavelengths_um": wavelengths,
        "channel_names": channel_names,
    }
    return stack.astype(np.float32, copy=False), metadata


def _roi_sum(
    image: np.ndarray, point_zyx: Sequence[float], radius_zyx: Sequence[int]
) -> float:
    """
    Sum image pixels in a clipped ROI around one point.

    Parameters
    ----------
    image : numpy.ndarray
        Image in Z, Y, X order.
    point_zyx : Sequence[float]
        Center point in Z, Y, X pixels.
    radius_zyx : Sequence[int]
        ROI half-widths in Z, Y, X pixels.

    Returns
    -------
    float
        Sum of ROI pixel values.
    """
    center = np.round(np.asarray(point_zyx, dtype=float)).astype(int)
    radius = np.asarray(radius_zyx, dtype=int)
    start = np.maximum(center - radius, 0)
    stop = np.minimum(center + radius + 1, image.shape)
    roi = image[start[0] : stop[0], start[1] : stop[1], start[2] : stop[2]]
    return float(np.sum(roi))


def detect_bead_centroids(
    image_zyx: np.ndarray,
    *,
    gpu_id: int = 0,
    ufish_model: str | Path | None = None,
    min_intensity_quantile: float = 0.5,
    max_beads: int | None = None,
) -> pd.DataFrame:
    """
    Detect bead centroids in one channel using U-FISH.

    Parameters
    ----------
    image_zyx : numpy.ndarray
        Deconvolved bead image in Z, Y, X order.
    gpu_id : int, default=0
        CUDA device ID.
    ufish_model : str or pathlib.Path or None, default=None
        U-FISH model alias or path.
    min_intensity_quantile : float, default=0.5
        Quantile threshold on local deconvolved intensity.
    max_beads : int or None, default=None
        Optional maximum number of beads to keep after sorting by brightness.

    Returns
    -------
    pandas.DataFrame
        Bead centroid table with columns ``z``, ``y``, ``x`` and
        ``sum_decon_pixels``.
    """
    from ufish.api import UFish

    ufish = UFish(device=f"cuda:{int(gpu_id)}")
    load_ufish_model(ufish, ufish_model)
    loc, _prediction = ufish.predict(
        image_zyx.astype(np.float32, copy=False),
        axes="zyx",
        blend_3d=False,
        batch_size=1,
    )
    if loc.empty:
        return pd.DataFrame(columns=["z", "y", "x", "sum_decon_pixels"])
    loc = loc.rename(columns={"axis-0": "z", "axis-1": "y", "axis-2": "x"})
    loc = loc.dropna(subset=["z", "y", "x"]).copy()
    loc["sum_decon_pixels"] = [
        _roi_sum(image_zyx, row[["z", "y", "x"]].to_numpy(), (2, 2, 2))
        for _idx, row in loc.iterrows()
    ]
    if not loc.empty:
        threshold = loc["sum_decon_pixels"].quantile(float(min_intensity_quantile))
        loc = loc[loc["sum_decon_pixels"] >= threshold]
    loc = loc.sort_values("sum_decon_pixels", ascending=False)
    if max_beads is not None:
        loc = loc.head(int(max_beads))
    return loc.reset_index(drop=True)


def deconvolve_channels(
    stack_czyx: np.ndarray,
    psfs: Sequence[np.ndarray],
    *,
    gpu_id: int = 0,
    crop_yx: int = 2048,
) -> np.ndarray:
    """
    Deconvolve every channel using RLGC.

    Parameters
    ----------
    stack_czyx : numpy.ndarray
        Channel stack in C, Z, Y, X order.
    psfs : Sequence[numpy.ndarray]
        One PSF per channel or one shared PSF.
    gpu_id : int, default=0
        CUDA device ID.
    crop_yx : int, default=2048
        Initial RLGC lateral crop size.

    Returns
    -------
    numpy.ndarray
        Deconvolved channel stack in C, Z, Y, X order.
    """
    from merfish3danalysis.utils.rlgc import chunked_rlgc

    if len(psfs) not in (1, stack_czyx.shape[0]):
        raise ValueError("Provide either one shared PSF or one PSF per channel.")
    outputs = []
    for channel_index, image in enumerate(stack_czyx):
        psf = psfs[0] if len(psfs) == 1 else psfs[channel_index]
        outputs.append(
            chunked_rlgc(
                np.asarray(image, dtype=np.float32),
                np.asarray(psf, dtype=np.float32),
                gpu_id=gpu_id,
                crop_yx=crop_yx,
                release_memory=True,
            )
        )
    return np.stack(outputs, axis=0)


def generate_channel_psfs(
    *,
    num_z: int,
    voxel_size_zyx_um: Sequence[float],
    wavelengths_um: Sequence[float],
    na: float = 1.35,
    ri: float = 1.51,
    psf_nx: int = 51,
) -> list[np.ndarray]:
    """
    Generate one vectorial PSF per channel.

    Parameters
    ----------
    num_z : int
        Number of z planes in the bead image.
    voxel_size_zyx_um : Sequence[float]
        Voxel spacing in Z, Y, X microns.
    wavelengths_um : Sequence[float]
        Channel emission wavelengths in microns.
    na : float, default=1.35
        Objective numerical aperture.
    ri : float, default=1.51
        Immersion refractive index.
    psf_nx : int, default=51
        Lateral PSF support in pixels.

    Returns
    -------
    list[numpy.ndarray]
        Normalized PSFs in Z, Y, X order.
    """
    from psfmodels import make_psf

    spacing = tuple(round_spacing_um(voxel_size_zyx_um))
    if len(spacing) != 3:
        raise ValueError("voxel_size_zyx_um must contain three values.")

    psfs = []
    for wavelength_um in wavelengths_um:
        psf = make_psf(
            z=int(num_z),
            nx=int(psf_nx),
            dxy=spacing[1],
            dz=spacing[0],
            NA=float(na),
            wvl=float(wavelength_um),
            ns=1.47,
            ni=float(ri),
            ni0=float(ri),
            model="vectorial",
        ).astype(np.float32)
        psf_sum = np.sum(psf, axis=(0, 1, 2))
        psfs.append(psf / (psf_sum if psf_sum != 0 else 1.0))
    return psfs


def _mutual_nearest_matches(
    reference_points_um: np.ndarray,
    moving_points_um: np.ndarray,
    radius_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Match points by mutual nearest neighbors within a radius.

    Parameters
    ----------
    reference_points_um : numpy.ndarray
        Reference points in physical Z, Y, X microns.
    moving_points_um : numpy.ndarray
        Moving points in physical Z, Y, X microns.
    radius_um : float
        Maximum matching distance.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Matched reference and moving points.
    """
    if reference_points_um.size == 0 or moving_points_um.size == 0:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty

    reference_tree = cKDTree(reference_points_um)
    moving_tree = cKDTree(moving_points_um)
    dist_to_moving, moving_indices = moving_tree.query(
        reference_points_um,
        distance_upper_bound=float(radius_um),
    )
    dist_to_ref, reference_indices = reference_tree.query(
        moving_points_um,
        distance_upper_bound=float(radius_um),
    )
    ref_matches = []
    mov_matches = []
    for reference_index, moving_index in enumerate(moving_indices):
        if moving_index >= moving_points_um.shape[0]:
            continue
        if not np.isfinite(dist_to_moving[reference_index]):
            continue
        if reference_indices[moving_index] != reference_index:
            continue
        if not np.isfinite(dist_to_ref[moving_index]):
            continue
        ref_matches.append(reference_index)
        mov_matches.append(int(moving_index))
    if not ref_matches:
        empty = np.empty((0, 3), dtype=np.float32)
        return empty, empty
    return (
        reference_points_um[np.asarray(ref_matches, dtype=np.int64)],
        moving_points_um[np.asarray(mov_matches, dtype=np.int64)],
    )


def fit_affine_source_to_reference(
    source_points_zyx_um: np.ndarray,
    reference_points_zyx_um: np.ndarray,
    *,
    max_iterations: int = 3,
    outlier_threshold_um: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Fit an affine transform mapping source points to reference points.

    Parameters
    ----------
    source_points_zyx_um : numpy.ndarray
        Moving/source points in physical Z, Y, X microns.
    reference_points_zyx_um : numpy.ndarray
        Fixed/reference points in physical Z, Y, X microns.
    max_iterations : int, default=3
        Number of residual rejection/refit iterations.
    outlier_threshold_um : float, default=1.0
        Residual threshold for keeping matches.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, Any]]
        4x4 affine transform and fit diagnostics.
    """
    source = np.asarray(source_points_zyx_um, dtype=np.float64)
    reference = np.asarray(reference_points_zyx_um, dtype=np.float64)
    if source.shape[0] < 4:
        raise ValueError(
            "At least four matched beads are required for 3D affine fitting."
        )

    keep = np.ones(source.shape[0], dtype=bool)
    affine = np.eye(4, dtype=np.float64)
    for _iteration in range(max(1, int(max_iterations))):
        design = np.concatenate(
            [source[keep], np.ones((int(np.sum(keep)), 1), dtype=np.float64)],
            axis=1,
        )
        solution, *_ = np.linalg.lstsq(design, reference[keep], rcond=None)
        affine = np.eye(4, dtype=np.float64)
        affine[:3, :3] = solution[:3, :].T
        affine[:3, 3] = solution[3, :]
        predicted = (
            np.concatenate([source, np.ones((source.shape[0], 1))], axis=1) @ affine.T
        )[:, :3]
        residuals = np.linalg.norm(predicted - reference, axis=1)
        next_keep = residuals <= float(outlier_threshold_um)
        if np.sum(next_keep) < 4 or np.array_equal(next_keep, keep):
            break
        keep = next_keep

    predicted = (
        np.concatenate([source, np.ones((source.shape[0], 1))], axis=1) @ affine.T
    )[:, :3]
    residuals = np.linalg.norm(predicted - reference, axis=1)
    kept_residuals = residuals[keep]
    diagnostics = {
        "matched_beads": int(source.shape[0]),
        "used_beads": int(np.sum(keep)),
        "median_residual_um": float(np.median(kept_residuals)),
        "p95_residual_um": float(np.percentile(kept_residuals, 95)),
        "max_residual_um": float(np.max(kept_residuals)),
    }
    return affine.astype(np.float32), diagnostics


def estimate_chromatic_affines(
    centroid_tables: Sequence[pd.DataFrame],
    *,
    voxel_size_zyx_um: Sequence[float],
    wavelengths_um: Sequence[float],
    channel_names: Sequence[str] | None = None,
    match_radius_um: float = 1.0,
    outlier_threshold_um: float = 1.0,
) -> dict[str, Any]:
    """
    Estimate channel chromatic affine transforms relative to the blue channel.

    Parameters
    ----------
    centroid_tables : Sequence[pandas.DataFrame]
        One centroid table per channel with ``z``, ``y`` and ``x`` columns.
    voxel_size_zyx_um : Sequence[float]
        Voxel spacing in Z, Y, X microns.
    wavelengths_um : Sequence[float]
        Channel wavelengths in microns.
    channel_names : Sequence[str] or None, default=None
        Optional channel names.
    match_radius_um : float, default=1.0
        Mutual nearest-neighbor match radius in microns.
    outlier_threshold_um : float, default=1.0
        Affine residual rejection threshold in microns.

    Returns
    -------
    dict[str, Any]
        Calibration metadata with one affine per channel.
    """
    spacing = round_spacing_um(voxel_size_zyx_um).astype(np.float32)
    wavelengths = np.asarray(wavelengths_um, dtype=np.float32)
    reference_index = int(np.argmin(wavelengths))
    if channel_names is None:
        channel_names = [f"channel{i:03d}" for i in range(len(centroid_tables))]

    reference_points_px = centroid_tables[reference_index][["z", "y", "x"]].to_numpy(
        dtype=np.float32
    )
    reference_points_um = reference_points_px * spacing
    channels = {}
    for channel_index, table in enumerate(centroid_tables):
        channel_key = str(channel_names[channel_index])
        if channel_index == reference_index:
            channels[channel_key] = {
                "channel_index": channel_index,
                "channel_name": channel_key,
                "wavelength_um": float(wavelengths[channel_index]),
                "reference_channel": True,
                "affine_zyx_um": np.eye(4, dtype=np.float32).tolist(),
                "diagnostics": {
                    "matched_beads": int(reference_points_um.shape[0]),
                    "used_beads": int(reference_points_um.shape[0]),
                    "median_residual_um": 0.0,
                    "p95_residual_um": 0.0,
                    "max_residual_um": 0.0,
                },
            }
            continue

        moving_points_px = table[["z", "y", "x"]].to_numpy(dtype=np.float32)
        moving_points_um = moving_points_px * spacing
        reference_matches, moving_matches = _mutual_nearest_matches(
            reference_points_um,
            moving_points_um,
            radius_um=match_radius_um,
        )
        try:
            affine, diagnostics = fit_affine_source_to_reference(
                moving_matches,
                reference_matches,
                outlier_threshold_um=outlier_threshold_um,
            )
            status = "ok"
        except ValueError as exc:
            affine = np.eye(4, dtype=np.float32)
            diagnostics = {
                "matched_beads": int(reference_matches.shape[0]),
                "used_beads": 0,
                "median_residual_um": None,
                "p95_residual_um": None,
                "max_residual_um": None,
                "error": str(exc),
            }
            status = "identity_fallback"

        channels[channel_key] = {
            "channel_index": channel_index,
            "channel_name": channel_key,
            "wavelength_um": float(wavelengths[channel_index]),
            "reference_channel": False,
            "affine_zyx_um": np.asarray(affine, dtype=np.float32).tolist(),
            "diagnostics": diagnostics,
            "status": status,
        }

    return {
        "reference_channel_index": reference_index,
        "reference_channel_name": str(channel_names[reference_index]),
        "reference_wavelength_um": float(wavelengths[reference_index]),
        "voxel_size_zyx_um": round_spacing_um(spacing).tolist(),
        "channels": channels,
    }


def save_calibration_json(calibration: dict[str, Any], output_path: Path | str) -> None:
    """Save chromatic calibration metadata as JSON.

    Parameters
    ----------
    calibration : dict[str, Any]
        Calibration metadata.
    output_path : pathlib.Path or str
        Output JSON path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(calibration, handle, indent=2)


def run_chromatic_calibration(
    image_path: Path | str,
    *,
    output_path: Path | str,
    datastore: Any | None = None,
    channel_axis: str | None = None,
    voxel_size_zyx_um: Sequence[float] | None = None,
    wavelengths_um: Sequence[float] | None = None,
    na: float = 1.35,
    ri: float = 1.51,
    psf_nx: int = 51,
    gpu_id: int = 0,
    crop_yx: int = 2048,
    ufish_model: str | Path | None = None,
    match_radius_um: float = 1.0,
    outlier_threshold_um: float = 1.0,
    min_intensity_quantile: float = 0.5,
    max_beads: int | None = None,
    save_intermediates: bool = False,
) -> dict[str, Any]:
    """
    Run full chromatic calibration from a multi-channel bead image.

    Parameters
    ----------
    image_path : pathlib.Path or str
        Multi-channel bead image.
    output_path : pathlib.Path or str
        Output JSON path.
    datastore : Any or None, default=None
        Optional qi2labDataStore. When provided, calibration metadata are saved
        into its calibration sidecar.
    channel_axis : str or None, default=None
        Optional input image axis string.
    voxel_size_zyx_um : Sequence[float] or None, default=None
        Optional voxel spacing override.
    wavelengths_um : Sequence[float] or None, default=None
        Optional channel emission wavelengths in microns.
    na : float, default=1.35
        Objective numerical aperture used to generate channel PSFs.
    ri : float, default=1.51
        Immersion refractive index used to generate channel PSFs.
    psf_nx : int, default=51
        Lateral PSF support in pixels.
    gpu_id : int, default=0
        CUDA device ID.
    crop_yx : int, default=2048
        Initial RLGC crop size.
    ufish_model : str or pathlib.Path or None, default=None
        U-FISH model alias or path.
    match_radius_um : float, default=1.0
        Bead matching radius in microns.
    outlier_threshold_um : float, default=1.0
        Affine residual rejection threshold in microns.
    min_intensity_quantile : float, default=0.5
        Quantile threshold for keeping bright U-FISH bead calls.
    max_beads : int or None, default=None
        Optional maximum number of beads per channel.
    save_intermediates : bool, default=False
        If True, save deconvolved stack and centroid CSV files next to JSON.

    Returns
    -------
    dict[str, Any]
        Calibration metadata.
    """
    stack, metadata = load_bead_channel_stack(
        image_path,
        channel_axis=channel_axis,
        voxel_size_zyx_um=voxel_size_zyx_um,
        wavelengths_um=wavelengths_um,
    )
    psfs = generate_channel_psfs(
        num_z=stack.shape[1],
        voxel_size_zyx_um=metadata["voxel_size_zyx_um"],
        wavelengths_um=metadata["wavelengths_um"],
        na=na,
        ri=ri,
        psf_nx=psf_nx,
    )
    deconvolved = deconvolve_channels(stack, psfs, gpu_id=gpu_id, crop_yx=crop_yx)
    centroid_tables = [
        detect_bead_centroids(
            deconvolved[channel_index],
            gpu_id=gpu_id,
            ufish_model=ufish_model,
            min_intensity_quantile=min_intensity_quantile,
            max_beads=max_beads,
        )
        for channel_index in range(deconvolved.shape[0])
    ]
    calibration = estimate_chromatic_affines(
        centroid_tables,
        voxel_size_zyx_um=metadata["voxel_size_zyx_um"],
        wavelengths_um=metadata["wavelengths_um"],
        channel_names=metadata["channel_names"],
        match_radius_um=match_radius_um,
        outlier_threshold_um=outlier_threshold_um,
    )
    calibration["source_image"] = str(Path(image_path))
    save_calibration_json(calibration, output_path)
    if datastore is not None:
        datastore.save_chromatic_affine_transforms_zyx_um(calibration)

    if save_intermediates:
        output_path = Path(output_path)
        np.save(output_path.with_suffix(".deconvolved.npy"), deconvolved)
        for channel_index, table in enumerate(centroid_tables):
            table.to_csv(
                output_path.with_name(
                    f"{output_path.stem}_channel{channel_index:03d}_beads.csv"
                ),
                index=False,
            )
    return calibration


__all__ = [
    "ChromaticAffineEstimationConfig",
    "estimate_chromatic_affines",
    "fit_affine_source_to_reference",
    "fit_rna_chromatic_affine",
    "generate_channel_psfs",
    "load_bead_channel_stack",
    "run_chromatic_calibration",
    "ufish_weighted_centroids",
]
