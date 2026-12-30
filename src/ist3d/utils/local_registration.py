"""Register acquisition rounds within a tile and resample images on the GPU."""

import gc
import timeit
from collections.abc import Sequence
from math import ceil
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from ist3d.utils.spacing import round_spacing_um

if TYPE_CHECKING:
    import cupy as cp


def _diag(message: str, *, enabled: bool) -> None:
    """Print a local registration diagnostic when enabled.

    Parameters
    ----------
    message : str
        Diagnostic message body.
    enabled : bool
        If True, print the diagnostic message.
    """
    if enabled:
        print(f"[local-registration] {message}", flush=True)


def _clear_cupy_memory(cp: Any, *, collect: bool = True) -> None:
    """Synchronize and release CuPy allocations and FFT plans.

    Parameters
    ----------
    cp : Any
        Imported ``cupy`` module.
    collect : bool, default True
        Collect Python objects here unless the worker manages collection
        across both CuPy and Torch.
    """
    cp.cuda.Stream.null.synchronize()
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    if collect:
        gc.collect()


def _overlap_slices(
    shape: Sequence[int], pull_shift_px: np.ndarray
) -> tuple[slice, ...]:
    """Crop the reference grid to samples inside the moving image.

    Parameters
    ----------
    shape : sequence of int
        Common YX or ZYX image dimensions.
    pull_shift_px : numpy.ndarray
        Reference-to-moving offset in pixels. Fractional shifts exclude any
        output pixel that would sample padding.
    """
    return tuple(
        slice(max(0, ceil(-shift)), size - max(0, ceil(shift)))
        for size, shift in zip(shape, pull_shift_px, strict=True)
    )


def _maximum_overlap_phase_shift_px(
    shift_px: ArrayLike, shape: Sequence[int]
) -> np.ndarray:
    """Choose the periodic FFT shift closest to zero on each axis.

    Parameters
    ----------
    shift_px : array_like
        Translation in YX or ZYX pixels.
    shape : sequence of int
        Image dimensions defining the period on each axis.
    """
    shift = np.asarray(shift_px, dtype=np.float64)
    period = np.asarray(shape, dtype=np.float64)
    return (shift + period / 2) % period - period / 2


def _overlap_weighted_translation_score(
    fixed: "np.ndarray | cp.ndarray",
    moving: "np.ndarray | cp.ndarray",
    pull_shift_px: np.ndarray,
) -> float:
    """Weight Pearson correlation by the fraction of overlapping pixels.

    Parameters
    ----------
    fixed : numpy.ndarray or cupy.ndarray
        Reference image in YX or ZYX order.
    moving : numpy.ndarray or cupy.ndarray
        Moving image on the same grid.
    pull_shift_px : numpy.ndarray
        Reference-to-moving shift in pixels, rounded only for scoring.
    """
    shift = np.rint(pull_shift_px)
    a = fixed[_overlap_slices(fixed.shape, shift)]
    b = moving[_overlap_slices(moving.shape, -shift)]
    # CuPy dispatches corrcoef on the device. Only the score returns to the CPU.
    correlation = float(np.corrcoef(a.ravel(), b.ravel(), dtype=np.float32)[0, 1])
    return correlation * (a.size / fixed.size) if np.isfinite(correlation) else -np.inf


def _select_phase_correlation_pull_shift_px(
    fixed: "cp.ndarray", moving: "cp.ndarray", *, diagnostics: bool = False
) -> np.ndarray:
    """Select a subpixel pull translation using real-space overlap.

    Parameters
    ----------
    fixed : cupy.ndarray
        Reference projection or volume in YX or ZYX order.
    moving : cupy.ndarray
        Moving image on the same grid.
    diagnostics : bool, default False
        Report candidate shifts and scores.
    """
    from cucim.skimage.registration import phase_cross_correlation
    from cupyx.scipy.fft import fftn

    # Phase normalization can amplify noise. Both estimates use the same spectra.
    fixed_fft = fftn(fixed)
    moving_fft = fftn(moving)
    candidates = {"identity": np.zeros(fixed.ndim, dtype=np.float32)}
    for normalization in ("phase", None):
        shift, _, _ = phase_cross_correlation(
            fixed_fft,
            moving_fft,
            space="fourier",
            upsample_factor=10,
            normalization=normalization,
        )
        # cuCIM reports the shift to apply to the moving image. Sampling uses its inverse.
        pull = _maximum_overlap_phase_shift_px(-np.asarray(shift), fixed.shape).astype(
            np.float32
        )
        if not any(np.allclose(pull, other) for other in candidates.values()):
            candidates[normalization or "unnormalized"] = pull
    del fixed_fft, moving_fft

    scores = {
        label: _overlap_weighted_translation_score(fixed, moving, pull)
        for label, pull in candidates.items()
    }
    best = max(scores, key=scores.__getitem__)
    if diagnostics:
        details = ", ".join(
            f"{label}:pull_px={tuple(pull.tolist())}:score={scores[label]:.6f}"
            for label, pull in candidates.items()
        )
        _diag(f"phase_candidates {details} selected={best}", enabled=True)
    return candidates[best]


def round_to_world_affine_zyx_um(
    tile_position_zyx_um: Sequence[float],
    stage_camera_zyx_um: np.ndarray,
    global_refinement_zyx_um: np.ndarray,
    round_transform_zyx_um: np.ndarray,
) -> np.ndarray:
    """Compose the rigid native-round transform on a stage-positioned grid.

    Parameters
    ----------
    tile_position_zyx_um : sequence of float
        First-round stage origin in physical ZYX micrometers.
    stage_camera_zyx_um : numpy.ndarray
        Forward camera-to-stage affine.
    global_refinement_zyx_um : numpy.ndarray
        Forward global registration refinement.
    round_transform_zyx_um : numpy.ndarray
        Native reference-to-moving pull affine in physical ZYX micrometers.
    """
    tile_origin = np.eye(4, dtype=np.float32)
    tile_origin[:3, 3] = np.asarray(tile_position_zyx_um, dtype=np.float32)
    global_stage = np.asarray(global_refinement_zyx_um, dtype=np.float32) @ np.asarray(
        stage_camera_zyx_um, dtype=np.float32
    )
    return (
        global_stage
        @ tile_origin
        @ np.linalg.inv(round_transform_zyx_um)
        @ np.linalg.inv(tile_origin)
    )


def register_pair_to_fixed(
    fixed: np.ndarray,
    moving: np.ndarray,
    *,
    spacing_zyx_um: Sequence[float] | np.ndarray,
    diagnostics: bool = False,
) -> np.ndarray:
    """
    Register a moving image to a fixed image with staged GPU phase correlation.

    The input arrays are interpreted as Z, Y, X images with physical spacing in
    microns. The registration first estimates lateral translation from maximum
    Z projections, warps the moving volume by that lateral estimate, then runs
    phase correlation on the full volume to estimate the residual translation.
    At both stages, phase-normalized, unnormalized, and identity candidates are
    scored in real space so decorrelated noise cannot promote a large
    half-period displacement. The returned affine maps fixed/reference
    physical coordinates to moving-image physical coordinates, matching the
    convention expected by :func:`warp_array_to_reference_gpu`.

    Parameters
    ----------
    fixed : numpy.ndarray
        Reference image in Z, Y, X order.
    moving : numpy.ndarray
        Image to align to ``fixed``, in Z, Y, X order.
    spacing_zyx_um : sequence of float or numpy.ndarray
        Physical voxel spacing in microns in Z, Y, X order.
    diagnostics : bool, default=False
        If True, print detailed timing diagnostics.

    Returns
    -------
    numpy.ndarray
        Homogeneous 4x4 affine transform in physical Z, Y, X coordinates. The
        transform maps coordinates in the fixed reference space to coordinates
        sampled from the moving image, matching the convention expected by
        :func:`warp_array_to_reference_gpu`.
    """
    import cupy as cp

    _diag(
        "register_pair_to_fixed_start "
        f"fixed_shape={tuple(int(v) for v in fixed.shape)} "
        f"moving_shape={tuple(int(v) for v in moving.shape)} "
        f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()
    spacing = round_spacing_um(spacing_zyx_um).astype(np.float32)
    fixed_gpu = cp.asarray(fixed, dtype=cp.float32)
    moving_gpu = cp.asarray(moving)
    xy_pull_shift_px = _select_phase_correlation_pull_shift_px(
        fixed_gpu.max(axis=0),
        moving_gpu.max(axis=0).astype(cp.float32, copy=False),
        diagnostics=diagnostics,
    )

    xy_transform = np.eye(4, dtype=np.float32)
    xy_transform[1:3, 3] = xy_pull_shift_px * spacing[1:]
    moving_gpu = warp_array_to_reference_gpu(
        moving_gpu,
        transform_zyx_um=xy_transform,
        spacing_zyx_um=spacing,
        reference_shape=fixed.shape,
        gpu_id=cp.cuda.Device().id,
        diagnostics=diagnostics,
        return_gpu=True,
    )

    # Estimate the residual only where the lateral warp sampled acquired pixels.
    overlap = _overlap_slices(fixed.shape, np.r_[0, xy_pull_shift_px])
    residual_pull_shift_px = _select_phase_correlation_pull_shift_px(
        fixed_gpu[overlap],
        moving_gpu[overlap].astype(cp.float32, copy=False),
        diagnostics=diagnostics,
    )
    del fixed_gpu, moving_gpu
    total_shift_px = residual_pull_shift_px.copy()
    total_shift_px[1:] += xy_pull_shift_px
    total_shift_px = _maximum_overlap_phase_shift_px(
        total_shift_px, fixed.shape
    ).astype(np.float32)

    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = total_shift_px * spacing
    _diag(
        "register_pair_to_fixed_done "
        f"xy_pull_shift_px=(0.000, {float(xy_pull_shift_px[0]):.3f}, {float(xy_pull_shift_px[1]):.3f}) "
        f"residual_pull_shift_px={tuple(float(v) for v in residual_pull_shift_px)} "
        f"total_pull_shift_px={tuple(float(v) for v in total_shift_px)} "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=diagnostics,
    )
    _clear_cupy_memory(cp)
    return transform


def warp_array_to_reference_gpu(
    image: "np.ndarray | cp.ndarray",
    *,
    transform_zyx_um: np.ndarray,
    spacing_zyx_um: Sequence[float] | np.ndarray,
    reference_shape: Sequence[int],
    reference_origin_zyx_um: Sequence[float] = (0.0, 0.0, 0.0),
    mode: str = "constant",
    cval: float = 0.0,
    order: int = 1,
    gpu_id: int = 0,
    diagnostics: bool = False,
    return_gpu: bool = False,
) -> "np.ndarray | cp.ndarray":
    """
    Warp an image into a reference ZYX grid using CuPy affine interpolation.

    The physical transform convention matches the local registration adapter:
    the 4x4 matrix maps output/reference physical coordinates to input/moving
    physical coordinates. The matrix is converted to the pixel-coordinate
    convention expected by ``cupyx.scipy.ndimage.affine_transform``.

    Parameters
    ----------
    image : numpy.ndarray or cupy.ndarray
        Moving image in Z, Y, X order.
    transform_zyx_um : numpy.ndarray
        Homogeneous 4x4 affine transform in physical Z, Y, X coordinates. The
        transform maps output/reference coordinates to input/moving
        coordinates.
    spacing_zyx_um : sequence of float or numpy.ndarray
        Physical voxel spacing in microns in Z, Y, X order for both input and
        output grids.
    reference_shape : Sequence[int]
        Output grid shape in Z, Y, X order.
    reference_origin_zyx_um : Sequence[float], default=(0.0, 0.0, 0.0)
        Physical output origin in microns in Z, Y, X order. The moving image is
        assumed to use the same origin convention as the reference grid.
    mode : str, default="constant"
        Boundary mode passed to ``cupyx.scipy.ndimage.affine_transform``.
    cval : float, default=0.0
        Constant fill value used when ``mode="constant"``. This matches the
        old SimpleITK registration path, which filled samples outside the
        moving image with background.
    order : int, default=1
        Interpolation order passed to ``cupyx.scipy.ndimage.affine_transform``.
    gpu_id : int, default=0
        CUDA device ID to use.
    diagnostics : bool, default=False
        If True, print detailed timing diagnostics.
    return_gpu : bool, default False
        Keep the warped image on the selected CUDA device.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Warped image sampled on the reference grid.
    """
    import cupy as cp
    from cupyx.scipy import ndimage

    cp.cuda.Device(gpu_id).use()

    spacing = round_spacing_um(spacing_zyx_um).astype(np.float32)
    origin = np.asarray(reference_origin_zyx_um, dtype=np.float32)
    transform = np.asarray(transform_zyx_um, dtype=np.float32)
    linear_um = transform[:3, :3]
    translation_um = transform[:3, 3]

    matrix_px = (linear_um * spacing[np.newaxis, :]) / spacing[:, np.newaxis]
    offset_px = (linear_um @ origin + translation_um - origin) / spacing

    _diag(
        "warp_array_to_reference_gpu_start "
        f"image_shape={tuple(int(v) for v in image.shape)} "
        f"reference_shape={tuple(int(v) for v in reference_shape)} "
        f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)} "
        f"mode={mode} "
        f"cval={float(cval)} "
        f"order={order} "
        f"gpu_id={gpu_id}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()
    image_gpu = cp.asarray(image)
    warped_gpu = ndimage.affine_transform(
        image_gpu,
        matrix=cp.asarray(matrix_px),
        offset=cp.asarray(offset_px),
        output_shape=tuple(int(v) for v in reference_shape),
        order=order,
        mode=mode,
        cval=float(cval),
    )
    warped = warped_gpu if return_gpu else cp.asnumpy(warped_gpu)
    del image_gpu, warped_gpu
    cp.cuda.Stream.null.synchronize()
    if not return_gpu:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    _diag(
        "warp_array_to_reference_gpu_done "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=diagnostics,
    )
    return warped


def sample_sofima_displacement_zyx_px(
    coordinates_zyx_px: "cp.ndarray",
    flow_xyz_px: "cp.ndarray",
    stride_zyx_px: "cp.ndarray",
    box_start_xyz_px: "cp.ndarray",
    *,
    mode: str = "constant",
    cval: float = 0.0,
) -> "cp.ndarray":
    """Interpolate SOFIMA displacement in ZYX pixels for image grids or spots.

    Parameters
    ----------
    coordinates_zyx_px : cupy.ndarray
        Reference pixels with shape (3, Z, Y, X) or (3, N).
    flow_xyz_px : cupy.ndarray
        Relative XYZ displacements on the (3, Z, Y, X) SOFIMA lattice.
    stride_zyx_px : cupy.ndarray
        Lattice spacing in ZYX reference pixels.
    box_start_xyz_px : cupy.ndarray
        First patch center in XYZ reference pixels.
    mode : str, default "constant"
        Boundary mode for linear interpolation.
    cval : float, default 0
        Displacement outside the lattice in constant mode.
    """
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates

    # SOFIMA stores vector components and the patch origin in XYZ order.
    lattice = (
        coordinates_zyx_px.reshape(3, -1) - box_start_xyz_px[::-1, None]
    ) / stride_zyx_px[:, None]
    displacement = cp.empty(lattice.shape, dtype=flow_xyz_px.dtype)
    for axis in range(3):
        map_coordinates(
            flow_xyz_px[2 - axis],
            lattice,
            output=displacement[axis],
            order=1,
            mode=mode,
            cval=cval,
        )
    return displacement.reshape(coordinates_zyx_px.shape)


def warp_array_to_reference_with_affine_and_sofima_flow_gpu(
    image: "np.ndarray | cp.ndarray",
    *,
    transform_zyx_um: np.ndarray,
    spacing_zyx_um: Sequence[float] | np.ndarray,
    reference_shape: Sequence[int],
    sofima_flow_field_xyz_px: np.ndarray,
    flow_field_stride_zyx_px: Sequence[float],
    flow_field_box_start_xyz_px: Sequence[float],
    reference_origin_zyx_um: Sequence[float] = (0.0, 0.0, 0.0),
    mode: str = "constant",
    cval: float = 0.0,
    order: int = 1,
    gpu_id: int = 0,
    z_batch_size: int = 4,
    diagnostics: bool = False,
    return_gpu: bool = False,
) -> "np.ndarray | cp.ndarray":
    """
    Warp an image with a stored affine transform and SOFIMA flow field.

    The image is sampled exactly once. The SOFIMA flow field is interpolated in
    reference pixel space, composed with the stored affine transform, and the
    original moving image is sampled at the composed source coordinates.

    Deformable-field convention
    ---------------------------
    ``sofima_flow_field_xyz_px`` has channel-first shape ``(3, z, y, x)``.
    Channels are ordered ``X, Y, Z`` and spatial axes are ordered ``Z, Y, X``.
    Each vector is a relative displacement in reference pixels from a
    reference-grid coordinate toward the affine-initialized moving image. The
    first map sample is located at ``flow_field_box_start_xyz_px`` in ``X, Y,
    Z`` pixel coordinates. SOFIMA estimates patch-centered vectors, so fields
    produced by :func:`estimate_sofima_flow_field_xyz_px` use half the patch
    size as this origin. The map stride is stored separately in ``Z, Y, X``
    order.

    Parameters
    ----------
    image : numpy.ndarray or cupy.ndarray
        Moving image in native Z, Y, X order.
    transform_zyx_um : numpy.ndarray
        Homogeneous 4x4 physical transform mapping reference Z, Y, X
        coordinates to moving native Z, Y, X coordinates.
    spacing_zyx_um : sequence of float or numpy.ndarray
        Voxel spacing in microns in Z, Y, X order.
    reference_shape : Sequence[int]
        Output shape in Z, Y, X order.
    sofima_flow_field_xyz_px : numpy.ndarray
        Relative SOFIMA flow field with channels X, Y, Z and spatial axes Z, Y,
        X. It maps reference pixels toward affine-initialized moving pixels.
    flow_field_stride_zyx_px : Sequence[float]
        Flow-field sampling stride in reference pixels in Z, Y, X order.
    flow_field_box_start_xyz_px : Sequence[float]
        Reference pixel coordinate of the first flow sample in X, Y, Z order.
    reference_origin_zyx_um : Sequence[float], default=(0.0, 0.0, 0.0)
        Physical origin for the reference and moving local grids.
    mode : str, default="constant"
        Boundary mode for flow-field interpolation and image sampling.
    cval : float, default=0.0
        Constant fill value used when sampling outside the flow field or moving
        image.
    order : int, default=1
        Interpolation order for the final image sampling.
    gpu_id : int, default=0
        CUDA device ID to use.
    z_batch_size : int, default=4
        Number of output z planes to process per GPU batch.
    diagnostics : bool, default=False
        If True, print detailed timing diagnostics.
    return_gpu : bool, default False
        Keep the warped image on the selected CUDA device.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Warped image on the reference grid.
    """
    import cupy as cp
    from cupyx.scipy import ndimage

    cp.cuda.Device(gpu_id).use()

    ref_shape = tuple(int(v) for v in reference_shape)
    spacing = cp.asarray(round_spacing_um(spacing_zyx_um), dtype=cp.float32)
    origin = cp.asarray(reference_origin_zyx_um, dtype=cp.float32)
    transform = cp.asarray(transform_zyx_um, dtype=cp.float32)
    flow_field = cp.asarray(sofima_flow_field_xyz_px, dtype=cp.float32)
    stride_zyx = cp.asarray(flow_field_stride_zyx_px, dtype=cp.float32)
    box_start_xyz = cp.asarray(flow_field_box_start_xyz_px, dtype=cp.float32)

    _diag(
        "warp_array_to_reference_with_affine_and_sofima_flow_gpu_start "
        f"image_shape={tuple(int(v) for v in image.shape)} "
        f"reference_shape={ref_shape} "
        f"flow_field_shape={tuple(int(v) for v in flow_field.shape)} "
        f"mode={mode} "
        f"cval={float(cval)} "
        f"order={order} "
        f"gpu_id={gpu_id} "
        f"z_batch_size={int(z_batch_size)}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()

    image_gpu = cp.asarray(image)
    warped = (cp if return_gpu else np).empty(ref_shape, dtype=image.dtype)
    for z_start in range(0, ref_shape[0], z_batch_size):
        z_stop = min(z_start + z_batch_size, ref_shape[0])
        grid = cp.indices((z_stop - z_start, *ref_shape[1:]), dtype=cp.float32)
        grid[0] += z_start
        grid += sample_sofima_displacement_zyx_px(
            grid, flow_field, stride_zyx, box_start_xyz, mode=mode, cval=cval
        )

        # Apply the pull affine in physical units before sampling the image once.
        grid *= spacing[:, None, None, None]
        grid += origin[:, None, None, None]
        source = cp.empty_like(grid)
        for axis, row in enumerate(transform[:3]):
            source[axis] = (
                row[0] * grid[0]
                + row[1] * grid[1]
                + row[2] * grid[2]
                + row[3]
                - origin[axis]
            ) / spacing[axis]
        batch = ndimage.map_coordinates(
            image_gpu, source, order=order, mode=mode, cval=cval
        )
        warped[z_start:z_stop] = batch if return_gpu else cp.asnumpy(batch)
        del grid, source, batch

    del image_gpu, flow_field
    cp.cuda.Stream.null.synchronize()
    if not return_gpu:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    _diag(
        "warp_array_to_reference_with_affine_and_sofima_flow_gpu_done "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=diagnostics,
    )
    return warped
