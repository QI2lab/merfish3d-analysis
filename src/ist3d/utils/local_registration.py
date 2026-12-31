"""Register acquisition rounds within a tile and resample images on the GPU."""

import timeit
from collections.abc import Sequence
from itertools import product
from math import ceil, prod
from typing import TYPE_CHECKING

import numpy as np

from ist3d.utils.dataio import time_stamp
from ist3d.utils.spacing import round_spacing_um

if TYPE_CHECKING:
    import cupy as cp


def _registration_diag(message: str, *, enabled: bool) -> None:
    """Print a timestamped registration diagnostic when enabled.

    Parameters
    ----------
    message : str
        Diagnostic message body.
    enabled : bool
        If True, print the diagnostic message.
    """
    if enabled:
        print(time_stamp(), f"[registration-diagnostics] {message}", flush=True)


def _overlap_slices(
    shape: Sequence[int], pull_shift_px: Sequence[float] | np.ndarray
) -> tuple[slice, ...]:
    """Crop the reference grid to samples inside the moving image.

    Parameters
    ----------
    shape : sequence of int
        Common YX or ZYX image dimensions.
    pull_shift_px : sequence of float or numpy.ndarray
        Reference-to-moving offset in pixels. Fractional shifts exclude any
        output pixel that would sample padding.
    """
    return tuple(
        slice(max(0, ceil(-shift)), size - max(0, ceil(shift)))
        for size, shift in zip(shape, pull_shift_px, strict=True)
    )


def _select_phase_correlation_pull_shift_px(
    fixed: "cp.ndarray", moving: "cp.ndarray", *, diagnostics: bool = False
) -> np.ndarray:
    """Select a pull shift by multiview-stitcher's structural similarity score.

    Parameters
    ----------
    fixed : cupy.ndarray
        Reference projection or volume in YX or ZYX order.
    moving : cupy.ndarray
        Moving image on the same grid.
    diagnostics : bool, default False
        Report candidate shifts and scores.
    """
    from cucim.skimage.exposure import rescale_intensity
    from cucim.skimage.metrics import structural_similarity
    from cucim.skimage.registration import phase_cross_correlation
    from cupyx.scipy.fft import fftn
    from cupyx.scipy.ndimage import shift

    fixed = rescale_intensity(fixed, out_range=(0, 1))
    moving = rescale_intensity(moving, out_range=(0, 1))
    fixed_fft = fftn(fixed)
    moving_fft = fftn(moving)
    candidates: list[tuple[float, ...]] = []
    for normalization in ("phase", None):
        estimate, _, _ = phase_cross_correlation(
            fixed_fft,
            moving_fft,
            space="fourier",
            upsample_factor=10,
            normalization=normalization,
        )
        # MVS tries both signs and the periodic alternatives on each axis.
        offsets = [
            (s, -s, size - s, -size - s) if s else (0.0,)
            for s, size in zip(map(float, estimate), fixed.shape, strict=True)
        ]
        for pull in product(*offsets):
            # The finite native grids give the exact overlap without warping a mask.
            overlap = _overlap_slices(fixed.shape, pull)
            pixels = prod(max(0, axis.stop - axis.start) for axis in overlap)
            if pixels >= 0.1 * fixed.size and pull not in candidates:
                candidates.append(pull)
    del fixed_fft, moving_fft

    # MVS scores the union of the two images, filling uncovered pixels with zero.
    extent = min(fixed.shape)
    window = min(7, extent if extent % 2 else extent - 1)
    scores: dict[tuple[float, ...], float] = {}
    for pull in candidates:
        # ndimage.shift moves the image, so negate the reference-to-moving offset.
        aligned = shift(
            moving, tuple(-s for s in pull), order=1, mode="constant", cval=0
        )
        if window >= 3 and aligned.max() > 0:
            scores[pull] = float(
                structural_similarity(fixed, aligned, data_range=1.0, win_size=window)
            )
    best = max(scores, key=scores.__getitem__, default=(0.0,) * fixed.ndim)
    if diagnostics:
        _registration_diag(
            f"phase_candidates ssim={scores} selected={best}", enabled=True
        )
    return np.asarray(best, dtype=np.float32)


def round_to_world_affine_zyx_um(
    tile_position_zyx_um: Sequence[float] | np.ndarray,
    stage_camera_zyx_um: np.ndarray,
    global_refinement_zyx_um: np.ndarray,
    round_transform_zyx_um: np.ndarray,
) -> np.ndarray:
    """Compose the rigid native-round transform on a stage-positioned grid.

    Parameters
    ----------
    tile_position_zyx_um : sequence of float or numpy.ndarray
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
    phase correlation on the overlap to estimate the residual translation.
    Both stages compare phase-normalized and unnormalized shifts, their signs,
    and periodic alternatives by structural similarity. The affine maps fixed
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

    _registration_diag(
        "register_pair_to_fixed_start "
        f"fixed_shape={fixed.shape} "
        f"moving_shape={moving.shape} "
        f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()
    spacing = round_spacing_um(spacing_zyx_um).astype(np.float32)
    fixed_gpu = cp.asarray(fixed, dtype=cp.float32)
    moving_gpu = cp.asarray(moving)
    lateral_shift_px = np.zeros(3, dtype=np.float32)
    lateral_shift_px[1:] = _select_phase_correlation_pull_shift_px(
        fixed_gpu.max(axis=0),
        moving_gpu.max(axis=0).astype(cp.float32, copy=False),
        diagnostics=diagnostics,
    )

    xy_transform = np.eye(4, dtype=np.float32)
    xy_transform[:3, 3] = lateral_shift_px * spacing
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
    overlap = _overlap_slices(fixed.shape, lateral_shift_px)
    residual_pull_shift_px = _select_phase_correlation_pull_shift_px(
        fixed_gpu[overlap],
        moving_gpu[overlap].astype(cp.float32, copy=False),
        diagnostics=diagnostics,
    )
    del fixed_gpu, moving_gpu
    total_shift_px = residual_pull_shift_px + lateral_shift_px

    transform = np.eye(4, dtype=np.float32)
    transform[:3, 3] = total_shift_px * spacing
    _registration_diag(
        "register_pair_to_fixed_done "
        f"xy_pull_shift_px={tuple(float(v) for v in lateral_shift_px)} "
        f"residual_pull_shift_px={tuple(float(v) for v in residual_pull_shift_px)} "
        f"total_pull_shift_px={tuple(float(v) for v in total_shift_px)} "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=diagnostics,
    )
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

    spacing = round_spacing_um(spacing_zyx_um).astype(np.float32)
    origin = np.asarray(reference_origin_zyx_um, dtype=np.float32)
    transform = np.asarray(transform_zyx_um, dtype=np.float32)
    linear_um = transform[:3, :3]
    translation_um = transform[:3, 3]

    matrix_px = (linear_um * spacing[np.newaxis, :]) / spacing[:, np.newaxis]
    offset_px = (linear_um @ origin + translation_um - origin) / spacing

    ref_shape = tuple(reference_shape)
    _registration_diag(
        "warp_array_to_reference_gpu_start "
        f"image_shape={image.shape} "
        f"reference_shape={ref_shape} "
        f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)} "
        f"mode={mode} "
        f"cval={float(cval)} "
        f"order={order} "
        f"gpu_id={gpu_id}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()
    with cp.cuda.Device(gpu_id):
        image_gpu = cp.asarray(image)
        warped_gpu = ndimage.affine_transform(
            image_gpu,
            matrix=cp.asarray(matrix_px),
            offset=cp.asarray(offset_px),
            output_shape=ref_shape,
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
    _registration_diag(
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

    ref_shape = tuple(reference_shape)
    _registration_diag(
        "warp_array_to_reference_with_affine_and_sofima_flow_gpu_start "
        f"image_shape={image.shape} "
        f"reference_shape={ref_shape} "
        f"flow_field_shape={sofima_flow_field_xyz_px.shape} "
        f"mode={mode} "
        f"cval={float(cval)} "
        f"order={order} "
        f"gpu_id={gpu_id} "
        f"z_batch_size={int(z_batch_size)}",
        enabled=diagnostics,
    )
    start_time = timeit.default_timer()

    with cp.cuda.Device(gpu_id):
        spacing = cp.asarray(round_spacing_um(spacing_zyx_um), dtype=cp.float32)
        origin = cp.asarray(reference_origin_zyx_um, dtype=cp.float32)
        transform = cp.asarray(transform_zyx_um, dtype=cp.float32)
        flow_field = cp.asarray(sofima_flow_field_xyz_px, dtype=cp.float32)
        stride_zyx = cp.asarray(flow_field_stride_zyx_px, dtype=cp.float32)
        box_start_xyz = cp.asarray(flow_field_box_start_xyz_px, dtype=cp.float32)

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

    _registration_diag(
        "warp_array_to_reference_with_affine_and_sofima_flow_gpu_done "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=diagnostics,
    )
    return warped
