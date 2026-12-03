"""
Register qi2lab 3D MERFISH data using multiview-stitcher.

This module registers fiducial rounds to the first fiducial round, saves the
unwarped deconvolved readout data and U-FISH predictions, and records the
transforms needed by pixel decoding. If enabled, SOFIMA estimates a residual
deformable field after affine registration. The field is saved as an
``(3, z, y, x)`` XYZ-channel map whose vectors point from round001 reference
pixels toward the affine-initialized moving round; the map origin is the
SOFIMA patch center, not the image corner.

"""

import multiprocessing as mp
import os
import warnings
from collections.abc import Iterator

from ist3d.utils.dataio import time_stamp
from ist3d.utils.ufish import load_ufish_model

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*cupyx\.jit\.rawkernel is experimental.*",
)
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*block stride.*last level.*"
)

import gc
import queue
import timeit
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.sofima_registration import SofimaRegistrationConfig
from ist3d.utils.spacing import round_pixel_size_um, round_spacing_um

_SPAWN_CONTEXT = mp.get_context("spawn")


@dataclass(frozen=True)
class GlobalRegistrationConfig:
    """Configure global multiview-stitcher registration.

    Parameters
    ----------
    registration_binning_zyx : tuple[int, int, int], default (3, 6, 6)
        Integer registration downsampling factors in ZYX order.
    reg_channel_index : int, default 0
        Image channel index used to register tiles.
    post_registration_do_quality_filter : bool, default True
        Remove low-quality pairwise registration links before resolving tile
        transforms.
    reference_view : int, default 0
        Zero-based tile index fixed during groupwise transform resolution.
    transform : str, default 'translation'
        MVS transform family used for groupwise resolution.
    n_parallel_pairwise_regs : int, default 1
        Maximum number of concurrent pairwise tile registrations.
    fusion_workers : int | None, default None
        Number of direct-to-Zarr fusion workers; None uses the available CPU
        count.
    affine_round_decimals : int | None, default 2
        Decimal places retained in stored global transforms; None disables
        rounding.

    Notes
    -----
    MVS transform-key strings are internal identifiers shared by image loading,
    registration, and fusion.
    """

    registration_binning_zyx: tuple[int, int, int] = (3, 6, 6)
    reg_channel_index: int = 0
    post_registration_do_quality_filter: bool = True
    reference_view: int = 0
    transform: str = "translation"
    n_parallel_pairwise_regs: int = 1
    fusion_workers: int | None = None
    affine_round_decimals: int | None = 2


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


def _cleanup_fusion_worker_semaphore(name: str) -> None:
    """Unregister a worker semaphore even if another cleanup already removed it.

    Python 3.12's SemLock cleanup skips unregistering when sem_unlink raises
    FileNotFoundError. That leaves a stale entry in the standard resource
    tracker, producing another missing-semaphore warning at shutdown. Only
    ENOENT is harmless here; other unlink errors must remain visible and tracked.

    Parameters
    ----------
    name : str
        POSIX semaphore name registered by the worker resource tracker.
    """
    from multiprocessing.resource_tracker import unregister
    from multiprocessing.synchronize import sem_unlink

    try:
        sem_unlink(name)
    except FileNotFoundError:
        pass
    unregister(name, "semaphore")


def _configure_loky_fusion_worker() -> None:
    """Disable Loky's RSS recycler and tolerate already-unlinked semaphores.

    Keep this initializer at module scope so Loky can pickle it for workers.
    """
    from joblib.externals.loky import process_executor

    process_executor._USE_PSUTIL = False
    if os.name == "posix":
        from multiprocessing.synchronize import SemLock

        # This initializer runs in the child only. Keep Loky's own tracker and
        # synchronization primitives unchanged; this handles stdlib locks that
        # libraries create inside fusion workers.
        SemLock._cleanup = staticmethod(_cleanup_fusion_worker_semaphore)


def _direct_zarr_fusion_kwargs(
    *,
    misc_utils: Any,
    fusion_workers: int | None = None,
    compression: str = "blosc-zstd",
    compression_level: int = 1,
) -> dict[str, Any]:
    """Build direct-to-Zarr fusion and process-parallelization options.

    Parameters
    ----------
    misc_utils : Any
        Imported ``multiview_stitcher.misc_utils`` module.
    fusion_workers : int or None, default=None
        Number of Loky worker processes. The available CPU count is used when
        omitted.
    compression : str, default="blosc-zstd"
        Lossless output codec : ``blosc-zstd``, ``blosc-lz4``, or ``zstd``.
        Blosc codecs use bitshuffle with the array's element size. The codec
        applies to both full-resolution fusion and the OME-Zarr pyramid.
    compression_level : int, default=1
        Compression effort from 1 through 9. Compression is always enabled.

    Returns
    -------
    dict[str, Any]
        Batch scheduling and compute backend options for multiview-stitcher.

    Raises
    ------
    ValueError
        If the worker count, codec, or compression level is invalid.
    """
    from joblib._parallel_backends import LokyBackend

    if compression not in ("blosc-zstd", "blosc-lz4", "zstd"):
        raise ValueError(
            "Compression must be blosc-zstd, blosc-lz4, or zstd; "
            "uncompressed fusion output is not supported."
        )
    if not 1 <= compression_level <= 9:
        raise ValueError("Compression level must be between 1 and 9.")
    if fusion_workers is None:
        fusion_workers = max(1, os.cpu_count() or 1)
    elif fusion_workers < 1:
        raise ValueError("fusion_workers must be at least 1.")
    fusion_backend = LokyBackend(
        idle_worker_timeout=24 * 60 * 60,
        inner_max_num_threads=1,
        initializer=_configure_loky_fusion_worker,
    )
    return {
        "batch_options": {
            "batch_func": misc_utils.process_batch_using_joblib,
            "n_batch": 4 * fusion_workers,
            "batch_func_kwargs": {
                "n_jobs": fusion_workers,
                "backend": fusion_backend,
            },
        },
        "backend": "numpy",
    }


def _fuse_views_to_scene(
    datastore: qi2labDataStore,
    msims: list[Any],
    *,
    fusion_type: str,
    output_spacing: dict[str, float],
    output_chunksize: dict[str, int] | None,
    batch_options: dict[str, Any],
    compression: str,
    compression_level: int,
    extra_attributes: dict[str, Any] | None = None,
    verbose: bool = False,
    output_stack_properties: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Fuse directly into a Scene because MVS cannot write v0.6 metadata.

    Parameters
    ----------
    datastore : qi2labDataStore
        Datastore receiving the fused image and its NGFF v0.6 metadata.
    msims : list
        Multiscale tile images with stored ``global_registered`` transforms.
    fusion_type : {'fiducial', 'nucleus', 'cell', 'all_channels'}
        Downsampled scalar volume or full-resolution multichannel product.
    output_spacing : dict[str, float]
        Output voxel spacing in micrometers, keyed by spatial axis name.
    output_chunksize : dict[str, int] or None
        Output chunk lengths in pixels by spatial axis; None uses MVS defaults.
    batch_options : dict
        MVS batch function, batch size, and worker scheduling options.
    compression : {'blosc-zstd', 'blosc-lz4', 'zstd'}
        Lossless codec used for fused pixels and pyramid levels.
    compression_level : int
        Compression effort from 1 through 9.
    extra_attributes : dict or None, default None
        Additional NGFF image attributes saved with the fused image.
    verbose : bool, default False
        Show progress while fusing blocks and writing pyramid levels.
    output_stack_properties : dict or None, default None
        Existing world grid (shape, origin and spacing keyed by spatial axes).
        None calculates the union of the input views.
    """
    from multiview_stitcher import fusion, misc_utils, msi_utils, ngff_utils
    from multiview_stitcher import spatial_image_utils as si_utils
    from tqdm import tqdm
    from yaozarrs import DimSpec, v06
    from yaozarrs.write.v06 import prepare_image
    from zarr.codecs import BloscCodec, BytesCodec, ZstdCodec

    global_transform_key = "global_registered"
    sims = [msi_utils.get_sim_from_msim(msim) for msim in msims]
    if fusion_type != "all_channels":
        # MVS adds a time and a channel axis to each single-round fiducial view.
        # Publish the volume in ZYX so it shares the Scene's world axes.
        sims = [sim.squeeze(("t", "c"), drop=True) for sim in sims]
    grid = fusion.process_output_stack_properties(
        sims,
        output_spacing=output_spacing,
        transform_key=global_transform_key,
        output_stack_properties=output_stack_properties,
    )
    spatial_dims = si_utils.get_spatial_dims_from_sim(sims[0])
    nonspatial_dims = si_utils.get_nonspatial_dims_from_sim(sims[0])
    dims = [*nonspatial_dims, *spatial_dims]
    output_chunks = fusion.process_output_chunksize(sims, output_chunksize)
    chunks = tuple([1] * len(nonspatial_dims)) + tuple(
        int(output_chunks[dim]) for dim in spatial_dims
    )
    level_shapes, relative_factors, absolute_factors = msi_utils.calc_resolution_levels(
        grid["shape"]
    )
    shapes = [
        tuple(int(sims[0].sizes[dim]) for dim in nonspatial_dims)
        + tuple(int(level[dim]) for dim in spatial_dims)
        for level in level_shapes
    ]
    spacing = round_spacing_um([grid["spacing"][dim] for dim in spatial_dims])
    origin = np.asarray([grid["origin"][dim] for dim in spatial_dims])
    affine = np.eye(4, dtype=np.float32)
    metadata_grid = grid
    scene_affine = None
    if fusion_type != "all_channels":
        # Keep the pyramid offsets local and map the image origin to world in
        # the Scene. Napari uses the Scene affine for positioning.
        metadata_grid = {**grid, "origin": dict.fromkeys(spatial_dims, 0.0)}
        scene_affine = affine.copy()
        scene_affine[:3, 3] = origin
    transforms, _ = ngff_utils.calc_ngff_coordinate_transformations_and_axes(
        metadata_grid, absolute_factors, nsdims=nonspatial_dims
    )
    multiscale = v06.Multiscale.from_dims(
        [
            DimSpec(
                name=dim,
                size=size,
                unit="micrometer" if dim in spatial_dims else None,
            )
            for dim, size in zip(dims, shapes[0], strict=True)
        ]
    )
    intrinsic_name = multiscale.intrinsic_coordinate_system.name
    datasets = [
        v06.Dataset(
            path=str(level),
            coordinateTransformations=[
                v06.SequenceTransformation(
                    input=v06.CoordinateSystemRef(path=str(level)),
                    output=v06.CoordinateSystemRef(name=intrinsic_name),
                    transformations=[
                        v06.ScaleTransformation(scale=transforms[level][0]["scale"]),
                        v06.TranslationTransformation(
                            translation=transforms[level][1]["translation"]
                        ),
                    ],
                )
            ],
        )
        for level in range(len(shapes))
    ]
    image = v06.Image(
        multiscales=[multiscale.model_copy(update={"datasets": datasets})]
    )
    output_zarr_path, revision, expected_revision = (
        datastore.prepare_global_fused_image(fusion_type)
    )
    dtype = np.dtype(sims[0].dtype)
    if compression == "zstd":
        codec = ZstdCodec(level=compression_level)
    else:
        codec = BloscCodec(
            cname=compression.removeprefix("blosc-"),
            clevel=compression_level,
            shuffle="bitshuffle",
            typesize=dtype.itemsize,
        )
    creation_kwargs = {
        "zarr_format": 3,
        "codecs": [BytesCodec(), codec],
        "dimension_names": dims,
    }
    previous_level: Any = None

    def write_mvs_level(
        path: Path,
        shape: tuple[int, ...],
        dtype: Any,
        chunks: tuple[int, ...],
        *,
        shards: tuple[int, ...] | None,
        overwrite: bool,
        compression: str,
        dimension_names: list[str] | None,
    ) -> Any:
        """Let MVS write pixels while yaozarrs creates v0.6 metadata.

        Parameters
        ----------
        path : pathlib.Path
            Destination array path for this pyramid level.
        shape : tuple of int
            Level shape supplied by the yaozarrs writer interface.
        dtype : Any
            Array dtype supplied by the writer interface.
        chunks : tuple of int
            Chunk shape supplied by the writer interface.
        shards : tuple of int or None
            Sharding is unsupported for MVS fusion output and must be None.
        overwrite : bool
            Whether MVS may overwrite the destination array.
        compression : str
            Compression name supplied by the writer interface; MVS uses the
            codecs prepared for the fusion.
        dimension_names : list of str or None
            Axis names supplied by the writer interface; MVS uses the fusion
            dimensions prepared above.
        """
        nonlocal previous_level
        if shards is not None:
            raise ValueError("MVS fusion output must not be sharded.")
        level = int(path.name)
        if level == 0:
            # The high-level MVS writer reconstructs a TCZYX return value.
            # Its block writer can write directly with the requested axes.
            block_fusion = fusion.prepare_block_fusion(
                str(path),
                fuse_kwargs={
                    "images": sims,
                    "transform_key": global_transform_key,
                    "output_stack_properties": grid,
                    "output_chunksize": output_chunks,
                    "backend": "numpy",
                },
                zarr_array_creation_kwargs=creation_kwargs,
                overwrite=overwrite,
                verbose=verbose,
            )
            n_batch = batch_options["n_batch"]
            for batch in tqdm(
                misc_utils.ndindex_batches(block_fusion["nblocks"], n_batch),
                total=(int(np.prod(block_fusion["nblocks"])) + n_batch - 1) // n_batch,
                desc="Fusing",
                disable=not verbose,
            ):
                batch_options["batch_func"](
                    block_fusion["func"], batch, **batch_options["batch_func_kwargs"]
                )
        previous_level = ngff_utils.write_and_return_downsampled_sim(
            previous_level,
            dims=dims,
            output_zarr_array_url=str(path),
            chunksizes=list(chunks),
            downscale_factors_per_spatial_dim=relative_factors[level],
            overwrite=overwrite,
            zarr_array_creation_kwargs=creation_kwargs,
            res_level=level,
            show_progressbar=verbose,
            **batch_options,
        )
        return previous_level

    prepare_image(
        output_zarr_path,
        image,
        [(shape, dtype) for shape in shapes],
        chunks=chunks,
        writer=write_mvs_level,
        compression=compression,
        extra_attributes={
            **(extra_attributes or {}),
            "affine_zyx_um": affine.tolist(),
            "origin_zyx_um": origin.astype(np.float32).tolist(),
            "spacing_zyx_um": spacing.tolist(),
        },
    )
    datastore.publish_global_fused_image(
        fusion_type, image, revision, expected_revision, scene_affine=scene_affine
    )
    return output_zarr_path, {
        "affine_zyx_um": affine.tolist(),
        "origin_zyx_um": origin.astype(np.float32).tolist(),
        "spacing_zyx_um": spacing.tolist(),
    }


def _restrict_worker_to_assigned_gpu(gpu_id: int) -> int:
    """Expose one physical GPU to the worker and return its local index, 0.

    Parameters
    ----------
    gpu_id : int
        Physical GPU index assigned by the parent process.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    return 0


def _resolve_psf(psfs: Any, psf_idx: int) -> np.ndarray:
    """Return a float32 channel PSF from a stacked array or ragged list.

    Parameters
    ----------
    psfs : Any
        PSF container. This may be a list of arrays or a stacked numpy-like
        array whose first axis indexes channels.
    psf_idx : int
        Channel PSF index to return.
    """
    if isinstance(psfs, list):
        if psf_idx < 0 or psf_idx >= len(psfs):
            raise IndexError(f"PSF index {psf_idx} out of range for {len(psfs)} PSFs.")
        return np.asarray(psfs[psf_idx], dtype=np.float32)

    psf_array = np.asarray(psfs)
    if psf_array.ndim < 3:
        raise ValueError(f"Invalid PSF array shape: {psf_array.shape}")
    if psf_idx < 0 or psf_idx >= psf_array.shape[0]:
        raise IndexError(
            f"PSF index {psf_idx} out of range for shape {psf_array.shape}."
        )
    return np.asarray(psf_array[psf_idx], dtype=np.float32)


def _release_worker_gpu_memory(cp: Any) -> None:
    """Synchronize the worker and release cached CuPy and Torch allocations.

    Parameters
    ----------
    cp : Any
        Imported CuPy module for the worker process.
    """
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    try:
        cp.fft.config.get_plan_cache().clear()
    except Exception:
        pass
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def _run_chunked_rlgc_remembering_crop(
    dr: Any,
    chunked_rlgc: Any,
    image: np.ndarray,
    psf: np.ndarray,
    gpu_id: int,
    release_memory: bool = False,
) -> np.ndarray:
    """Deconvolve and cache a smaller lateral crop after GPU memory fallback.

    The successful crop is reused for subsequent images in this worker.
    ``release_memory`` asks RLGC to release CuPy memory pools before returning.

    Parameters
    ----------
    dr : DataRegistration
        Registration workflow whose successful lateral crop size is cached.
    chunked_rlgc : Any
        RLGC callable. It must accept ``on_successful_crop_yx``.
    image : np.ndarray
        Native image to deconvolve in ZYX order.
    psf : np.ndarray
        Channel point-spread function in ZYX order.
    gpu_id : int
        CUDA device index.
    release_memory : bool, default=False
        If True, ask RLGC to release its CuPy memory pools before returning.
    """
    image_arr = np.asarray(image)
    if image_arr.ndim == 2:
        image_max_yx = max(image_arr.shape)
    else:
        image_max_yx = max(image_arr.shape[-2:])

    def _remember_successful_crop(successful_crop_yx: int) -> None:
        """Cache a smaller lateral crop after GPU memory fallback.

        Parameters
        ----------
        successful_crop_yx : int
            Lateral crop size that completed without GPU memory fallback.
        """
        previous_crop_yx = int(dr._crop_yx_decon)
        requested_crop_yx = min(previous_crop_yx, int(image_max_yx))
        if int(successful_crop_yx) >= requested_crop_yx:
            return

        dr._crop_yx_decon = int(successful_crop_yx)
        if dr._verbose >= 1:
            print(
                time_stamp(),
                "RLGC reduced crop_yx after GPU memory fallback: "
                f"{previous_crop_yx} -> {successful_crop_yx}.",
            )

    try:
        import cupy as cp

        _release_worker_gpu_memory(cp)
    except Exception:
        pass

    return chunked_rlgc(
        image=image,
        psf=psf,
        gpu_id=gpu_id,
        crop_yx=dr._crop_yx_decon,
        release_memory=release_memory,
        on_successful_crop_yx=_remember_successful_crop,
    )


def _load_deconvolve_fiducial_round(
    dr,  # noqa: ANN001
    round_id: str,
    gpu_id: int,
    chunked_rlgc: Any,
) -> np.ndarray:
    """Load one corrected fiducial and optionally save its deconvolution.

    Return the native-frame image as uint16 in ZYX order.

    Parameters
    ----------
    dr : DataRegistration
        Registration object containing datastore and deconvolution settings.
    round_id : str
        Fiducial round identifier to load.
    gpu_id : int
        CUDA device index used for RLGC.
    chunked_rlgc : Any
        RLGC function imported in the process using this helper.
    """
    if (
        dr._decon_fiducial
        and not dr._overwrite_outputs
        and dr._has_valid_deconvolved_fiducial_image(round_id=round_id)
    ):
        decon = dr._datastore.load_local_deconvolved_fiducial_image(
            tile=dr._tile_id, round=round_id, return_future=False
        )
        if decon is not None:
            _registration_diag(
                f"fiducial_decon_reuse tile={dr._tile_id} round={round_id}",
                enabled=dr._registration_diagnostics,
            )
            return decon

    raw = dr._datastore.load_local_corrected_image(
        tile=dr._tile_id, round=round_id, return_future=False
    )
    _registration_diag(
        "fiducial_decon_start "
        f"tile={dr._tile_id} round={round_id} "
        f"raw_shape={tuple(int(v) for v in raw.shape)}",
        enabled=dr._registration_diagnostics,
    )
    start_time = timeit.default_timer()
    if dr._decon_fiducial:
        metadata = dr._datastore.load_image_metadata(
            dr._datastore.local_image_path(
                dr._tile_id, "corrected_data", round=round_id
            )
        )
        decon = _run_chunked_rlgc_remembering_crop(
            dr=dr,
            chunked_rlgc=chunked_rlgc,
            image=raw,
            psf=_resolve_psf(dr._psfs, metadata["psf_idx"]),
            gpu_id=gpu_id,
            release_memory=True,
        )
        decon = decon.clip(0, 2**16 - 1).astype(np.uint16)
        dr._datastore.save_local_deconvolved_fiducial_image(
            decon,
            tile=dr._tile_id,
            round=round_id,
        )
    else:
        decon = raw.copy().astype(np.uint16)
    _registration_diag(
        "fiducial_decon_done "
        f"tile={dr._tile_id} round={round_id} "
        f"input_shape={tuple(int(v) for v in raw.shape)} "
        f"output_shape={tuple(int(v) for v in decon.shape)} "
        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
        enabled=dr._registration_diagnostics,
    )
    del raw
    gc.collect()
    return decon


def _process_fiducial_rounds_on_gpu(
    dr,  # noqa: ANN001
    round_list: list,
    reference_image: np.ndarray,
    gpu_id: int,
    result_queue: Any,
) -> None:
    """Register fiducials and save round-to-reference affine transforms.

    ``reference_image`` is the first-round fiducial in ZYX order. Bind the
    worker to physical ``gpu_id``, optionally deconvolve each round, and report
    ``("result", round_id, crop_yx)``
    or a formatted ``"error"`` through ``result_queue``.

    Parameters
    ----------
    dr : DataRegistration
        Registration object pickled into the worker process. The worker uses its
        datastore, PSF list, deconvolution settings, and current tile id.
    round_list : list
        Moving fiducial round identifiers assigned to this worker.
    reference_image : numpy.ndarray
        First-round fiducial in ZYX order, deconvolved when enabled.
    gpu_id : int
        Physical CUDA device index assigned to this worker.
    result_queue : multiprocessing.Queue
        Queue used to send ``("result", round_id, crop_yx)`` messages back to
        the parent. On failure the worker sends an ``"error"`` message
        containing the formatted traceback.
    """
    assigned_gpu_id = int(gpu_id)
    local_gpu_id = _restrict_worker_to_assigned_gpu(assigned_gpu_id)

    import cupy as cp
    import torch

    try:
        torch.cuda.set_device(local_gpu_id)
        cp.cuda.Device(local_gpu_id).use()

        from ist3d.utils.multiview_registration import (
            register_pair_to_fixed,
        )
        from ist3d.utils.rlgc import chunked_rlgc, clear_rlgc_caches

        spacing_zyx_um = dr._datastore.voxel_size_zyx_um
        reference_float = reference_image.astype(np.float32, copy=False)
        with dr._datastore.batch_updates():
            for round_id in round_list:
                decon = _load_deconvolve_fiducial_round(
                    dr=dr,
                    round_id=round_id,
                    gpu_id=local_gpu_id,
                    chunked_rlgc=chunked_rlgc,
                )
                clear_rlgc_caches(clear_memory_pool=True)
                _release_worker_gpu_memory(cp)

                _registration_diag(
                    "fiducial_phase_registration_start "
                    f"tile={dr._tile_id} round={round_id} "
                    f"fixed_shape={tuple(int(v) for v in reference_image.shape)} "
                    f"moving_shape={tuple(int(v) for v in decon.shape)} "
                    f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)}",
                    enabled=dr._registration_diagnostics,
                )
                start_time = timeit.default_timer()
                local_transform_zyx_um = register_pair_to_fixed(
                    reference_float,
                    decon.astype(np.float32, copy=False),
                    spacing_zyx_um=spacing_zyx_um,
                    diagnostics=dr._registration_diagnostics,
                )
                clear_rlgc_caches(clear_memory_pool=True)
                _release_worker_gpu_memory(cp)
                dr._datastore.save_local_round_transform_zyx_um(
                    transform_zyx_um=local_transform_zyx_um,
                    tile=dr._tile_id,
                    round=round_id,
                )
                _registration_diag(
                    "fiducial_phase_registration_done "
                    f"tile={dr._tile_id} round={round_id} "
                    f"elapsed_s={timeit.default_timer() - start_time:.2f}",
                    enabled=dr._registration_diagnostics,
                )

                if dr._verbose >= 1:
                    print(
                        time_stamp(),
                        f"Finished fiducial tile id: {dr._tile_id}; round id: {round_id}.",
                    )
                result_queue.put(("result", round_id, int(dr._crop_yx_decon)))
                del decon
                clear_rlgc_caches(clear_memory_pool=True)
                _release_worker_gpu_memory(cp)

        clear_rlgc_caches(clear_memory_pool=True)
        _release_worker_gpu_memory(cp)
    except Exception:
        result_queue.put(("error", None, traceback.format_exc()))
        raise


def _process_sofima_rounds_on_gpu(
    dr,  # noqa: ANN001
    round_list: list,
    gpu_id: int,
    result_queue: Any,
) -> None:
    """Estimate and save SOFIMA residuals in a worker bound to physical gpu_id.

    Report completion or a formatted traceback through ``result_queue``.

    Parameters
    ----------
    dr : DataRegistration
        Registration object pickled into the worker process.
    round_list : list
        Moving fiducial round identifiers assigned to this worker.
    gpu_id : int
        Physical GPU index assigned by the parent process.
    result_queue : multiprocessing.Queue
        Queue used to send completion or error messages to the parent.
    """
    local_gpu_id = _restrict_worker_to_assigned_gpu(int(gpu_id))

    import cupy as cp

    try:
        cp.cuda.Device(local_gpu_id).use()

        from ist3d.utils.multiview_registration import (
            warp_array_to_reference_gpu,
        )
        from ist3d.utils.rlgc import clear_rlgc_caches
        from ist3d.utils.sofima_registration import (
            estimate_sofima_flow_field_xyz_px,
        )

        spacing_zyx_um = dr._datastore.voxel_size_zyx_um
        reference_round_id = dr._round_ids[0]
        load_fiducial = (
            dr._datastore.load_local_fiducial_image
            if dr._decon_fiducial
            else dr._datastore.load_local_corrected_image
        )
        fixed = load_fiducial(
            tile=dr._tile_id,
            round=reference_round_id,
            return_future=False,
        )
        if fixed is None:
            raise RuntimeError(
                f"Missing reference fiducial for tile={dr._tile_id} "
                f"round={reference_round_id}."
            )
        fixed = fixed.astype(np.float32, copy=False)

        with dr._datastore.batch_updates():
            for round_id in round_list:
                moving = load_fiducial(
                    tile=dr._tile_id,
                    round=round_id,
                    return_future=False,
                )
                if moving is None:
                    raise RuntimeError(
                        f"Missing moving fiducial for tile={dr._tile_id} round={round_id}."
                    )
                transform_zyx_um = dr._datastore.load_local_round_transform_zyx_um(
                    tile=dr._tile_id,
                    round=round_id,
                )
                if transform_zyx_um is None:
                    raise RuntimeError(
                        f"Missing local affine transform for tile={dr._tile_id} "
                        f"round={round_id}."
                    )

                _release_worker_gpu_memory(cp)
                warp_start_time = timeit.default_timer()
                warped = warp_array_to_reference_gpu(
                    moving,
                    transform_zyx_um=transform_zyx_um,
                    spacing_zyx_um=spacing_zyx_um,
                    reference_shape=fixed.shape,
                    gpu_id=local_gpu_id,
                    diagnostics=dr._registration_diagnostics,
                )
                _registration_diag(
                    "fiducial_affine_warp "
                    f"tile={dr._tile_id} round={round_id} "
                    f"shape={tuple(int(v) for v in moving.shape)} "
                    f"elapsed_s={timeit.default_timer() - warp_start_time:.2f}",
                    enabled=dr._registration_diagnostics,
                )
                clear_rlgc_caches(clear_memory_pool=True)
                _release_worker_gpu_memory(cp)

                sofima_start_time = timeit.default_timer()
                sofima_flow_field, metadata = estimate_sofima_flow_field_xyz_px(
                    fixed,
                    warped.astype(np.float32, copy=False),
                    config=dr._sofima_config,
                )
                dr._datastore.save_local_sofima_flow_field(
                    sofima_flow_field,
                    tile=dr._tile_id,
                    round=round_id,
                    reference_round=reference_round_id,
                    map_stride_zyx_px=metadata["map_stride_zyx_px"],
                    map_box_start_xyz_px=metadata["map_box_start_xyz_px"],
                    map_box_size_xyz_px=metadata["map_box_size_xyz_px"],
                    reference_shape_zyx_px=fixed.shape,
                    moving_shape_zyx_px=warped.shape,
                    sofima_status=metadata.get("status", "ok"),
                    valid_flow_vectors=metadata.get("valid_flow_vectors"),
                )
                _registration_diag(
                    "fiducial_sofima_done "
                    f"tile={dr._tile_id} round={round_id} "
                    f"status={metadata.get('status', 'ok')} "
                    f"valid_flow_vectors={metadata.get('valid_flow_vectors')} "
                    f"elapsed_s={timeit.default_timer() - sofima_start_time:.2f}",
                    enabled=dr._registration_diagnostics,
                )
                result_queue.put(("result", round_id, None))
                del moving, warped, sofima_flow_field
                clear_rlgc_caches(clear_memory_pool=True)
                _release_worker_gpu_memory(cp)

            del fixed
        clear_rlgc_caches(clear_memory_pool=True)
        _release_worker_gpu_memory(cp)
    except Exception:
        result_queue.put(("error", None, traceback.format_exc()))
        raise


def _read_fiducial_sim(
    array: Any,
    scale: dict[str, float],
    translation: dict[str, float],
    affine_zyx_px: Any,
    transform_key: str,
) -> Any:
    """Attach datastore coordinates to MVS's Zarr-backed SpatialImage.

    MVS singleton-axis expansion needs an unlabeled Zarr v3 handle. Remove
    labels from the handle only; retain the stored axis order in ``dims``.

    Parameters
    ----------
    array : zarr.Array
        Datastore-provided Zarr handle for MVS direct access.
    scale : dict[str, float]
        Physical pixel spacing by spatial dimension.
    translation : dict[str, float]
        Stage-derived physical origin by spatial dimension.
    affine_zyx_px : Any
        Camera-to-stage affine transform loaded from datastore metadata.
    transform_key : str
        Transform key used for stage metadata in the returned SpatialImage.
    """
    import zarr
    from multiview_stitcher import spatial_image_utils as si_utils

    metadata = array.metadata.to_dict()
    dims = tuple(metadata["dimension_names"])
    if metadata.get("zarr_format") == 3 and "dimension_names" in metadata:
        metadata.pop("dimension_names")
        array = zarr.Array(
            zarr.AsyncArray(metadata=metadata, store_path=array.store_path)
        )
    return si_utils.get_sim_from_array(
        array,
        dims=dims,
        scale={axis: round_pixel_size_um(value) for axis, value in scale.items()},
        translation=translation,
        affine=affine_zyx_px,
        transform_key=transform_key,
        c_coords=None,
        t_coords=None,
    )


def _iter_zarr_max_projection_tiles(
    array: Any,
    *,
    dims: tuple[str, ...],
    tile_shape_yx: tuple[int, int] = (1024, 1024),
) -> Iterator[np.ndarray]:
    """
    Yield padded tiles from a streaming Z maximum projection.

    Parameters
    ----------
    array : Any
        Open TensorStore array containing Z, Y, and X dimensions. Any additional
        dimensions must be singleton.
    dims : tuple of str
        Axis names from the image's NGFF model.
    tile_shape_yx : tuple[int, int], default=(1024, 1024)
        Output tile height and width.

    Yields
    ------
    numpy.ndarray
        One YX projection tile. Tiles at the image boundary are zero-padded to
        ``tile_shape_yx``.

    Raises
    ------
    ValueError
        If required spatial axes are missing, a non-spatial axis is not
        singleton, or the Z axis is empty.
    """
    if not {"z", "y", "x"}.issubset(dims):
        raise ValueError(f"Expected z, y, and x axes in fused Zarr array; got {dims}.")

    axis = {dim: dims.index(dim) for dim in dims}
    for dim in dims:
        if dim not in {"z", "y", "x"} and int(array.shape[axis[dim]]) != 1:
            raise ValueError(
                "Fused max projection requires singleton non-spatial axes; "
                f"axis {dim!r} has size {array.shape[axis[dim]]}."
            )

    z_size = int(array.shape[axis["z"]])
    y_size = int(array.shape[axis["y"]])
    x_size = int(array.shape[axis["x"]])
    z_chunk = max(1, int(array.chunk_layout.read_chunk.shape[axis["z"]]))
    dtype = np.dtype(array.dtype.numpy_dtype)
    tile_y, tile_x = (int(tile_shape_yx[0]), int(tile_shape_yx[1]))
    spatial_order = [dim for dim in dims if dim in {"z", "y", "x"}]
    transpose_order = tuple(spatial_order.index(dim) for dim in ("z", "y", "x"))

    for y_start in range(0, y_size, tile_y):
        y_stop = min(y_start + tile_y, y_size)
        for x_start in range(0, x_size, tile_x):
            x_stop = min(x_start + tile_x, x_size)
            projection = None
            for z_start in range(0, z_size, z_chunk):
                z_stop = min(z_start + z_chunk, z_size)
                selection: list[int | slice] = [0] * array.ndim
                selection[axis["z"]] = slice(z_start, z_stop)
                selection[axis["y"]] = slice(y_start, y_stop)
                selection[axis["x"]] = slice(x_start, x_stop)
                block = array[tuple(selection)].read().result()
                block = np.transpose(block, transpose_order)
                block_projection = np.max(block, axis=0)
                if projection is None:
                    projection = np.array(block_projection, copy=True)
                else:
                    np.maximum(projection, block_projection, out=projection)

            if projection is None:
                raise ValueError(
                    "Cannot project a fused Zarr array with an empty z axis."
                )
            padded_tile = np.zeros((tile_y, tile_x), dtype=dtype)
            padded_tile[: y_stop - y_start, : x_stop - x_start] = projection
            yield padded_tile


def _write_zarr_max_projection_tiff(
    *,
    array: Any,
    dims: tuple[str, ...],
    filename_path: Path,
    spacing_zyx_um: np.ndarray,
    tile_shape_yx: tuple[int, int] = (1024, 1024),
) -> None:
    """Write a tiled OME-TIFF Z projection without materializing the mosaic.

    Parameters
    ----------
    array : Any
        Open fused TensorStore array.
    dims : tuple of str
        Axis names from the image's NGFF model.
    filename_path : pathlib.Path
        Destination OME-TIFF path.
    spacing_zyx_um : numpy.ndarray
        Physical voxel spacing in micrometers and Z, Y, X order.
    tile_shape_yx : tuple[int, int], default=(1024, 1024)
        TIFF tile height and width.
    """
    from tifffile import TiffWriter

    axis = {dim: dims.index(dim) for dim in dims}
    shape_yx = (int(array.shape[axis["y"]]), int(array.shape[axis["x"]]))
    dtype = np.dtype(array.dtype.numpy_dtype)
    with TiffWriter(filename_path, bigtiff=True) as tif:
        tif.write(
            data=_iter_zarr_max_projection_tiles(
                array,
                dims=dims,
                tile_shape_yx=tile_shape_yx,
            ),
            shape=shape_yx,
            dtype=dtype,
            tile=tile_shape_yx,
            resolution=(
                1e4 / round_pixel_size_um(spacing_zyx_um[2]),
                1e4 / round_pixel_size_um(spacing_zyx_um[1]),
            ),
            compression="zlib",
            compressionargs={"level": 8},
            predictor=True,
            photometric="minisblack",
            resolutionunit="CENTIMETER",
            metadata={
                "axes": "YX",
                "SignificantBits": int(dtype.itemsize * 8),
                "PhysicalSizeX": round_pixel_size_um(spacing_zyx_um[2]),
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": round_pixel_size_um(spacing_zyx_um[1]),
                "PhysicalSizeYUnit": "µm",
            },
        )


def max_projection_from_fused_array(array: Any) -> np.ndarray:
    """Return a YX max projection from a lazy fused ZYX volume.

    Parameters
    ----------
    array : tensorstore.TensorStore
        Native fused image with labeled spatial axes.
    """
    dims = tuple(array.domain.labels)
    y_size, x_size = (int(array.shape[dims.index(axis)]) for axis in "yx")
    projection = np.empty((y_size, x_size), dtype=array.dtype.numpy_dtype)
    tile_size = 1024
    tiles_x = (x_size + tile_size - 1) // tile_size
    for index, tile in enumerate(_iter_zarr_max_projection_tiles(array, dims=dims)):
        y, x = divmod(index, tiles_x)
        y_start, x_start = y * tile_size, x * tile_size
        y_end, x_end = (
            min(y_start + tile_size, y_size),
            min(x_start + tile_size, x_size),
        )
        projection[y_start:y_end, x_start:x_end] = tile[
            : y_end - y_start, : x_end - x_start
        ]
    return projection


def _apply_bits_on_gpu(
    dr: "DataRegistration",
    bit_list: list,
    gpu_id: int = 0,
    auxiliary_channels: Sequence[tuple[int, int]] = (),
) -> bool:
    """Process readout bits and optional nonbarcoded channels on one GPU.

    Bind the worker to physical ``gpu_id`` and optionally deconvolve readouts.
    Return True after all assigned bits have been processed.

    Parameters
    ----------
    dr : DataRegistration
        DataRegistration instance pickled into this process.
    bit_list : list
        Bit identifiers to process on this GPU.
    gpu_id : int
        Physical CUDA device index assigned to this worker.
    auxiliary_channels : sequence of tuple of int, default ()
        Nonbarcoded round/channel pairs assigned to this worker.
    """
    local_gpu_id = _restrict_worker_to_assigned_gpu(gpu_id)

    import cupy as cp
    import torch

    torch.cuda.set_device(local_gpu_id)
    cp.cuda.Device(local_gpu_id).use()

    import os

    os.environ["ORT_LOG_SEVERITY_LEVEL"] = "3"
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    from ufish.api import UFish

    from ist3d.utils.rlgc import chunked_rlgc, clear_rlgc_caches

    spacing_zyx_um = dr._datastore.voxel_size_zyx_um
    with dr._datastore.batch_updates():
        for bit_id in bit_list:
            r_idx = (
                dr._datastore.load_local_round_linker(tile=dr._tile_id, bit=bit_id) - 1
            )
            decon_on_disk = dr._has_valid_deconvolved_readout_image(bit_id=bit_id)
            feature_predictor_on_disk = dr._has_valid_feature_predictor_outputs(
                bit_id=bit_id
            )

            if (
                (decon_on_disk or not dr._decon_readout)
                and feature_predictor_on_disk
                and not dr._overwrite_outputs
            ):
                continue

            if (
                (dr._decon_readout and not decon_on_disk)
                or (not feature_predictor_on_disk)
                or dr._overwrite_outputs
            ):
                # load data
                corrected_image = dr._datastore.load_local_corrected_image(
                    tile=dr._tile_id, bit=bit_id, return_future=False
                )
                _registration_diag(
                    "bit_start "
                    f"tile={dr._tile_id} bit={bit_id} linked_round={dr._round_ids[r_idx]} "
                    f"raw_shape={tuple(int(v) for v in corrected_image.shape)} "
                    f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)}",
                    enabled=dr._registration_diagnostics,
                )

                # deconvolution
                if dr._decon_readout and decon_on_disk and not dr._overwrite_outputs:
                    predictor_input_image = (
                        dr._datastore.load_local_deconvolved_readout_image(
                            tile=dr._tile_id, bit=bit_id, return_future=False
                        )
                    )
                elif dr._decon_readout:
                    start_time = timeit.default_timer()
                    metadata = dr._datastore.load_image_metadata(
                        dr._datastore.local_image_path(
                            dr._tile_id, "corrected_data", bit=bit_id
                        )
                    )
                    predictor_input_image = _run_chunked_rlgc_remembering_crop(
                        dr=dr,
                        chunked_rlgc=chunked_rlgc,
                        image=corrected_image,
                        psf=_resolve_psf(dr._psfs, metadata["psf_idx"]),
                        gpu_id=local_gpu_id,
                        release_memory=True,
                    )
                    predictor_input_image = predictor_input_image.clip(
                        0, 2**16 - 1
                    ).astype(np.uint16)
                    _registration_diag(
                        "bit_decon "
                        f"tile={dr._tile_id} bit={bit_id} "
                        f"input_shape={tuple(int(v) for v in corrected_image.shape)} "
                        f"output_shape={tuple(int(v) for v in predictor_input_image.shape)} "
                        f"elapsed_s={timeit.default_timer() - start_time:.2f}",
                        enabled=dr._registration_diagnostics,
                    )
                    dr._datastore.save_local_deconvolved_readout_image(
                        predictor_input_image,
                        tile=dr._tile_id,
                        bit=bit_id,
                    )
                else:
                    predictor_input_image = corrected_image

                ufish = UFish(device=f"cuda:{local_gpu_id}")
                load_ufish_model(ufish, dr._ufish_model)
                start_time = timeit.default_timer()
                feature_predictor_loc, feature_predictor_data = ufish.predict(
                    predictor_input_image, axes="zyx", blend_3d=False, batch_size=1
                )
                _registration_diag(
                    "bit_ufish "
                    f"tile={dr._tile_id} bit={bit_id} "
                    f"image_shape={tuple(int(v) for v in predictor_input_image.shape)} "
                    f"spots={len(feature_predictor_loc)} "
                    f"elapsed_s={timeit.default_timer() - start_time:.2f}",
                    enabled=dr._registration_diagnostics,
                )
                feature_predictor_loc = feature_predictor_loc.rename(
                    columns={"axis-0": "z", "axis-1": "y", "axis-2": "x"}
                )
                del ufish
                torch.cuda.empty_cache()
                gc.collect()

                _registration_diag(
                    "bit_feature_predictor_done "
                    f"tile={dr._tile_id} bit={bit_id} "
                    f"round={dr._round_ids[r_idx]} "
                    f"image_shape={tuple(int(v) for v in predictor_input_image.shape)} "
                    f"feature_shape={tuple(int(v) for v in feature_predictor_data.shape)} "
                    f"spots={len(feature_predictor_loc)}",
                    enabled=dr._registration_diagnostics,
                )

                # feature_predictor ROI sums
                roi_z, roi_y, roi_x = 7, 5, 5

                def sum_pixels_in_roi(row, image, roi_dims):  # noqa
                    """Sum image intensities in the clipped ZYX ROI centered on a spot.

                    Parameters
                    ----------
                    row : pandas.Series
                        Feature predictor spot row containing ``z``, ``y``, and
                        ``x`` coordinates.
                    image : numpy.ndarray
                        ZYX image from which to sample intensities.
                    roi_dims : tuple[int, int, int]
                        ROI shape in ZYX pixels.
                    """
                    z, y, x = row["z"], row["y"], row["x"]
                    rz, ry, rx = roi_dims
                    zmin = max(0, z - rz // 2)
                    ymin = max(0, y - ry // 2)
                    xmin = max(0, x - rx // 2)
                    zmax = min(image.shape[0], z - rz // 2 + rz)
                    ymax = min(image.shape[1], y - ry // 2 + ry)
                    xmax = min(image.shape[2], x - rx // 2 + rx)
                    roi = image[
                        int(zmin) : int(zmax),
                        int(ymin) : int(ymax),
                        int(xmin) : int(xmax),
                    ]
                    return np.sum(roi)

                feature_predictor_loc["sum_prob_pixels"] = feature_predictor_loc.apply(
                    sum_pixels_in_roi,
                    axis=1,
                    image=feature_predictor_data,
                    roi_dims=(roi_z, roi_y, roi_x),
                )
                feature_predictor_loc["sum_decon_pixels"] = feature_predictor_loc.apply(
                    sum_pixels_in_roi,
                    axis=1,
                    image=predictor_input_image,
                    roi_dims=(roi_z, roi_y, roi_x),
                )

                feature_predictor_loc["tile_idx"] = dr._tile_ids.index(dr._tile_id)
                feature_predictor_loc["bit_idx"] = dr._bit_ids.index(bit_id) + 1
                feature_predictor_loc["tile_z_px"] = feature_predictor_loc["z"]
                feature_predictor_loc["tile_y_px"] = feature_predictor_loc["y"]
                feature_predictor_loc["tile_x_px"] = feature_predictor_loc["x"]

                # save results
                dr._datastore.save_local_feature_predictor_image(
                    feature_predictor_data,
                    tile=dr._tile_id,
                    bit=bit_id,
                    source_image="decon_data"
                    if dr._decon_readout
                    else "corrected_data",
                )
                dr._datastore.save_local_feature_predictor_spots(
                    feature_predictor_loc, tile=dr._tile_id, bit=bit_id
                )
                if dr._verbose >= 1:
                    print(
                        time_stamp(),
                        f"Finished readout tile id: {dr._tile_id}; bit id: {bit_id}.",
                    )

                del predictor_input_image, feature_predictor_data, feature_predictor_loc
                gc.collect()

        if dr._decon_readout:
            for round_idx, channel in auxiliary_channels:
                if (
                    not dr._overwrite_outputs
                    and dr._datastore.auxiliary_deconvolution_is_current(
                        dr._tile_id, round_idx, channel
                    )
                ):
                    continue
                image = dr._datastore.load_local_auxiliary_image(
                    dr._tile_id, round_idx, channel, return_future=False
                )
                if image is None:
                    raise FileNotFoundError("Corrected auxiliary channel is missing.")
                metadata = dr._datastore.load_image_metadata(
                    dr._datastore.local_auxiliary_image_path(
                        dr._tile_id, round_idx, channel
                    )
                )
                decon = _run_chunked_rlgc_remembering_crop(
                    dr=dr,
                    chunked_rlgc=chunked_rlgc,
                    image=image,
                    psf=_resolve_psf(dr._psfs, metadata["psf_idx"]),
                    gpu_id=local_gpu_id,
                    release_memory=True,
                )
                dr._datastore.save_local_deconvolved_auxiliary_image(
                    decon.clip(0, 2**16 - 1).astype(np.uint16),
                    dr._tile_id,
                    round_idx,
                    channel,
                )
                del image, decon
                if dr._verbose >= 1:
                    print(
                        time_stamp(),
                        f"Finished auxiliary tile={dr._tile_id}, round={round_idx}, channel={channel}.",
                    )

    try:
        clear_rlgc_caches(clear_memory_pool=False)
        cp.cuda.Stream.null.synchronize()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass

    return True


class DataRegistration:
    """Register 2D or 3D MERFISH data across rounds.

    Parameters
    ----------
    datastore : qi2labDataStore
        Datastore containing corrected images, PSFs, metadata, and outputs.
    decon_fiducial : bool, default True
        Deconvolve fiducial images before registration. If False, use the
        corrected fiducial images directly.
    decon_readout : bool, default False
        Deconvolve readout images before U-FISH feature prediction; registration
        is applied when the images are loaded for decoding.
    overwrite_outputs : bool, default False
        Overwrite existing local transforms and preprocessing outputs.
    perform_deformable_registration : bool, default True
        Estimate and save a residual SOFIMA deformable flow field after affine
        fiducial registration. The field has X, Y, Z channels, Z, Y, X
        spatial axes, and a patch-centered map origin. Decoding composes it
        with affine and chromatic transforms.
    num_gpus : int, default 1
        Number of GPUs to use for registration.
    crop_yx_decon : int, default 2048
        Initial lateral deconvolution crop size. GPU memory fallback can reduce
        this value and cache the successful size.
    ufish_model : str or pathlib.Path or None, default None
        U-FISH model to use for feature prediction. If omitted or ``None``, use
        the official default ``generic`` weights. Known aliases include
        ``generic``, ``simfish``, ``merfish``, ``seqfish``,
        ``deepspot``, and ``exseq``. A local ``.onnx``/``.pth`` path or
        HuggingFace weights filename can also be supplied.
    global_registration : bool, default False
        Run global tile registration and fused fiducial OME-Zarr generation
        after local tile preprocessing.
    registration_diagnostics : bool, default False
        Print detailed registration diagnostics.
    sofima_config : SofimaRegistrationConfig or None, default None
        SOFIMA deformable registration parameters.
    global_registration_config : GlobalRegistrationConfig or None, default None
        Multiview-stitcher global registration parameters.
    verbose : int, default 1
        Progress verbosity. Set to 0 to suppress routine progress prints.
    """

    def __init__(
        self,
        datastore: qi2labDataStore,
        decon_fiducial: bool = True,
        decon_readout: bool = False,
        overwrite_outputs: bool = False,
        perform_deformable_registration: bool = True,
        num_gpus: int = 1,
        crop_yx_decon: int = 2048,
        ufish_model: str | Path | None = None,
        global_registration: bool = False,
        registration_diagnostics: bool = False,
        sofima_config: SofimaRegistrationConfig | None = None,
        global_registration_config: GlobalRegistrationConfig | None = None,
        verbose: int = 1,
    ) -> None:
        """Initialize the registration workflow.

        Parameters
        ----------
        datastore : qi2labDataStore
            Datastore containing corrected images, PSFs, metadata, and outputs.
        decon_fiducial : bool, default True
            Deconvolve fiducial images before registration. If False, use the
            corrected fiducial images directly.
        decon_readout : bool, default False
            Deconvolve readouts before U-FISH and dedicated segmentation channels
            without U-FISH. Readouts are aligned when loaded for decoding.
        overwrite_outputs : bool, default False
            Overwrite existing local transforms and preprocessing outputs.
        perform_deformable_registration : bool, default True
            Estimate and save a residual SOFIMA deformable flow field after affine
            fiducial registration. The field has X, Y, Z channels, Z, Y, X
            spatial axes, and a patch-centered map origin. Decoding composes it
            with affine and chromatic transforms.
        num_gpus : int, default 1
            Number of GPUs to use for registration.
        crop_yx_decon : int, default 2048
            Initial lateral deconvolution crop size. GPU memory fallback can reduce
            this value and cache the successful size.
        ufish_model : str or pathlib.Path or None, default None
            U-FISH model to use for feature prediction. If omitted or ``None``, use
            the official default ``generic`` weights. Known aliases include
            ``generic``, ``simfish``, ``merfish``, ``seqfish``,
            ``deepspot``, and ``exseq``. A local ``.onnx``/``.pth`` path or
            HuggingFace weights filename can also be supplied.
        global_registration : bool, default False
            Run global tile registration and fused fiducial OME-Zarr generation
            after local tile preprocessing.
        registration_diagnostics : bool, default False
            Print detailed registration diagnostics.
        sofima_config : SofimaRegistrationConfig or None, default None
            SOFIMA deformable registration parameters.
        global_registration_config : GlobalRegistrationConfig or None, default None
            Multiview-stitcher global registration parameters.
        verbose : int, default 1
            Progress verbosity. Set to 0 to suppress routine progress prints.
        """
        self._datastore = datastore
        self._decon_fiducial = decon_fiducial
        self._tile_ids = self._datastore.tile_ids
        self._round_ids = self._datastore.round_ids
        self._bit_ids = self._datastore.bit_ids
        self._psfs = self._datastore.channel_psfs
        self._num_gpus = num_gpus
        self._crop_yx_decon = crop_yx_decon
        self._perform_deformable_registration = perform_deformable_registration
        self._tile_id: str | None = None
        self._overwrite_outputs = overwrite_outputs
        self._decon_readout = decon_readout
        self._ufish_model = ufish_model
        self._global_registration = global_registration
        self._registration_diagnostics = bool(registration_diagnostics)
        self._sofima_config = sofima_config or SofimaRegistrationConfig()
        self._global_registration_config = (
            global_registration_config or GlobalRegistrationConfig()
        )
        self._verbose = verbose

    # -----------------------------------
    # property access for class variables
    # -----------------------------------
    @property
    def datastore(self) -> qi2labDataStore:
        """Return the qi2labDataStore object.

        Returns
        -------
        qi2labDataStore
            qi2labDataStore object
        """
        return self._datastore

    @property
    def tile_id(self) -> str | None:
        """Get the current tile id.

        Returns
        -------
        tile_id : int or str
            Tile id
        """
        return self._tile_id

    @tile_id.setter
    def tile_id(self, value: int | str) -> None:
        """Set the tile id.

        Parameters
        ----------
        value : int or str
            Tile id
        """
        if isinstance(value, int):
            if value < 0 or value >= self._datastore.num_tiles:
                print("Set value index >=0 and <" + str(self._datastore.num_tiles))
                return None
            else:
                self._tile_id = self._datastore.tile_ids[value]
        elif isinstance(value, str):
            if value not in self._datastore.tile_ids:
                print("set valid tile id")
                return None
            else:
                self._tile_id = value

    @property
    def perform_deformable_registration(self) -> bool:
        """Get the deformable registration flag.

        Returns
        -------
        bool
            True when SOFIMA deformable flow-field registration is enabled.
        """
        return self._perform_deformable_registration

    @perform_deformable_registration.setter
    def perform_deformable_registration(self, value: bool) -> None:
        """Set the deformable registration flag.

        Parameters
        ----------
        value : bool
            True to enable SOFIMA deformable flow-field registration.
        """
        self._perform_deformable_registration = value

    @property
    def overwrite_outputs(self) -> bool:
        """Get the overwrite_outputs flag.

        Returns
        -------
        bool
            Overwrite existing local transforms and preprocessing outputs.
        """
        return self._overwrite_outputs

    @overwrite_outputs.setter
    def overwrite_outputs(self, value: bool) -> None:
        """Set the overwrite_outputs flag.

        Parameters
        ----------
        value : bool
            Overwrite existing local transforms and preprocessing outputs.
        """
        self._overwrite_outputs = value

    def _has_valid_deconvolved_fiducial_image(
        self,
        tile_id: str | None = None,
        round_id: str | None = None,
    ) -> bool:
        """Check fiducial deconvolution shape and source metadata.

        Use the current tile when ``tile_id`` is omitted.

        Parameters
        ----------
        tile_id : str | None
            Stored tile identifier; None selects the current tile.
        round_id : str | None
            Stored fiducial round identifier.
        """
        if round_id is None:
            raise ValueError("round_id is required for fiducial images.")

        tile_id = self._tile_id if tile_id is None else tile_id
        corrected_shape = self._datastore.image_shape(
            self._datastore.local_image_path(tile_id, "corrected_data", round=round_id)
        )
        decon_shape = self._datastore.image_shape(
            self._datastore.local_image_path(tile_id, "decon_data", round=round_id)
        )
        return (
            corrected_shape is not None
            and decon_shape == corrected_shape
            and self._datastore.local_deconvolution_source_is_current(
                tile_id, round=round_id
            )
            is True
        )

    def _has_valid_deconvolved_readout_image(
        self,
        tile_id: str | None = None,
        bit_id: str | None = None,
    ) -> bool:
        """Check readout deconvolution shape and source metadata.

        Use the current tile when ``tile_id`` is omitted.

        Parameters
        ----------
        tile_id : str | None
            Tile identifier.
        bit_id : str | None
            Bit identifier.
        """
        tile_id = self._tile_id if tile_id is None else tile_id
        if bit_id is None:
            raise ValueError("bit_id is required for readout images.")

        corrected_shape = self._datastore.image_shape(
            self._datastore.local_image_path(tile_id, "corrected_data", bit=bit_id)
        )
        readout_shape = self._datastore.image_shape(
            self._datastore.local_image_path(tile_id, "decon_data", bit=bit_id)
        )
        return (
            corrected_shape is not None
            and readout_shape == corrected_shape
            and self._datastore.local_deconvolution_source_is_current(
                tile_id, bit=bit_id
            )
            is True
        )

    def _has_valid_feature_predictor_outputs(
        self,
        tile_id: str | None = None,
        bit_id: str | None = None,
    ) -> bool:
        """Check U-FISH image shape, source metadata, and spot localizations.

        Use the current tile when ``tile_id`` is omitted.

        Parameters
        ----------
        tile_id : str | None
            Stored tile identifier; None selects the current tile.
        bit_id : str | None
            Stored readout bit identifier.
        """
        tile_id = self._tile_id if tile_id is None else tile_id
        if bit_id is None:
            raise ValueError("bit_id is required for feature predictor outputs.")

        corrected_shape = self._datastore.image_shape(
            self._datastore.local_image_path(tile_id, "corrected_data", bit=bit_id)
        )
        feature_path = self._datastore.local_image_path(
            tile_id,
            f"{self._datastore.feature_predictor_folder_name}_data",
            bit=bit_id,
        )
        feature_shape = self._datastore.image_shape(feature_path)
        spots_path = self._datastore.local_feature_predictor_spots_path(tile_id, bit_id)
        if (
            corrected_shape is None
            or feature_shape != corrected_shape
            or not spots_path.exists()
            or not self._datastore.local_feature_predictor_spots_are_current(
                tile_id, bit_id
            )
        ):
            return False
        expected = "decon_data" if self._decon_readout else "corrected_data"
        attributes = self._datastore.load_image_metadata(feature_path)
        if attributes.get("source_image") != expected:
            return False
        try:
            return self._datastore.local_readout_image_name(tile_id, bit_id) == expected
        except ValueError:
            return False

    def _is_tile_complete(
        self,
        tile_id: str,
        *,
        process_readouts: bool = True,
    ) -> bool:
        """Check that requested preprocessing outputs and transforms are current.

        If ``process_readouts`` is False, check only fiducials and local transforms.

        Parameters
        ----------
        tile_id : str
            Tile identifier.
        process_readouts : bool, default=True
            If False, assess only fiducial deconvolution and local transforms.
        """
        if self._decon_fiducial:
            for round_id in self._round_ids:
                if not self._has_valid_deconvolved_fiducial_image(
                    tile_id=tile_id,
                    round_id=round_id,
                ):
                    return False

        for round_id in self._round_ids:
            if (
                self._datastore.load_local_round_transform_zyx_um(
                    tile=tile_id,
                    round=round_id,
                )
                is None
            ):
                return False

        if self._perform_deformable_registration:
            for round_id in self._round_ids[1:]:
                field = self._datastore.load_local_sofima_flow_field(
                    tile=tile_id, round=round_id, return_future=None
                )
                if field is None or field[0] is None:
                    return False

        if not process_readouts:
            return True

        for bit_id in self._bit_ids:
            if self._decon_readout and not self._has_valid_deconvolved_readout_image(
                tile_id=tile_id, bit_id=bit_id
            ):
                return False
            if not self._has_valid_feature_predictor_outputs(
                tile_id=tile_id, bit_id=bit_id
            ):
                return False

        for round_idx, channel in self._datastore.auxiliary_channels:
            if not self._datastore.local_auxiliary_image_path(
                tile_id, round_idx, channel
            ).exists():
                return False
            if (
                self._decon_readout
                and not self._datastore.auxiliary_deconvolution_is_current(
                    tile_id, round_idx, channel
                )
            ):
                return False

        return True

    def register_all_tiles(self, *, process_readouts: bool = True) -> None:
        """Register all tiles.

        Parameters
        ----------
        process_readouts : bool, default=True
            If True, also regenerate readout deconvolution and U-FISH outputs.
            Set False to recompute only the complete fiducial registration
            chain : local affine transforms, optional SOFIMA fields, global
            transforms, and global fiducial fusion.
        """
        processed = False
        for idx, tile_id in enumerate(self._datastore.tile_ids):
            if not self._overwrite_outputs and self._is_tile_complete(
                tile_id, process_readouts=process_readouts
            ):
                continue
            if not processed and idx > 0 and self._verbose >= 1:
                print(
                    time_stamp(),
                    f"Resuming local registration at tile id: {tile_id}.",
                )
            self.tile_id = tile_id
            if (
                process_readouts
                and not self._overwrite_outputs
                and self._is_tile_complete(tile_id, process_readouts=False)
            ):
                if self._verbose >= 1:
                    print(
                        time_stamp(), f"Resuming readout preprocessing for {tile_id}."
                    )
            else:
                self._generate_registrations()
            if process_readouts:
                self._apply_registration_to_bits()
            processed = True

        if not processed and self._verbose >= 1:
            print(
                time_stamp(),
                "All tiles already have complete preprocessing outputs.",
            )

        if self._global_registration:
            self.global_register(fuse_segmentation=process_readouts)

    def register_one_tile(self, tile_id: int | str) -> None:
        """Register one tile.

        Parameters
        ----------
        tile_id : int or str
            Tile id
        """
        self.tile_id = tile_id
        if tile_id not in self._tile_ids and tile_id not in range(len(self._tile_ids)):
            return
        self._generate_registrations()
        self._apply_registration_to_bits()

    def apply_registration_to_one_tile(self, tile_id: int | str) -> None:
        """
        Apply existing local registrations to readout bits for one tile.

        This uses the local transforms already stored in the datastore. It does
        not estimate or overwrite fiducial registrations.

        Parameters
        ----------
        tile_id : int or str
            Tile identifier.
        """
        self.tile_id = tile_id
        if tile_id not in self._tile_ids and tile_id not in range(len(self._tile_ids)):
            return
        self._apply_registration_to_bits()

    def load_global_fiducial_views(
        self,
        *,
        use_stored_global_transforms: bool = False,
    ) -> list[Any]:
        """Load native fiducial views with stage or stored global transforms.

        Parameters
        ----------
        use_stored_global_transforms : bool, default False
            Attach saved global transforms instead of only stage metadata.

        Returns
        -------
        list
            Multiview-stitcher images in datastore tile order. Pixels remain lazy.
        """
        from multiview_stitcher import msi_utils, param_utils

        stage_transform_key = "stage_metadata"
        global_transform_key = "global_registered"
        voxel_zyx_um = round_spacing_um(self._datastore.voxel_size_zyx_um)
        if (
            voxel_zyx_um.shape != (3,)
            or not np.all(np.isfinite(voxel_zyx_um))
            or np.any(voxel_zyx_um <= 0)
        ):
            raise ValueError(
                "Global registration requires three positive finite voxel sizes in Z, Y, X order."
            )
        scale = {
            "z": float(voxel_zyx_um[0]),
            "y": float(voxel_zyx_um[1]),
            "x": float(voxel_zyx_um[2]),
        }
        reference_round_id = self._round_ids[0]
        msims = []

        for tile_index, tile_id in enumerate(self._tile_ids):
            if self._verbose >= 1:
                print(
                    time_stamp(),
                    "Loading global registration input "
                    f"tile={tile_id} ({tile_index + 1}/{len(self._tile_ids)})",
                )
            tile_position_zyx_um, affine_zyx_px = (
                self._datastore.load_local_stage_position_zyx_um(
                    tile_id, reference_round_id
                )
            )
            tile_grid_positions = {
                "z": float(np.round(tile_position_zyx_um[0], 2)),
                "y": float(np.round(tile_position_zyx_um[1], 2)),
                "x": float(np.round(tile_position_zyx_um[2], 2)),
            }
            array = self._datastore.load_local_fusion_image(
                tile_id, round=reference_round_id, decon_fiducial=self._decon_fiducial
            )
            sim = _read_fiducial_sim(
                array=array,
                scale=scale,
                translation=tile_grid_positions,
                affine_zyx_px=affine_zyx_px,
                transform_key=stage_transform_key,
            )
            msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

            if use_stored_global_transforms:
                affine_zyx_um, _origin_zyx_um, _spacing_zyx_um = (
                    self._datastore.load_global_coord_xforms_um(tile=tile_id)
                )
                if affine_zyx_um is None:
                    raise RuntimeError(
                        "Stored global transform is required for direct global "
                        f"fusion, but none was found for tile {tile_id!r}."
                    )
                msi_utils.set_affine_transform(
                    msim,
                    param_utils.affine_to_xaffine(
                        np.asarray(affine_zyx_um, dtype=np.float32)
                    ),
                    transform_key=global_transform_key,
                    base_transform_key=stage_transform_key,
                )

            msims.append(msim)
            if self._verbose >= 1:
                print(
                    time_stamp(),
                    f"Loaded global registration input tile={tile_id}",
                )
            gc.collect()

        return msims

    def fuse_global_fiducial_views(
        self,
        msims: list[Any],
        *,
        create_max_proj_tiff: bool = True,
        fuse_segmentation: bool = True,
    ) -> None:
        """Write registered views on the downsampled fiducial segmentation grid.

        Parameters
        ----------
        msims : list
            Multiview-stitcher images carrying global_registered transforms.
        create_max_proj_tiff : bool, default True
            Also write the fiducial maximum-Z OME-TIFF.
        fuse_segmentation : bool, default True
            Fuse configured segmentation sources on the same world grid.
        """
        from multiview_stitcher import misc_utils

        # downsample Y/X toward Z spacing for segmentation and ROI coordinates
        voxel_zyx_um = round_spacing_um(self._datastore.voxel_size_zyx_um)
        output_spacing = {
            "z": voxel_zyx_um[0],
            "y": round_pixel_size_um(
                voxel_zyx_um[1] * np.round(voxel_zyx_um[0] / voxel_zyx_um[1], 1)
            ),
            "x": round_pixel_size_um(
                voxel_zyx_um[2] * np.round(voxel_zyx_um[0] / voxel_zyx_um[2], 1)
            ),
        }

        if self._verbose >= 1:
            print(time_stamp(), "Starting global fiducial fusion.")
        fusion_start_time = timeit.default_timer()
        options = _direct_zarr_fusion_kwargs(
            misc_utils=misc_utils,
            fusion_workers=self._global_registration_config.fusion_workers,
        )["batch_options"]
        reference_path, metadata = _fuse_views_to_scene(
            self._datastore,
            msims,
            fusion_type="fiducial",
            output_spacing=output_spacing,
            output_chunksize=None,
            batch_options=options,
            compression="blosc-zstd",
            compression_level=1,
            verbose=self._verbose >= 1,
        )
        affine = np.asarray(metadata["affine_zyx_um"], dtype=np.float32)
        origin = np.asarray(metadata["origin_zyx_um"], dtype=np.float32)
        spacing = np.asarray(metadata["spacing_zyx_um"], dtype=np.float32)
        if self._verbose >= 1:
            print(
                time_stamp(),
                "Finished direct-to-Zarr fiducial fusion "
                f"elapsed_s={timeit.default_timer() - fusion_start_time:.2f}",
            )

        gc.collect()

        fused_image = self._datastore.load_global_fused_image(return_future=None)
        if fused_image is None:
            raise RuntimeError("The fused fiducial image was not published.")
        fused_array, _ = fused_image
        dims = tuple(fused_array.domain.labels)
        projection = max_projection_from_fused_array(fused_array)
        self._datastore.save_global_fiducial_projection(
            projection,
            affine_zyx_um=affine,
            origin_zyx_um=origin,
            spacing_zyx_um=spacing,
        )
        del projection

        if create_max_proj_tiff:
            projection_start_time = timeit.default_timer()
            cellpose_path = self._datastore.fiducial_projection_tiff_path()
            cellpose_path.mkdir(parents=True, exist_ok=True)
            filename_path = cellpose_path / "fiducial_max_projection.ome.tiff"
            _write_zarr_max_projection_tiff(
                array=fused_array,
                dims=dims,
                filename_path=filename_path,
                spacing_zyx_um=np.asarray(spacing, dtype=np.float32),
            )
            if self._verbose >= 1:
                print(
                    time_stamp(),
                    "Finished fused max-projection TIFF "
                    f"elapsed_s={timeit.default_timer() - projection_start_time:.2f}",
                )

        if fuse_segmentation and self._datastore.segmentation_sources:
            self._fuse_segmentation_sources(fused_array, metadata, options)
            if any(
                self._datastore.segmentation_fusion_type(role) != "fiducial"
                for role in self._datastore.segmentation_sources
            ):
                self._datastore.publish_segmentation_grid(reference_path)

        del fused_array

        datastore_state = self._datastore.datastore_state.copy()
        datastore_state.update({"GlobalRegistered": True, "Fused": True})
        self._datastore.datastore_state = datastore_state

        if self._verbose >= 1:
            print(
                time_stamp(),
                "Finished global fiducial fusion "
                f"elapsed_s={timeit.default_timer() - fusion_start_time:.2f}",
            )

    def _fuse_segmentation_sources(
        self,
        reference_array: Any,
        reference_metadata: dict[str, Any],
        batch_options: dict[str, Any],
    ) -> None:
        """Fuse distinct segmentation volumes on the registered fiducial grid.

        Parameters
        ----------
        reference_array : tensorstore.TensorStore
            Fused reference volume defining the output shape.
        reference_metadata : dict
            Reference world origin and physical voxel spacing.
        batch_options : dict
            Existing MVS fusion worker options.
        """
        from multiview_stitcher import msi_utils

        from ist3d.utils.multiview_registration import round_to_world_affine_zyx_um

        datastore = self._datastore
        axes = tuple(reference_array.domain.labels)
        grid = {
            "shape": {
                dim: int(reference_array.shape[axes.index(dim)]) for dim in "zyx"
            },
            "origin": dict(
                zip("zyx", reference_metadata["origin_zyx_um"], strict=True)
            ),
            "spacing": dict(
                zip("zyx", reference_metadata["spacing_zyx_um"], strict=True)
            ),
        }
        scale = dict(
            zip("zyx", round_spacing_um(datastore.voxel_size_zyx_um), strict=True)
        )
        fused = {"fiducial"}
        for role, (round_idx, _) in datastore.segmentation_sources.items():
            product = datastore.segmentation_fusion_type(role)
            if product in fused:
                continue
            views = []
            for tile in datastore.tile_ids:
                position, camera = datastore.load_local_stage_position_zyx_um(tile, 0)
                global_affine, _, _ = datastore.load_global_coord_xforms_um(tile)
                local_affine = (
                    np.eye(4, dtype=np.float32)
                    if round_idx == 0
                    else datastore.load_local_round_transform_zyx_um(tile, round_idx)
                )
                if global_affine is None or local_affine is None:
                    raise RuntimeError(f"Missing registration for {tile}, {role}.")
                affine = round_to_world_affine_zyx_um(
                    position, camera, global_affine, local_affine
                )
                array = datastore.load_local_segmentation_fusion_image(
                    tile,
                    role,
                    decon_fiducial=self._decon_fiducial,
                    decon_readout=self._decon_readout,
                )
                sim = _read_fiducial_sim(
                    array=array,
                    scale=scale,
                    translation=dict(zip("zyx", np.round(position, 2), strict=True)),
                    affine_zyx_px=affine,
                    transform_key="global_registered",
                )
                views.append(msi_utils.get_msim_from_sim(sim, scale_factors=[]))
            _fuse_views_to_scene(
                datastore,
                views,
                fusion_type=product,
                output_spacing=grid["spacing"],
                output_chunksize=None,
                output_stack_properties=grid,
                batch_options=batch_options,
                compression="blosc-zstd",
                compression_level=1,
                verbose=self._verbose >= 1,
            )
            fused.add(product)

    def global_register(
        self,
        create_max_proj_tiff: bool = True,
        *,
        fuse_segmentation: bool = True,
    ) -> None:
        """Globally register first-round fiducial tiles and write fused OME-Zarr.

        The method reads each tile's first fiducial round, combines stage
        metadata with multiview-stitcher global registration, saves per-tile
        global transforms back to the datastore, and fuses the transformed
        views directly into the datastore as OME-Zarr v0.6.

        Parameters
        ----------
        create_max_proj_tiff : bool, default=True
            If True, write ``fiducial_projection_tiff/fiducial_max_projection.ome.tiff``
            from the downsampled fused fiducial OME-Zarr, retaining its spacing.
        fuse_segmentation : bool, default True
            Also fuse configured segmentation sources. False fuses fiducials only.

        Notes
        -----
        For one tile, save its stage origin rounded to the MVS grid precision
        and an identity registration correction without a pairwise fit, then
        fuse the tile.
        """
        from multiview_stitcher import (
            msi_utils,
            param_utils,
            registration,
        )
        from multiview_stitcher import spatial_image_utils as si_utils

        if not self._tile_ids:
            raise ValueError("Global registration requires at least one tile.")
        if len(self._tile_ids) == 1:
            origin, _camera_to_stage = self._datastore.load_local_stage_position_zyx_um(
                self._tile_ids[0], self._round_ids[0]
            )
            self._datastore.save_global_coord_xforms_um(
                affine_zyx_um=np.eye(4, dtype=np.float32),
                origin_zyx_um=np.round(origin, 2),
                spacing_zyx_um=round_spacing_um(self._datastore.voxel_size_zyx_um),
                tile=self._tile_ids[0],
            )
            state = self._datastore.datastore_state.copy()
            state["GlobalRegistered"] = True
            self._datastore.datastore_state = state
            if self._verbose >= 1:
                print(
                    time_stamp(),
                    "Skipping global registration because datastore has one tile.",
                )
            self.fuse_global_registered(
                create_max_proj_tiff=create_max_proj_tiff,
                fuse_segmentation=fuse_segmentation,
            )
            return

        if self._verbose >= 1:
            print(time_stamp(), "Starting global fiducial registration.")

        msims = self.load_global_fiducial_views(
            use_stored_global_transforms=False,
        )

        registration_config = self._global_registration_config
        stage_transform_key = "stage_metadata"
        global_transform_key = "global_registered"
        registration_binning = dict(
            zip(
                "zyx",
                (int(value) for value in registration_config.registration_binning_zyx),
                strict=True,
            )
        )
        if self._verbose >= 1:
            print(
                time_stamp(),
                "Running multiview-stitcher global registration "
                f"tiles={len(msims)} registration_binning={registration_binning} "
                "pre_registration_pruning_method=None "
                "post_registration_do_quality_filter="
                f"{registration_config.post_registration_do_quality_filter} "
                "n_parallel_pairwise_regs="
                f"{registration_config.n_parallel_pairwise_regs}",
            )
        registration_start_time = timeit.default_timer()
        global_transforms = registration.register(
            msims,
            reg_channel_index=int(registration_config.reg_channel_index),
            transform_key=stage_transform_key,
            new_transform_key=global_transform_key,
            pre_registration_pruning_method=None,
            registration_binning=registration_binning,
            post_registration_do_quality_filter=bool(
                registration_config.post_registration_do_quality_filter
            ),
            groupwise_resolution_kwargs={
                "reference_view": int(registration_config.reference_view),
                "transform": registration_config.transform,
            },
            n_parallel_pairwise_regs=int(registration_config.n_parallel_pairwise_regs),
        )
        if self._verbose >= 1:
            print(
                time_stamp(),
                "Finished multiview-stitcher global registration "
                f"elapsed_s={timeit.default_timer() - registration_start_time:.2f}",
            )

        with self._datastore.batch_updates():
            for tile_idx, (msim, transform) in enumerate(
                zip(msims, global_transforms, strict=True)
            ):
                affine = np.asarray(transform).squeeze()
                if registration_config.affine_round_decimals is not None:
                    affine = np.round(
                        affine,
                        int(registration_config.affine_round_decimals),
                    )
                msi_utils.set_affine_transform(
                    msim,
                    param_utils.affine_to_xaffine(affine),
                    transform_key=global_transform_key,
                    base_transform_key=stage_transform_key,
                )
                sim = msi_utils.get_sim_from_msim(msim)
                origin = si_utils.get_origin_from_sim(sim, asarray=True)
                spacing = round_spacing_um(
                    si_utils.get_spacing_from_sim(sim, asarray=True)
                )
                self._datastore.save_global_coord_xforms_um(
                    affine_zyx_um=affine,
                    origin_zyx_um=origin,
                    spacing_zyx_um=spacing,
                    tile=tile_idx,
                )

        self.fuse_global_fiducial_views(
            msims=msims,
            create_max_proj_tiff=create_max_proj_tiff,
            fuse_segmentation=fuse_segmentation,
        )

        if self._verbose >= 1:
            print(time_stamp(), "Finished global fiducial registration.")

    def fuse_global_registered(
        self,
        create_max_proj_tiff: bool = True,
        *,
        fuse_segmentation: bool = True,
    ) -> None:
        """Fuse fiducials, registering globally first when transforms are absent.

        Existing per-tile global transforms are reused when every tile has one.
        Before normal preprocessing, or for a partially registered datastore,
        global registration is run from the first-round fiducials before the
        fused OME-Zarr is created.

        Parameters
        ----------
        create_max_proj_tiff : bool, default=True
            If True, write ``fiducial_projection_tiff/fiducial_max_projection.ome.tiff``
            from the downsampled fused fiducial OME-Zarr, retaining its spacing.
        fuse_segmentation : bool, default True
            Also fuse configured segmentation sources. False fuses fiducials only.
        """
        if not self._global_transforms_available():
            if self._verbose >= 1:
                print(
                    time_stamp(),
                    "Stored global transforms are incomplete; running global "
                    "registration before fusion.",
                )
            self.global_register(
                create_max_proj_tiff=create_max_proj_tiff,
                fuse_segmentation=fuse_segmentation,
            )
            return

        if self._verbose >= 1:
            print(
                time_stamp(),
                "Starting global fiducial fusion from stored transforms.",
            )

        msims = self.load_global_fiducial_views(
            use_stored_global_transforms=True,
        )
        self.fuse_global_fiducial_views(
            msims=msims,
            create_max_proj_tiff=create_max_proj_tiff,
            fuse_segmentation=fuse_segmentation,
        )

        if self._verbose >= 1:
            print(
                time_stamp(),
                "Finished global fiducial fusion from stored transforms.",
            )

    def _global_transforms_available(self) -> bool:
        """Check that every tile has a stored global affine transform."""
        for tile_id in self._tile_ids:
            affine_zyx_um, _origin_zyx_um, _spacing_zyx_um = (
                self._datastore.load_global_coord_xforms_um(tile=tile_id)
            )
            if affine_zyx_um is None:
                return False
        return True

    def _generate_registrations(self) -> None:
        """Register fiducials to the first round and save local transforms.

        Optionally deconvolve each round. Distribute later rounds across GPU
        workers and estimate SOFIMA residuals when enabled.
        """
        if self._num_gpus == 0:
            raise RuntimeError(
                "No GPUs detected. Cannot run _generate_registrations()."
            )

        start_time = timeit.default_timer()
        reference_round_id = self._round_ids[0]

        import cupy as cp

        from ist3d.utils.rlgc import chunked_rlgc, clear_rlgc_caches

        cp.cuda.Device(0).use()
        reference_image = _load_deconvolve_fiducial_round(
            dr=self,
            round_id=reference_round_id,
            gpu_id=0,
            chunked_rlgc=chunked_rlgc,
        )
        self._datastore.save_local_round_transform_zyx_um(
            np.eye(4, dtype=np.float32),
            tile=self._tile_id,
            round=reference_round_id,
        )
        if self._verbose >= 1:
            print(
                time_stamp(),
                f"Finished fiducial tile id: {self._tile_id}; round id: {reference_round_id}.",
            )

        clear_rlgc_caches(clear_memory_pool=True)

        moving_rounds = list(self._round_ids[1:])
        if not moving_rounds:
            del reference_image
            gc.collect()
            return

        result_queue = _SPAWN_CONTEXT.Queue()
        num_workers = min(self._num_gpus, len(moving_rounds))
        chunk_size = (len(moving_rounds) + num_workers - 1) // num_workers
        processes = []

        for gpu_id in range(num_workers):
            start = gpu_id * chunk_size
            end = min(start + chunk_size, len(moving_rounds))
            if start >= end:
                break

            subset = moving_rounds[start:end]
            process = _SPAWN_CONTEXT.Process(
                target=_process_fiducial_rounds_on_gpu,
                args=(self, subset, reference_image, gpu_id, result_queue),
            )
            process.start()
            processes.append(process)

        completed_rounds = set()
        errors = []
        while len(completed_rounds) + len(errors) < len(moving_rounds):
            try:
                status, round_id, payload = result_queue.get(timeout=5)
            except queue.Empty:
                if any(process.exitcode not in (None, 0) for process in processes):
                    break
                if all(process.exitcode is not None for process in processes):
                    break
                continue
            if status == "result":
                completed_rounds.add(round_id)
                if payload is not None:
                    requested_crop_yx = min(
                        int(self._crop_yx_decon),
                        int(max(reference_image.shape[-2:])),
                    )
                    if int(payload) < requested_crop_yx:
                        self._crop_yx_decon = int(payload)
            else:
                errors.append(payload)

        for process in processes:
            process.join()
            if process.exitcode not in (0, None):
                errors.append(
                    f"Fiducial worker pid={process.pid} failed with "
                    f"exitcode={process.exitcode}."
                )

        missing_rounds = [
            round_id for round_id in moving_rounds if round_id not in completed_rounds
        ]
        if missing_rounds:
            errors.append(f"Missing processed fiducial rounds: {missing_rounds}")
        if errors:
            raise RuntimeError("Fiducial registration failed:\n" + "\n".join(errors))

        del reference_image
        clear_rlgc_caches(clear_memory_pool=True)
        gc.collect()

        if self._perform_deformable_registration:
            sofima_queue = _SPAWN_CONTEXT.Queue()
            sofima_processes = []

            for gpu_id in range(num_workers):
                start = gpu_id * chunk_size
                end = min(start + chunk_size, len(moving_rounds))
                if start >= end:
                    break

                subset = moving_rounds[start:end]
                process = _SPAWN_CONTEXT.Process(
                    target=_process_sofima_rounds_on_gpu,
                    args=(self, subset, gpu_id, sofima_queue),
                )
                process.start()
                sofima_processes.append(process)

            completed_sofima_rounds = set()
            sofima_errors = []
            while len(completed_sofima_rounds) + len(sofima_errors) < len(
                moving_rounds
            ):
                try:
                    status, round_id, payload = sofima_queue.get(timeout=5)
                except queue.Empty:
                    if any(
                        process.exitcode not in (None, 0)
                        for process in sofima_processes
                    ):
                        break
                    if all(
                        process.exitcode is not None for process in sofima_processes
                    ):
                        break
                    continue
                if status == "result":
                    completed_sofima_rounds.add(round_id)
                else:
                    sofima_errors.append(payload)

            for process in sofima_processes:
                process.join()
                if process.exitcode not in (0, None):
                    sofima_errors.append(
                        f"SOFIMA worker pid={process.pid} failed with "
                        f"exitcode={process.exitcode}."
                    )

            missing_sofima_rounds = [
                round_id
                for round_id in moving_rounds
                if round_id not in completed_sofima_rounds
            ]
            if missing_sofima_rounds:
                sofima_errors.append(
                    f"Missing processed SOFIMA rounds: {missing_sofima_rounds}"
                )
            if sofima_errors:
                raise RuntimeError(
                    "SOFIMA registration failed:\n" + "\n".join(sofima_errors)
                )

        _registration_diag(
            "fiducial_registration_all_done "
            f"tile={self._tile_id} rounds={len(self._round_ids)} "
            f"elapsed_s={timeit.default_timer() - start_time:.2f}",
            enabled=self._registration_diagnostics,
        )
        gc.collect()

    def _apply_registration_to_bits(self) -> None:
        """Optionally deconvolve readouts and save native-frame U-FISH outputs."""
        # 1) How many GPUs do we have?
        if self._num_gpus == 0:
            raise RuntimeError(
                "No GPUs detected. Cannot run _apply_registration_to_bits()."
            )

        # 2) Grab all bit IDs and split into `num_gpus` chunks
        tasks = [("bit", bit) for bit in self._bit_ids]
        if self._decon_readout:
            tasks.extend(
                ("auxiliary", slot) for slot in self._datastore.auxiliary_channels
            )
        chunk_size = (len(tasks) + self._num_gpus - 1) // self._num_gpus

        # 3) Launch one process per GPU (only as many as needed)
        processes = []
        for gpu_id in range(self._num_gpus):
            start = gpu_id * chunk_size
            end = min(start + chunk_size, len(tasks))
            if start >= end:
                break
            subset = tasks[start:end]
            bits = [value for kind, value in subset if kind == "bit"]
            auxiliary = [value for kind, value in subset if kind == "auxiliary"]
            p = _SPAWN_CONTEXT.Process(
                target=_apply_bits_on_gpu, args=(self, bits, gpu_id, auxiliary)
            )
            p.start()
            processes.append(p)

        # 4) Wait for all GPU-workers to finish
        errors = []
        for p in processes:
            p.join()
            if p.exitcode not in (0, None):
                errors.append(
                    f"Readout worker pid={p.pid} failed with exitcode={p.exitcode}."
                )
        if errors:
            raise RuntimeError("Readout preprocessing failed:\n" + "\n".join(errors))
