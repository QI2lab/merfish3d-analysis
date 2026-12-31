"""
Align acquisition rounds on the GPU and stitch tiles with multiview-stitcher.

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

from ist3d.utils.dataio import time_stamp

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*cupyx\.jit\.rawkernel is experimental.*",
)
warnings.filterwarnings(
    "ignore", category=UserWarning, message=r".*block stride.*last level.*"
)

import gc
import timeit
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import KW_ONLY, dataclass, field
from itertools import batched
from math import ceil
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ist3d import istDatastore
from ist3d.storage import PREDICTOR_IMAGE
from ist3d.storage.mvs import fuse_views_to_scene, fusion_batch_options
from ist3d.storage.ome import edit_scene
from ist3d.utils.local_registration import (
    _registration_diag,
    register_pair_to_fixed,
    round_to_world_affine_zyx_um,
    warp_array_to_reference_gpu,
)
from ist3d.utils.sofima_registration import SofimaRegistrationConfig
from ist3d.utils.spacing import round_pixel_size_um, round_spacing_um

if TYPE_CHECKING:
    import pandas as pd
    from numpy.typing import ArrayLike
    from tensorstore import TensorStore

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


def _restrict_worker_to_assigned_gpu(gpu_id: int) -> int:
    """Expose one physical GPU to the worker and return its local index, 0.

    Parameters
    ----------
    gpu_id : int
        Physical GPU index assigned by the parent process.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
    return 0


def _release_worker_gpu_memory() -> None:
    """Release CuPy FFT plans and GPU pools between worker stages."""
    import torch

    from ist3d.utils.rlgc import clear_rlgc_caches

    clear_rlgc_caches(clear_memory_pool=True)
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _process_fiducial_rounds_on_gpu(
    dr: "istPreprocess",
    round_list: Sequence[str],
    reference_image: np.ndarray,
    gpu_id: int,
) -> int:
    """Save round-to-reference affines and return the RLGC crop size in pixels.

    Parameters
    ----------
    dr : istPreprocess
        Registration object pickled into the worker process. The worker uses its
        datastore, PSF list, deconvolution settings, and current tile id.
    round_list : sequence of str
        Moving fiducial round identifiers assigned to this worker.
    reference_image : numpy.ndarray
        First-round fiducial in ZYX order, deconvolved when enabled.
    gpu_id : int
        Physical CUDA device index assigned to this worker.
    """
    local_gpu_id = _restrict_worker_to_assigned_gpu(gpu_id)

    import cupy as cp
    import torch

    tile_id = cast("str", dr._tile_id)
    torch.cuda.set_device(local_gpu_id)
    cp.cuda.Device(local_gpu_id).use()

    spacing_zyx_um = dr.datastore.voxel_size_zyx_um
    reference_float = reference_image.astype(np.float32, copy=False)
    for round_id in round_list:
        decon = dr._load_registration_image(local_gpu_id, round=round_id)
        _release_worker_gpu_memory()

        _registration_diag(
            "fiducial_phase_registration_start "
            f"tile={tile_id} round={round_id} "
            f"fixed_shape={tuple(int(v) for v in reference_image.shape)} "
            f"moving_shape={tuple(int(v) for v in decon.shape)} "
            f"spacing_zyx_um={tuple(float(v) for v in spacing_zyx_um)}",
            enabled=dr.registration_diagnostics,
        )
        start_time = timeit.default_timer()
        local_transform_zyx_um = register_pair_to_fixed(
            reference_float,
            decon.astype(np.float32, copy=False),
            spacing_zyx_um=spacing_zyx_um,
            diagnostics=dr.registration_diagnostics,
        )
        dr.datastore.save_local_round_transform_zyx_um(
            transform_zyx_um=local_transform_zyx_um,
            tile=tile_id,
            round=round_id,
        )
        _registration_diag(
            "fiducial_phase_registration_done "
            f"tile={tile_id} round={round_id} "
            f"elapsed_s={timeit.default_timer() - start_time:.2f}",
            enabled=dr.registration_diagnostics,
        )

        if dr.verbose >= 1:
            print(
                time_stamp(),
                f"Finished fiducial tile id: {tile_id}; round id: {round_id}.",
            )
        del decon
        _release_worker_gpu_memory()

    return dr.crop_yx_decon


def _process_sofima_rounds_on_gpu(
    dr: "istPreprocess",
    round_list: Sequence[str],
    gpu_id: int,
) -> None:
    """Estimate and store SOFIMA residuals after affine registration.

    Parameters
    ----------
    dr : istPreprocess
        Registration object pickled into the worker process.
    round_list : sequence of str
        Moving fiducial round identifiers assigned to this worker.
    gpu_id : int
        Physical GPU index assigned by the parent process.
    """
    local_gpu_id = _restrict_worker_to_assigned_gpu(gpu_id)

    import cupy as cp

    tile_id = cast("str", dr._tile_id)
    cp.cuda.Device(local_gpu_id).use()

    from ist3d.utils.sofima_registration import (
        estimate_sofima_flow_field_xyz_px,
    )

    spacing_zyx_um = dr.datastore.voxel_size_zyx_um
    reference_round_id = dr.datastore.round_ids[0]
    load_fiducial = (
        dr.datastore.load_local_fiducial_image
        if dr.decon_fiducial
        else dr.datastore.load_local_corrected_image
    )
    fixed = np.asarray(
        load_fiducial(tile=tile_id, round=reference_round_id, return_future=False),
        dtype=np.float32,
    )
    for round_id in round_list:
        moving = np.asarray(
            load_fiducial(tile=tile_id, round=round_id, return_future=False)
        )
        transform_zyx_um = dr.datastore.load_local_round_transform_zyx_um(
            tile_id, round_id
        )
        warp_start_time = timeit.default_timer()
        warped = warp_array_to_reference_gpu(
            moving,
            transform_zyx_um=cast("np.ndarray", transform_zyx_um),
            spacing_zyx_um=spacing_zyx_um,
            reference_shape=fixed.shape,
            gpu_id=local_gpu_id,
            diagnostics=dr.registration_diagnostics,
        )
        _registration_diag(
            "fiducial_affine_warp "
            f"tile={tile_id} round={round_id} "
            f"shape={tuple(int(v) for v in moving.shape)} "
            f"elapsed_s={timeit.default_timer() - warp_start_time:.2f}",
            enabled=dr.registration_diagnostics,
        )
        _release_worker_gpu_memory()

        sofima_start_time = timeit.default_timer()
        sofima_flow_field, metadata = estimate_sofima_flow_field_xyz_px(
            fixed,
            warped.astype(np.float32, copy=False),
            config=dr.sofima_config,
        )
        dr.datastore.save_local_sofima_flow_field(
            sofima_flow_field,
            tile=tile_id,
            round=round_id,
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
            f"tile={tile_id} round={round_id} "
            f"status={metadata.get('status', 'ok')} "
            f"valid_flow_vectors={metadata.get('valid_flow_vectors')} "
            f"elapsed_s={timeit.default_timer() - sofima_start_time:.2f}",
            enabled=dr.registration_diagnostics,
        )
        del moving, warped, sofima_flow_field
        _release_worker_gpu_memory()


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
    dims = tuple(metadata.pop("dimension_names"))
    array = zarr.Array(zarr.AsyncArray(metadata=metadata, store_path=array.store_path))
    return si_utils.get_sim_from_array(
        cast("ArrayLike", array),
        dims=dims,
        scale=scale,
        translation=translation,
        affine=affine_zyx_px,
        transform_key=transform_key,
    )


def max_projection_from_fused_array(array: "TensorStore") -> np.ndarray:
    """Return a YX max projection from a lazy, labeled fused volume.

    Parameters
    ----------
    array : tensorstore.TensorStore
        Fused image with Z, Y, X axes and optional singleton nonspatial axes.
    """
    import tensorstore as ts

    # Fiducial volumes can carry singleton T and C axes.
    selection = tuple(slice(None) if dim in "zyx" else 0 for dim in array.domain.labels)
    volume = array[selection].transpose(["z", "y", "x"])
    view = ts.downsample(volume, (volume.shape[0], 1, 1), method="max")[0]
    projection = np.empty(view.shape, dtype=view.dtype.numpy_dtype)
    # Read one lateral tile at a time, rather than loading the fused volume.
    for y in range(0, projection.shape[0], 1024):
        for x in range(0, projection.shape[1], 1024):
            region = (
                slice(y, min(y + 1024, projection.shape[0])),
                slice(x, min(x + 1024, projection.shape[1])),
            )
            projection[region] = view[region].read().result()
    return projection


def _sum_pixels_in_roi(
    row: "pd.Series", image: np.ndarray, roi_dims: tuple[int, int, int]
) -> np.number:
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


def _apply_bits_on_gpu(
    dr: "istPreprocess",
    bit_list: Sequence[str],
    gpu_id: int = 0,
    auxiliary_channels: Sequence[tuple[int, int]] = (),
) -> bool:
    """Process readout bits and optional nonbarcoded channels on one GPU.

    Bind the worker to physical ``gpu_id`` and optionally deconvolve readouts.
    Return True after all assigned bits have been processed.

    Parameters
    ----------
    dr : istPreprocess
        istPreprocess instance pickled into this process.
    bit_list : sequence of str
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

    os.environ["ORT_LOG_SEVERITY_LEVEL"] = "3"
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    from ufish.api import UFish

    from ist3d.utils.rlgc import clear_rlgc_caches

    datastore = dr.datastore
    tile_id = cast("str", dr._tile_id)
    for bit_id in bit_list:
        image = dr._load_registration_image(local_gpu_id, bit=bit_id)
        # Each worker sees only its assigned GPU as cuda:0.
        ufish = UFish(device="cuda").load_weights()
        start_time = timeit.default_timer()
        spots, prediction = ufish.predict(
            image, axes="zyx", blend_3d=False, batch_size=1
        )
        _registration_diag(
            f"bit_ufish tile={tile_id} bit={bit_id} image_shape={image.shape} "
            f"spots={len(spots)} elapsed_s={timeit.default_timer() - start_time:.2f}",
            enabled=dr.registration_diagnostics,
        )
        del ufish
        torch.cuda.empty_cache()
        gc.collect()

        spots = spots.rename(columns={"axis-0": "z", "axis-1": "y", "axis-2": "x"})
        # Both sums use the same 7 x 5 x 5 voxel ROI on the native ZYX grid.
        for column, pixels in (
            ("sum_prob_pixels", prediction),
            ("sum_decon_pixels", image),
        ):
            spots[column] = spots.apply(
                _sum_pixels_in_roi, axis=1, image=pixels, roi_dims=(7, 5, 5)
            )
        spots["tile_idx"] = dr.datastore.tile_ids.index(tile_id)
        spots["bit_idx"] = dr.datastore.bit_ids.index(bit_id) + 1
        spots[["tile_z_px", "tile_y_px", "tile_x_px"]] = spots[["z", "y", "x"]]
        datastore.save_local_feature_predictor_image(
            prediction,
            tile=tile_id,
            bit=bit_id,
            source_image="decon_data" if dr.decon_readout else "corrected_data",
        )
        datastore.save_local_feature_predictor_spots(spots, tile=tile_id, bit=bit_id)
        if dr.verbose >= 1:
            print(
                time_stamp(),
                f"Finished readout tile id: {tile_id}; bit id: {bit_id}.",
            )
        del image, pixels, prediction, spots
        gc.collect()

    if dr.decon_readout:
        for r, channel in auxiliary_channels:
            dr._load_registration_image(local_gpu_id, round=r, channel=channel)

    clear_rlgc_caches(clear_memory_pool=True)
    return True


@dataclass(eq=False)
class istPreprocess:
    """Register each tile to its first fiducial round and prepare native readouts.

    Local affines map reference to moving ZYX coordinates in micrometers.
    SOFIMA stores residual XYZ displacements in pixels on a patch-centered
    ZYX lattice. Decoding applies these transforms to the native readouts.

    Parameters
    ----------
    datastore : istDatastore
        Calibrated acquisition containing the corrected images.
    decon_fiducial : bool, default True
        Deconvolve fiducials before registration.
    decon_readout : bool, default False
        Deconvolve barcode and segmentation channels. Only barcodes use U-FISH.
    overwrite_outputs : bool, default False
        Recompute saved local registrations, deconvolutions and predictions.
    perform_deformable_registration : bool, default True
        Estimate SOFIMA residuals after affine registration.
    num_gpus : int, default 1
        GPUs to split moving rounds and readouts across.
    crop_yx_decon : int, default 2048
        Initial lateral RLGC crop in pixels. A smaller successful crop is reused.
    global_registration : bool, default False
        Register and fuse first-round tiles after local preprocessing.
    registration_diagnostics : bool, default False
        Print registration details and timings.
    sofima_config : SofimaRegistrationConfig or None, default None
        Residual estimation settings. None uses the SOFIMA defaults.
    global_registration_config : GlobalRegistrationConfig or None, default None
        Tile registration and fusion settings. None uses the default settings.
    verbose : int, default 1
        Set to zero to suppress progress messages.
    """

    datastore: istDatastore
    decon_fiducial: bool = True
    decon_readout: bool = False
    overwrite_outputs: bool = False
    perform_deformable_registration: bool = True
    num_gpus: int = 1
    crop_yx_decon: int = 2048
    _: KW_ONLY
    global_registration: bool = False
    registration_diagnostics: bool = False
    sofima_config: SofimaRegistrationConfig | None = None
    global_registration_config: GlobalRegistrationConfig | None = None
    verbose: int = 1
    _tile_id: str | None = field(init=False, default=None)

    @property
    def tile_id(self) -> str | None:
        """Selected datastore tile name, or None before local processing."""
        return self._tile_id

    @tile_id.setter
    def tile_id(self, value: int | str) -> None:
        """Select a tile for local processing.

        Parameters
        ----------
        value : int or str
            Zero-based tile index or stored tile name.
        """
        self._tile_id = (
            value if isinstance(value, str) else self.datastore.tile_ids[value]
        )

    def _progress(self, message: str) -> None:
        """Report progress for the current tile or fusion.

        Parameters
        ----------
        message : str
            Processing stage or completed image.
        """
        if self.verbose >= 1:
            print(time_stamp(), message)

    def _load_registration_image(
        self,
        gpu_id: int,
        *,
        round: int | str | None = None,
        bit: str | None = None,
        channel: int | None = None,
    ) -> np.ndarray:
        """Load a native image, running RLGC when requested.

        Parameters
        ----------
        gpu_id : int
            Local CUDA device index.
        round : int or str or None
            Zero-based round index or stored fiducial round identifier.
        bit : str or None
            Readout identifier in place of a round.
        channel : int or None
            Optical channel of a nonbarcoded stain in the selected round.
        """
        tile = cast("str", self._tile_id)
        store = self.datastore
        fiducial = bit is None and channel is None
        deconvolve = self.decon_fiducial if fiducial else self.decon_readout
        if deconvolve and not self.overwrite_outputs:
            saved = store.load_local_deconvolved_image(
                tile, round=round, bit=bit, channel=channel, return_future=False
            )
            if saved is not None:
                return np.asarray(saved)

        image = np.asarray(
            store.load_local_corrected_image(
                tile, round=round, bit=bit, channel=channel, return_future=False
            )
        )
        if not deconvolve:
            return image.astype(np.uint16) if fiducial else image

        from ist3d.utils.rlgc import chunked_rlgc, chunked_rlgc_2d

        metadata = store.load_local_image_metadata(
            tile, round=round, bit=bit, channel=channel
        )
        psfs = cast("list[np.ndarray]", store.channel_psfs)
        psf = psfs[metadata["psf_idx"]]
        start_time = timeit.default_timer()
        _release_worker_gpu_memory()

        def remember_crop(successful_crop_yx: int) -> None:
            """Reuse a smaller crop after a GPU memory fallback.

            Parameters
            ----------
            successful_crop_yx : int
                Lateral crop size in pixels that fit on the GPU.
            """
            if successful_crop_yx < min(self.crop_yx_decon, max(image.shape[-2:])):
                if self.verbose >= 1:
                    print(
                        time_stamp(),
                        f"RLGC reduced crop_yx after GPU memory fallback: {self.crop_yx_decon} -> {successful_crop_yx}.",
                    )
                self.crop_yx_decon = successful_crop_yx

        # A single-plane PSF reconstructs each plane of a Z stack independently.
        if (
            image.ndim == 3
            and image.shape[0] > 1
            and (psf.ndim == 2 or (psf.ndim == 3 and psf.shape[0] == 1))
        ):
            result = chunked_rlgc_2d(
                image[None],
                (psf,),
                gpu_id=gpu_id,
                crop_yx=self.crop_yx_decon,
                release_memory=True,
            )[0]
        else:
            result = chunked_rlgc(
                image=image,
                psf=psf,
                gpu_id=gpu_id,
                crop_yx=self.crop_yx_decon,
                release_memory=True,
                on_successful_crop_yx=remember_crop,
            )
        decon = result.clip(0, 65535).astype(np.uint16)
        store.save_local_deconvolved_image(
            decon, tile, round=round, bit=bit, channel=channel
        )
        _registration_diag(
            f"decon tile={tile} round={round} bit={bit} channel={channel} "
            f"image_shape={image.shape} elapsed_s={timeit.default_timer() - start_time:.2f}",
            enabled=self.registration_diagnostics,
        )
        return decon

    def register_all_tiles(self, *, process_readouts: bool = True) -> None:
        """Register the tiles and optionally preprocess their readouts.

        Parameters
        ----------
        process_readouts : bool, default True
            Run readout deconvolution and U-FISH. False limits processing to
            fiducial registration and any requested global fiducial fusion.
        """
        store = self.datastore
        for tile_id in self.datastore.tile_ids:
            self.tile_id = tile_id
            # Round 1 is the reference for all local registrations in this tile.
            if (
                self.overwrite_outputs
                or store.load_local_round_transform_zyx_um(tile_id, 0) is None
                or (
                    self.decon_fiducial
                    and store.local_image_path(tile_id, "decon_data", round=0) is None
                )
            ):
                self._generate_registrations()
            if process_readouts:
                self._apply_registration_to_bits()

        if self.global_registration:
            self.global_register(fuse_segmentation=process_readouts)

    def register_one_tile(self, tile_id: int | str) -> None:
        """Register one tile.

        Parameters
        ----------
        tile_id : int or str
            Tile id
        """
        self.tile_id = tile_id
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
        scale = dict(zip("zyx", self.datastore.voxel_size_zyx_um, strict=True))
        reference_round_id = self.datastore.round_ids[0]
        msims = []

        for tile_index, tile_id in enumerate(self.datastore.tile_ids):
            if self.verbose >= 1:
                print(
                    time_stamp(),
                    "Loading global registration input "
                    f"tile={tile_id} ({tile_index + 1}/{len(self.datastore.tile_ids)})",
                )
            tile_position_zyx_um, affine_zyx_px = (
                self.datastore.load_local_stage_position_zyx_um(
                    tile_id, reference_round_id
                )
            )
            array = self.datastore.load_local_fusion_image(
                tile_id, round=reference_round_id, decon_fiducial=self.decon_fiducial
            )
            sim = _read_fiducial_sim(
                array=array,
                scale=scale,
                translation=dict(
                    zip("zyx", np.round(tile_position_zyx_um, 2), strict=True)
                ),
                affine_zyx_px=affine_zyx_px,
                transform_key=stage_transform_key,
            )
            msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

            if use_stored_global_transforms:
                affine_zyx_um, _origin_zyx_um, _spacing_zyx_um = (
                    self.datastore.load_global_coord_xforms_um(tile=tile_id)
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
            if self.verbose >= 1:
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
        # Downsample square camera pixels toward the Z step in tenths of a pixel.
        z_step, pixel_size, _ = self.datastore.voxel_size_zyx_um
        fused_pixel = round_pixel_size_um(pixel_size * np.round(z_step / pixel_size, 1))
        output_spacing = {"z": z_step, "y": fused_pixel, "x": fused_pixel}

        if self.verbose >= 1:
            print(time_stamp(), "Starting global fiducial fusion.")
        fusion_start_time = timeit.default_timer()
        options = fusion_batch_options(
            (
                self.global_registration_config or GlobalRegistrationConfig()
            ).fusion_workers
        )
        grid = fuse_views_to_scene(
            self.datastore,
            msims,
            fusion_type="fiducial",
            output_spacing=output_spacing,
            batch_options=options,
            verbose=self.verbose >= 1,
        )
        if fuse_segmentation:
            self._fuse_segmentation_sources(grid, options)

        fused_array, metadata = cast(
            "tuple[TensorStore, dict[str, Any]]",
            self.datastore.load_global_fused_image(return_future=None),
        )
        if self.verbose >= 1:
            print(
                time_stamp(),
                "Finished direct-to-Zarr fiducial fusion "
                f"elapsed_s={timeit.default_timer() - fusion_start_time:.2f}",
            )

        gc.collect()

        projection = max_projection_from_fused_array(fused_array)
        self.datastore.save_global_fiducial_projection(
            projection,
            affine_zyx_um=metadata["affine_zyx_um"],
            origin_zyx_um=metadata["origin_zyx_um"],
            spacing_zyx_um=metadata["spacing_zyx_um"],
        )

        if create_max_proj_tiff:
            projection_start_time = timeit.default_timer()
            self.datastore.save_calibrated_tiff(
                projection,
                self.datastore.fiducial_projection_tiff_path,
                fused_pixel,
                tile_shape_yx=(1024, 1024),
            )
            if self.verbose >= 1:
                print(
                    time_stamp(),
                    "Finished fused max-projection TIFF "
                    f"elapsed_s={timeit.default_timer() - projection_start_time:.2f}",
                )

        self.datastore.datastore_state = {"GlobalRegistered": True, "Fused": True}

        if self.verbose >= 1:
            print(
                time_stamp(),
                "Finished global fiducial fusion "
                f"elapsed_s={timeit.default_timer() - fusion_start_time:.2f}",
            )

    def _fuse_segmentation_sources(
        self,
        grid: dict[str, Any],
        batch_options: dict[str, Any],
    ) -> None:
        """Fuse distinct segmentation volumes on the registered fiducial grid.

        Parameters
        ----------
        grid : dict
            Fiducial shape in pixels and world origin and spacing in micrometers.
        batch_options : dict
            Existing MVS fusion worker options.
        """
        from multiview_stitcher import msi_utils

        datastore = self.datastore
        scale = dict(zip("zyx", datastore.voxel_size_zyx_um, strict=True))
        fused = {"fiducial"}
        for role, (round_idx, channel) in datastore.segmentation_sources.items():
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
                array = datastore.load_local_fusion_image(
                    tile,
                    round=round_idx,
                    channel=channel,
                    decon_fiducial=self.decon_fiducial,
                    decon_readout=self.decon_readout,
                )
                sim = _read_fiducial_sim(
                    array=array,
                    scale=scale,
                    translation=dict(zip("zyx", np.round(position, 2), strict=True)),
                    affine_zyx_px=affine,
                    transform_key="global_registered",
                )
                views.append(msi_utils.get_msim_from_sim(sim, scale_factors=[]))
            fuse_views_to_scene(
                datastore,
                views,
                fusion_type=product,
                output_stack_properties=grid,
                batch_options=batch_options,
                verbose=self.verbose >= 1,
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

        if len(self.datastore.tile_ids) == 1:
            origin, _camera_to_stage = self.datastore.load_local_stage_position_zyx_um(
                self.datastore.tile_ids[0], self.datastore.round_ids[0]
            )
            self.datastore.save_global_coord_xforms_um(
                affine_zyx_um=np.eye(4, dtype=np.float32),
                origin_zyx_um=np.round(origin, 2),
                spacing_zyx_um=self.datastore.voxel_size_zyx_um,
                tile=self.datastore.tile_ids[0],
            )
            self.datastore.datastore_state = {"GlobalRegistered": True}
            if self.verbose >= 1:
                print(
                    time_stamp(),
                    "Skipping global registration because datastore has one tile.",
                )
            self.fuse_global_registered(
                create_max_proj_tiff=create_max_proj_tiff,
                fuse_segmentation=fuse_segmentation,
            )
            return

        if self.verbose >= 1:
            print(time_stamp(), "Starting global fiducial registration.")

        msims = self.load_global_fiducial_views(
            use_stored_global_transforms=False,
        )

        registration_config = (
            self.global_registration_config or GlobalRegistrationConfig()
        )
        stage_transform_key = "stage_metadata"
        global_transform_key = "global_registered"
        registration_binning = dict(
            zip(
                "zyx",
                (int(value) for value in registration_config.registration_binning_zyx),
                strict=True,
            )
        )
        if self.verbose >= 1:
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
        if self.verbose >= 1:
            print(
                time_stamp(),
                "Finished multiview-stitcher global registration "
                f"elapsed_s={timeit.default_timer() - registration_start_time:.2f}",
            )

        with edit_scene(self.datastore.tile_scene_path):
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
                self.datastore.save_global_coord_xforms_um(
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

        if self.verbose >= 1:
            print(time_stamp(), "Finished global fiducial registration.")

    def fuse_global_registered(
        self,
        create_max_proj_tiff: bool = True,
        *,
        fuse_segmentation: bool = True,
    ) -> None:
        """Fuse fiducials, registering globally first when transforms are absent.

        Parameters
        ----------
        create_max_proj_tiff : bool, default=True
            If True, write ``fiducial_projection_tiff/fiducial_max_projection.ome.tiff``
            from the downsampled fused fiducial OME-Zarr, retaining its spacing.
        fuse_segmentation : bool, default True
            Also fuse configured segmentation sources. False fuses fiducials only.
        """
        if (
            self.datastore.load_global_coord_xforms_um(self.datastore.tile_ids[0])[0]
            is None
        ):
            self.global_register(
                create_max_proj_tiff=create_max_proj_tiff,
                fuse_segmentation=fuse_segmentation,
            )
            return

        if self.verbose >= 1:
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

        if self.verbose >= 1:
            print(
                time_stamp(),
                "Finished global fiducial fusion from stored transforms.",
            )

    def _generate_registrations(self) -> None:
        """Register fiducials to the first round and save local transforms.

        Optionally deconvolve each round. Distribute later rounds across GPU
        workers and estimate SOFIMA residuals when enabled.
        """
        if self.num_gpus == 0:
            raise RuntimeError(
                "No GPUs detected. Cannot run _generate_registrations()."
            )

        start_time = timeit.default_timer()
        reference_round_id = self.datastore.round_ids[0]

        import cupy as cp

        from ist3d.utils.rlgc import clear_rlgc_caches

        cp.cuda.Device(0).use()
        reference_image = self._load_registration_image(0, round=reference_round_id)
        self.datastore.save_local_round_transform_zyx_um(
            np.eye(4, dtype=np.float32),
            tile=self._tile_id,
            round=reference_round_id,
        )
        if self.verbose >= 1:
            print(
                time_stamp(),
                f"Finished fiducial tile id: {self._tile_id}; round id: {reference_round_id}.",
            )

        clear_rlgc_caches(clear_memory_pool=True)

        moving_rounds = list(self.datastore.round_ids[1:])
        if not moving_rounds:
            del reference_image
            gc.collect()
            return

        rounds_per_gpu = ceil(len(moving_rounds) / self.num_gpus)
        batches = list(batched(moving_rounds, rounds_per_gpu))
        # Each process binds CUDA to one GPU. SOFIMA reads the saved affines.
        with ProcessPoolExecutor(
            max_workers=len(batches), mp_context=_SPAWN_CONTEXT, max_tasks_per_child=1
        ) as workers:
            registrations = [
                workers.submit(
                    _process_fiducial_rounds_on_gpu, self, rounds, reference_image, gpu
                )
                for gpu, rounds in enumerate(batches)
            ]
            self.crop_yx_decon = min(job.result() for job in registrations)
            del reference_image

            if self.perform_deformable_registration:
                residuals = [
                    workers.submit(_process_sofima_rounds_on_gpu, self, rounds, gpu)
                    for gpu, rounds in enumerate(batches)
                ]
                for job in residuals:
                    job.result()

        _registration_diag(
            "fiducial_registration_all_done "
            f"tile={self._tile_id} rounds={len(self.datastore.round_ids)} "
            f"elapsed_s={timeit.default_timer() - start_time:.2f}",
            enabled=self.registration_diagnostics,
        )
        gc.collect()

    def _apply_registration_to_bits(self) -> None:
        """Optionally deconvolve readouts and save native-frame U-FISH outputs."""
        tile_id = cast("str", self._tile_id)
        source = "decon_data" if self.decon_readout else "corrected_data"
        tasks: list[str | tuple[int, int]] = []
        for bit in self.datastore.bit_ids:
            if not self.overwrite_outputs:
                metadata = self.datastore.load_local_image_metadata(
                    tile_id, bit=bit, image_name=PREDICTOR_IMAGE
                )
                if metadata.get("source_image") == source:
                    continue
            tasks.append(bit)
        if self.decon_readout:
            for r, channel in self.datastore.auxiliary_channels:
                if (
                    self.overwrite_outputs
                    or self.datastore.local_image_path(
                        tile_id, "decon_data", round=r, channel=channel
                    )
                    is None
                ):
                    tasks.append((r, channel))
        if not tasks:
            return

        processes = []
        chunk_size = ceil(len(tasks) / self.num_gpus)
        for gpu_id, subset in enumerate(batched(tasks, chunk_size)):
            bits = [task for task in subset if isinstance(task, str)]
            auxiliary = [task for task in subset if isinstance(task, tuple)]
            p = _SPAWN_CONTEXT.Process(
                target=_apply_bits_on_gpu, args=(self, bits, gpu_id, auxiliary)
            )
            p.start()
            processes.append(p)

        errors = []
        for p in processes:
            p.join()
            if p.exitcode not in (0, None):
                errors.append(
                    f"Readout worker pid={p.pid} failed with exitcode={p.exitcode}."
                )
        if errors:
            raise RuntimeError("Readout preprocessing failed:\n" + "\n".join(errors))
