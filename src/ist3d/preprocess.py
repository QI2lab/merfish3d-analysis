"""Preprocess native images, align acquisition rounds and stitch tiles."""

from __future__ import annotations

import os
from dataclasses import KW_ONLY, dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from ist3d._gpu import SPAWN, run_gpu_workers
from ist3d.storage import PREDICTOR_IMAGE
from ist3d.utils.dataio import time_stamp
from ist3d.utils.local_registration import (
    _registration_diag,
    register_pair_to_fixed,
    round_to_world_affine_zyx_um,
    warp_array_to_reference_gpu,
)
from ist3d.utils.sofima_registration import (
    SofimaRegistrationConfig,
    estimate_sofima_flow_field_xyz_px,
)
from ist3d.utils.spacing import round_pixel_size_um

if TYPE_CHECKING:
    from collections.abc import Sequence
    from multiprocessing.sharedctypes import Synchronized
    from typing import TypedDict, Unpack

    import pandas as pd
    from tensorstore import TensorStore
    from xarray import DataTree

    from ist3d import istDatastore

    class _ImageSelection(TypedDict, total=False):
        round: int
        bit: int
        channel: int


@dataclass(frozen=True)
class GlobalRegistrationConfig:
    """Configure first-round registration and fusion with multiview-stitcher.

    Parameters
    ----------
    registration_binning_zyx : tuple of int, default (3, 6, 6)
        Downsampling factors for pairwise registration in ZYX order.
    reg_channel_index : int, default 0
        Zero-based channel used to register tiles.
    post_registration_do_quality_filter : bool, default True
        Remove low-quality pairwise links before groupwise registration.
    reference_view : int, default 0
        Zero-based tile index held fixed in the groupwise fit.
    transform : str, default "translation"
        MVS transform family for groupwise registration.
    n_parallel_pairwise_regs : int, default 1
        Concurrent pairwise tile registrations.
    fusion_workers : int or None, default None
        Fusion processes. None uses the available CPUs.
    affine_round_decimals : int or None, default 2
        Decimal places retained in global affines. None disables rounding.
    """

    registration_binning_zyx: tuple[int, int, int] = (3, 6, 6)
    reg_channel_index: int = 0
    post_registration_do_quality_filter: bool = True
    reference_view: int = 0
    transform: str = "translation"
    n_parallel_pairwise_regs: int = 1
    fusion_workers: int | None = None
    affine_round_decimals: int | None = 2


def max_projection_from_fused_array(array: TensorStore) -> np.ndarray:
    """Project a lazy fused volume along Z in bounded lateral blocks.

    Parameters
    ----------
    array : tensorstore.TensorStore
        Fused ZYX pixels with optional leading singleton axes.
    """
    import tensorstore as ts

    volume = array[(0,) * (array.ndim - 3)]
    view = ts.downsample(volume, (volume.shape[0], 1, 1), method="max")[0]
    height, width = view.shape
    projection = np.empty(view.shape, dtype=view.dtype.numpy_dtype)
    for y in range(0, height, 1024):
        for x in range(0, width, 1024):
            region = np.s_[y : min(y + 1024, height), x : min(x + 1024, width)]
            projection[region] = view[region].read().result()
    return projection


def readout_spots(
    spots: pd.DataFrame, image: np.ndarray, prediction: np.ndarray, tile: int, bit: int
) -> pd.DataFrame:
    """Measure U-FISH spots on the native readout grid.

    Parameters
    ----------
    spots : pandas.DataFrame
        U-FISH detections with axis-0, axis-1 and axis-2 in ZYX pixels.
    image : numpy.ndarray
        Corrected or deconvolved ZYX input to U-FISH.
    prediction : numpy.ndarray
        Corresponding ZYX probability image.
    tile : int
        Zero-based tile index.
    bit : int
        Zero-based readout index. The stored bit_idx is one-based.
    """
    spots = spots.rename(columns={"axis-0": "z", "axis-1": "y", "axis-2": "x"})
    coordinates = spots[["z", "y", "x"]]
    # Both sums use a 7 x 5 x 5 voxel ROI clipped to the native image.
    centers = coordinates.to_numpy(dtype=np.intp)
    for column, pixels in (
        ("sum_prob_pixels", prediction),
        ("sum_decon_pixels", image),
    ):
        spots[column] = [
            pixels[
                max(z - 3, 0) : z + 4, max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3
            ].sum()
            for z, y, x in centers
        ]
    spots["tile_idx"] = tile
    spots["bit_idx"] = bit + 1
    spots[["tile_z_px", "tile_y_px", "tile_x_px"]] = coordinates
    return spots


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

    def register_all_tiles(self, *, process_readouts: bool = True) -> None:
        """Register all tiles, reusing saved local results unless overwritten.

        A complete run including readouts sets the LocalRegistered flag.

        Parameters
        ----------
        process_readouts : bool, default True
            Preprocess barcode and segmentation images. False limits the run
            to fiducials, including any requested global fusion.
        """
        store = self.datastore
        for tile in store.tile_ids:
            self.tile_id = tile
            self._register_fiducials(refit=self.overwrite_outputs)
            if process_readouts:
                self._process_readouts()

        if self.global_registration:
            self.global_register(fuse_segmentation=process_readouts)
        if process_readouts:
            store.datastore_state = {"LocalRegistered": True}

    def register_one_tile(self, tile_id: int | str) -> None:
        """Fit local transforms and preprocess the readouts of one tile.

        Parameters
        ----------
        tile_id : int or str
            Zero-based tile index or stored tile name.
        """
        self.tile_id = tile_id
        self._register_fiducials(refit=True)
        self._process_readouts()

    def apply_registration_to_one_tile(self, tile_id: int | str) -> None:
        """Prepare native readouts without estimating local transforms.

        Parameters
        ----------
        tile_id : int or str
            Zero-based tile index or stored tile name.
        """
        self.tile_id = tile_id
        self._process_readouts()

    def _load_image(self, **selection: Unpack[_ImageSelection]) -> np.ndarray:
        """Read native pixels and run RLGC when requested.

        Parameters
        ----------
        **selection : int
            Zero-based datastore indices. Use round for a fiducial, bit for
            a barcode, or round and channel for a dedicated stain.
        """
        tile = cast("str", self.tile_id)
        store = self.datastore
        fiducial = "bit" not in selection and "channel" not in selection
        deconvolve = self.decon_fiducial if fiducial else self.decon_readout
        if deconvolve and not self.overwrite_outputs:
            saved = store.load_local_deconvolved_image(
                tile, return_future=False, **selection
            )
            if saved is not None:
                return cast("np.ndarray", saved)

        image = cast(
            "np.ndarray",
            store.load_local_corrected_image(tile, return_future=False, **selection),
        )
        if not deconvolve:
            return image.astype(np.uint16, copy=False) if fiducial else image

        from ist3d.utils.rlgc import chunked_rlgc, chunked_rlgc_2d

        metadata = store.load_local_image_metadata(tile, **selection)
        psf = cast("list[np.ndarray]", store.channel_psfs)[metadata["psf_idx"]]
        start = perf_counter()

        def remember_crop(crop: int) -> None:
            """Reuse a smaller crop after a GPU memory fallback.

            Parameters
            ----------
            crop : int
                Successful lateral chunk size in pixels.
            """
            if crop < min(self.crop_yx_decon, max(image.shape[-2:])):
                self._progress(
                    f"RLGC reduced crop_yx from {self.crop_yx_decon} to {crop}."
                )
                self.crop_yx_decon = crop

        # A single-plane PSF reconstructs each XY plane independently.
        if (
            image.ndim == 3
            and image.shape[0] > 1
            and (psf.ndim == 2 or psf.shape[0] == 1)
        ):
            result = chunked_rlgc_2d(image[None], (psf,), crop_yx=self.crop_yx_decon)[0]
        else:
            result = chunked_rlgc(
                image,
                psf,
                crop_yx=self.crop_yx_decon,
                on_successful_crop_yx=remember_crop,
            )
        decon = result.clip(0, 65535).astype(np.uint16)
        store.save_local_deconvolved_image(decon, tile, **selection)
        _registration_diag(
            f"decon tile={tile} {selection} "
            f"image_shape={image.shape} elapsed_s={perf_counter() - start:.2f}",
            enabled=self.registration_diagnostics,
        )
        return decon

    def _register_fiducials(self, *, refit: bool) -> None:
        """Fit round affines before estimating residuals from the saved images.

        Parameters
        ----------
        refit : bool
            Fit transforms even when a registered reference is available.
        """
        tile = cast("str", self.tile_id)
        store = self.datastore
        prepare_reference = self.decon_fiducial and (
            self.overwrite_outputs
            or store.local_image_path(tile, "decon_data", round=0) is None
        )
        if (
            not (refit or prepare_reference)
            and store.load_local_round_transform_zyx_um(tile, 0) is not None
        ):
            return

        crop = SPAWN.Value("i", self.crop_yx_decon)
        if prepare_reference:
            run_gpu_workers(self._register_rounds, (0,), self.num_gpus, crop)
            self.crop_yx_decon = crop.value
        rounds = range(1, store.num_rounds)
        run_gpu_workers(self._register_rounds, rounds, self.num_gpus, crop)
        self.crop_yx_decon = crop.value
        if self.perform_deformable_registration:
            run_gpu_workers(self._estimate_residuals, rounds, self.num_gpus)
        # register_all_tiles uses the reference affine to resume completed tiles.
        store.save_local_round_transform_zyx_um(np.eye(4), tile, 0)
        self._progress(f"Registered {tile} to {store.round_ids[0]}.")

    def _fiducial(self, round: int) -> np.ndarray:
        """Read a previously prepared fiducial for affine or SOFIMA registration.

        Parameters
        ----------
        round : int
            Zero-based acquisition round.
        """
        load = (
            self.datastore.load_local_deconvolved_image
            if self.decon_fiducial
            else self.datastore.load_local_corrected_image
        )
        return cast(
            "np.ndarray",
            load(cast("str", self.tile_id), round=round, return_future=False),
        )

    def _register_rounds(self, rounds: Sequence[int], crop: Synchronized[int]) -> None:
        """Prepare the reference or fit its affines to later rounds.

        Parameters
        ----------
        rounds : sequence of int
            The reference alone, or the moving rounds assigned to this GPU.
        crop : multiprocessing.sharedctypes.Synchronized
            Smallest successful RLGC crop across workers, in pixels.
        """
        from ist3d.utils.rlgc import clear_rlgc_caches

        if rounds[0] == 0:
            self._load_image(round=0)
            crop.value = self.crop_yx_decon
            return

        store = self.datastore
        tile = cast("str", self.tile_id)
        fixed = self._fiducial(0)
        if not self.decon_fiducial:
            fixed = fixed.astype(np.uint16, copy=False)
        for r in rounds:
            moving = self._load_image(round=r)
            transform = register_pair_to_fixed(
                fixed,
                moving.astype(np.float32, copy=False),
                spacing_zyx_um=store.voxel_size_zyx_um,
                diagnostics=self.registration_diagnostics,
            )
            store.save_local_round_transform_zyx_um(transform, tile, r)
            self._progress(f"Registered {tile} {store.round_ids[r]}.")
            del moving
            clear_rlgc_caches(clear_memory_pool=True)
        with crop.get_lock():
            crop.value = min(crop.value, self.crop_yx_decon)

    def _estimate_residuals(self, rounds: Sequence[int]) -> None:
        """Estimate SOFIMA displacements on the affine-aligned reference grid.

        Parameters
        ----------
        rounds : sequence of int
            Zero-based moving rounds with saved affine transforms.
        """
        from ist3d.utils.rlgc import clear_rlgc_caches

        tile = cast("str", self.tile_id)
        store = self.datastore
        fixed = self._fiducial(0).astype(np.float32, copy=False)
        for r in rounds:
            transform = store.load_local_round_transform_zyx_um(tile, r)
            warped = warp_array_to_reference_gpu(
                self._fiducial(r),
                transform_zyx_um=cast("np.ndarray", transform),
                spacing_zyx_um=store.voxel_size_zyx_um,
                reference_shape=fixed.shape,
                diagnostics=self.registration_diagnostics,
            )
            clear_rlgc_caches(clear_memory_pool=True)
            start = perf_counter()
            flow, metadata = estimate_sofima_flow_field_xyz_px(
                fixed, warped.astype(np.float32, copy=False), config=self.sofima_config
            )
            store.save_local_sofima_flow_field(
                flow,
                tile=tile,
                round=r,
                map_stride_zyx_px=metadata["map_stride_zyx_px"],
                map_box_start_xyz_px=metadata["map_box_start_xyz_px"],
                map_box_size_xyz_px=metadata["map_box_size_xyz_px"],
                reference_shape_zyx_px=fixed.shape,
                moving_shape_zyx_px=warped.shape,
                sofima_status=metadata["status"],
                valid_flow_vectors=metadata["valid_flow_vectors"],
            )
            _registration_diag(
                f"fiducial_sofima_done tile={tile} round={store.round_ids[r]} "
                f"status={metadata['status']} valid_flow_vectors={metadata['valid_flow_vectors']} "
                f"elapsed_s={perf_counter() - start:.2f}",
                enabled=self.registration_diagnostics,
            )
            del warped, flow
            clear_rlgc_caches(clear_memory_pool=True)

    @property
    def _readout_source(self) -> Literal["decon_data", "corrected_data"]:
        """Native input used for U-FISH and subsequent decoding."""
        return "decon_data" if self.decon_readout else "corrected_data"

    def _process_readouts(self) -> None:
        """Schedule missing predictions and deconvolutions of dedicated stains."""
        store = self.datastore
        tile = cast("str", self.tile_id)
        tasks: list[int | tuple[int, int]] = [
            bit
            for bit in range(store.num_bits)
            if self.overwrite_outputs
            or store.load_local_image_metadata(
                tile, bit=bit, image_name=PREDICTOR_IMAGE
            ).get("source_image")
            != self._readout_source
        ]
        if self.decon_readout:
            tasks.extend(
                (r, c)
                for r, c in store.auxiliary_channels
                if self.overwrite_outputs
                or store.local_image_path(tile, "decon_data", round=r, channel=c)
                is None
            )
        run_gpu_workers(self._prepare_readouts, tasks, self.num_gpus)

    def _prepare_readouts(self, tasks: Sequence[int | tuple[int, int]]) -> None:
        """Deconvolve selected channels and predict barcode spots on one GPU.

        Parameters
        ----------
        tasks : sequence of int or (int, int)
            Zero-based bits followed by dedicated stain (round, channel) pairs.
        """
        store = self.datastore
        tile = cast("str", self.tile_id)
        tile_index = store.tile_ids.index(tile)
        model = None
        for task in tasks:
            if isinstance(task, tuple):
                r, channel = task
                self._load_image(round=r, channel=channel)
                continue

            bit = task
            image = self._load_image(bit=bit)
            if model is None:
                os.environ["ORT_LOG_SEVERITY_LEVEL"] = "3"
                import onnxruntime as ort
                from ufish.api import UFish

                ort.set_default_logger_severity(3)
                model = UFish(device="cuda").load_weights()
            start = perf_counter()
            spots, prediction = model.predict(
                image, axes="zyx", blend_3d=False, batch_size=1
            )
            _registration_diag(
                f"bit_ufish tile={tile} bit={store.bit_ids[bit]} image_shape={image.shape} "
                f"spots={len(spots)} elapsed_s={perf_counter() - start:.2f}",
                enabled=self.registration_diagnostics,
            )
            spots = readout_spots(spots, image, prediction, tile_index, bit)
            store.save_local_feature_predictor_image(
                prediction, tile, bit, source_image=self._readout_source
            )
            store.save_local_feature_predictor_spots(spots, tile, bit)
            self._progress(f"Processed {tile} {store.bit_ids[bit]}.")
            del image, prediction, spots

    def load_global_fiducial_views(
        self, *, use_stored_global_transforms: bool = False
    ) -> list[DataTree]:
        """Load lazy first-round fiducials in datastore tile order.

        Parameters
        ----------
        use_stored_global_transforms : bool, default False
            Apply saved world corrections after stage and camera placement.
        """
        from multiview_stitcher import msi_utils, param_utils

        from ist3d.storage.mvs import tile_view

        store = self.datastore
        views = []
        for tile in store.tile_ids:
            position, camera = cast(
                "tuple[np.ndarray, np.ndarray]",
                store.load_local_stage_position_zyx_um(tile, 0),
            )
            view = tile_view(
                store.load_local_fusion_image(
                    tile, round=0, decon_fiducial=self.decon_fiducial
                ),
                store.voxel_size_zyx_um,
                position,
                camera,
            )
            if use_stored_global_transforms:
                affine, _, _ = store.load_global_coord_xforms_um(tile)
                msi_utils.set_affine_transform(
                    view,
                    param_utils.affine_to_xaffine(affine),
                    transform_key="global_registered",
                    base_transform_key="stage_metadata",
                )
            views.append(view)
        return views

    def global_register(
        self, create_max_proj_tiff: bool = True, *, fuse_segmentation: bool = True
    ) -> None:
        """Register first-round tiles in world coordinates and fuse their images.

        A single tile retains its stage origin and camera orientation with an
        identity global correction.

        Parameters
        ----------
        create_max_proj_tiff : bool, default True
            Also export the fiducial maximum-Z projection as OME-TIFF.
        fuse_segmentation : bool, default True
            Fuse configured stains on the fiducial world grid.
        """
        from multiview_stitcher import (
            msi_utils,
            param_utils,
            registration,
            spatial_image_utils,
        )

        store = self.datastore
        config = self.global_registration_config or GlobalRegistrationConfig()
        views = self.load_global_fiducial_views()
        if store.num_tiles == 1:
            transforms = [np.eye(4, dtype=np.float32)]
        else:
            self._progress(f"Registering {store.num_tiles} fiducial tiles.")
            transforms = registration.register(
                views,
                reg_channel_index=config.reg_channel_index,
                transform_key="stage_metadata",
                pre_registration_pruning_method=None,
                registration_binning=dict(
                    zip("zyx", config.registration_binning_zyx, strict=True)
                ),
                post_registration_do_quality_filter=config.post_registration_do_quality_filter,
                groupwise_resolution_kwargs={
                    "reference_view": config.reference_view,
                    "transform": config.transform,
                },
                n_parallel_pairwise_regs=config.n_parallel_pairwise_regs,
            )
        with store.edit_tile_scene():
            for tile, view, transform in zip(
                store.tile_ids, views, transforms, strict=True
            ):
                affine = np.asarray(transform).squeeze()
                if store.num_tiles > 1 and config.affine_round_decimals is not None:
                    affine = np.round(affine, config.affine_round_decimals)
                msi_utils.set_affine_transform(
                    view,
                    param_utils.affine_to_xaffine(affine),
                    transform_key="global_registered",
                    base_transform_key="stage_metadata",
                )
                sim = msi_utils.get_sim_from_msim(view)
                store.save_global_coord_xforms_um(
                    affine_zyx_um=affine,
                    origin_zyx_um=spatial_image_utils.get_origin_from_sim(
                        sim, asarray=True
                    ),
                    spacing_zyx_um=(
                        store.voxel_size_zyx_um
                        if store.num_tiles == 1
                        else spatial_image_utils.get_spacing_from_sim(sim, asarray=True)
                    ),
                    tile=tile,
                )
        self.fuse_global_fiducial_views(
            views,
            create_max_proj_tiff=create_max_proj_tiff,
            fuse_segmentation=fuse_segmentation,
        )

    def fuse_global_registered(
        self, create_max_proj_tiff: bool = True, *, fuse_segmentation: bool = True
    ) -> None:
        """Fuse saved tile placements, fitting them first if absent.

        Parameters
        ----------
        create_max_proj_tiff : bool, default True
            Also export the fiducial maximum-Z projection as OME-TIFF.
        fuse_segmentation : bool, default True
            Fuse configured stains on the fiducial world grid.
        """
        if self.datastore.load_global_coord_xforms_um(0)[0] is None:
            self.global_register(
                create_max_proj_tiff, fuse_segmentation=fuse_segmentation
            )
            return
        self.fuse_global_fiducial_views(
            self.load_global_fiducial_views(use_stored_global_transforms=True),
            create_max_proj_tiff=create_max_proj_tiff,
            fuse_segmentation=fuse_segmentation,
        )

    def fuse_global_fiducial_views(
        self,
        msims: list[DataTree],
        *,
        create_max_proj_tiff: bool = True,
        fuse_segmentation: bool = True,
    ) -> None:
        """Fuse registered views and save a calibrated maximum-Z projection.

        Parameters
        ----------
        msims : list of xarray.DataTree
            Multiview-stitcher images with global_registered transforms.
        create_max_proj_tiff : bool, default True
            Also export the fiducial maximum-Z projection as OME-TIFF.
        fuse_segmentation : bool, default True
            Fuse configured stains on the fiducial world grid.
        """
        from ist3d.storage.mvs import fuse_views_to_scene, fusion_batch_options

        store = self.datastore
        # Downsample square camera pixels toward the Z step in tenths of a pixel.
        z_step, pixel_size, _ = store.voxel_size_zyx_um
        fused_pixel = round_pixel_size_um(pixel_size * np.round(z_step / pixel_size, 1))
        config = self.global_registration_config or GlobalRegistrationConfig()
        options = fusion_batch_options(config.fusion_workers)
        self._progress("Fusing registered fiducials.")
        grid = fuse_views_to_scene(
            store,
            msims,
            fusion_type="fiducial",
            output_spacing={"z": z_step, "y": fused_pixel, "x": fused_pixel},
            batch_options=options,
            verbose=self.verbose >= 1,
        )
        if fuse_segmentation:
            self._fuse_segmentation_sources(grid, options)

        array, metadata = cast(
            "tuple[TensorStore, dict[str, Any]]",
            store.load_global_fused_image(return_future=None),
        )
        projection = max_projection_from_fused_array(array)
        store.save_global_fiducial_projection(
            projection,
            affine_zyx_um=metadata["affine_zyx_um"],
            origin_zyx_um=metadata["origin_zyx_um"],
            spacing_zyx_um=metadata["spacing_zyx_um"],
        )
        if create_max_proj_tiff:
            store.save_calibrated_tiff(
                projection,
                store.fiducial_projection_tiff_path,
                fused_pixel,
                tile_shape_yx=(1024, 1024),
            )
        store.datastore_state = {"GlobalRegistered": True, "Fused": True}
        self._progress("Finished global fiducial fusion.")

    def _fuse_segmentation_sources(
        self, grid: dict[str, Any], batch_options: dict[str, Any]
    ) -> None:
        """Fuse each distinct stain on the registered fiducial grid.

        Parameters
        ----------
        grid : dict
            Fiducial shape in pixels and world origin and spacing in micrometers.
        batch_options : dict
            Shared multiview-stitcher fusion worker options.
        """
        from ist3d.storage.mvs import fuse_views_to_scene, tile_view

        store = self.datastore
        for role, (r, channel) in store.segmentation_sources.items():
            if store.segmentation_fusion_type(role) != role:
                continue
            views = []
            for tile in store.tile_ids:
                position, camera = cast(
                    "tuple[np.ndarray, np.ndarray]",
                    store.load_local_stage_position_zyx_um(tile, 0),
                )
                global_affine, _, _ = store.load_global_coord_xforms_um(tile)
                local_affine = (
                    np.eye(4, dtype=np.float32)
                    if r == 0
                    else store.load_local_round_transform_zyx_um(tile, r)
                )
                if global_affine is None or local_affine is None:
                    raise RuntimeError(f"Missing registration for {tile}, {role}.")
                affine = round_to_world_affine_zyx_um(
                    position, camera, global_affine, local_affine
                )
                array = store.load_local_fusion_image(
                    tile,
                    round=r,
                    channel=channel,
                    decon_fiducial=self.decon_fiducial,
                    decon_readout=self.decon_readout,
                )
                views.append(
                    tile_view(
                        array,
                        store.voxel_size_zyx_um,
                        position,
                        affine,
                        transform_key="global_registered",
                    )
                )
            fuse_views_to_scene(
                store,
                views,
                fusion_type=role,
                output_stack_properties=grid,
                batch_options=batch_options,
                verbose=self.verbose >= 1,
            )
