"""Foreground/background normalization and soft-decision pixel decoding."""

import gc
import operator
import os
import shutil
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path
from random import sample
from typing import Literal

import cupy as cp
import numpy as np
import pandas as pd
import shapely
from cucim.skimage.measure import label
from cucim.skimage.measure import regionprops_table as gpu_regionprops_table
from cucim.skimage.morphology import remove_small_objects
from cupyx.scipy.ndimage import gaussian_filter
from cuvs.distance import pairwise_distance
from shapely.geometry import Polygon
from skimage.draw import polygon as rasterize_polygon
from skimage.measure import regionprops_table
from tqdm.auto import tqdm, trange

from ist3d.PixelDecoder import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_LOWPASS_SIGMA,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    PixelDecoder,
    _join_gpu_workers,
    _start_gpu_worker_process,
)
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.cosine import CosineOptimizationConfig
from ist3d.utils.dataio import time_stamp
from ist3d.utils.decode_warping import (
    optimizer_calibration_is_applicable,
    warp_bit_image_to_reference,
)
from ist3d.utils.imageprocessing import image_has_signal
from ist3d.utils.rlgc import _gpu_memory_budget
from ist3d.utils.spacing import round_spacing_um

warnings.filterwarnings(
    "ignore",
    message="Only one label was provided to `remove_small_objects`. Did you mean to use a boolean array?",
)


def decode_tiles_worker(
    datastore_path: Path,
    tile_indices: Sequence[int],
    gpu_id: int,
    merfish_bits: int,
    verbose: int,
    decode_mode: Literal["auto", "2d", "3d"],
    lowpass_sigma: Sequence[float],
    magnitude_threshold: Sequence[float],
    minimum_pixels: float,
    normalization_method: Literal["iterative", "global", "none"],
    decode_run_key: str | None = None,
    normalization_features: Literal["all", "cells"] = "cells",
) -> None:
    """Decode and save the assigned tiles on one GPU.

    Isolated workers use local GPU index 0; logs show its physical device.
    ``lowpass_sigma`` is in ZYX pixels.

    Parameters
    ----------
    datastore_path : Path
        Path to the qi2lab datastore containing the tiles to decode.
    tile_indices : Sequence[int]
        Datastore tile indices assigned to this worker.
    gpu_id : int
        Process-local CUDA device index. Isolated workers use 0; progress logs
        report the corresponding identifier in ``CUDA_VISIBLE_DEVICES`` instead.
    merfish_bits : int
        Number of MERFISH bits used by the decoder.
    verbose : int
        Print tile start and completion messages when at least 1.
    decode_mode : Literal['auto', '2d', '3d']
        Decode connected-component/filtering mode.
    lowpass_sigma : Sequence[float]
        Gaussian lowpass standard deviations in ZYX pixel units.
    magnitude_threshold : Sequence[float]
        Lower and upper pixel-trace magnitude thresholds.
    minimum_pixels : float
        Minimum connected-component size accepted as a transcript.
    normalization_method : Literal['iterative', 'global', 'none']
        Normalization source used for pixel traces.
    decode_run_key : str or None
        Optional run whose normalization and decoded outputs the worker uses.
    normalization_features : Literal['all', 'cells']
        Feature population used to fit normalization vectors.
    """
    import cupy as cp
    import torch

    torch.cuda.set_device(gpu_id)
    cp.cuda.Device(gpu_id).use()
    cp.cuda.Stream.null.synchronize()

    # CUDA renumbers each isolated worker's assigned GPU to local device 0.
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_label = (
        visible_devices.split(",")[gpu_id].strip() if visible_devices else str(gpu_id)
    )

    local_datastore = qi2labDataStore(datastore_path, validate=False)
    local_decoder = PixelDecoder(
        datastore=local_datastore,
        merfish_bits=merfish_bits,
        num_gpus=1,
        verbose=0,
        decode_mode=decode_mode,
        decode_run_key=decode_run_key,
        normalization_features=normalization_features,
    )

    if normalization_method != "none":
        local_decoder._load_global_normalization_vectors(
            gpu_id=gpu_id,
            lowpass_sigma=lowpass_sigma,
        )
    if normalization_method == "iterative":
        local_decoder._load_iterative_normalization_vectors(gpu_id=gpu_id)
    local_decoder._optimize_normalization_weights = False

    for tile_tracker, tile_idx in enumerate(tile_indices):
        if verbose >= 1:
            print(
                time_stamp(),
                f"GPU {gpu_label}: starting tile {tile_tracker + 1} of {len(tile_indices)} (tile index: {tile_idx}).",
                flush=True,
            )
        local_decoder.decode_one_tile(
            tile_idx=tile_idx,
            display_results=False,
            return_results=False,
            lowpass_sigma=lowpass_sigma,
            magnitude_threshold=magnitude_threshold,
            minimum_pixels=minimum_pixels,
            normalization_method=normalization_method,
            gpu_id=gpu_id,
        )

        local_decoder._save_barcodes()
        local_decoder._cleanup()
        if verbose >= 1:
            print(
                time_stamp(),
                f"GPU {gpu_label}: decoded and saved tile {tile_tracker + 1} of {len(tile_indices)} (tile index: {tile_idx}).",
                flush=True,
            )

    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def _optimize_norm_worker(
    datastore_path: Path,
    tile_indices: Sequence[int],
    gpu_id: int,
    merfish_bits: int,
    decode_mode: Literal["auto", "2d", "3d"],
    temp_dir: Path,
    iteration: int,
    lowpass_sigma: Sequence[float],
    magnitude_threshold: Sequence[float],
    minimum_pixels: float,
    excluded_gene_ids: Sequence[str],
    decode_run_key: str | None = None,
    normalization_features: Literal["all", "cells"] = "cells",
) -> None:
    """Run one normalization iteration for the assigned tiles on one GPU.

    Seed iteration zero with global normalization. Save per-tile features to
    ``temp_dir``.
    ``lowpass_sigma`` is in ZYX pixels.

    Parameters
    ----------
    datastore_path : Path
        Path to the existing datastore shared by the GPU workers.
    tile_indices : Sequence[int]
        Zero-based tile indices assigned to this worker.
    gpu_id : int
        CUDA device index used for decoding and normalization.
    merfish_bits : int
        Number of readout bits used from the codebook.
    decode_mode : Literal['auto', '2d', '3d']
        Decode connected-component/filtering mode.
    temp_dir : Path
        Directory for per-tile normalization Parquet outputs.
    iteration : int
        Zero-based normalization iteration; iteration zero starts from global estimates.
    lowpass_sigma : Sequence[float]
        Gaussian filter widths in Z, Y, X pixels.
    magnitude_threshold : Sequence[float]
        Lower and upper accepted pixel-vector magnitudes.
    minimum_pixels : float
        Minimum connected-component size in pixels.
    excluded_gene_ids : Sequence[str]
        Codebook gene IDs whose winning pixel assignments are suppressed during
        iterative optimization.
    decode_run_key : str or None
        Optional run whose normalization vectors the worker loads and updates.
    normalization_features : Literal['all', 'cells']
        Feature population used to fit normalization vectors.
    """
    import cupy as cp
    import torch

    torch.cuda.set_device(gpu_id)
    cp.cuda.Device(gpu_id).use()
    cp.cuda.Stream.null.synchronize()

    local_datastore = qi2labDataStore(datastore_path, validate=False)
    local_decoder = PixelDecoder(
        datastore=local_datastore,
        merfish_bits=merfish_bits,
        num_gpus=1,
        verbose=0,
        decode_mode=decode_mode,
        excluded_gene_ids=excluded_gene_ids,
        decode_run_key=decode_run_key,
        normalization_features=normalization_features,
    )

    local_decoder._load_global_normalization_vectors(
        gpu_id=gpu_id,
        lowpass_sigma=lowpass_sigma,
    )
    local_decoder._optimize_normalization_weights = True
    local_decoder._temp_dir = temp_dir

    # Seed the first iteration from global normalization, then refine iteratively.
    use_norm = iteration > 0
    for tile_idx in tile_indices:
        local_decoder.decode_one_tile(
            tile_idx=tile_idx,
            display_results=False,
            return_results=False,
            lowpass_sigma=lowpass_sigma,
            magnitude_threshold=magnitude_threshold,
            minimum_pixels=minimum_pixels,
            normalization_method="iterative" if use_norm else "global",
            gpu_id=gpu_id,
        )
        local_decoder._save_barcodes()

    local_decoder._optimize_normalization_weights = False

    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


class _IterativeDecoder(PixelDecoder):
    """Decode pixels with iterative median-based normalization."""

    def _initialize_decoder(
        self,
        excluded_gene_ids: Sequence[str] | None,
        normalization_features: Literal["all", "cells"] | None,
        cosine_config: CosineOptimizationConfig | None,
    ) -> None:
        """Initialize foreground and background normalization.

        Parameters
        ----------
        excluded_gene_ids : Sequence[str] or None
            Codewords suppressed during optimization.
        normalization_features : {'all', 'cells'} or None
            Training population. None selects cells.
        cosine_config : CosineOptimizationConfig or None
            CoSiD-only settings; must be None.
        """
        if cosine_config is not None:
            raise ValueError("cosine_config requires decoder='cosid'.")
        normalization_features = (
            "cells" if normalization_features is None else normalization_features
        )
        if normalization_features not in {"all", "cells"}:
            raise ValueError("normalization_features must be 'all' or 'cells'.")
        self._normalization_features = normalization_features
        self._load_codebook()
        (
            self._optimization_excluded_gene_ids,
            self._excluded_codeword_indices,
        ) = self._resolve_excluded_gene_ids(excluded_gene_ids)
        self._decoding_matrix = self._normalize_codebook(include_errors=False)
        self._barcode_count = self._decoding_matrix.shape[0]
        self._optimize_normalization_weights = False
        self._global_normalization_loaded = False
        self._iterative_normalization_loaded = False
        self._normalization_cell_polygons: list[Polygon] | None = None
        self._normalization_cell_segmentation_present = False
        self._normalization_cell_mask_cache: dict[
            tuple[str, tuple[int, ...], int], np.ndarray
        ] = {}

    def _load_normalization_cell_polygons(self) -> list[Polygon]:
        """Load valid global Cellpose polygons once for normalization masking."""
        if getattr(self, "_normalization_features", "cells") == "all":
            self._normalization_cell_segmentation_present = False
            return []
        cached = getattr(self, "_normalization_cell_polygons", None)
        if cached is not None:
            if not hasattr(self, "_normalization_cell_segmentation_present"):
                self._normalization_cell_segmentation_present = True
            return cached

        outlines = None
        segmentation_geometry_exists = (
            self._datastore.cellpose_global_rois_path().exists()
            or self._datastore.cellpose_outlines_path().exists()
        )

        if segmentation_geometry_exists:
            outlines = self._datastore.load_global_cellpose_roi_zip()
            if outlines is None:
                outlines = self._datastore.load_global_cellpose_outlines()

        polygons = []
        for coordinates in (outlines or {}).values():
            coordinate_array = np.asarray(coordinates, dtype=np.float64)
            if coordinate_array.ndim != 2 or coordinate_array.shape[1] < 2:
                continue
            polygon = Polygon(coordinate_array[:, :2])
            if not polygon.is_empty and polygon.is_valid and polygon.area > 0:
                polygons.append(polygon)

        self._normalization_cell_polygons = polygons
        self._normalization_cell_segmentation_present = segmentation_geometry_exists
        if polygons and getattr(self, "_verbose", 0) >= 1:
            print(
                time_stamp(),
                "Restricting global and iterative normalization to segmented cells.",
            )
        return polygons

    def _normalization_cell_mask_for_tile(
        self,
        *,
        tile_id: str,
        image_shape_zyx: Sequence[int],
    ) -> np.ndarray | None:
        """Rasterize global cell polygons into one tile's round-1 YX grid.

        Parameters
        ----------
        tile_id : str
            Datastore tile identifier whose first-round grid receives the mask.
        image_shape_zyx : Sequence[int]
            Decoding volume shape in ZYX pixels, after selecting the Z range.
        """
        polygons = self._load_normalization_cell_polygons()
        if not self._normalization_cell_segmentation_present:
            return None

        shape_zyx = tuple(int(value) for value in image_shape_zyx)
        cache_key = (str(tile_id), shape_zyx, int(self._z_range[0]))
        mask_cache = getattr(self, "_normalization_cell_mask_cache", None)
        if mask_cache is None:
            mask_cache = {}
            self._normalization_cell_mask_cache = mask_cache
        if cache_key in mask_cache:
            return mask_cache[cache_key]

        stage_metadata = self._datastore.load_local_stage_position_zyx_um(
            tile=tile_id,
            round=0,
        )
        stage_origin = np.zeros(3, dtype=np.float64)
        camera_to_stage = np.eye(4, dtype=np.float64)
        if stage_metadata is not None:
            stage_origin, camera_to_stage = stage_metadata
            stage_origin = np.asarray(stage_origin, dtype=np.float64)
            if stage_origin.size == 2:
                stage_origin = np.asarray(
                    [0.0, stage_origin[0], stage_origin[1]],
                    dtype=np.float64,
                )
            camera_to_stage = np.asarray(camera_to_stage, dtype=np.float64)

        affine, origin, spacing = self._datastore.load_global_coord_xforms_um(
            tile=tile_id
        )
        if affine is None:
            affine = np.eye(4, dtype=np.float64)
        if origin is None:
            origin = stage_origin
        if spacing is None:
            spacing = self._datastore.voxel_size_zyx_um
        affine = np.asarray(affine, dtype=np.float64)
        origin = np.asarray(origin, dtype=np.float64)
        spacing = round_spacing_um(spacing)
        if origin.size == 2:
            origin = np.asarray([0.0, origin[0], origin[1]], dtype=np.float64)

        pixel_to_physical = np.eye(4, dtype=np.float64)
        pixel_to_physical[:3, :3] = np.diag(spacing)
        pixel_to_physical[:3, 3] = origin
        pixel_to_global = affine @ camera_to_stage @ pixel_to_physical
        global_to_pixel = np.linalg.inv(pixel_to_global)

        source_z = float(self._z_range[0]) + (shape_zyx[0] - 1) / 2.0
        global_z = float((pixel_to_global @ np.asarray([source_z, 0.0, 0.0, 1.0]))[0])
        mask = np.zeros(shape_zyx[-2:], dtype=bool)
        for polygon in polygons:
            coordinates_xy = np.asarray(polygon.exterior.coords, dtype=np.float64)
            global_points = np.column_stack(
                (
                    np.full(coordinates_xy.shape[0], global_z),
                    coordinates_xy[:, 1],
                    coordinates_xy[:, 0],
                    np.ones(coordinates_xy.shape[0]),
                )
            )
            local_points = (global_to_pixel @ global_points.T).T
            rows, columns = rasterize_polygon(
                local_points[:, 1],
                local_points[:, 2],
                shape=mask.shape,
            )
            mask[rows, columns] = True

        mask_cache[cache_key] = mask
        return mask

    @staticmethod
    def _points_within_cell_polygons(
        global_x: np.ndarray,
        global_y: np.ndarray,
        polygons: Sequence[Polygon],
    ) -> np.ndarray:
        """Return whether each global XY point is covered by any cell polygon.

        Parameters
        ----------
        global_x : numpy.ndarray
            One-dimensional world X coordinates in micrometers.
        global_y : numpy.ndarray
            World Y coordinates in micrometers, matching ``global_x``.
        polygons : Sequence[Polygon]
            Cell outlines in the same world XY coordinate system.
        """
        inside = np.zeros(len(global_x), dtype=bool)
        finite = np.flatnonzero(np.isfinite(global_x) & np.isfinite(global_y))
        matches = shapely.STRtree(polygons).query(
            shapely.points(global_x[finite], global_y[finite]), predicate="covered_by"
        )
        inside[finite[matches[0]]] = True
        return inside

    @staticmethod
    def _normalization_pixels(image: object, cell_mask: object | None) -> object:
        """Flatten all voxels, or only voxels whose YX center lies in a cell.

        Parameters
        ----------
        image : numpy.ndarray or cupy.ndarray
            Image data in ZYX order.
        cell_mask : numpy.ndarray or cupy.ndarray or None
            Boolean YX mask selecting normalization pixels across all Z planes;
            None selects every voxel.
        """
        if cell_mask is None:
            return image.reshape(-1)
        return image[:, cell_mask].reshape(-1)

    def _restrict_barcodes_to_segmented_cells(
        self,
        barcodes: pd.DataFrame,
    ) -> pd.DataFrame:
        """Keep normalization barcodes inside cells when segmentation exists.

        Parameters
        ----------
        barcodes : pandas.DataFrame
            Normalization transcripts with ``global_x`` and ``global_y`` columns
            in micrometers.
        """
        polygons = self._load_normalization_cell_polygons()
        if not self._normalization_cell_segmentation_present or barcodes.empty:
            return barcodes
        if not polygons:
            return barcodes.iloc[0:0].copy()
        required_columns = {"global_x", "global_y"}
        if not required_columns.issubset(barcodes.columns):
            missing = sorted(required_columns.difference(barcodes.columns))
            raise ValueError(
                "Cell-restricted iterative normalization requires global "
                f"coordinates; missing columns: {missing}."
            )
        inside = self._points_within_cell_polygons(
            barcodes["global_x"].to_numpy(dtype=np.float64),
            barcodes["global_y"].to_numpy(dtype=np.float64),
            polygons,
        )
        return barcodes.loc[inside].copy()

    def _load_codebook(self) -> None:
        """Load the MERFISH codebook and the HW4/HD4 distance cutoff."""
        self._df_codebook = self._datastore.codebook.copy()
        self._df_codebook.fillna(0, inplace=True)
        bit_columns = self._df_codebook.columns[1 : self._n_merfish_bits + 1]
        on_counts = (
            self._df_codebook.loc[:, bit_columns]
            .to_numpy(dtype=np.int8, copy=False)
            .sum(axis=1)
        )
        self._df_codebook = self._df_codebook.loc[on_counts != 1].reset_index(drop=True)

        self._codebook_matrix = self._df_codebook.loc[:, bit_columns].to_numpy(
            dtype=int, copy=False
        )
        self._pixel_assignment_threshold = DEFAULT_DECODE_DISTANCE_THRESHOLD
        self._transcript_distance_threshold = DEFAULT_DECODE_DISTANCE_THRESHOLD

        self._blank_count = int(
            self._df_codebook["gene_id"]
            .astype("string")
            .str.lower()
            .str.startswith("blank", na=False)
            .sum()
        )
        self._gene_ids = self._df_codebook.iloc[:, 0].tolist()

    def _resolve_excluded_gene_ids(
        self,
        excluded_gene_ids: Sequence[str] | None,
    ) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Resolve requested gene IDs to stable full-codebook row indices.

        Parameters
        ----------
        excluded_gene_ids : Sequence[str] or None
            Case-sensitive codebook gene IDs to exclude during normalization;
            None excludes no codewords.
        """
        if not excluded_gene_ids:
            return (), ()

        requested = []
        seen = set()
        for value in excluded_gene_ids:
            gene_id = str(value).strip()
            if not gene_id or gene_id in seen:
                continue
            requested.append(gene_id)
            seen.add(gene_id)

        index_by_gene: dict[str, list[int]] = {}
        for index, value in enumerate(self._gene_ids):
            index_by_gene.setdefault(str(value), []).append(index)

        unknown = [gene_id for gene_id in requested if gene_id not in index_by_gene]
        if unknown:
            raise ValueError(
                "Optimization exclusion gene IDs are not present in the active "
                f"codebook: {', '.join(unknown)}. Matching is case-sensitive."
            )

        excluded_indices = tuple(
            index for gene_id in requested for index in index_by_gene[gene_id]
        )
        if len(excluded_indices) >= len(self._gene_ids):
            raise ValueError("Optimization exclusions cannot remove every codeword.")

        resolved_set = set(requested)
        resolved_gene_ids = tuple(
            str(gene_id) for gene_id in self._gene_ids if str(gene_id) in resolved_set
        )
        resolved_gene_ids = tuple(dict.fromkeys(resolved_gene_ids))
        return resolved_gene_ids, excluded_indices

    def _iterative_normalization_metadata(self) -> dict[str, object]:
        """Return provenance for the current iterative-normalization fit."""
        return {
            "scope": "iterative_optimization",
            "excluded_gene_ids": list(self._optimization_excluded_gene_ids),
            "codebook_sha256": self._codebook_fingerprint(),
            "normalization_features": getattr(self, "_normalization_features", "cells"),
        }

    def _normalization_features_match_metadata(
        self, metadata: dict[str, object] | None
    ) -> bool:
        """Check the feature population, treating untagged vectors as cell-based.

        Parameters
        ----------
        metadata : dict or None
            Saved normalization metadata. Missing ``normalization_features``
            identifies cell-based normalization.
        """
        cached_features = (
            metadata.get("normalization_features", "cells")
            if isinstance(metadata, dict)
            else "cells"
        )
        return cached_features == getattr(self, "_normalization_features", "cells")

    @staticmethod
    def _suppress_excluded_codeword_assignments(
        decoded_trace: object,
        codebook_index_trace: object,
        excluded_codeword_indices: Sequence[int],
    ) -> None:
        """Mark excluded winning assignments as background, without fallback.

        Parameters
        ----------
        decoded_trace : numpy.ndarray or cupy.ndarray
            Winning pixel assignments, modified in place to mark exclusions as -1.
        codebook_index_trace : numpy.ndarray or cupy.ndarray
            Full-codebook row index of each winning assignment.
        excluded_codeword_indices : Sequence[int]
            Full-codebook row indices whose winning assignments become background.
        """
        if not excluded_codeword_indices:
            return
        array_module = cp.get_array_module(decoded_trace)
        excluded_indices = array_module.asarray(
            excluded_codeword_indices,
            dtype=codebook_index_trace.dtype,
        )
        decoded_trace[array_module.isin(codebook_index_trace, excluded_indices)] = -1

    def _normalize_codebook(
        self, gpu_id: int = 0, include_errors: bool = False
    ) -> np.ndarray:
        """Normalize each codeword by L2 norm.

        Parameters
        ----------
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        include_errors : bool, default False
            Append normalized single-bit errors to the decoding matrix.

        Returns
        -------
        all_barcodes : np.ndarray
            normalized codebook
        """
        with cp.cuda.Device(gpu_id):
            barcode_set = cp.asarray(self._codebook_matrix[:, 0 : self._n_merfish_bits])
            magnitudes = cp.linalg.norm(barcode_set, axis=1, keepdims=True)
            magnitudes[magnitudes == 0] = 1

            if not include_errors:
                # Normalize directly using broadcasting
                normalized_barcodes = barcode_set / magnitudes
                return cp.asnumpy(normalized_barcodes)
            else:
                # Pre-compute the normalized barcodes
                normalized_barcodes = barcode_set / magnitudes

                # Initialize an empty list to hold all barcodes with single errors
                barcodes_with_single_errors = [normalized_barcodes]

                # Generate single-bit errors
                for bit_index in range(barcode_set.shape[1]):
                    flipped_barcodes = barcode_set.copy()
                    flipped_barcodes[:, bit_index] = 1 - flipped_barcodes[:, bit_index]
                    flipped_magnitudes = cp.sqrt(
                        cp.sum(flipped_barcodes**2, axis=1, keepdims=True)
                    )
                    flipped_magnitudes = cp.where(
                        flipped_magnitudes == 0, 1, flipped_magnitudes
                    )
                    normalized_flipped = flipped_barcodes / flipped_magnitudes
                    barcodes_with_single_errors.append(normalized_flipped)

                # Stack all barcodes (original normalized + with single errors)
                all_barcodes = cp.vstack(barcodes_with_single_errors)

                cp.cuda.Stream.null.synchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()

                return cp.asnumpy(all_barcodes)

    def _load_global_normalization_vectors(
        self,
        gpu_id: int = 0,
        recalculate: bool = False,
        tile_indices: Sequence[int] | None = None,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
    ) -> None:
        """Load or calculate global normalization and background vectors.

        Parameters
        ----------
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        recalculate : bool, default False
            Recompute global normalization/background vectors instead of
            reusing cached datastore values.
        tile_indices : Sequence[int], optional
            Explicit tile indices to use when recalculating.
        lowpass_sigma : Sequence[float], default = (3, 1, 1)
            Lowpass sigma applied to ``data * prediction`` before estimating
            the global background and foreground normalization vectors.
        """
        self._global_normalization_loaded = False
        with cp.cuda.Device(gpu_id):
            normalization_vector, background_vector, metadata = (
                self._datastore.load_decode_normalization_vectors(
                    self._decode_run_key, "global", include_metadata=True
                )
            )
            if (
                not recalculate
                and normalization_vector is not None
                and background_vector is not None
                and self._normalization_features_match_metadata(metadata)
            ):
                normalization_vector = np.asarray(normalization_vector)
                background_vector = np.asarray(background_vector)
                if (
                    normalization_vector.ndim != 1
                    or background_vector.ndim != 1
                    or normalization_vector.size < self._n_merfish_bits
                    or background_vector.size < self._n_merfish_bits
                    or not np.all(np.isfinite(normalization_vector))
                    or not np.all(np.isfinite(background_vector))
                    or np.any(normalization_vector <= 0)
                ):
                    raise ValueError(
                        "Cached normalization vectors must be finite one-dimensional "
                        "arrays covering every bit, with positive normalization values."
                    )
                self._global_normalization_vector = cp.asarray(normalization_vector)
                self._global_background_vector = cp.asarray(background_vector)
                self._global_normalization_loaded = True
            else:
                self._global_normalization_vectors(
                    gpu_id=gpu_id,
                    tile_indices=tile_indices,
                    lowpass_sigma=lowpass_sigma,
                )

            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _global_normalization_vectors(
        self,
        low_percentile_cut: float = 10.0,
        high_percentile_cut: float = 90.0,
        hot_pixel_threshold: int = 50000,
        gpu_id: int = 0,
        tile_indices: Sequence[int] | None = None,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
    ) -> None:
        """Calculate global normalization and background vectors.

        Parameters
        ----------
        low_percentile_cut : float, default 10.0
            Lower percentile cut for background estimation.
        high_percentile_cut : float, default 90.0
            Upper percentile cut for normalization estimation.
        hot_pixel_threshold : int, default 50000
            Threshold for hot pixel removal.
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        tile_indices : Sequence[int], optional
            Explicit tile indices to use. If omitted, up to five random tiles
            are sampled from the datastore.
        lowpass_sigma : Sequence[float], default = (3, 1, 1)
            Lowpass sigma applied to ``data * prediction`` before estimating
            background and foreground normalization vectors. When global
            Cellpose polygons are present and normalization_features='cells',
            percentile samples include only tile pixels inside those cells
            (extruded across Z). The 'all' setting uses all tile pixels.
        """
        with cp.cuda.Device(gpu_id):
            effective_lowpass_sigma = self._effective_lowpass_sigma(lowpass_sigma)
            if tile_indices is not None:
                random_tiles = [
                    self._datastore.tile_ids[tile_idx] for tile_idx in tile_indices
                ]
            elif len(self._datastore.tile_ids) > 5:
                random_tiles = sample(self._datastore.tile_ids, 5)
            else:
                random_tiles = self._datastore.tile_ids

            normalization_vector = cp.ones(
                len(self._datastore.bit_ids), dtype=cp.float32
            )
            background_vector = cp.zeros(len(self._datastore.bit_ids), dtype=cp.float32)

            if self._verbose >= 1:
                print("calculate normalizations")
                iterable_bits = enumerate(
                    tqdm(self._datastore.bit_ids, desc="bit", leave=False)
                )
            else:
                iterable_bits = enumerate(self._datastore.bit_ids)

            for bit_idx, bit_id in iterable_bits:
                all_images = []
                all_cell_masks = []

                if self._verbose >= 1:
                    iterable_tiles = tqdm(
                        random_tiles, desc="loading tiles", leave=False
                    )
                else:
                    iterable_tiles = random_tiles

                for tile_id in iterable_tiles:
                    readout_image = self._datastore.load_local_readout_image(
                        tile=tile_id, bit=bit_id, return_future=False
                    )
                    feature_predictor_image = (
                        self._datastore.load_local_feature_predictor_image(
                            tile=tile_id, bit=bit_id, return_future=False
                        )
                    )
                    _ex_wvl, em_wvl = self._datastore.load_local_wavelengths_um(
                        tile=tile_id,
                        bit=bit_id,
                    )

                    current_image = np.asarray(
                        readout_image, dtype=np.float32
                    ) * np.asarray(feature_predictor_image, dtype=np.float32)
                    current_image = warp_bit_image_to_reference(
                        current_image,
                        datastore=self._datastore,
                        tile=tile_id,
                        bit_id=bit_id,
                        emission_wavelength_um=em_wvl,
                        gpu_id=gpu_id,
                    )
                    current_image = cp.asarray(current_image, dtype=cp.float32)
                    current_image[current_image > hot_pixel_threshold] = cp.median(
                        current_image[current_image.shape[0] // 2, :, :]
                    ).astype(cp.float32)
                    current_image = current_image[self._z_slice, :, :]
                    current_image = self._lowpass_image(
                        current_image,
                        sigma=effective_lowpass_sigma,
                    )
                    all_cell_masks.append(
                        self._normalization_cell_mask_for_tile(
                            tile_id=tile_id,
                            image_shape_zyx=current_image.shape,
                        )
                    )
                    all_images.append(cp.asnumpy(current_image).astype(np.float32))
                    del current_image
                    cp.get_default_memory_pool().free_all_blocks()
                    gc.collect()

                all_images = np.array(all_images)

                if self._verbose >= 1:
                    iterable_tiles = enumerate(
                        tqdm(random_tiles, desc="background est.", leave=False)
                    )
                else:
                    iterable_tiles = enumerate(random_tiles)

                low_pixels = []
                for tile_idx, _ in iterable_tiles:
                    current_image = cp.asarray(
                        all_images[tile_idx, :], dtype=cp.float32
                    )
                    cell_mask = all_cell_masks[tile_idx]
                    selected_pixels = self._normalization_pixels(
                        current_image,
                        None if cell_mask is None else cp.asarray(cell_mask),
                    )
                    if selected_pixels.size == 0:
                        del current_image, selected_pixels
                        continue
                    low_cutoff = cp.percentile(selected_pixels, low_percentile_cut)
                    low_pixels.append(
                        selected_pixels[selected_pixels < low_cutoff].astype(cp.float32)
                    )
                    del current_image, selected_pixels
                    cp.get_default_memory_pool().free_all_blocks()
                    gc.collect()

                low_pixels = (
                    cp.concatenate(low_pixels, axis=0)
                    if low_pixels
                    else cp.empty((0,), dtype=cp.float32)
                )
                if low_pixels.size > 0:
                    background_vector[bit_idx] = cp.median(low_pixels)
                else:
                    background_vector[bit_idx] = 0

                del low_pixels
                cp.get_default_memory_pool().free_all_blocks()
                gc.collect()

                if self._verbose >= 1:
                    iterable_tiles = enumerate(
                        tqdm(random_tiles, desc="normalization est.", leave=False)
                    )
                else:
                    iterable_tiles = enumerate(random_tiles)

                high_pixels = []
                for tile_idx, _ in iterable_tiles:
                    current_image = (
                        cp.asarray(all_images[tile_idx, :], dtype=cp.float32)
                        - background_vector[bit_idx]
                    )
                    current_image[current_image < 0] = 0
                    cell_mask = all_cell_masks[tile_idx]
                    selected_pixels = self._normalization_pixels(
                        current_image,
                        None if cell_mask is None else cp.asarray(cell_mask),
                    )
                    if selected_pixels.size == 0:
                        del current_image, selected_pixels
                        continue
                    high_cutoff = cp.percentile(
                        selected_pixels,
                        high_percentile_cut,
                    )
                    high_pixels.append(
                        selected_pixels[selected_pixels > high_cutoff].astype(
                            cp.float32
                        )
                    )

                    del current_image, selected_pixels
                    cp.get_default_memory_pool().free_all_blocks()
                    gc.collect()

                high_pixels = (
                    cp.concatenate(high_pixels, axis=0)
                    if high_pixels
                    else cp.empty((0,), dtype=cp.float32)
                )
                if high_pixels.size > 0:
                    normalization_vector[bit_idx] = cp.median(high_pixels)
                else:
                    normalization_vector[bit_idx] = 1

                del high_pixels
                cp.get_default_memory_pool().free_all_blocks()
                gc.collect()

            self._datastore.save_decode_normalization_vectors(
                self._decode_run_key,
                "global",
                cp.asnumpy(normalization_vector).astype(np.float32),
                cp.asnumpy(background_vector).astype(np.float32),
                decode_mode=self._effective_decode_mode,
                metadata={
                    "normalization_features": getattr(
                        self, "_normalization_features", "cells"
                    )
                },
            )

            self._global_background_vector = background_vector
            self._global_normalization_vector = normalization_vector
            self._global_normalization_loaded = True

            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _load_iterative_normalization_vectors(self, gpu_id: int = 0) -> None:
        """Load or calculate iterative normalization and background vectors.

        Parameters
        ----------
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        """
        self._iterative_normalization_loaded = False
        with cp.cuda.Device(gpu_id):
            normalization_vector, background_vector, metadata = (
                self._datastore.load_decode_normalization_vectors(
                    self._decode_run_key, "iterative", include_metadata=True
                )
            )
            expected_fingerprint = (
                metadata.get("codebook_sha256") if isinstance(metadata, dict) else None
            )
            if (
                expected_fingerprint is not None
                and expected_fingerprint != self._codebook_fingerprint()
            ):
                raise ValueError(
                    "Cached iterative normalization vectors were fitted with a "
                    "different active codebook. Re-run iterative optimization."
                )
            if normalization_vector is not None and background_vector is not None:
                if not self._normalization_features_match_metadata(metadata):
                    raise ValueError(
                        "Cached iterative normalization uses a different "
                        "normalization_features setting. Re-run qi2lab-decode "
                        "without --skip-optimization to fit the selected features."
                    )
                normalization_vector = np.asarray(normalization_vector)
                background_vector = np.asarray(background_vector)
                if (
                    normalization_vector.ndim != 1
                    or background_vector.ndim != 1
                    or normalization_vector.size < self._n_merfish_bits
                    or background_vector.size < self._n_merfish_bits
                    or not np.all(np.isfinite(normalization_vector))
                    or not np.all(np.isfinite(background_vector))
                    or np.any(normalization_vector <= 0)
                ):
                    raise ValueError(
                        "Cached normalization vectors must be finite one-dimensional "
                        "arrays covering every bit, with positive normalization values."
                    )
                self._iterative_normalization_vector = cp.asarray(normalization_vector)
                self._iterative_background_vector = cp.asarray(background_vector)
                self._iterative_normalization_loaded = True
            else:
                if getattr(self, "_df_barcodes_loaded", None) is None:
                    raise ValueError(
                        "Iterative normalization is not available for this decode "
                        "run. Run iterative optimization before decoding."
                    )
                self._iterative_normalization_vectors(gpu_id=gpu_id)

            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _iterative_normalization_vectors(self, gpu_id: int = 0) -> None:
        """Calculate iterative normalization and background vectors.

        With normalization_features='cells' and Cellpose segmentation present,
        the loaded temporary transcript table is restricted to global XY
        positions inside cells. The 'all' setting uses the full transcript table.

        Parameters
        ----------
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        """
        with cp.cuda.Device(gpu_id):
            keep = ~(
                self._df_barcodes_loaded["gene_id"]
                .astype("string")
                .str.lower()
                .str.startswith("blank", na=False)
            )

            df_barcodes_loaded_no_blanks = self._df_barcodes_loaded[keep]

            if (
                self._iterative_background_vector is None
                and self._iterative_normalization_vector is None
            ):
                old_iterative_background_vector = np.round(
                    cp.asnumpy(
                        self._global_background_vector[0 : self._n_merfish_bits]
                    ),
                    1,
                )
                old_iterative_normalization_vector = np.round(
                    cp.asnumpy(
                        self._global_normalization_vector[0 : self._n_merfish_bits]
                    ),
                    1,
                )
            else:
                old_iterative_background_vector = np.asarray(
                    cp.asnumpy(self._iterative_background_vector)
                )
                old_iterative_normalization_vector = np.asarray(
                    cp.asnumpy(self._iterative_normalization_vector)
                )

            bit_columns = [
                col
                for col in df_barcodes_loaded_no_blanks.columns
                if col.startswith("bit") and col.endswith("_mean_intensity")
            ]

            if df_barcodes_loaded_no_blanks.empty or not bit_columns:
                self._datastore.save_decode_normalization_vectors(
                    self._decode_run_key,
                    "iterative",
                    old_iterative_normalization_vector.astype(np.float32),
                    old_iterative_background_vector.astype(np.float32),
                    decode_mode=self._effective_decode_mode,
                    metadata=self._iterative_normalization_metadata(),
                )
                self._iterative_normalization_vector = (
                    old_iterative_normalization_vector
                )
                self._iterative_background_vector = old_iterative_background_vector
                self._iterative_normalization_loaded = True
                return

            barcode_intensities = []
            barcode_background = []
            for _index, row in df_barcodes_loaded_no_blanks.iterrows():
                selected_columns = [
                    f"bit{int(row['on_bit_1']):02d}_mean_intensity",
                    f"bit{int(row['on_bit_2']):02d}_mean_intensity",
                    f"bit{int(row['on_bit_3']):02d}_mean_intensity",
                    f"bit{int(row['on_bit_4']):02d}_mean_intensity",
                ]

                selected_dict = {
                    col: (row[col] if col in selected_columns else None)
                    for col in bit_columns
                }
                not_selected_dict = {
                    col: (row[col] if col not in selected_columns else None)
                    for col in bit_columns
                }

                barcode_intensities.append(selected_dict)
                barcode_background.append(not_selected_dict)

            df_barcode_intensities = pd.DataFrame(barcode_intensities)
            df_barcode_background = pd.DataFrame(barcode_background)

            df_barcode_intensities = df_barcode_intensities.reindex(
                sorted(df_barcode_intensities.columns), axis=1
            )
            df_barcode_background = df_barcode_background.reindex(
                sorted(df_barcode_background.columns), axis=1
            )

            barcode_based_normalization_vector = np.round(
                df_barcode_intensities.median(skipna=True).to_numpy(
                    dtype=np.float32, copy=True
                ),
                1,
            )
            barcode_based_background_vector = np.round(
                df_barcode_background.median(skipna=True).to_numpy(
                    dtype=np.float32, copy=True
                ),
                1,
            )

            barcode_based_normalization_vector = np.nan_to_num(
                barcode_based_normalization_vector, 1.0
            )
            barcode_based_normalization_vector = np.where(
                barcode_based_normalization_vector == 0.0,
                1.0,
                barcode_based_normalization_vector,
            )
            barcode_based_background_vector = np.nan_to_num(
                barcode_based_background_vector, 0.0
            )

            diff_iterative_background_vector = np.round(
                np.abs(
                    barcode_based_background_vector - old_iterative_background_vector
                ),
                1,
            )
            diff_iterative_normalization_vector = np.round(
                np.abs(
                    barcode_based_normalization_vector
                    - old_iterative_normalization_vector
                ),
                1,
            )
            self._datastore.save_decode_normalization_vectors(
                self._decode_run_key,
                "iterative",
                barcode_based_normalization_vector.astype(np.float32),
                barcode_based_background_vector.astype(np.float32),
                decode_mode=self._effective_decode_mode,
                metadata=self._iterative_normalization_metadata(),
            )

            if self._verbose > 1:
                print(time_stamp(), "Normalizations updated.")
                print("---")
                print(f"Background delta: {diff_iterative_background_vector}")
                print(f"Background estimate: {barcode_based_background_vector}")
                print("---")
                print(f"Foreground delta: {diff_iterative_normalization_vector}")
                print(f"Foreground estimate: {barcode_based_normalization_vector}")
                print("---")
                print(f"Num. barcodes: {len(df_barcodes_loaded_no_blanks)}")
                print("---")

            self._iterative_normalization_vector = barcode_based_normalization_vector
            self._iterative_background_vector = barcode_based_background_vector
            self._iterative_normalization_loaded = True

            del df_barcodes_loaded_no_blanks
            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _load_bit_data(
        self,
        *,
        gpu_id: int = 0,
    ) -> None:
        """Load prediction-weighted readout data for all bits in the tile.

        Parameters
        ----------
        gpu_id : int, default=0
            CUDA device ID used for decode-time warping.
        """
        if self._verbose > 1:
            print("load raw data")
            iterable_bits = tqdm(
                self._datastore.bit_ids[0 : self._n_merfish_bits],
                desc="bit",
                leave=False,
            )
        elif self._verbose >= 1:
            iterable_bits = tqdm(
                self._datastore.bit_ids[0 : self._n_merfish_bits],
                desc="loading",
                leave=False,
            )
        else:
            iterable_bits = self._datastore.bit_ids[0 : self._n_merfish_bits]

        images = []
        for bit_id in iterable_bits:
            readout_image = self._datastore.load_local_readout_image(
                tile=self._tile_idx,
                bit=bit_id,
            )
            feature_predictor_image = (
                self._datastore.load_local_feature_predictor_image(
                    tile=self._tile_idx,
                    bit=bit_id,
                )
            )

            feature_predictor_array = feature_predictor_image.result()
            readout_array = readout_image.result()
            _ex_wvl, em_wvl = self._datastore.load_local_wavelengths_um(
                tile=self._tile_idx,
                bit=bit_id,
            )
            prediction_weighted = np.asarray(
                readout_array, dtype=np.float32
            ) * np.asarray(feature_predictor_array, dtype=np.float32)
            warped_data = warp_bit_image_to_reference(
                prediction_weighted,
                datastore=self._datastore,
                tile=self._tile_idx,
                bit_id=bit_id,
                emission_wavelength_um=em_wvl,
                gpu_id=gpu_id,
            )
            images.append(warped_data[self._z_slice, :, :])
            del feature_predictor_array, readout_array

        self._image_data = np.stack(images, axis=0)
        self._load_tile_coordinates()

        del images
        gc.collect()

    def _lowpass_image(
        self,
        image: cp.ndarray,
        sigma: Sequence[float] | None,
    ) -> cp.ndarray:
        """
        Apply lowpass filtering to one prediction-weighted bit image.

        Parameters
        ----------
        image : cupy.ndarray
            Prediction-weighted image in Z, Y, X order.
        sigma : Sequence[float] or None
            Lowpass sigma in the sampled image coordinates. If None or any
            element is zero, the image is returned unchanged.

        Returns
        -------
        cupy.ndarray
            Filtered image. No post-filter intensity rescaling is applied.
        """
        if sigma is None or np.any(np.asarray(sigma, dtype=float) == 0):
            return image
        if self._is_3D:
            return gaussian_filter(image, sigma=sigma)

        filtered = cp.empty_like(image)
        for z_idx in range(image.shape[0]):
            filtered[z_idx, :, :] = gaussian_filter(
                image[z_idx, :, :],
                sigma=(sigma[1], sigma[2]),
            )
        return filtered

    def _lp_filter(
        self,
        gpu_id: int = 0,
        sigma: Sequence[float] = DEFAULT_DECODE_LOWPASS_SIGMA,
    ) -> None:
        """Apply low-pass filter to the raw data.

        Parameters
        ----------
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        sigma : Sequence[float], default (3, 1, 1)
            Gaussian standard deviations in ZYX pixels.
        """
        with cp.cuda.Device(gpu_id):
            self._image_data_lp = self._image_data.copy()

            if self._verbose > 1:
                print("lowpass filter")
                iterable_lp = tqdm(
                    range(self._image_data_lp.shape[0]), desc="bit", leave=False
                )
            elif self._verbose >= 1:
                iterable_lp = tqdm(
                    range(self._image_data_lp.shape[0]), desc="lowpass", leave=False
                )
            else:
                iterable_lp = range(self._image_data_lp.shape[0])

            for i in iterable_lp:
                image_data_cp = cp.asarray(self._image_data[i, :], dtype=cp.float32)
                filtered_cp = self._lowpass_image(image_data_cp, sigma=sigma)
                self._image_data_lp[i, :, :, :] = cp.asnumpy(filtered_cp)
                del filtered_cp

            self._filter_type = "lp"

            del image_data_cp
            del self._image_data
            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _effective_lowpass_sigma(
        self, sigma: Sequence[float] | None
    ) -> tuple[float, float, float] | None:
        """Return a validated sigma tuple for lowpass filtering.

        Parameters
        ----------
        sigma : Sequence[float] or None
            Gaussian standard deviations in ZYX pixels; None disables filtering.
        """
        if sigma is None:
            return None
        sigma_zyx = tuple(float(v) for v in sigma)
        if len(sigma_zyx) != 3:
            raise ValueError("lowpass_sigma must contain three values: z, y, x.")
        return sigma_zyx

    @staticmethod
    def _scale_pixel_traces(
        pixel_traces: np.ndarray | cp.ndarray,
        background_vector: np.ndarray | cp.ndarray,
        normalization_vector: np.ndarray | cp.ndarray,
        merfish_bits: int = 16,
        gpu_id: int = 0,
    ) -> cp.ndarray:
        """Scale pixel traces using background and normalization vectors.

        Parameters
        ----------
        pixel_traces : np.ndarray or cp.ndarray
            Pixel traces to scale.
        background_vector : np.ndarray or cp.ndarray
            Background vector.
        normalization_vector : np.ndarray or cp.ndarray
            Normalization vector.
        merfish_bits : int, default = 16
            Number of MERFISH bits. Default 16. Assume MERFISH bits are [0, merfish_bits].
        gpu_id : int, default = 0
            CUDA device index used for this operation.

        Returns
        -------
        scaled_traces : cp.ndarray
            Scaled pixel traces.
        """
        with cp.cuda.Device(gpu_id):
            if isinstance(pixel_traces, np.ndarray):
                pixel_traces = cp.asarray(pixel_traces, dtype=cp.float32)
            if isinstance(background_vector, np.ndarray):
                background_vector = cp.asarray(background_vector, dtype=cp.float32)
            if isinstance(normalization_vector, np.ndarray):
                normalization_vector = cp.asarray(
                    normalization_vector, dtype=cp.float32
                )

            background_vector = background_vector[0:merfish_bits]
            normalization_vector = normalization_vector[0:merfish_bits]

            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

            return (
                pixel_traces - background_vector[:, cp.newaxis]
            ) / normalization_vector[:, cp.newaxis]

    @staticmethod
    def _clip_pixel_traces(
        pixel_traces: np.ndarray | cp.ndarray,
        clip_lower: float = 0.0,
        clip_upper: float = 1.0,
        gpu_id: int = 0,
    ) -> cp.ndarray:
        """Clip pixel traces to a range.

        Parameters
        ----------
        pixel_traces : np.ndarray or cp.ndarray
            Pixel traces to clip.
        clip_lower : float, default 0.0
            clip lower bound.
        clip_upper : float, default 1.0
            clip upper bound.
        gpu_id : int, default = 0
            CUDA device index used for this operation.

        Returns
        -------
        clipped_traces : cp.ndarray
            Clipped pixel traces.
        """
        with cp.cuda.Device(gpu_id):
            clipped = cp.clip(pixel_traces, clip_lower, clip_upper, pixel_traces)
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            return clipped

    @staticmethod
    def _normalize_pixel_traces(
        pixel_traces: np.ndarray | cp.ndarray, gpu_id: int = 0
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Normalize pixel traces by L2 norm.

        Parameters
        ----------
        pixel_traces : np.ndarray or cp.ndarray
            Pixel traces to normalize.
        gpu_id : int, default = 0
            CUDA device index used for this operation.

        Returns
        -------
        normalized_traces : cp.ndarray
            Normalized pixel traces.
        norms : cp.ndarray
            L2 norms of pixel traces.
        """
        with cp.cuda.Device(gpu_id):
            if isinstance(pixel_traces, np.ndarray):
                pixel_traces = cp.asarray(pixel_traces, dtype=cp.float32)

            norms = cp.linalg.norm(pixel_traces, axis=0)
            norms = cp.where(norms == 0, np.inf, norms)
            normalized_traces = pixel_traces / norms
            norms = cp.where(norms == np.inf, -1, norms)

            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

            return normalized_traces, norms

    @staticmethod
    def _calculate_distances(
        pixel_traces: np.ndarray | cp.ndarray,
        codebook_matrix: np.ndarray | cp.ndarray,
        gpu_id: int = 0,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Calculate distances between pixel traces and codebook matrix.

        Parameters
        ----------
        pixel_traces : np.ndarray or cp.ndarray
            Pixel traces.
        codebook_matrix : np.ndarray or cp.ndarray
            Codebook matrix.
        gpu_id : int, default = 0
            CUDA device index used for this operation.

        Returns
        -------
        min_distances : cp.ndarray
            Minimum distances.
        min_indices : cp.ndarray
            Minimum indices.
        """
        with cp.cuda.Device(gpu_id):
            if isinstance(pixel_traces, np.ndarray):
                pixel_traces = cp.asarray(pixel_traces, dtype=cp.float32)
            if isinstance(codebook_matrix, np.ndarray):
                codebook_matrix = cp.asarray(codebook_matrix, dtype=cp.float32)

            distances = cp.ascontiguousarray(
                cp.zeros(
                    (pixel_traces.shape[1], codebook_matrix.shape[0]), dtype=cp.float32
                )
            )
            pairwise_distance(
                cp.ascontiguousarray(pixel_traces.T),
                cp.ascontiguousarray(codebook_matrix),
                metric="euclidean",
                out=distances,
            )

            min_indices = cp.argmin(distances, axis=1)
            min_distances = cp.min(distances, axis=1)

            del pixel_traces, codebook_matrix
            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

            return min_distances, min_indices

    def _decode_pixels(
        self,
        magnitude_threshold: Sequence[float] = (1.1, 2.0),
        gpu_id: int = 0,
    ) -> None:
        """Decode pixels using the decoding matrix.

        Parameters
        ----------
        magnitude_threshold : Sequence[float], default (1.1, 2.0)
            Inclusive lower and upper pixel-trace L2 magnitudes.
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        """
        with cp.cuda.Device(gpu_id):
            if self._filter_type == "lp":
                original_shape = self._image_data_lp.shape
                self._decoded_image = np.zeros((original_shape[1:]), dtype=np.int16)
                self._magnitude_image = np.zeros((original_shape[1:]), dtype=np.float16)
                self._scaled_pixel_images = np.zeros((original_shape), dtype=np.float16)
                self._distance_image = np.zeros((original_shape[1:]), dtype=np.float16)
            else:
                original_shape = self._image_data.shape
                self._decoded_image = np.zeros((original_shape[1:]), dtype=np.int16)
                self._magnitude_image = np.zeros((original_shape[1:]), dtype=np.float16)
                self._scaled_pixel_images = np.zeros((original_shape), dtype=np.float16)
                self._distance_image = np.zeros((original_shape[1:]), dtype=np.float16)

            if self._verbose > 1:
                print("decode pixels")
                iterable_z = tqdm(range(original_shape[1]), desc="z", leave=False)
            elif self._verbose >= 1:
                iterable_z = tqdm(
                    range(original_shape[1]), desc="decoding", leave=False
                )
            else:
                iterable_z = range(original_shape[1])

            for z_idx in iterable_z:
                if self._filter_type == "lp":
                    z_plane_shape = self._image_data_lp[:, z_idx, :].shape
                    scaled_pixel_traces = (
                        cp.asarray(self._image_data_lp[:, z_idx, :])
                        .reshape(self._n_merfish_bits, -1)
                        .astype(cp.float32)
                    )
                else:
                    z_plane_shape = self._image_data[:, z_idx, :].shape
                    scaled_pixel_traces = (
                        cp.asarray(self._image_data[:, z_idx, :])
                        .reshape(self._n_merfish_bits, -1)
                        .astype(cp.float32)
                    )

                if self._iterative_normalization_loaded:
                    scaled_pixel_traces = self._scale_pixel_traces(
                        scaled_pixel_traces,
                        self._iterative_background_vector,
                        self._iterative_normalization_vector,
                        self._n_merfish_bits,
                        gpu_id=gpu_id,
                    )
                elif self._global_normalization_loaded:
                    scaled_pixel_traces = self._scale_pixel_traces(
                        scaled_pixel_traces,
                        self._global_background_vector,
                        self._global_normalization_vector,
                        self._n_merfish_bits,
                        gpu_id=gpu_id,
                    )

                scaled_pixel_traces = self._clip_pixel_traces(
                    scaled_pixel_traces, gpu_id=gpu_id
                )
                normalized_pixel_traces, pixel_magnitude_trace = (
                    self._normalize_pixel_traces(scaled_pixel_traces, gpu_id=gpu_id)
                )
                distance_trace, codebook_index_trace = self._calculate_distances(
                    normalized_pixel_traces, self._decoding_matrix, gpu_id=gpu_id
                )

                del normalized_pixel_traces
                gc.collect()
                cp.cuda.Stream.null.synchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()

                decoded_trace = cp.full(distance_trace.shape[0], -1, dtype=cp.int16)
                mask_trace = distance_trace <= self._pixel_assignment_threshold
                decoded_trace[mask_trace] = codebook_index_trace[mask_trace]
                decoded_trace[pixel_magnitude_trace < magnitude_threshold[0]] = -1
                decoded_trace[pixel_magnitude_trace > magnitude_threshold[1]] = -1
                self._suppress_excluded_codeword_assignments(
                    decoded_trace,
                    codebook_index_trace,
                    self._excluded_codeword_indices,
                )

                self._decoded_image[z_idx, :] = cp.asnumpy(
                    cp.reshape(cp.round(decoded_trace, 5), z_plane_shape[1:])
                )
                self._magnitude_image[z_idx, :] = cp.asnumpy(
                    cp.reshape(cp.round(pixel_magnitude_trace, 5), z_plane_shape[1:])
                )
                self._scaled_pixel_images[:, z_idx, :] = cp.asnumpy(
                    cp.reshape(cp.round(scaled_pixel_traces, 5), z_plane_shape)
                )
                self._distance_image[z_idx, :] = cp.asnumpy(
                    cp.reshape(cp.round(distance_trace, 5), z_plane_shape[1:])
                )

                del (
                    decoded_trace,
                    pixel_magnitude_trace,
                    scaled_pixel_traces,
                    distance_trace,
                )
                gc.collect()
                cp.cuda.Stream.null.synchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()

    @staticmethod
    def _warp_pixel(
        pixel_space_point: np.ndarray,
        spacing: np.ndarray,
        origin: np.ndarray,
        affine: np.ndarray,
        camera_to_stage_affine: np.ndarray | None = None,
    ) -> np.ndarray:
        """Warp pixel space point to physical space point.

        Parameters
        ----------
        pixel_space_point : np.ndarray
            Native Z, Y, X pixel coordinates, including any crop offset.
        spacing : np.ndarray
            Z, Y, X voxel sizes in micrometers.
        origin : np.ndarray
            Z, Y, X image origin in micrometers, before the camera transform.
        affine : np.ndarray
            4x4 global physical transform, applied after the camera transform.
        camera_to_stage_affine : np.ndarray | None, optional
            Camera-to-stage affine transform from datastore stage metadata.

        Returns
        -------
        transformed_space_point : np.ndarray
            Global Z, Y, X coordinates in micrometers.
        """
        physical_space_point = pixel_space_point * spacing + origin
        if camera_to_stage_affine is not None:
            physical_space_point = (
                np.asarray(camera_to_stage_affine)
                @ np.array([*list(physical_space_point), 1])
            )[:-1]
        transformed_space_point = (
            np.array(affine) @ np.array([*list(physical_space_point), 1])
        )[:-1]

        return transformed_space_point

    def _extract_barcodes(
        self, minimum_pixels: int = 3, maximum_pixels: int = 500, gpu_id: int = 0
    ) -> None:
        """Extract connected-component transcripts from the decoded image.

        Parameters
        ----------
        minimum_pixels : int, default 3
            Minimum number of pixels for a barcode.
        maximum_pixels : int, default 500
            Maximum number of pixels for a barcode.
        gpu_id : int, default = 0
            CUDA device index used for this operation.

        Notes
        -----
        After connected-component extraction, each transcript is annotated with
        ``distance_min`` from the voxelwise distance image and filtered locally
        against the exact transcript-distance threshold before saving.
        """
        self._df_barcodes = pd.DataFrame()

        with cp.cuda.Device(gpu_id):
            if self._verbose > 1:
                print("extract barcodes")

            decoded_image_cp = cp.asarray(self._decoded_image, dtype=cp.int16)
            if self._optimize_normalization_weights:
                if self._filter_type == "lp":
                    intensity_image = self._image_data_lp.transpose(1, 2, 3, 0)
                else:
                    intensity_image = self._image_data.transpose(1, 2, 3, 0)
            else:
                intensity_image = self._scaled_pixel_images.transpose(1, 2, 3, 0)

            if self._verbose > 1:
                print("")
                print("label image")
            if self._is_3D:
                # create label image for all valid codewords at once
                codewords_label_image_cp = label(
                    decoded_image_cp, background=-1, connectivity=3
                ).astype(cp.int32, copy=False)
            else:
                z = decoded_image_cp.shape[0]
                codewords_label_image_cp = cp.zeros(
                    decoded_image_cp.shape, dtype=cp.int32
                )

                offset = 0
                for zi in range(z):
                    lab2d, n = label(
                        decoded_image_cp[zi],
                        background=-1,
                        connectivity=2,
                        return_num=True,
                    )
                    lab2d = lab2d.astype(cp.int32, copy=False)

                    # make globally unique, keep background as 0
                    if n:
                        codewords_label_image_cp[zi] = cp.where(
                            lab2d != 0, lab2d + offset, 0
                        )
                        offset += int(n)

            if self._verbose > 1:
                print("remove large")
            pixel_counts = cp.bincount(codewords_label_image_cp.ravel())
            large_labels = cp.where(pixel_counts > maximum_pixels)[0]
            large_labels = large_labels[large_labels != 0]  # exclude background

            if large_labels.size:
                codewords_label_image_cp[
                    cp.isin(codewords_label_image_cp, large_labels)
                ] = 0

            if self._verbose > 1:
                print("remove small")
            codewords_label_image_cp = remove_small_objects(
                codewords_label_image_cp, max_size=max(int(minimum_pixels) - 1, 0)
            )

            props_distance = gpu_regionprops_table(
                codewords_label_image_cp,
                intensity_image=cp.asarray(self._distance_image, dtype=cp.float32),
                properties=["label", "intensity_min", "area"],
            )
            df_distance = pd.DataFrame(
                {
                    key: (
                        cp.asnumpy(value)
                        if isinstance(value, cp.ndarray)
                        else np.asarray(value)
                    )
                    for key, value in props_distance.items()
                }
            )
            if not df_distance.empty:
                df_distance = df_distance[df_distance["area"] > 0].copy()
                df_distance = df_distance.sort_values("label").reset_index(drop=True)
                df_distance = df_distance.rename(
                    columns={"intensity_min": "distance_min"}
                )

            # Move labels to CPU for the existing regionprops path.
            codewords_label_image = cp.asnumpy(codewords_label_image_cp)

            del decoded_image_cp
            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()

            if self._verbose > 1:
                print("regionprops table")

            props = regionprops_table(
                codewords_label_image,
                intensity_image=intensity_image,
                properties=[
                    "label",
                    "area",
                    "centroid",
                    "intensity_mean",
                    "inertia_tensor_eigvals",
                ],
            )
            df_barcode = pd.DataFrame(props)

            props_magnitude = regionprops_table(
                codewords_label_image,
                intensity_image=self._magnitude_image,
                properties=["label", "intensity_mean"],
            )
            df_magnitude = pd.DataFrame(props_magnitude)

            if not df_distance.empty:
                df_barcode = df_barcode.merge(
                    df_distance[["label", "distance_min"]],
                    on="label",
                    how="left",
                )

            if not df_magnitude.empty:
                df_magnitude = df_magnitude.rename(
                    columns={"intensity_mean": "magnitude_mean"}
                )
                df_barcode = df_barcode.merge(
                    df_magnitude[["label", "magnitude_mean"]],
                    on="label",
                    how="left",
                )

            df_barcode = df_barcode[df_barcode["area"] > 0.1].reset_index(drop=True)
            if "distance_min" not in df_barcode.columns:
                df_barcode["distance_min"] = np.nan

            labels_flat = codewords_label_image.ravel()
            decoded_flat = self._decoded_image.ravel()

            max_label = int(labels_flat.max())
            label_to_id = np.full(max_label + 1, -1, dtype=np.int16)

            order = np.argsort(labels_flat, kind="mergesort")
            labels_sorted = labels_flat[order]
            decoded_sorted = decoded_flat[order]

            uniq_labels, first_idx = np.unique(labels_sorted, return_index=True)
            label_to_id[uniq_labels] = decoded_sorted[first_idx]
            label_to_id[0] = -1

            region_labels = df_barcode["label"].to_numpy(dtype=np.int64)
            decoded_ids = label_to_id[region_labels].astype(np.int32, copy=False)
            df_barcode["decoded_id"] = decoded_ids
            df_barcode = df_barcode[df_barcode["decoded_id"] >= 0].reset_index(
                drop=True
            )

            # barcode_id is 1-based, matches old code
            df_barcode["barcode_id"] = df_barcode["decoded_id"].astype(np.int32) + 1
            df_barcode["gene_id"] = [
                self._gene_ids[x]
                for x in df_barcode["decoded_id"].to_numpy(dtype=np.int32)
            ]
            df_barcode["tile_idx"] = self._tile_idx

            # Precompute on-bits per codeword once (vectorized)
            # Assumes codebook_matrix is shape (n_codewords, n_bits), bool or 0/1
            codebook_bool = self._codebook_matrix.astype(bool, copy=False)
            _n_codewords, _n_bits = codebook_bool.shape

            # Exactly 4 on-bits per codeword after codebook validation.
            on_bits_0based = np.argsort(~codebook_bool, axis=1)[:, :4].astype(np.int32)
            on_bits_1based = on_bits_0based + 1
            sel = df_barcode["decoded_id"].to_numpy(dtype=np.int32)
            on_sel = on_bits_1based[sel]  # shape (n_regions, 4)

            df_barcode["on_bit_1"] = on_sel[:, 0]
            df_barcode["on_bit_2"] = on_sel[:, 1]
            df_barcode["on_bit_3"] = on_sel[:, 2]
            df_barcode["on_bit_4"] = on_sel[:, 3]
            n_on = 4

            df_barcode = df_barcode.rename(
                columns={"centroid-0": "z", "centroid-1": "y", "centroid-2": "x"}
            )
            if self._z_crop:
                df_barcode["z"] = self._decoded_z_to_source_z(df_barcode["z"])

            df_barcode["tile_z"] = np.round(df_barcode["z"], 0).astype(int)
            df_barcode["tile_y"] = np.round(df_barcode["y"], 0).astype(int)
            df_barcode["tile_x"] = np.round(df_barcode["x"], 0).astype(int)

            pts = df_barcode[["z", "y", "x"]].to_numpy(copy=True)
            for pt_idx in range(pts.shape[0]):
                pts[pt_idx, :] = self._warp_pixel(
                    pts[pt_idx, :].copy(),
                    self._spacing,
                    self._origin,
                    self._affine,
                    self._camera_to_stage_affine,
                )

            df_barcode["global_z"] = np.round(pts[:, 0], 2)
            df_barcode["global_y"] = np.round(pts[:, 1], 2)
            df_barcode["global_x"] = np.round(pts[:, 2], 2)

            for i in range(1, self._n_merfish_bits + 1):
                src = f"intensity_mean-{i - 1}"
                dst = f"bit{i:02d}_mean_intensity"
                if src in df_barcode.columns:
                    df_barcode = df_barcode.rename(columns={src: dst})

            # Build a dense matrix of bit means: shape (n_regions, n_bits)
            bit_cols = [
                f"bit{i:02d}_mean_intensity" for i in range(1, self._n_merfish_bits + 1)
            ]
            bit_means = df_barcode[bit_cols].to_numpy(dtype=np.float64, copy=False)

            total_sum = bit_means.sum(axis=1)

            on0 = (
                df_barcode[["on_bit_1", "on_bit_2", "on_bit_3", "on_bit_4"]].to_numpy(
                    dtype=np.int32
                )
                - 1
            )  # shape (n_regions, 4)
            signal_vals = np.take_along_axis(bit_means, on0, axis=1)  # (n_regions, 4)
            signal_sum = signal_vals.sum(axis=1)
            denom = float(self._n_merfish_bits - 4)

            df_barcode["signal_mean"] = signal_sum / float(n_on)
            df_barcode["bkd_mean"] = (total_sum - signal_sum) / denom
            df_barcode["s-b_mean"] = df_barcode["signal_mean"] - df_barcode["bkd_mean"]
            df_barcode = df_barcode.drop(columns=["label", "decoded_id"])
            df_barcode = df_barcode[
                df_barcode["distance_min"] <= self._transcript_distance_threshold
            ].reset_index(drop=True)

            if self._df_barcodes.empty:
                self._df_barcodes = df_barcode.copy()
            else:
                if not df_barcode.empty:
                    self._df_barcodes = pd.concat(
                        [self._df_barcodes, df_barcode], ignore_index=True
                    )

            # Cleanup
            del (
                codewords_label_image,
                codewords_label_image_cp,
                props,
                props_distance,
                props_magnitude,
                df_distance,
                df_magnitude,
                df_barcode,
            )
            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _save_barcodes(self) -> None:
        """Save barcodes to datastore."""
        if self._verbose > 1:
            print("save barcodes")

        if self._optimize_normalization_weights:
            decoded_dir_path = self._temp_dir
            decoded_dir_path.mkdir(parents=True, exist_ok=True)
            temp_decoded_path = decoded_dir_path / Path(
                "tile" + str(self._tile_idx).zfill(3) + "_temp_decoded.parquet"
            )
            self._df_barcodes.to_parquet(temp_decoded_path)
        else:
            super()._save_barcodes()

    def _prepare_normalization_state(
        self,
        normalization_method: Literal["iterative", "global", "none"],
        *,
        gpu_id: int = 0,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
    ) -> None:
        """Load the requested normalization vectors for pixel decoding.

        ``lowpass_sigma`` is in ZYX pixels and matches decoding preprocessing
        when global normalization must be recalculated.

        Parameters
        ----------
        normalization_method : Literal['iterative', 'global', 'none']
            Normalization vectors to load.
        gpu_id : int
            CUDA device index used for decoding and normalization.
        lowpass_sigma : Sequence[float], default = (3, 1, 1)
            Lowpass sigma used when global normalization needs to be
            recalculated, keeping normalization preprocessing aligned with
            decoding preprocessing.
        """
        if normalization_method == "iterative":
            self._load_iterative_normalization_vectors(gpu_id=gpu_id)
        elif normalization_method == "global":
            self._iterative_normalization_loaded = False
            self._load_global_normalization_vectors(
                gpu_id=gpu_id,
                lowpass_sigma=lowpass_sigma,
            )
        elif normalization_method == "none":
            self._iterative_normalization_loaded = False
            self._global_normalization_loaded = False
        else:
            raise ValueError(
                "normalization_method must be one of 'iterative', 'global', "
                f"'none'. Got {normalization_method!r}."
            )

    def _load_all_barcodes(self) -> None:
        """Load local transcripts or temporary normalization features."""
        if not self._optimize_normalization_weights:
            super()._load_all_barcodes()
            return
        decoded_dir_path = self._temp_dir

        tile_files = decoded_dir_path.glob("*.parquet")
        tile_files = sorted(tile_files, key=operator.attrgetter("name"))

        if self._verbose >= 1:
            iterable_files = tqdm(tile_files, desc="tile", leave=False)
        else:
            iterable_files = tile_files

        tile_data = [pd.read_parquet(parquet_file) for parquet_file in iterable_files]
        self._df_barcodes_loaded = pd.concat(tile_data)
        self._barcodes_filtered = False

        if self._df_barcodes_loaded.empty:
            if "gene_id" not in self._df_barcodes_loaded.columns:
                self._df_barcodes_loaded["gene_id"] = pd.Series(dtype="string")
            for column in ("distance_min", "magnitude_mean", "area"):
                if column not in self._df_barcodes_loaded.columns:
                    self._df_barcodes_loaded[column] = pd.Series(dtype=np.float32)

        self._df_barcodes_loaded = self._df_barcodes_loaded[
            self._df_barcodes_loaded["gene_id"].notna()
            & self._df_barcodes_loaded["gene_id"].astype(str).str.strip().ne("")
        ]
        if self._optimize_normalization_weights:
            self._df_barcodes_loaded = self._restrict_barcodes_to_segmented_cells(
                self._df_barcodes_loaded
            )
        if "distance_min" not in self._df_barcodes_loaded.columns:
            raise ValueError(
                "Decoded transcripts are missing 'distance_min'. "
                "Re-decode local transcript parquet files with the exact two-threshold caller."
            )

    def _display_results(self) -> None:
        """Display image, normalized pixels, labels, magnitude, and distance in NDV."""
        from ist3d.viewer.diagnostics import show_diagnostic_images

        show_diagnostic_images(
            {
                "image": self._image_data_lp,
                "scaled pixels": self._scaled_pixel_images,
                "decoded": self._decoded_image,
                "magnitude": self._magnitude_image,
                "distance": self._distance_image,
            },
            [self._axial_step, self._pixel_size, self._pixel_size],
        )

    def _cleanup(self) -> None:
        """Cleanup memory."""
        for gpu_id in range(self._num_gpus):
            cp.cuda.Device(gpu_id).use()
            cp.cuda.Device(gpu_id).synchronize()
            try:
                if self._filter_type == "lp":
                    del self._image_data_lp
                else:
                    del self._image_data
            except AttributeError:
                pass

            try:
                del (
                    self._scaled_pixel_images,
                    self._decoded_image,
                    self._distance_image,
                    self._magnitude_image,
                )
            except AttributeError:
                pass

            try:
                del self._df_barcodes
            except AttributeError:
                pass
            if self._barcodes_filtered:
                try:
                    del self._df_filtered_barcodes
                except AttributeError:
                    pass

            gc.collect()
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _decode_one_tile(
        self,
        tile_idx: int = 0,
        gpu_id: int = 0,
        display_results: bool = False,
        return_results: bool = False,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
        magnitude_threshold: Sequence[float] | None = None,
        minimum_pixels: float | None = None,
        *,
        normalization_method: Literal["iterative", "global", "none"] = "iterative",
    ) -> tuple[np.ndarray, ...] | None:
        """Decode one tile.

        Helper function to decode one tile. Can also display results in NDV or return results as np.ndarray.

        Parameters
        ----------
        tile_idx : int, default 0
            Tile index.
        gpu_id : int, default 0
            GPU ID to use for decoding.
        display_results : bool, default False
            Display results in NDV.
        return_results : bool, default False
            Return results as np.ndarray
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            Gaussian standard deviations in ZYX pixels; None disables filtering.
        magnitude_threshold : Sequence[float] or None, optional
            Inclusive lower and upper pixel-trace L2 magnitudes. None uses
            (1.5, 10.0).
        minimum_pixels : float, optional
            Minimum number of pixels for a barcode.
        normalization_method : {"iterative", "global", "none"}, default "iterative"
            Normalization source for pixel traces. ``iterative`` uses cached or
            calculated iterative normalization, ``global`` uses global
            normalization, and ``none`` decodes unnormalized traces.

        Returns
        -------
        tuple[np.ndarray,...]
            If return_results is True, returns a tuple of np.ndarray containing the following:
            1. Image data (filtered or unfiltered).
            2. Scaled pixel images.
            3. Magnitude image.
            4. Distance image.
            5. Decoded image.
        """
        with cp.cuda.Device(gpu_id):
            if magnitude_threshold is None:
                magnitude_threshold = DEFAULT_DECODE_MAGNITUDE_THRESHOLD
            if minimum_pixels is None:
                minimum_pixels = self._default_minimum_pixels()
            self._prepare_normalization_state(
                normalization_method=normalization_method,
                gpu_id=gpu_id,
                lowpass_sigma=lowpass_sigma,
            )

            self._tile_idx = tile_idx
            self._load_bit_data(
                gpu_id=gpu_id,
            )
            self._filter_type = "raw"
            effective_lowpass_sigma = self._effective_lowpass_sigma(lowpass_sigma)
            if effective_lowpass_sigma is not None and not np.any(
                np.asarray(effective_lowpass_sigma, dtype=float) == 0
            ):
                self._lp_filter(
                    sigma=effective_lowpass_sigma,
                    gpu_id=gpu_id,
                )
            self._decode_pixels(
                magnitude_threshold=magnitude_threshold,
                gpu_id=gpu_id,
            )
            self._extract_barcodes(minimum_pixels=minimum_pixels, gpu_id=gpu_id)

            if display_results:
                if not (self._df_barcodes.empty):
                    print(f"Number of extracted barcodes: {len(self._df_barcodes)}")
                else:
                    print("No barcodes extracted.")
                self._display_results()
            if return_results:
                if self._filter_type == "lp":
                    return (
                        self._image_data_lp,
                        self._scaled_pixel_images,
                        self._magnitude_image,
                        self._distance_image,
                        self._decoded_image,
                    )
                else:
                    return (
                        self._image_data,
                        self._scaled_pixel_images,
                        self._magnitude_image,
                        self._distance_image,
                        self._decoded_image,
                    )

    def _select_normalization_tiles(
        self, count: int, tile_indices: Sequence[int] | None = None
    ) -> list[int]:
        """Sample tiles once each until enough contain fiducial signal or none remain.

        Explicit indices restrict the candidates and preserve their order. Screen
        the requested Z range and, when present, the round-1 cell mask. Use fewer
        tiles with a warning if the candidates are exhausted; fail if none qualify.

        Parameters
        ----------
        count : int
            Requested number of signal-containing tiles when sampling the datastore.
        tile_indices : Sequence[int] or None, default None
            Explicit zero-based candidate tile indices in the desired order. If given,
            inspect all unique candidates rather than limiting selection to ``count``.
        """
        if count < 1:
            raise ValueError("The normalization tile count must be at least 1.")
        all_tiles = list(range(len(self._datastore.tile_ids)))
        candidates = (
            list(dict.fromkeys(tile_indices))
            if tile_indices is not None
            else sample(all_tiles, len(all_tiles))
        )
        if any(tile < 0 or tile >= len(all_tiles) for tile in candidates):
            raise ValueError("Normalization tile index is outside the datastore.")
        target = (
            len(candidates) if tile_indices is not None else min(count, len(candidates))
        )
        selected = []
        for tile in candidates:
            tile_id = self._datastore.tile_ids[tile]
            image = self._datastore.load_local_fiducial_image(
                tile=tile_id, round=0, return_future=False
            )[self._z_slice]
            mask = self._normalization_cell_mask_for_tile(
                tile_id=tile_id, image_shape_zyx=image.shape
            )
            if image_has_signal(image, mask=mask):
                selected.append(tile)
            if len(selected) == target:
                break
        if not selected:
            raise ValueError(
                "No normalization tiles contain fiducial signal above background."
            )
        if len(selected) < target:
            warnings.warn(
                f"Only {len(selected)} of {target} requested normalization tiles contain signal; "
                "using all available signal tiles.",
                stacklevel=2,
            )
        return selected

    def _fit_normalization(
        self,
        n_random_tiles: int = 5,
        n_iterations: int = 10,
        minimum_pixels: float | None = None,
        *,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
        magnitude_threshold: Sequence[float] | None = None,
        tile_indices: Sequence[int] | None = None,
        estimate_chromatic_affines: bool | None = None,
        excluded_gene_ids: Sequence[str] | None = None,
    ) -> None:
        """Refine normalization vectors using exact-called transcripts.

        In 2D mode, collapse adjacent-plane calibration calls within one X
        pixel in XY and one Z step before updating the vectors.

        Parameters
        ----------
        n_random_tiles : int, default 5
            Target number of random tiles with fiducial signal above background.
        n_iterations : int, default 10
            Number of iterations.
        minimum_pixels : float, optional
            Minimum number of pixels for a barcode.
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            Gaussian standard deviations in ZYX pixels; None disables filtering.
        magnitude_threshold : Sequence[float] or None, optional
            Inclusive lower and upper pixel-trace L2 magnitudes. None uses
            (1.5, 10.0).
        tile_indices : Sequence[int], optional
            Explicit candidate tile indices to screen for normalization. If omitted,
            sample without replacement until ``n_random_tiles`` qualify or tiles run out.
        estimate_chromatic_affines : bool or None, optional
            If True, estimate chromatic affine transforms after each iterative
            decoding round. If None, use the instance setting supplied at
            construction.
        excluded_gene_ids : Sequence[str] or None, optional
            Codebook gene IDs to suppress during iterative decoding. Excluded
            codewords remain in the nearest-neighbor search but their winning
            assignments are marked as background.
        """
        if self._num_gpus < 1:
            raise RuntimeError("No GPUs allocated.")
        if magnitude_threshold is None:
            magnitude_threshold = DEFAULT_DECODE_MAGNITUDE_THRESHOLD
        if minimum_pixels is None:
            minimum_pixels = self._default_minimum_pixels()
        (
            self._optimization_excluded_gene_ids,
            excluded_codeword_indices,
        ) = self._resolve_excluded_gene_ids(excluded_gene_ids)
        if excluded_codeword_indices and self._verbose >= 1:
            print(
                "Excluding codewords from iterative optimization: "
                + ", ".join(self._optimization_excluded_gene_ids)
            )
        blank_exclusions = [
            gene_id
            for gene_id in self._optimization_excluded_gene_ids
            if gene_id.lower().startswith("blank")
        ]
        if blank_exclusions:
            warnings.warn(
                "Blank codewords already do not contribute to iterative "
                "normalization; excluding them only suppresses their temporary "
                "assignments: " + ", ".join(blank_exclusions),
                stacklevel=2,
            )
        random_tiles = self._select_normalization_tiles(n_random_tiles, tile_indices)

        # preload global normalization once
        self._iterative_background_vector = None
        self._iterative_normalization_vector = None
        self._global_background_vector = None
        self._optimize_normalization_weights = True
        run_chromatic_estimation = (
            self._estimate_chromatic_affines
            if estimate_chromatic_affines is None
            else bool(estimate_chromatic_affines)
        )
        if run_chromatic_estimation and not optimizer_calibration_is_applicable(
            self._datastore.load_chromatic_affine_transforms_zyx_um()
        ):
            self._update_chromatic_affines({})
        self._load_global_normalization_vectors(
            gpu_id=0,
            recalculate=True,
            tile_indices=random_tiles,
            lowpass_sigma=lowpass_sigma,
        )
        if self._decode_run_key is None:
            temp_dir = Path(tempfile.mkdtemp())
        else:
            temp_dir = self._datastore.decoded_temporary_dir(self._decode_run_key)
            temp_dir.mkdir(parents=True, exist_ok=True)
        self._temp_dir = temp_dir

        # split the same set of tiles each iteration
        chunk_size = (len(random_tiles) + self._num_gpus - 1) // self._num_gpus

        if self._verbose >= 1:
            iterator = trange(n_iterations, desc="Iterative normalization")
        else:
            iterator = range(n_iterations)

        for iteration in iterator:
            iteration_temp_dir = (
                self._datastore.decoded_temporary_dir(
                    self._decode_run_key,
                    iteration=iteration,
                )
                if self._decode_run_key is not None
                else temp_dir
            )
            iteration_temp_dir.mkdir(parents=True, exist_ok=True)
            self._temp_dir = iteration_temp_dir
            # launch one process per GPU
            processes = []
            for gpu in range(self._num_gpus):
                start = gpu * chunk_size
                end = min(start + chunk_size, len(random_tiles))
                subset = random_tiles[start:end]
                if not subset:
                    continue
                p = _start_gpu_worker_process(
                    target=_optimize_norm_worker,
                    args=(
                        self._datastore_path,
                        subset,
                        0,
                        self._n_merfish_bits,
                        self._decode_mode,
                        iteration_temp_dir,
                        iteration,
                        lowpass_sigma,
                        magnitude_threshold,
                        minimum_pixels,
                        self._optimization_excluded_gene_ids,
                        self._decode_run_key,
                        getattr(self, "_normalization_features", "cells"),
                    ),
                    physical_gpu_id=gpu,
                )
                processes.append(p)

            _join_gpu_workers(processes, "Iterative normalization")

            with cp.cuda.Device(0):
                # gather results and update
                self._load_all_barcodes()
                if not (self._is_3D):
                    self._remove_duplicates_within_tile(
                        radius_xy=self._datastore.voxel_size_zyx_um[-1]
                    )
                if run_chromatic_estimation:
                    with _gpu_memory_budget(0):
                        correspondences = {}
                        if not self._df_barcodes_loaded.empty:
                            for tile, table in self._df_barcodes_loaded.groupby(
                                "tile_idx", sort=False
                            ):
                                for (
                                    wavelength,
                                    pairs,
                                ) in self._chromatic_pairs_from_barcodes(
                                    int(tile), table
                                ).items():
                                    correspondences.setdefault(wavelength, []).append(
                                        pairs
                                    )
                        self._update_chromatic_affines(correspondences)
                        del correspondences
                self._load_global_normalization_vectors(
                    gpu_id=0,
                    lowpass_sigma=lowpass_sigma,
                )
                self._iterative_normalization_vectors(gpu_id=0)
                del self._global_background_vector, self._global_normalization_vector
                gc.collect()
                cp.cuda.Stream.null.synchronize()
                cp.get_default_memory_pool().free_all_blocks()
                cp.get_default_pinned_memory_pool().free_all_blocks()

        # cleanup temp files, etc.
        self._cleanup()
        self._optimize_normalization_weights = False
        if self._decode_run_key is None:
            shutil.rmtree(temp_dir)

    def _decode_all_tiles(
        self,
        assign_to_cells: bool = True,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
        magnitude_threshold: Sequence[float] | None = None,
        minimum_pixels: float | None = None,
        *,
        normalization_method: Literal["iterative", "global", "none"] = "iterative",
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        target_gross_misid_rate: float = 0.05,
    ) -> None:
        """Decode all tiles and filter the collapsed transcripts.

        Parameters
        ----------
        assign_to_cells : bool, default True
            Assign transcripts to segmented cells.
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            Gaussian standard deviations in ZYX pixels; None disables filtering.
        magnitude_threshold : Sequence[float] or None, optional
            Inclusive lower and upper pixel-trace L2 magnitudes. None uses
            (1.5, 10.0).
        minimum_pixels : float or None, default None
            Minimum component size, using the 2D or 3D default when None.
        normalization_method : {"iterative", "global", "none"}, default "iterative"
            Normalization source for pixel traces.
        duplicate_radius_xy : float or None, default None
            XY radius in microns for within-tile duplicate collapse. None uses
            three X pixels.
        duplicate_radius_z : float or None, default None
            Z radius in microns for within-tile duplicate collapse. None uses
            one Z step.
        target_gross_misid_rate : float, default 0.05
            Gross misidentification-rate target for blank-fraction filtering.
        """
        if self._num_gpus < 1:
            raise RuntimeError("No GPUs allocated.")
        if magnitude_threshold is None:
            magnitude_threshold = DEFAULT_DECODE_MAGNITUDE_THRESHOLD
        if minimum_pixels is None:
            minimum_pixels = self._default_minimum_pixels()
        # All workers share one run's cached vectors. Calculate them once
        # before spawning workers so they cannot race to replace the cache.
        if normalization_method != "none":
            self._load_global_normalization_vectors(
                gpu_id=0, lowpass_sigma=lowpass_sigma
            )
        if normalization_method == "iterative":
            self._load_iterative_normalization_vectors(gpu_id=0)
        all_tiles = list(range(len(self._datastore.tile_ids)))
        chunk_size = (len(all_tiles) + self._num_gpus - 1) // self._num_gpus

        processes = []
        for gpu in range(self._num_gpus):
            start = gpu * chunk_size
            end = min(start + chunk_size, len(all_tiles))
            subset = all_tiles[start:end]
            if not subset:
                continue
            p = _start_gpu_worker_process(
                target=decode_tiles_worker,
                args=(
                    self._datastore_path,
                    subset,
                    0,
                    self._n_merfish_bits,
                    self._verbose,
                    self._decode_mode,
                    lowpass_sigma,
                    magnitude_threshold,
                    minimum_pixels,
                    normalization_method,
                    self._decode_run_key,
                    getattr(self, "_normalization_features", "cells"),
                ),
                physical_gpu_id=gpu,
            )
            processes.append(p)

        _join_gpu_workers(processes, "Tile decoding")

        self.optimize_filtering(
            assign_to_cells=assign_to_cells,
            duplicate_radius_xy=duplicate_radius_xy,
            duplicate_radius_z=duplicate_radius_z,
            target_gross_misid_rate=target_gross_misid_rate,
        )
