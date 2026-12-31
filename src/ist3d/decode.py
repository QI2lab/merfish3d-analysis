"""Select the ist3d decoder and share transcript postprocessing."""

from __future__ import annotations

import gc
import itertools
import os
import warnings
from random import sample
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from tqdm import tqdm, trange

from ist3d import istDatastore
from ist3d._gpu import _available_gpu_bytes, _gpu_memory_budget, run_gpu_workers
from ist3d.utils.chromatic import (
    ChromaticAffineEstimationConfig,
    fit_rna_chromatic_affine,
    ufish_weighted_centroids,
)
from ist3d.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
    CosineOptimizationConfig,
    validate_decode_thresholds,
)
from ist3d.utils.cosine import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD as COSID_DECODE_MAGNITUDE_THRESHOLD,
)
from ist3d.utils.dataio import time_stamp
from ist3d.utils.decode_warping import (
    load_bit_round_transform_zyx_um,
    load_optimizer_chromatic_affine,
    map_reference_points_to_round,
    map_round_points_to_reference,
    validate_chromatic_affine,
    warp_bit_image_to_reference,
)
from ist3d.utils.imageprocessing import image_has_signal

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix
    from tensorstore import TensorStore

    _FieldCache = dict[int, cp.ndarray | tuple[tuple[int, ...], csr_matrix]]

DEFAULT_DECODE_LOWPASS_SIGMA = (3.0, 1.0, 1.0)
DEFAULT_DECODE_MAGNITUDE_THRESHOLD = (1.5, 10.0)
DEFAULT_2D_MINIMUM_PIXELS = 7
DEFAULT_3D_MINIMUM_PIXELS = 16
DecoderMethod = Literal["iterative", "cosid"]


def _decode_tiles(
    tiles: Sequence[int],
    path: Path,
    settings: dict,
    options: dict,
    verbose: int,
    fit_directory: Path | None = None,
) -> None:
    """Decode one tile batch on the worker's sole visible device.

    Parameters
    ----------
    tiles : sequence of int
        Assigned zero-based tile indices.
    path : Path
        Datastore directory to reopen in the worker.
    settings : dict
        Decoder constructor arguments for this acquisition.
    options : dict
        Single-tile thresholds and normalization settings.
    verbose : int
        Progress verbosity in the parent.
    fit_directory : Path or None
        Destination for temporary iterative fit tables. None saves final calls.
    """
    decoder = istDecode(istDatastore(path), **settings)
    if fit_directory is not None:
        decoder._optimize_normalization_weights = True
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    for index, tile in enumerate(tiles, start=1):
        label = f"tile {index} of {len(tiles)} (tile index: {tile})."
        if verbose:
            print(time_stamp(), f"GPU {gpu}: starting {label}", flush=True)
        decoder.decode_one_tile(tile, **options)
        if fit_directory is None:
            decoder.save_decoded_barcodes()
        else:
            decoder._df_barcodes.to_parquet(fit_directory / f"tile{tile:04d}.parquet")
        if verbose:
            print(time_stamp(), f"GPU {gpu}: decoded and saved {label}", flush=True)


class istDecode:
    """Decode a preprocessed ist3d datastore with ist3d-iterative or ist3d-cosid.

    Both methods use the same registered acquisition, chromatic estimator,
    duplicate collapse, blank-fraction filter, and output format. Their
    normalization, pixel calling and component measurements retain their own
    mathematical conventions.

    Parameters
    ----------
    datastore : istDatastore
        Datastore containing preprocessed images, transforms, and codebook.
    merfish_bits : int, default 16
        Leading barcode readouts to use, from 1 through datastore.num_bits.
    num_gpus : int, default 1
        Number of GPUs used by the decoder.
    verbose : int, default 1
        Progress verbosity.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    z_range : Sequence[int] or None, default None
        Half-open Z-index range. None selects all planes.
    decode_mode : {'auto', '2d', '3d'}, default 'auto'
        Connected-component extraction mode.
    estimate_chromatic_affines : bool, default False
        Estimate RNA-derived chromatic corrections during normalization.
    chromatic_affine_config : ChromaticAffineEstimationConfig or None
        Shared U-FISH centroid localization and 3D RANSAC parameters.
    excluded_gene_ids : Sequence[str] or None, default None
        ist3d-iterative codeword exclusions during normalization.
    normalization_features : {'all', 'cells'} or None, default None
        ist3d-iterative training population. None selects cells, falling back to all
        features without segmentation. CoSiD uses its native training selection.
    cosine_config : CosineOptimizationConfig or None, default None
        CoSiD histogram, training selection, and regularization parameters.
    ufish_threshold : float, default 0.05
        Strict U-FISH mask cutoff for chromatic localization and CoSiD decoding.
        ist3d-iterative pixel decoding retains prediction-weighted intensities.
    decode_run_key : str or None, default None
        Optional run name for separate normalization and decoded output.
    """

    _df_barcodes: pd.DataFrame
    _image_data: np.ndarray | cp.ndarray
    _scaled_pixel_images: np.ndarray | cp.ndarray
    _decoded_image: np.ndarray | cp.ndarray
    _distance_image: np.ndarray | cp.ndarray
    _magnitude_image: np.ndarray | cp.ndarray

    def __new__(
        cls, *args: Any, decoder: DecoderMethod = "iterative", **kwargs: Any
    ) -> istDecode:
        """Select the private decoder implementation.

        Parameters
        ----------
        args : tuple
            Positional constructor arguments.
        decoder : {'iterative', 'cosid'}, default 'iterative'
            Decoding strategy.
        kwargs : dict
            Keyword constructor arguments.
        """
        if cls is istDecode:
            if decoder == "iterative":
                from ist3d.decoding._iterative import _IterativeDecoder

                cls = _IterativeDecoder
            elif decoder == "cosid":
                from ist3d.decoding._cosid import _CoSiDDecoder

                cls = _CoSiDDecoder
            else:
                raise ValueError("decoder must be 'iterative' or 'cosid'.")
        return object.__new__(cls)

    def __init__(
        self,
        datastore: istDatastore,
        merfish_bits: int = 16,
        num_gpus: int = 1,
        verbose: int = 1,
        *,
        decoder: DecoderMethod = "iterative",
        z_range: Sequence[int] | None = None,
        decode_mode: Literal["auto", "2d", "3d"] = "auto",
        estimate_chromatic_affines: bool = False,
        chromatic_affine_config: ChromaticAffineEstimationConfig | None = None,
        excluded_gene_ids: Sequence[str] | None = None,
        normalization_features: Literal["all", "cells"] | None = None,
        cosine_config: CosineOptimizationConfig | None = None,
        ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
        decode_run_key: str | None = None,
    ) -> None:
        """Initialize the selected decoding workflow.

        Parameters
        ----------
        datastore : istDatastore
            Preprocessed acquisition and codebook.
        merfish_bits : int, default 16
            Leading barcode readouts to use, from 1 through datastore.num_bits.
        num_gpus : int, default 1
            Number of decoding GPUs.
        verbose : int, default 1
            Progress verbosity.
        decoder : {'iterative', 'cosid'}, default 'iterative'
            Decoding strategy.
        z_range : Sequence[int] or None, default None
            Half-open interval of source planes for fitting and decoding.
        decode_mode : {'auto', '2d', '3d'}, default 'auto'
            Connected-component extraction mode.
        estimate_chromatic_affines : bool, default False
            Estimate chromatic transforms during normalization.
        chromatic_affine_config : ChromaticAffineEstimationConfig or None
            Shared U-FISH centroid and RANSAC settings.
        excluded_gene_ids : Sequence[str] or None, default None
            ist3d-iterative codeword exclusions during normalization.
        normalization_features : {'all', 'cells'} or None, default None
            Iterative fit population. None uses cells when available, otherwise all features.
        cosine_config : CosineOptimizationConfig or None, default None
            CoSiD normalization settings.
        ufish_threshold : float, default 0.05
            Strict mask threshold for chromatic localization and CoSiD.
        decode_run_key : str or None, default None
            Optional normalization and decoded-output run name.
        """
        self._decoder = decoder
        self._datastore = datastore
        if not 1 <= merfish_bits <= datastore.num_bits:
            raise ValueError(
                "merfish_bits must select at least one available readout and cannot exceed datastore.num_bits."
            )
        self._n_merfish_bits = merfish_bits
        self._num_gpus = num_gpus
        self._active_gpu_id = 0
        self._optimize_normalization_weights = False
        self._verbose = verbose
        self._barcodes_filtered = False
        self._blank_fraction_filter_results = None
        self._estimate_chromatic_affines = bool(estimate_chromatic_affines)
        self._chromatic_affine_config = (
            chromatic_affine_config or ChromaticAffineEstimationConfig()
        )
        if not 0 <= ufish_threshold <= 1:
            raise ValueError("ufish_threshold must be between zero and one.")
        self._ufish_threshold = float(ufish_threshold)
        if decode_mode not in {"auto", "2d", "3d"}:
            raise ValueError("decode_mode must be one of 'auto', '2d', or '3d'.")
        self._decode_mode = decode_mode
        self._effective_decode_mode = (
            ("2d" if datastore.microscope_type == "2D" else "3d")
            if decode_mode == "auto"
            else decode_mode
        )
        self._is_3D = self._effective_decode_mode == "3d"
        self._decode_run_key = decode_run_key
        self._z_range = [0, None] if z_range is None else list(z_range)
        self._z_slice = slice(*self._z_range)
        # Transcript tables number readouts from one and store four active bits.
        self._bit_columns = [
            f"bit{i:02d}_mean_intensity" for i in range(1, merfish_bits + 1)
        ]
        self._on_bit_columns = [f"on_bit_{i}" for i in range(1, 5)]
        self._load_codebook()
        self._initialize_decoder(
            excluded_gene_ids, normalization_features, cosine_config
        )

    def _load_codebook(self) -> None:
        """Select the MERFISH bits and keep gene IDs in decoding order."""
        codebook = cast("pd.DataFrame", self._datastore.codebook).fillna(0)
        bits = codebook.iloc[:, 1 : self._n_merfish_bits + 1].to_numpy()
        if self._decoder == "cosid":
            if bits.shape[1] != self._n_merfish_bits or not np.all(
                np.isin(bits, [0, 1])
            ):
                raise ValueError("Decoding requires a binary MERFISH codebook.")
            # CoSiD excludes targets entirely outside the selected readouts.
            counts = bits.sum(axis=1)
            selected = counts > 1
            if not selected.any() or not np.all(counts[selected] == 4):
                raise ValueError("Decoding requires weight-four MERFISH codewords.")
            self._codebook_matrix = bits[selected].astype(np.int32)
        else:
            # Iterative decoding drops only single-bit targets.
            selected = bits.astype(np.int8, copy=False).sum(axis=1) != 1
            self._codebook_matrix = bits[selected].astype(int, copy=False)

        # CoSiD trains on float32 unit vectors. Iterative scaling uses float64.
        dtype = np.float32 if self._decoder == "cosid" else np.float64
        matrix = self._codebook_matrix.astype(dtype)
        lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
        lengths[lengths == 0] = 1
        self._decoding_matrix = matrix / lengths
        genes = codebook.loc[selected, "gene_id"]
        self._gene_ids = genes.tolist()
        self._barcode_count = len(genes)
        self._blank_count = int(
            genes.astype("string").str.lower().str.startswith("blank", na=False).sum()
        )

    @property
    def decoder(self) -> DecoderMethod:
        """Selected decoding strategy."""
        return self._decoder

    def _decode_options(
        self,
        lowpass_sigma: Sequence[float] | None,
        magnitude_threshold: float | Sequence[float] | None,
        normalization_method: Literal["iterative", "global", "none"],
        distance_threshold: float,
    ) -> dict:
        """Select the native decoder's pixel-calling arguments.

        Parameters
        ----------
        lowpass_sigma : Sequence[float] or None
            ist3d-iterative Gaussian ZYX standard deviations in pixels.
        magnitude_threshold : float or Sequence[float] or None
            CoSiD lower limit or ist3d-iterative lower and upper magnitude limits.
        normalization_method : {'iterative', 'global', 'none'}
            ist3d-iterative normalization source.
        distance_threshold : float
            Unit-codeword distance cutoff.
        """
        if self._decoder == "iterative":
            if distance_threshold != DEFAULT_DECODE_DISTANCE_THRESHOLD:
                raise ValueError(
                    "ist3d-iterative uses the fixed HW4/HD4 distance cutoff."
                )
            if magnitude_threshold is not None and np.shape(magnitude_threshold) != (
                2,
            ):
                raise ValueError(
                    "ist3d-iterative requires lower and upper magnitude limits."
                )
            return {
                "lowpass_sigma": lowpass_sigma,
                "magnitude_threshold": DEFAULT_DECODE_MAGNITUDE_THRESHOLD
                if magnitude_threshold is None
                else magnitude_threshold,
                "normalization_method": normalization_method,
            }
        if normalization_method != "iterative" or (
            lowpass_sigma is not None
            and tuple(lowpass_sigma) != DEFAULT_DECODE_LOWPASS_SIGMA
        ):
            raise ValueError(
                "Lowpass and normalization_method require ist3d-iterative."
            )
        if magnitude_threshold is not None and np.ndim(magnitude_threshold) != 0:
            raise ValueError("CoSiD requires a scalar minimum magnitude.")
        return {
            "magnitude_threshold": COSID_DECODE_MAGNITUDE_THRESHOLD
            if magnitude_threshold is None
            else float(cast("float", magnitude_threshold)),
            "distance_threshold": distance_threshold,
        }

    def optimize_normalization_by_decoding(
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
        """Learn normalization and optional chromatic corrections.

        Parameters
        ----------
        n_random_tiles : int, default 5
            Number of signal-containing training tiles.
        n_iterations : int, default 10
            Iterative refinement rounds or maximum CoSiD fit iterations.
        minimum_pixels : float or None, default None
            ist3d-iterative training component size; CoSiD uses its own configuration.
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            ist3d-iterative Gaussian ZYX standard deviations in pixels.
        magnitude_threshold : Sequence[float] or None, default None
            ist3d-iterative training magnitude limits.
        tile_indices : Sequence[int] or None, default None
            Explicit training tile candidates.
        estimate_chromatic_affines : bool or None, default None
            Override the instance's chromatic estimation setting.
        excluded_gene_ids : Sequence[str] or None, default None
            ist3d-iterative codeword exclusions during fitting.
        """
        options = {
            "tile_indices": tile_indices,
            "estimate_chromatic_affines": estimate_chromatic_affines,
        }
        if self._decoder == "iterative":
            options.update(
                minimum_pixels=minimum_pixels,
                lowpass_sigma=lowpass_sigma,
                magnitude_threshold=magnitude_threshold,
                excluded_gene_ids=excluded_gene_ids,
            )
        elif (
            minimum_pixels is not None
            or magnitude_threshold is not None
            or excluded_gene_ids
            or (
                lowpass_sigma is not None
                and tuple(lowpass_sigma) != DEFAULT_DECODE_LOWPASS_SIGMA
            )
        ):
            raise ValueError("Specify CoSiD training settings in cosine_config.")
        self._fit_normalization(n_random_tiles, n_iterations, **options)

    def decode_one_tile(
        self,
        tile_idx: int = 0,
        gpu_id: int = 0,
        display_results: bool = False,
        return_results: bool = False,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
        magnitude_threshold: float | Sequence[float] | None = None,
        minimum_pixels: float | None = None,
        *,
        normalization_method: Literal["iterative", "global", "none"] = "iterative",
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
    ) -> tuple[np.ndarray, ...] | None:
        """Decode one tile with the selected normalization strategy.

        Parameters
        ----------
        tile_idx : int, default 0
            Zero-based tile index.
        gpu_id : int, default 0
            CUDA device index.
        display_results : bool, default False
            Display diagnostic images.
        return_results : bool, default False
            Return diagnostic arrays.
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            ist3d-iterative Gaussian ZYX standard deviations in pixels.
        magnitude_threshold : float or Sequence[float] or None, default None
            CoSiD minimum magnitude (0.75) or ist3d-iterative magnitude range (1.5, 10).
        minimum_pixels : float or None, default None
            Minimum component size; defaults to 7 pixels or 16 voxels.
        normalization_method : {'iterative', 'global', 'none'}, default 'iterative'
            ist3d-iterative normalization source.
        distance_threshold : float, default 0.5176
            CoSiD maximum distance to a unit codeword. ist3d-iterative uses the fixed cutoff.

        Returns
        -------
        tuple of numpy.ndarray or None
            Registered and scaled BZYX readouts, then ZYX magnitude, distance
            and codeword index. Rejected CoSiD distances are NaN.
        """
        import cupy as cp

        options = self._decode_options(
            lowpass_sigma, magnitude_threshold, normalization_method, distance_threshold
        )
        self._tile_idx = tile_idx
        self._barcodes_filtered = False
        if minimum_pixels is None:
            minimum_pixels = self._default_minimum_pixels()
        if self._decoder == "cosid":
            self._load_cosine_normalization_vectors()
            with _gpu_memory_budget(gpu_id):
                self._load_bit_data(gpu_id=gpu_id)
                self._decode_loaded_tile(
                    minimum_pixels=minimum_pixels, gpu_id=gpu_id, **options
                )
        else:
            with cp.cuda.Device(gpu_id):
                self._prepare_normalization_state(
                    normalization_method, gpu_id=gpu_id, lowpass_sigma=lowpass_sigma
                )
                self._load_bit_data(gpu_id=gpu_id)
                sigma = self._effective_lowpass_sigma(lowpass_sigma)
                if sigma is not None:
                    for bit, image in enumerate(self._image_data):
                        self._image_data[bit] = cp.asnumpy(
                            self._lowpass_image(cp.asarray(image), sigma)
                        )
                self._decode_pixels(options["magnitude_threshold"], gpu_id=gpu_id)
                self._extract_barcodes(minimum_pixels=minimum_pixels, gpu_id=gpu_id)

        if not (display_results or return_results):
            return None
        decoded = cp.asnumpy(self._decoded_image)
        distances = cp.asnumpy(self._distance_image)
        if self._decoder == "cosid":
            distances = np.where(decoded >= 0, distances, np.nan)
        else:
            distances = np.round(distances, 5).astype(np.float16)
        magnitude = cp.asnumpy(self._magnitude_image)
        if self._decoder == "iterative":
            magnitude = np.round(magnitude, 5).astype(np.float16)
        images = {
            "image": cp.asnumpy(self._image_data),
            "scaled pixels": cp.asnumpy(self._scaled_pixel_images),
            "magnitude": magnitude,
            "distance": distances,
            "decoded": decoded,
        }
        if display_results:
            from ist3d.viewer.diagnostics import show_diagnostic_images

            show_diagnostic_images(images, self._datastore.voxel_size_zyx_um)
        return tuple(images.values()) if return_results else None

    def decode_all_tiles(
        self,
        assign_to_cells: bool = True,
        lowpass_sigma: Sequence[float] | None = DEFAULT_DECODE_LOWPASS_SIGMA,
        magnitude_threshold: float | Sequence[float] | None = None,
        minimum_pixels: float | None = None,
        *,
        normalization_method: Literal["iterative", "global", "none"] = "iterative",
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        target_gross_misid_rate: float = 0.05,
    ) -> None:
        """Decode all tiles and apply the shared transcript postprocessing.

        Parameters
        ----------
        assign_to_cells : bool, default True
            Assign transcripts to segmented cells.
        lowpass_sigma : Sequence[float] or None, default (3, 1, 1)
            ist3d-iterative Gaussian ZYX standard deviations in pixels.
        magnitude_threshold : float or Sequence[float] or None, default None
            CoSiD minimum magnitude or ist3d-iterative magnitude range.
        minimum_pixels : float or None, default None
            Minimum component size; defaults to 7 pixels or 16 voxels.
        normalization_method : {'iterative', 'global', 'none'}, default 'iterative'
            ist3d-iterative normalization source.
        distance_threshold : float, default 0.5176
            CoSiD distance cutoff. ist3d-iterative uses the fixed cutoff.
        duplicate_radius_xy : float or None, default None
            Within-tile XY collapse radius in microns. None uses three X pixels.
        duplicate_radius_z : float or None, default None
            Within-tile Z collapse radius in microns. None uses one Z step.
        target_gross_misid_rate : float, default 0.05
            Blank-fraction filtering target.
        """
        if self._num_gpus < 1:
            raise RuntimeError("Decoding requires at least one GPU.")
        options = self._decode_options(
            lowpass_sigma, magnitude_threshold, normalization_method, distance_threshold
        )
        if self._decoder == "cosid":
            validate_decode_thresholds(
                options["magnitude_threshold"], distance_threshold
            )
            self._load_cosine_normalization_vectors()
        else:
            # Initialize the shared cache once before any workers read it.
            if normalization_method != "none":
                self._load_global_normalization_vectors(lowpass_sigma=lowpass_sigma)
            if normalization_method == "iterative":
                self._load_iterative_normalization_vectors()
        self._cleanup()
        run_gpu_workers(
            _decode_tiles,
            range(self._datastore.num_tiles),
            self._num_gpus,
            self._datastore.datastore_path,
            self._worker_settings(),
            dict(options, minimum_pixels=minimum_pixels),
            self._verbose,
        )
        self.optimize_filtering(
            assign_to_cells=assign_to_cells,
            duplicate_radius_xy=duplicate_radius_xy,
            duplicate_radius_z=duplicate_radius_z,
            target_gross_misid_rate=target_gross_misid_rate,
        )

    def _worker_settings(self) -> dict:
        """Pass acquisition settings to workers without pickling image or GPU state."""
        return {
            "decoder": self._decoder,
            "merfish_bits": self._n_merfish_bits,
            "z_range": self._z_range,
            "decode_mode": self._decode_mode,
            "decode_run_key": self._decode_run_key,
            "ufish_threshold": self._ufish_threshold,
            "normalization_features": getattr(self, "_normalization_features", None),
            "cosine_config": getattr(self, "_cosine_config", None),
            "chromatic_affine_config": self._chromatic_affine_config,
            "verbose": max(self._verbose - 1, 0),
        }

    def _select_normalization_tiles(
        self, count: int, tile_indices: Sequence[int] | None = None
    ) -> list[int]:
        """Select tiles with first-round fiducial signal without replacement.

        Parameters
        ----------
        count : int
            Requested number of training tiles.
        tile_indices : Sequence[int] or None, default None
            Explicit zero-based candidates. Inspect all unique candidates.
        """
        if count < 1:
            raise ValueError("The normalization tile count must be at least one.")
        all_tiles = list(range(len(self._datastore.tile_ids)))
        if tile_indices is not None:
            candidates = list(dict.fromkeys(tile_indices))
        elif self._decoder == "iterative":
            candidates = sample(all_tiles, len(all_tiles))
        else:
            rng = np.random.default_rng(self._cosine_config.random_seed)
            candidates = rng.permutation(all_tiles).tolist()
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
            if self._decoder == "iterative":
                mask = self._normalization_cell_mask_for_tile(
                    tile_id=tile_id, image_shape_zyx=image.shape
                )
                has_signal = image_has_signal(image, mask=mask)
            else:
                import cupy as cp

                with cp.cuda.Device(0):
                    has_signal = image_has_signal(cp.asarray(image))
            if has_signal:
                selected.append(tile)
            if len(selected) == target:
                break
        if not selected:
            raise ValueError(
                "No normalization tiles contain fiducial signal above background."
            )
        if len(selected) < target:
            warnings.warn(
                f"Only {len(selected)} of {target} normalization tiles contain signal.",
                stacklevel=2,
            )
        return selected

    def _decoding_bit_ids(self) -> Iterable[str]:
        """Return decoding readouts with the requested progress display."""
        bits = self._datastore.bit_ids[: self._n_merfish_bits]
        if self._verbose > 1:
            print("load raw data")
        if self._verbose >= 1:
            return tqdm(
                bits, desc="bit" if self._verbose > 1 else "loading", leave=False
            )
        return bits

    def _load_registered_bit(
        self,
        tile: int | str,
        bit: str,
        gpu_id: int,
        *,
        synchronous: bool = False,
    ) -> np.ndarray | cp.ndarray:
        """Load one weighted readout and resample it to the first-round frame.

        Parameters
        ----------
        tile : int or str
            Tile index or identifier.
        bit : str
            Barcode readout identifier.
        gpu_id : int
            CUDA device used for interpolation.
        synchronous : bool, default False
            Read arrays sequentially for global iterative normalization.

        Returns
        -------
        numpy.ndarray or cupy.ndarray
            Registered float32 ZYX intensities on the GPU for CoSiD or in
            host memory for iterative decoding.
        """
        import cupy as cp

        readout, prediction = self._datastore.load_local_decode_images(
            tile, bit, return_future=not synchronous
        )
        if not synchronous:
            prediction = prediction.result()
            readout = readout.result()
        _, emission = self._datastore.load_local_wavelengths_um(tile=tile, bit=bit)
        if self._decoder == "cosid":
            with cp.cuda.Device(gpu_id):
                image = cp.where(
                    cp.asarray(prediction) > self._ufish_threshold,
                    cp.asarray(readout),
                    0,
                ).astype(cp.float32)
        else:
            image = np.asarray(readout, dtype=np.float32) * np.asarray(
                prediction, dtype=np.float32
            )
        return warp_bit_image_to_reference(
            image,
            datastore=self._datastore,
            tile=tile,
            bit_id=bit,
            emission_wavelength_um=emission,
            gpu_id=gpu_id,
            return_gpu=self._decoder == "cosid",
        )

    def _release_tile_arrays(self, *, keep_image: bool = False) -> None:
        """Release intermediate arrays without clearing reusable CUDA resources.

        Parameters
        ----------
        keep_image : bool, default False
            Retain the currently loaded readout image.
        """
        for name in (
            "_scaled_pixel_images",
            "_decoded_image",
            "_distance_image",
            "_magnitude_image",
            "_df_barcodes",
        ):
            self.__dict__.pop(name, None)
        if not keep_image:
            self.__dict__.pop("_image_data", None)

    def _cleanup(self) -> None:
        """Release the current FOV and CuPy memory pools."""
        import cupy as cp

        self._release_tile_arrays()
        gc.collect()
        with cp.cuda.Device(self._active_gpu_id):
            cp.cuda.Device(self._active_gpu_id).synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def _fits_on_gpu(
        self, shape: tuple[int, int, int, int], stack_bytes: int | None = None
    ) -> bool:
        """Estimate room for one bit stack and plane or component workspace.

        Parameters
        ----------
        shape : tuple of int
            Registered field dimensions in bit, Z, Y, X order.
        stack_bytes : int or None, default None
            Additional storage for the field. Defaults to a dense float32 stack.
        """
        bits, planes, height, width = shape
        plane = height * width * np.dtype(np.float32).itemsize
        volume = planes * plane
        # Check readouts and scaled outputs separately. Allow three volumes
        # for magnitude, distance and labels or for readout resampling.
        fields = (bits * volume if stack_bytes is None else stack_bytes) + 3 * volume
        # Dense plane distances, unit traces and their transposed copy, or
        # the full-field labels and int64 foreground indices during extraction.
        workspace = max((len(self._decoding_matrix) + 3 * bits) * plane, 3 * volume)
        return fields + workspace <= _available_gpu_bytes()

    def _load_fit_tile(self, tile: int, count: int, cache: _FieldCache) -> None:
        """Load or reuse one registered field during a single-GPU fit.

        Parameters
        ----------
        tile : int
            Zero-based training tile index.
        count : int
            Number of fields in the fit.
        cache : dict
            Dense BZYX fields or shape and CSR matrix pairs for the current warp.
        """
        import cupy as cp
        from cupyx import cusparse

        self._tile_idx = tile
        field = cache.get(tile)
        if field is not None:
            if isinstance(field, tuple):
                shape, sparse = field
                self._image_data = cusparse.sparseToDense(sparse).T.reshape(shape)
            else:
                self._image_data = field
            self._load_tile_coordinates()
            return

        self._load_bit_data()
        if not isinstance(self._image_data, cp.ndarray):
            return
        shape = self._image_data.shape
        # Leave room to load or expand any remaining field.
        dense = sum(isinstance(a, cp.ndarray) for a in cache.values())
        if dense + 1 == count or self._fits_on_gpu(shape):
            cache[tile] = self._image_data
            return
        # cuSPARSE expects column-major input. Each column is one masked
        # XY plane. CSR stores float32 intensities and int32 indices.
        flat = self._image_data.reshape(-1, shape[-2] * shape[-1]).T
        nnz = int(cp.count_nonzero(flat))
        size = (2 * nnz + flat.shape[0] + 1) * flat.itemsize
        if max(nnz, *flat.shape) <= np.iinfo(np.int32).max and self._fits_on_gpu(
            shape, size
        ):
            cache[tile] = shape, cusparse.denseToSparse(flat)

    def _load_bit_data(self, *, gpu_id: int = 0) -> None:
        """Load one registered BZYX field one readout at a time.

        Parameters
        ----------
        gpu_id : int, default 0
            Local CUDA device used for loading and interpolation.
        """
        import cupy as cp

        self._cleanup()
        self._active_gpu_id = gpu_id
        with cp.cuda.Device(gpu_id):
            for index, bit_id in enumerate(self._decoding_bit_ids()):
                image = self._load_registered_bit(self._tile_idx, bit_id, gpu_id)
                cropped = image[self._z_slice]
                if index == 0:
                    shape = (self._n_merfish_bits, *cropped.shape)
                    resident = self._decoder == "cosid" and self._fits_on_gpu(shape)
                    self._image_data = (cp if resident else np).empty(
                        shape, dtype=np.float32
                    )
                if resident:
                    self._image_data[index] = cropped
                else:
                    cp.asnumpy(cropped, out=self._image_data[index])
                del image, cropped

        self._load_tile_coordinates()

    @staticmethod
    def _calculate_distances(
        pixel_traces: cp.ndarray,
        codebook_matrix: np.ndarray,
    ) -> tuple[cp.ndarray, cp.ndarray]:
        """Find the nearest unit codeword for each unit pixel trace.

        Parameters
        ----------
        pixel_traces : cupy.ndarray
            Unit pixel traces in readout by pixel order.
        codebook_matrix : numpy.ndarray
            Unit codewords in codeword by readout order.

        Returns
        -------
        cupy.ndarray
            Minimum Euclidean distances.
        cupy.ndarray
            Nearest zero-based codeword indices.
        """
        import cupy as cp
        from cuvs.distance import pairwise_distance

        matrix = cp.asarray(codebook_matrix, dtype=cp.float32)
        distances = cp.empty((pixel_traces.shape[1], matrix.shape[0]), dtype=cp.float32)
        pairwise_distance(
            cp.ascontiguousarray(pixel_traces.T),
            cp.ascontiguousarray(matrix),
            metric="euclidean",
            out=distances,
        )
        return distances.min(axis=1), distances.argmin(axis=1)

    def _decode_plane(
        self,
        image: np.ndarray | cp.ndarray,
        magnitude_threshold: float | Sequence[float],
        distance_threshold: float,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Scale and decode one XY plane.

        Parameters
        ----------
        image : numpy.ndarray or cupy.ndarray
            Registered masked readout intensities in BYX order.
        magnitude_threshold : float or sequence of float
            CoSiD lower limit or iterative lower and upper L2 limits.
        distance_threshold : float
            Maximum Euclidean distance between unit vectors.

        Returns
        -------
        tuple of cupy.ndarray
            Scaled BYX intensities, magnitude YX, distance YX, and decoded
            YX codeword indices (-1 for rejected pixels).
        """
        import cupy as cp

        traces = cp.asarray(image, dtype=cp.float32).reshape(self._n_merfish_bits, -1)
        scaled = self._scale_traces(traces)
        iterative = self._decoder == "iterative"
        if iterative:
            lower, upper = magnitude_threshold
            distance_threshold = self._pixel_assignment_threshold
        else:
            lower, upper = magnitude_threshold, np.inf
        magnitudes = cp.linalg.norm(scaled, axis=0)
        distances = cp.ones(magnitudes.shape, dtype=cp.float32)
        decoded = cp.full(magnitudes.shape, -1, dtype=cp.int32)

        nonzero = cp.flatnonzero(magnitudes > 0)
        if nonzero.size:
            unit = scaled[:, nonzero] / magnitudes[nonzero][None, :]
            nearest_distances, indices = self._calculate_distances(
                unit, self._decoding_matrix
            )
            distances[nonzero] = nearest_distances
            keep = (
                (nearest_distances <= distance_threshold)
                & (magnitudes[nonzero] >= lower)
                & (magnitudes[nonzero] <= upper)
            )
            decoded[nonzero[keep]] = indices[keep]

        if iterative:
            self._suppress_excluded_codeword_assignments(
                decoded, decoded, self._excluded_codeword_indices
            )
            magnitudes[magnitudes == 0] = -1
            decoded = decoded.astype(cp.int16)
            if not self._optimize_normalization_weights:
                scaled = cp.round(scaled, 5).astype(cp.float16)

        shape = image.shape[1:]
        return (
            scaled.reshape(image.shape),
            magnitudes.reshape(shape),
            distances.reshape(shape),
            decoded.reshape(shape),
        )

    def _decode_pixels(
        self,
        magnitude_threshold: float | Sequence[float],
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        gpu_id: int = 0,
    ) -> None:
        """Decode each XY plane into device or host arrays.

        Parameters
        ----------
        magnitude_threshold : float or sequence of float
            CoSiD lower limit or iterative lower and upper L2 limits.
        distance_threshold : float, default 0.5176
            Maximum pixel distance to a unit-normalized codeword.
        gpu_id : int, default 0
            CUDA device index.
        """
        import cupy as cp

        iterative = self._decoder == "iterative"
        if not iterative:
            validate_decode_thresholds(magnitude_threshold, distance_threshold)
        shape = self._image_data.shape
        with cp.cuda.Device(gpu_id):
            # Iterative fitting measures the original intensities directly.
            keep_scaled = not self._optimize_normalization_weights
            dtype = np.float16 if iterative else np.float32
            stack_bytes = (
                self._image_data.size * np.dtype(dtype).itemsize if keep_scaled else 0
            )
            resident = isinstance(self._image_data, cp.ndarray) and self._fits_on_gpu(
                shape, stack_bytes
            )
            xp = cp if resident else np
            if keep_scaled:
                self._scaled_pixel_images = xp.empty(shape, dtype=dtype)
            self._magnitude_image = xp.empty(shape[1:], dtype=np.float32)
            self._distance_image = xp.empty(shape[1:], dtype=np.float32)
            self._decoded_image = xp.empty(
                shape[1:], dtype=np.int16 if iterative else np.int32
            )
            for z in trange(
                shape[1], desc="decoding", leave=False, disable=not self._verbose
            ):
                scaled, magnitudes, distances, decoded = self._decode_plane(
                    self._image_data[:, z], magnitude_threshold, distance_threshold
                )
                if keep_scaled:
                    self._scaled_pixel_images[:, z] = (
                        scaled if resident else cp.asnumpy(scaled)
                    )
                if resident:
                    self._magnitude_image[z] = magnitudes
                    self._distance_image[z] = distances
                    self._decoded_image[z] = decoded
                else:
                    magnitudes.get(out=self._magnitude_image[z])
                    distances.get(out=self._distance_image[z])
                    decoded.get(out=self._decoded_image[z])
                del scaled, magnitudes, distances, decoded

    def _decode_loaded_tile(
        self,
        magnitude_threshold: float | Sequence[float],
        distance_threshold: float,
        minimum_pixels: int,
        gpu_id: int = 0,
    ) -> None:
        """Decode the loaded FOV without retaining another FOV.

        Parameters
        ----------
        magnitude_threshold : float or sequence of float
            CoSiD lower limit or iterative lower and upper L2 limits.
        distance_threshold : float
            Maximum unit-vector distance.
        minimum_pixels : int
            Minimum connected-component size.
        gpu_id : int, default 0
            Local CUDA device index.
        """
        self._barcodes_filtered = False
        self._release_tile_arrays(keep_image=True)
        self._decode_pixels(magnitude_threshold, distance_threshold, gpu_id)
        self._extract_barcodes(minimum_pixels, gpu_id)

    def _label_components(
        self, decoded: cp.ndarray, minimum: int, maximum: int | None = None
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        """Label connected calls and retain components within inclusive size limits.

        Parameters
        ----------
        decoded : cupy.ndarray
            ZYX codeword indices, with -1 for background.
        minimum : int
            Smallest retained pixel count.
        maximum : int or None
            Largest retained count, or None for no upper bound.

        Returns
        -------
        tuple of cupy.ndarray
            ZYX labels, original areas by label and retained label IDs.
        """
        import cupy as cp
        from cucim.skimage.measure import label

        if self._is_3D:
            regions = label(decoded, background=-1, connectivity=3)
        else:
            regions = cp.empty(decoded.shape, dtype=cp.int32)
            offset = 0
            for z in range(decoded.shape[0]):
                plane, count = label(
                    decoded[z], background=-1, connectivity=2, return_num=True
                )
                regions[z] = cp.where(plane > 0, plane + offset, 0)
                offset += int(count)
        areas = cp.bincount(regions.ravel())
        keep = areas >= minimum
        if maximum is not None:
            keep &= areas <= maximum
        keep[0] = False
        regions[~keep[regions]] = 0
        return regions, areas, cp.flatnonzero(keep)

    def _extract_barcodes(
        self, minimum_pixels: int, gpu_id: int = 0, *, maximum_pixels: int | None = None
    ) -> None:
        """Extract connected-component transcripts from accepted pixels.

        Parameters
        ----------
        minimum_pixels : int
            Inclusive minimum component size, in pixels or voxels.
        gpu_id : int, default 0
            CUDA device index.
        """
        import cupy as cp

        if minimum_pixels < 1 or int(minimum_pixels) != minimum_pixels:
            raise ValueError("minimum_pixels must be a positive integer.")
        iterative = self._decoder == "iterative"
        if iterative and maximum_pixels is None:
            maximum_pixels = 500
        intensities = (
            self._image_data
            if self._optimize_normalization_weights
            else self._scaled_pixel_images
        )
        with cp.cuda.Device(gpu_id):
            decoded = cp.asarray(self._decoded_image)
            regions, areas, selected = self._label_components(
                decoded, minimum_pixels, maximum_pixels
            )
            foreground = cp.flatnonzero(regions.ravel())
            n_components = selected.size
            lookup = cp.zeros(areas.size, dtype=cp.int32)
            lookup[selected] = cp.arange(n_components, dtype=cp.int32)
            component_ids = lookup[regions.ravel()[foreground]]
            area = areas[selected].astype(cp.float64)

            def component_sum(values: cp.ndarray) -> cp.ndarray:
                """Sum retained-pixel measurements by connected component.

                Parameters
                ----------
                values : cupy.ndarray
                    One measurement per retained pixel.
                """
                return cp.bincount(
                    component_ids, weights=values, minlength=n_components
                )

            # Compact region indices allow all measurements to be accumulated
            # by GPU reductions, without one regionprops call per spot.
            bit_means = cp.empty((n_components, self._n_merfish_bits), dtype=cp.float32)
            codes = cp.full(n_components, -1, dtype=cp.int32)
            distance_min = cp.full(n_components, cp.inf, dtype=cp.float32)
            magnitude_max = cp.zeros(n_components, dtype=cp.float32)
            if n_components:
                distances = cp.asarray(self._distance_image).ravel()[foreground]
                magnitudes = (
                    cp.asarray(self._magnitude_image)
                    .ravel()[foreground]
                    .astype(cp.float32, copy=False)
                )
                distance_mean = component_sum(distances) / area
                if iterative:
                    # The iterative cutoff uses the rounded diagnostic distance.
                    distances = cp.round(distances, 5).astype(cp.float16)
                else:
                    distance_mean = distance_mean.astype(cp.float32)
                cp.minimum.at(distance_min, component_ids, distances)
                cp.maximum.at(magnitude_max, component_ids, magnitudes)
                cp.maximum.at(codes, component_ids, decoded.ravel()[foreground])
                magnitude_total = component_sum(magnitudes)
                magnitude_mean = (magnitude_total / area).astype(cp.float32)

                height, width = decoded.shape[1:]
                coords = cp.column_stack(
                    (
                        foreground // (height * width),
                        (foreground // width) % height,
                        foreground % width,
                    )
                ).astype(cp.float64)
                points = cp.column_stack(
                    [
                        component_sum(magnitudes * coords[:, axis]) / magnitude_total
                        for axis in range(3)
                    ]
                )
                # Inertia describes the shape of the binary component.
                centroids = cp.column_stack(
                    [component_sum(coords[:, axis]) / area for axis in range(3)]
                )
                centered = coords - centroids[component_ids]
                covariance = cp.empty((n_components, 3, 3), dtype=cp.float64)
                for axis in range(3):
                    for other in range(axis, 3):
                        covariance[:, axis, other] = (
                            component_sum(centered[:, axis] * centered[:, other]) / area
                        )
                        covariance[:, other, axis] = covariance[:, axis, other]
                # The inertia tensor is tr(C)I - C for the spatial covariance C.
                inertia = (
                    cp.trace(covariance, axis1=1, axis2=2)[:, None, None] * cp.eye(3)
                    - covariance
                )
                eigenvalues = cp.maximum(cp.linalg.eigvalsh(inertia)[:, ::-1], 0)
                for bit in range(self._n_merfish_bits):
                    values = cp.asarray(intensities[bit]).ravel()[foreground]
                    bit_means[:, bit] = component_sum(values) / area
            else:
                distance_mean = cp.empty(0, dtype=cp.float32)
                magnitude_mean = cp.empty(0, dtype=cp.float32)
                points = cp.empty((0, 3), dtype=cp.float64)
                eigenvalues = cp.empty((0, 3), dtype=cp.float64)

            on_bits = cp.nonzero(cp.asarray(self._codebook_matrix)[codes])[1].reshape(
                -1, 4
            )
            points[:, 0] += self._z_slice.start
            global_points = cp.round(
                self._warp_pixel(
                    points,
                    self._spacing,
                    self._origin,
                    self._affine,
                    self._camera_to_stage_affine,
                ),
                2,
            )
            means = bit_means.astype(cp.float64)
            signal_sum = cp.take_along_axis(means, on_bits, axis=1).sum(axis=1)
            n_off = self._n_merfish_bits - 4
            background = (
                (means.sum(axis=1) - signal_sum) / n_off
                if n_off
                else cp.zeros(n_components)
            )
            columns = {
                "area": area,
                **{
                    name: bit_means[:, bit]
                    for bit, name in enumerate(self._bit_columns)
                },
                **{
                    f"inertia_tensor_eigvals-{axis}": eigenvalues[:, axis]
                    for axis in range(3)
                },
                "distance_min": distance_min,
                "distance_mean": distance_mean,
                **{axis: points[:, index] for index, axis in enumerate("zyx")},
                "magnitude_mean": magnitude_mean,
                "magnitude_max": magnitude_max,
                "barcode_id": codes + 1,
                **{
                    name: on_bits[:, index] + 1
                    for index, name in enumerate(self._on_bit_columns)
                },
                **{
                    f"tile_{axis}": cp.rint(points[:, index]).astype(cp.int64)
                    for index, axis in enumerate("zyx")
                },
                **{
                    f"global_{axis}": global_points[:, index]
                    for index, axis in enumerate("zyx")
                },
                "signal_mean": signal_sum / 4,
                "bkd_mean": background,
                "s-b_mean": signal_sum / 4 - background,
            }
            df_barcode = pd.DataFrame(
                {key: cp.asnumpy(value) for key, value in columns.items()}
            )
            df_barcode["gene_id"] = [self._gene_ids[code] for code in cp.asnumpy(codes)]
            df_barcode["tile_idx"] = self._tile_idx
            if iterative:
                self._df_barcodes = df_barcode[
                    df_barcode["distance_min"] <= self._transcript_distance_threshold
                ].reset_index(drop=True)
                return
            self._df_barcodes = df_barcode
            decoded[regions == 0] = -1
            if isinstance(self._decoded_image, np.ndarray):
                decoded.get(out=self._decoded_image)

    def _tile_grid(
        self, tile: int | str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read the grid shared by decoding and cell-mask rasterization.

        Parameters
        ----------
        tile : int or str
            Zero-based tile index or identifier.

        Returns
        -------
        tuple of numpy.ndarray
            Global affine, ZYX origin and spacing in micrometers, and camera
            affine. Before registration use the first-round stage and native grid.
        """
        stage, camera = self._datastore.load_local_stage_position_zyx_um(tile, 0) or (
            np.zeros(3, dtype=np.float32),
            np.eye(4, dtype=np.float32),
        )
        grid = self._datastore.load_global_coord_xforms_um(tile)
        if grid[0] is not None:
            return (*grid, camera)
        spacing = np.asarray(self._datastore.voxel_size_zyx_um)
        return np.eye(4, dtype=np.float32), stage, spacing, camera

    def _load_tile_coordinates(self) -> None:
        """Load the physical coordinates of the current tile."""
        if self._decode_mode == "3d" and self._image_data.shape[1] < 2:
            raise ValueError(
                "decode_mode='3d' requires at least two z planes after applying "
                "z_range."
            )
        self._affine, self._origin, spacing, self._camera_to_stage_affine = (
            self._tile_grid(self._tile_idx)
        )
        self._spacing = spacing.astype(np.float32)

    def _chromatic_pairs_from_barcodes(
        self, tile_idx: int, table: pd.DataFrame, gpu_id: int = 0
    ) -> dict[float, cp.ndarray]:
        """Pair native U-FISH centroids for decoded on bits across wavelengths.

        Parameters
        ----------
        tile_idx : int
            Zero-based tile index.
        table : pandas.DataFrame
            Decoded components in the local reference frame.
        gpu_id : int, default 0
            CUDA device index.

        Returns
        -------
        dict[float, cupy.ndarray]
            Source and reference centers in physical ZYX microns, followed by
            correspondence weight, grouped by alternate wavelength.
        """
        import cupy as cp
        from cupyx.scipy.spatial import KDTree

        config = self._chromatic_affine_config
        table = table.loc[
            table.area.ge(config.min_area)
            & ~table.gene_id.str.lower().str.startswith("blank")
        ]
        if table.empty:
            return {}
        bit_wavelengths = np.asarray(
            [
                float(
                    self._datastore.load_local_wavelengths_um(tile=tile_idx, bit=bit)[1]
                )
                for bit in self._datastore.bit_ids[: self._n_merfish_bits]
            ]
        )
        reference = float(bit_wavelengths.min())
        pairs = {}
        round_mappings = {}
        round_flows = {}
        radii = (config.patch_radius_z, config.patch_radius_xy, config.patch_radius_xy)
        with cp.cuda.Device(gpu_id):
            spacing = cp.asarray(self._datastore.voxel_size_zyx_um, dtype=cp.float64)
            radius = cp.asarray(radii, dtype=cp.float64)
            positions = cp.asarray(table[["z", "y", "x"]].to_numpy()) * spacing
            on_bits = cp.asarray(table[self._on_bit_columns].to_numpy()) - 1
            wavelengths = cp.asarray(bit_wavelengths)[on_bits]
            mixed = (wavelengths == reference).any(axis=1) & (
                wavelengths != reference
            ).any(axis=1)
            positions, on_bits, wavelengths = (
                positions[mixed],
                on_bits[mixed],
                wavelengths[mixed],
            )
            localized = cp.full((*on_bits.shape, 3), cp.nan, dtype=cp.float64)
            weights = cp.zeros(on_bits.shape, dtype=cp.float64)
            for bit in range(self._n_merfish_bits):
                rows, slots = cp.nonzero(on_bits == bit)
                if not rows.size:
                    continue
                bit_id = self._datastore.bit_ids[bit]
                round_id, transform = load_bit_round_transform_zyx_um(
                    self._datastore, tile=tile_idx, bit_id=bit_id
                )
                if round_id is not None and round_id not in round_flows:
                    round_flows[round_id] = (
                        self._datastore.load_local_sofima_flow_field(
                            tile=tile_idx, round=round_id, return_future=False
                        )
                    )
                flow = round_flows.get(round_id)
                round_mappings[bit] = (transform, flow)
                chromatic = cp.asarray(
                    load_optimizer_chromatic_affine(
                        self._datastore, wavelength_um=float(bit_wavelengths[bit])
                    ),
                    dtype=cp.float64,
                )
                inverse = cp.linalg.inv(chromatic)
                expected = map_reference_points_to_round(
                    positions[rows],
                    round_transform_zyx_um=transform,
                    spacing_zyx_um=spacing,
                    loaded_flow_field=flow,
                )
                native = (expected @ inverse[:3, :3].T + inverse[:3, 3]) / spacing
                finite_queries = cp.all(cp.isfinite(native), axis=1)
                rows, slots, native = (
                    rows[finite_queries],
                    slots[finite_queries],
                    native[finite_queries],
                )
                if not rows.size:
                    continue
                spots = self._datastore.load_local_feature_predictor_spots(
                    tile_idx, bit_id
                )
                if spots is None:
                    raise FileNotFoundError(
                        f"Missing U-FISH localizations for {bit_id}."
                    )
                if spots.empty:
                    continue
                peaks = cp.asarray(spots[["z", "y", "x"]].to_numpy(dtype=np.float64))
                finite = cp.all(cp.isfinite(peaks), axis=1)
                if not finite.any():
                    continue
                valid_indices = cp.flatnonzero(finite)
                tree = KDTree(peaks[valid_indices] / radius)
                _, match = tree.query(native / radius, k=1)
                match = valid_indices[match]
                keep = cp.all(cp.abs(peaks[match] - native) <= radius, axis=1)
                rows, slots, match = rows[keep], slots[keep], match[keep]
                if not rows.size:
                    continue
                readout, prediction = self._datastore.load_local_decode_images(
                    tile_idx, bit_id, return_future=False
                )
                masked = cp.where(
                    cp.asarray(prediction) > self._ufish_threshold,
                    cp.asarray(readout, dtype=cp.float32),
                    0,
                )
                centers, totals = ufish_weighted_centroids(
                    masked, cp.rint(peaks[match]).astype(cp.int64), radii
                )
                corrected = (centers * spacing) @ chromatic[:3, :3].T + chromatic[:3, 3]
                registered = map_round_points_to_reference(
                    corrected,
                    round_transform_zyx_um=transform,
                    spacing_zyx_um=spacing,
                    loaded_flow_field=flow,
                    initial_reference_points=positions[rows],
                )
                confidence = cp.asarray(
                    spots["sum_decon_pixels"].to_numpy(dtype=np.float64)
                )[match]
                valid = (
                    (totals > 0)
                    & cp.all(cp.isfinite(registered), axis=1)
                    & cp.isfinite(confidence)
                    & (confidence > 0)
                )
                localized[rows[valid], slots[valid]] = registered[valid]
                weights[rows[valid], slots[valid]] = confidence[valid]
                del readout, prediction, masked
            for first, second in itertools.permutations(range(4), 2):
                valid = (
                    (wavelengths[:, first] == reference)
                    & (wavelengths[:, second] != reference)
                    & (weights[:, first] > 0)
                    & (weights[:, second] > 0)
                )
                for bit in cp.asnumpy(cp.unique(on_bits[valid, second])):
                    rows = valid & (on_bits[:, second] == bit)
                    transform, flow = round_mappings[bit]
                    mapped = map_reference_points_to_round(
                        cp.concatenate(
                            (localized[rows, second], localized[rows, first])
                        ),
                        round_transform_zyx_um=transform,
                        spacing_zyx_um=spacing,
                        loaded_flow_field=flow,
                    )
                    source, target = cp.split(mapped, 2)
                    confidence = cp.sqrt(weights[rows, first] * weights[rows, second])
                    wavelength = float(bit_wavelengths[bit])
                    pairs.setdefault(wavelength, []).append(
                        cp.column_stack((source, target, confidence))
                    )
            return {key: cp.concatenate(value, axis=0) for key, value in pairs.items()}

    def _update_chromatic_affines(
        self, correspondences: dict[float, list[np.ndarray | cp.ndarray]]
    ) -> bool:
        """Compose RNA-derived residuals with the current channel corrections.

        Parameters
        ----------
        correspondences : dict[float, list[numpy.ndarray]]
            Native-round paired ZYX centers in microns and confidence weight,
            grouped by alternate emission wavelength.

        Returns
        -------
        bool
            Whether any physical correction changed.
        """
        import cupy as cp

        wavelengths = sorted(
            {
                float(self._datastore.load_local_wavelengths_um(tile=0, bit=bit)[1])
                for bit in self._datastore.bit_ids[: self._n_merfish_bits]
            }
        )
        reference = wavelengths[0]
        config = self._chromatic_affine_config
        spacing = self._datastore.voxel_size_zyx_um
        image = cast(
            "TensorStore",
            self._datastore.load_local_corrected_image(0, bit=0, return_future=None),
        )
        estimate_z = image.shape[0] > 1
        threshold = (
            max(
                config.residual_threshold_um,
                config.residual_threshold_z_spacing_fraction * spacing[0],
            )
            if estimate_z
            else config.residual_threshold_um
        )
        channels = {}
        changed = False
        for index, wavelength in enumerate(wavelengths):
            previous = load_optimizer_chromatic_affine(
                self._datastore, wavelength_um=wavelength
            )
            matrix = (
                np.eye(4, dtype=np.float32) if wavelength == reference else previous
            )
            diagnostics = {"input_pairs": 0, "used_pairs": 0}
            estimated = False
            if wavelength != reference and correspondences.get(wavelength):
                with cp.cuda.Device(0):
                    pairs = cp.concatenate(
                        [cp.asarray(batch) for batch in correspondences[wavelength]],
                        axis=0,
                    )
                    residual, diagnostics = fit_rna_chromatic_affine(
                        pairs[:, :3],
                        pairs[:, 3:6],
                        weights=pairs[:, 6],
                        config=config,
                        residual_threshold_um=threshold,
                        estimate_z=estimate_z,
                    )
                    if residual is not None:
                        candidate = validate_chromatic_affine(
                            cp.asnumpy(
                                (residual @ cp.asarray(previous)).astype(cp.float32)
                            )
                        )
                        if candidate is None:
                            diagnostics["status"] = "invalid_cumulative_affine"
                        else:
                            matrix = candidate
                            estimated = True
            diagnostics = {
                key: value
                for key, value in diagnostics.items()
                if not isinstance(value, float) or np.isfinite(value)
            }
            changed |= not np.array_equal(matrix, previous)
            key = f"wavelength_{wavelength:.6f}"
            channels[key] = {
                "channel_index": index,
                "channel_name": key,
                "wavelength_um": wavelength,
                "reference_channel": wavelength == reference,
                "affine_zyx_um": matrix.tolist(),
                "diagnostics": diagnostics,
                "status": (
                    "identity_reference"
                    if wavelength == reference
                    else "estimated"
                    if estimated
                    else "retained"
                ),
            }
        self._datastore.save_chromatic_affine_transforms_zyx_um(
            {
                "reference_wavelength_um": reference,
                "voxel_size_zyx_um": self._datastore.voxel_size_zyx_um,
                "estimator": "decoded_rna_ufish_centroid_z_translation_yx_radial_scale_ransac",
                "channels": channels,
            }
        )
        return changed

    def save_decoded_barcodes(self) -> None:
        """Save local or filtered global transcript tables."""
        if self._barcodes_filtered:
            self._datastore.save_global_filtered_decoded_spots(
                self._df_filtered_barcodes, decode_run_key=self._decode_run_key
            )
        else:
            self._datastore.save_local_decoded_spots(
                self._df_barcodes,
                tile=self._tile_idx,
                decode_run_key=self._decode_run_key,
            )

    def _load_all_barcodes(self) -> None:
        """Load the unfiltered local transcript tables."""
        tables = []
        for tile in self._datastore.tile_ids:
            table = self._datastore.load_local_decoded_spots(
                tile, decode_run_key=self._decode_run_key
            )
            if table is None:
                raise FileNotFoundError(f"Missing decoded transcripts for {tile}.")
            tables.append(table)
        calls = pd.concat(tables, ignore_index=True)
        required = ["gene_id", "area", "distance_min", "magnitude_mean"]
        if calls.empty:
            calls = calls.reindex(columns=calls.columns.union(required, sort=False))
        elif not set(required).issubset(calls):
            raise ValueError(
                "Local transcript tables lack decoding features. Re-decode the tiles."
            )
        genes = calls["gene_id"].astype("string").str.strip()
        self._df_barcodes_loaded = calls.loc[genes.notna() & genes.ne("")].reset_index(
            drop=True
        )
        self._barcodes_filtered = False

    @staticmethod
    def _warp_pixel(
        pixel_space_point: np.ndarray | cp.ndarray,
        spacing: np.ndarray,
        origin: np.ndarray,
        affine: np.ndarray,
        camera_to_stage_affine: np.ndarray | None = None,
    ) -> np.ndarray | cp.ndarray:
        """Warp pixel space point to physical space point.

        Parameters
        ----------
        pixel_space_point : numpy.ndarray or cupy.ndarray
            Native ZYX pixel coordinates, either one point or an N by 3
            array, including any crop offset.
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
        transformed_space_point : numpy.ndarray or cupy.ndarray
            Global Z, Y, X coordinates in micrometers.
        """
        if isinstance(pixel_space_point, np.ndarray):
            xp = np
        else:
            import cupy as xp
        physical_space_point = xp.asarray(
            pixel_space_point, dtype=xp.float64
        ) * xp.asarray(spacing) + xp.asarray(origin)
        if camera_to_stage_affine is not None:
            camera = xp.asarray(camera_to_stage_affine)
            physical_space_point = (
                physical_space_point @ camera[:3, :3].T + camera[:3, 3]
            )
        transform = xp.asarray(affine)
        return physical_space_point @ transform[:3, :3].T + transform[:3, 3]

    def _default_minimum_pixels(self) -> int:
        """Return the default final component size."""
        return DEFAULT_3D_MINIMUM_PIXELS if self._is_3D else DEFAULT_2D_MINIMUM_PIXELS

    @property
    def decoded_barcodes(self) -> pd.DataFrame:
        """
        Decoded barcodes from the most recent ``decode_one_tile`` call.

        Returns
        -------
        pd.DataFrame
            Copy of the latest per-tile barcode table, or an empty table before decoding.
        """
        if not hasattr(self, "_df_barcodes"):
            return pd.DataFrame()
        return self._df_barcodes.copy()

    def _filter_all_barcodes_blank_fraction(
        self,
        target_gross_misid_rate: float = 0.05,
        intensity_bins: Sequence[float] | None = None,
        voxel_number_bins: Sequence[float] | None = None,
        vector_distance_bins: Sequence[float] | None = None,
    ) -> None:
        """Filter collapsed transcripts using their feature-bin blank fractions.

        Parameters
        ----------
        target_gross_misid_rate : float, default 0.05
            Target ratio of retained calls per blank barcode to calls per barcode.
        intensity_bins : Sequence[float] or None
            Scaled L2 magnitude bin edges. None uses intensity deciles.
        voxel_number_bins : Sequence[float] or None
            Component size in pixels or voxels. None uses integer sizes or deciles.
        vector_distance_bins : Sequence[float] or None
            Minimum unit-codeword distance bin edges. None uses equal-width bins.
        """
        columns = ["magnitude_mean", "area", "distance_min"]
        missing = sorted({"gene_id", *columns} - set(self._df_barcodes_loaded.columns))
        if missing:
            raise ValueError(
                "Blank-fraction filtering requires columns: "
                + ", ".join(missing)
                + ". Re-decode the tiles."
            )

        annotated = self._df_barcodes_loaded.copy()
        features = annotated[columns].to_numpy(dtype=np.float64, copy=False)
        annotated[["voxel_intensity", "voxel_number", "vector_distance"]] = features
        is_blank = (
            annotated["gene_id"]
            .astype("string")
            .str.lower()
            .str.startswith("blank", na=False)
            .to_numpy(dtype=bool)
        )
        annotated["is_blank"] = is_blank
        valid = np.isfinite(features).all(axis=1)
        flat_bins = np.full(len(annotated), -1, dtype=np.int64)
        fractions = np.full(len(annotated), np.nan)
        keep = np.zeros(len(annotated), dtype=bool)
        diagnostics = {
            "target_gross_misid_rate": float(target_gross_misid_rate),
            "chosen_threshold": np.nan,
            "achieved_gross_misid_rate": np.inf,
            "target_reached": False,
            "all_histogram": np.zeros((0, 0, 0), dtype=np.int64),
            "blank_histogram": np.zeros((0, 0, 0), dtype=np.int64),
            "blank_fraction_histogram": np.zeros((0, 0, 0), dtype=float),
            "intensity_bins": np.array([], dtype=float),
            "voxel_number_bins": np.array([], dtype=float),
            "vector_distance_bins": np.array([], dtype=float),
            "threshold_sweep": pd.DataFrame(
                columns=["threshold", "gross_misid_rate", "kept_transcripts"]
            ),
        }

        if annotated.empty:
            diagnostics["reason"] = "no_transcripts"
        elif not valid.any():
            diagnostics["reason"] = "no_valid_features"
        elif self._blank_count <= 0:
            keep = valid
            diagnostics["reason"] = "no_blank_barcodes"
        elif not is_blank[valid].any():
            keep = valid
            diagnostics["reason"] = "no_blank_transcripts"
        else:
            edges = []
            quantiles = np.linspace(0, 1, 11)
            for axis, supplied in enumerate(
                (intensity_bins, voxel_number_bins, vector_distance_bins)
            ):
                values = features[valid, axis]
                if supplied is not None:
                    bins = np.asarray(supplied, dtype=float)
                elif axis == 0:
                    bins = np.quantile(values, quantiles)
                elif axis == 1:
                    lower = int(np.floor(values.min()))
                    upper = int(np.ceil(values.max()))
                    if upper - lower + 1 <= 10:
                        bins = np.arange(lower - 0.5, upper + 1.5, 1.0)
                    else:
                        # The first quantile includes the smallest observed area.
                        bins = (
                            np.append(
                                np.floor(np.quantile(values, quantiles)), upper + 1
                            )
                            - 0.5
                        )
                else:
                    bins = np.linspace(values.min(), values.max(), 11)

                bins = np.unique(np.asarray(bins, dtype=float))
                bins = bins[np.isfinite(bins)]
                if supplied is not None:
                    if bins.size < 2:
                        raise ValueError(
                            "Explicit histogram edges must contain at least two finite values."
                        )
                else:
                    if bins.size < 2:
                        center = float(values.mean())
                        bins = np.array([center - 0.5, center + 0.5])
                    elif np.allclose(bins[0], bins[-1]):
                        center = float(bins[0])
                        bins = np.array([center - 0.5, center + 0.5])
                    bins[0] = min(bins[0], float(values.min()))
                    bins[-1] = max(bins[-1], float(values.max()))
                # Include the upper edge of the last bin.
                bins[-1] = np.nextafter(bins[-1], np.inf)
                edges.append(bins)

            diagnostics.update(
                intensity_bins=edges[0],
                voxel_number_bins=edges[1],
                vector_distance_bins=edges[2],
            )
            shape = tuple(len(bins) - 1 for bins in edges)
            import cupy as cp

            data = cp.asarray(features)
            indices = cp.column_stack(
                [
                    cp.searchsorted(cp.asarray(bins), data[:, axis], side="right") - 1
                    for axis, bins in enumerate(edges)
                ]
            )
            in_range = valid & cp.asnumpy(
                cp.all((indices >= 0) & (indices < cp.asarray(shape)), axis=1)
            )
            if not in_range.any():
                diagnostics["reason"] = "no_transcripts_in_histogram_range"
            else:
                bins = cp.ravel_multi_index(tuple(indices[in_range].T), dims=shape)
                all_histogram = cp.zeros(int(np.prod(shape)), dtype=cp.int32)
                blank_histogram = cp.zeros_like(all_histogram)
                cp.add.at(all_histogram, bins, 1)
                cp.add.at(blank_histogram, bins[is_blank[in_range]], 1)

                nonempty = all_histogram > 0
                fraction_histogram = cp.full(
                    all_histogram.shape, cp.nan, dtype=cp.float32
                )
                fraction_histogram[nonempty] = (
                    blank_histogram[nonempty] / all_histogram[nonempty]
                )
                flat_bins[in_range] = cp.asnumpy(bins)
                fractions[in_range] = cp.asnumpy(fraction_histogram[bins])

                all_histogram = cp.asnumpy(all_histogram).reshape(shape)
                blank_histogram = cp.asnumpy(blank_histogram).reshape(shape)
                fraction_histogram = cp.asnumpy(fraction_histogram).reshape(shape)
                nonempty = all_histogram > 0

                # Group bins with equal blank fractions before accumulating counts.
                thresholds, groups = np.unique(
                    fraction_histogram[nonempty], return_inverse=True
                )
                total = np.zeros(len(thresholds), dtype=np.int64)
                blank = np.zeros_like(total)
                np.add.at(total, groups, all_histogram[nonempty])
                np.add.at(blank, groups, blank_histogram[nonempty])
                total = np.cumsum(total)
                blank = np.cumsum(blank)
                rates = (blank / self._blank_count) / (total / self._barcode_count)

                passing = np.flatnonzero(rates <= target_gross_misid_rate)
                # Retain the most calls meeting the target, or the lowest
                # achievable gross rate when no threshold meets the target.
                selected = passing[-1] if passing.size else rates.argmin()
                threshold = float(thresholds[selected])
                keep = in_range & (fractions <= threshold)
                diagnostics.update(
                    chosen_threshold=threshold,
                    achieved_gross_misid_rate=float(rates[selected]),
                    target_reached=bool(passing.size),
                    all_histogram=all_histogram,
                    blank_histogram=blank_histogram,
                    blank_fraction_histogram=fraction_histogram,
                    threshold_sweep=pd.DataFrame(
                        {
                            "threshold": thresholds.astype(float),
                            "gross_misid_rate": rates,
                            "kept_transcripts": total,
                        }
                    ),
                )

        annotated["blank_fraction_bin"] = flat_bins
        annotated["blank_fraction"] = fractions
        annotated["blank_fraction_keep"] = keep
        self._blank_fraction_filter_results = diagnostics
        self._df_filtered_barcodes = annotated.loc[keep].copy()
        self._df_filtered_barcodes["cell_id"] = -1
        self._barcodes_filtered = True
        if self._verbose > 1:
            print(
                f"Blank fraction threshold: {diagnostics['chosen_threshold']}; "
                f"estimated gross misidentification rate: "
                f"{diagnostics['achieved_gross_misid_rate']}"
            )

    def _assign_cells(self) -> None:
        """Assign strict XY interiors to the first containing Cellpose ROI."""
        rois = self._datastore.load_global_cellpose_roi_zip()
        if rois is None:
            return
        table = self._df_filtered_barcodes
        if table.empty or not rois:
            table["cell_id"] = 0
            return
        tree = shapely.STRtree([shapely.Polygon(xy) for xy in rois.values()])
        points = shapely.points(table["global_x"], table["global_y"])
        rows, cells = tree.query(points, predicate="within")
        # The archive numbers ROIs from one. Zero denotes an unassigned transcript.
        ids = np.full(len(table), len(rois))
        np.minimum.at(ids, rows, cells)
        table["cell_id"] = np.where(ids < len(rois), ids + 1, 0)

    def _remove_duplicates_in_tile_overlap(self, radius: float = 0.75) -> None:
        """Keep the closer codeword match in each cross-tile pair of one gene.

        Parameters
        ----------
        radius : float, default 0.75
            Maximum world-space distance in micrometers.
        """
        table = self._df_barcodes_loaded
        if len(table) < 2:
            return
        xyz = table[["global_z", "global_y", "global_x"]].to_numpy()
        i, j = cKDTree(xyz).query_pairs(radius, output_type="ndarray").T
        tile = table["tile_idx"].to_numpy()
        gene = table["gene_id"].to_numpy()
        paired = (tile[i] != tile[j]) & (gene[i] == gene[j])
        i, j = i[paired], j[paired]
        distance = table["distance_min"].to_numpy(dtype=float)
        # query_pairs returns i < j, so the first row wins a tie.
        drop = np.where(distance[i] <= distance[j], j, i)
        keep = np.ones(len(table), dtype=bool)
        keep[drop] = False
        self._df_barcodes_loaded = table.loc[keep].reset_index(drop=True)
        if self._verbose > 1:
            print("Dropped overlapping transcripts:", len(table) - keep.sum())

    def _remove_duplicates_within_tile(
        self,
        radius_xy: float | None = None,
        radius_z: float | None = None,
    ) -> None:
        """Collapse same-gene detections in different planes of one tile.

        The XY radius and axial window define graph edges. Retain the smallest
        distance_min in each connected component, breaking ties by row index.

        Parameters
        ----------
        radius_xy : float or None, default None
            XY search radius in micrometers; None uses three X pixels.
        radius_z : float or None, default None
            Axial search radius in micrometers; None uses one Z step.
        """
        df = self._df_barcodes_loaded
        if len(df) < 2:
            return

        spacing = self._datastore.voxel_size_zyx_um
        radius_xy = 3 * spacing[-1] if radius_xy is None else float(radius_xy)
        radius_z = spacing[0] if radius_z is None else float(radius_z)

        df = df.reset_index(drop=True)
        coords = df[["global_z", "global_y", "global_x"]].to_numpy(
            dtype=float, copy=False
        )
        tiles = df["tile_idx"].to_numpy()
        genes = df["gene_id"].to_numpy()
        dmin = df["distance_min"].to_numpy(dtype=float, copy=False)
        retained = np.ones(len(df), dtype=bool)
        for tile in np.unique(tiles):
            local_idx = np.flatnonzero(tiles == tile)
            if local_idx.size < 2:
                continue
            sub = coords[local_idx]
            pairs = cKDTree(sub[:, 1:]).query_pairs(radius_xy, output_type="ndarray")
            if not pairs.size:
                continue
            i, j = pairs.T
            dz = np.abs(sub[i, 0] - sub[j, 0])
            same_gene = genes[local_idx[i]] == genes[local_idx[j]]
            keep = (dz > 0) & (dz <= radius_z) & same_gene
            if not keep.any():
                continue
            graph = coo_matrix(
                (np.ones(int(keep.sum()), dtype=np.uint8), (i[keep], j[keep])),
                shape=(local_idx.size, local_idx.size),
            ).tocsr()
            _, labels = connected_components(graph, directed=False, return_labels=True)
            # The component label groups candidates; distance and original index
            # select exactly the same winner as the original disjoint-set walk.
            order = np.lexsort((local_idx, dmin[local_idx], labels))
            first = np.r_[True, np.diff(labels[order]) != 0]
            retained[local_idx[order[~first]]] = False
        self._df_barcodes_loaded = df.loc[retained].reset_index(drop=True)
        if self._verbose > 1:
            print("Dropped within-tile transcripts:", len(df) - retained.sum())

    def optimize_filtering(
        self,
        assign_to_cells: bool = True,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        target_gross_misid_rate: float = 0.05,
    ) -> None:
        """Collapse and filter previously decoded local transcripts.

        Parameters
        ----------
        assign_to_cells : bool, default True
            Assign transcripts to segmented cells.
        duplicate_radius_xy : float or None, default None
            Within-tile duplicate XY radius in microns. None uses three pixels.
        duplicate_radius_z : float or None, default None
            Within-tile duplicate Z radius in microns. None uses one Z step.
        target_gross_misid_rate : float, default 0.05
            Gross misidentification-rate target for blank-fraction filtering.
        """
        self._load_all_barcodes()
        if not self._is_3D:
            self._remove_duplicates_within_tile(
                radius_xy=duplicate_radius_xy, radius_z=duplicate_radius_z
            )
        if len(self._datastore.tile_ids) > 1:
            self._remove_duplicates_in_tile_overlap()
        self._filter_all_barcodes_blank_fraction(
            target_gross_misid_rate=float(target_gross_misid_rate)
        )
        if assign_to_cells:
            self._assign_cells()
        self.save_decoded_barcodes()
        if self._verbose:
            print(f"Number of retained barcodes: {len(self._df_filtered_barcodes)}")

    @property
    def decoded_image(self) -> np.ndarray:
        """
        Decoded pixel-label image from the most recent ``decode_one_tile`` call.

        Returns
        -------
        np.ndarray
            Copy of the latest decoded ZYX label image, or an empty array before decoding.
        """
        if not hasattr(self, "_decoded_image"):
            return np.empty((0,), dtype=np.int16)
        if isinstance(self._decoded_image, np.ndarray):
            return self._decoded_image.copy()
        import cupy as cp

        return cp.asnumpy(self._decoded_image)
