"""Perform GPU-accelerated cosine pixel decoding for MERFISH data."""

import gc
import hashlib
import itertools
import multiprocessing as mp
import os
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cupy as cp
import numpy as np
import pandas as pd
import rtree
from cucim.skimage.measure import label
from cupyx.scipy.spatial import KDTree
from cuvs.distance import pairwise_distance
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon
from tqdm.auto import tqdm, trange

from merfish3danalysis.qi2labDataStore import qi2labDataStore
from merfish3danalysis.utils.chromatic import (
    ChromaticAffineEstimationConfig as ChromaticAffineEstimationConfig,
)
from merfish3danalysis.utils.chromatic import (
    fit_rna_chromatic_affine,
    ufish_weighted_centroids,
)
from merfish3danalysis.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
    fit_cosine_divisors,
    histogram_divisors,
    readout_histograms,
    validate_decode_thresholds,
)
from merfish3danalysis.utils.cosine import (
    CosineOptimizationConfig as CosineOptimizationConfig,
)
from merfish3danalysis.utils.dataio import time_stamp
from merfish3danalysis.utils.decode_warping import (
    load_bit_round_transform_zyx_um,
    load_optimizer_chromatic_affine,
    map_reference_points_to_round,
    map_round_points_to_reference,
    optimizer_calibration_is_applicable,
    warp_bit_image_to_reference,
)
from merfish3danalysis.utils.decoder_workers import (
    DecodeStage,
    DecodeWorkerSession,
    Stage,
)
from merfish3danalysis.utils.imageprocessing import image_has_signal
from merfish3danalysis.utils.rlgc import _gpu_memory_budget, _is_gpu_memory_error
from merfish3danalysis.utils.spacing import round_spacing_um

DEFAULT_2D_MINIMUM_PIXELS = 7
DEFAULT_3D_MINIMUM_PIXELS = 16
_SPAWN_CONTEXT = mp.get_context("spawn")


def _start_gpu_worker_process(
    *,
    target: object,
    args: tuple,
    physical_gpu_id: int,
) -> mp.Process:
    """Start a worker with only its assigned physical GPU visible.

    Worker arguments use local GPU index 0.

    Parameters
    ----------
    target : object
        Worker function passed to :class:`multiprocessing.Process`.
    args : tuple
        Worker arguments. These should use local GPU index 0 because the child
        process sees only ``physical_gpu_id``.
    physical_gpu_id : int
        Physical GPU index to expose to the child process.
    """
    previous_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(int(physical_gpu_id))
    try:
        process = _SPAWN_CONTEXT.Process(target=target, args=args)
        process.start()
    finally:
        if previous_visible_devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous_visible_devices
    return process


def _join_gpu_workers(processes: Sequence[mp.Process], label: str) -> None:
    """Join GPU workers and raise RuntimeError if any worker failed.

    Parameters
    ----------
    processes : Sequence[multiprocessing.Process]
        Worker processes to join.
    label : str
        Human-readable worker group name used in the error message.
    """
    errors = []
    for process in processes:
        process.join()
        if process.exitcode not in (0, None):
            errors.append(
                f"{label} worker pid={process.pid} failed with "
                f"exitcode={process.exitcode}."
            )
    if errors:
        raise RuntimeError(f"{label} failed:\n" + "\n".join(errors))


@dataclass
class _TileImages:
    """Registered, masked intensities and their physical coordinate metadata.

    Parameters
    ----------
    images : numpy.ndarray or cupy.ndarray
        Masked intensities in BZYX order.
    wavelengths : numpy.ndarray
        Emission wavelengths in readout order, in micrometers.
    pixel_size : float
        XY pixel size in micrometers.
    axial_step : float
        Axial spacing in micrometers.
    affine : numpy.ndarray
        Global registration affine in physical ZYX coordinates.
    origin : numpy.ndarray
        Stage origin in ZYX micrometers.
    spacing : numpy.ndarray
        Voxel spacing in ZYX micrometers.
    camera_affine : numpy.ndarray
        Camera-to-stage affine in physical ZYX coordinates.
    """

    images: np.ndarray | cp.ndarray
    wavelengths: np.ndarray
    pixel_size: float
    axial_step: float
    affine: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray
    camera_affine: np.ndarray


class PixelDecoder:
    """Retrieve and decode tiles from a qi2lab datastore.

    Normalize masked readout intensities with histogram and learned cosine
    divisors, decode pixels, extract transcripts, and collapse duplicates.

    Parameters
    ----------
    datastore : qi2labDataStore
        Datastore containing preprocessed images, transforms, and codebook.
    merfish_bits : int, default 16
        Number of MERFISH readout bits.
    num_gpus : int, default 1
        Number of GPUs used for decoding and normalization.
    verbose : int, default 1
        Progress verbosity. Zero suppresses routine output.
    z_range : Sequence[int] or None, default None
        Half-open Z-index range to decode. None selects all planes.
    decode_mode : {'auto', '2d', '3d'}, default 'auto'
        Final component extraction mode. Auto follows the microscope type.
    estimate_chromatic_affines : bool, default False
        Estimate RNA-derived chromatic corrections during normalization.
    chromatic_affine_config : ChromaticAffineEstimationConfig or None
        U-FISH centroid localization and RANSAC fitting parameters.
    cosine_config : CosineOptimizationConfig or None
        Histogram prescaling, training selection, and cosine regularization.
    ufish_threshold : float, default 0.05
        Keep native readout intensity only where the U-FISH prediction
        exceeds this value.
    decode_run_key : str or None, default None
        Optional run name for normalization and decoded output.
    """

    def __init__(
        self,
        datastore: qi2labDataStore,
        merfish_bits: int = 16,
        num_gpus: int = 1,
        verbose: int = 1,
        *,
        z_range: Sequence[int] | None = None,
        decode_mode: Literal["auto", "2d", "3d"] = "auto",
        estimate_chromatic_affines: bool = False,
        chromatic_affine_config: ChromaticAffineEstimationConfig | None = None,
        cosine_config: CosineOptimizationConfig | None = None,
        ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
        decode_run_key: str | None = None,
    ) -> None:
        """Initialize pixel decoding.

        Parameters
        ----------
        datastore : qi2labDataStore
            Datastore containing preprocessed images, transforms, and codebook.
        merfish_bits : int, default 16
            Number of MERFISH readout bits.
        num_gpus : int, default 1
            Number of GPUs used for decoding and normalization.
        verbose : int, default 1
            Progress verbosity.
        z_range : Sequence[int] or None, default None
            Half-open Z-index range to decode.
        decode_mode : {'auto', '2d', '3d'}, default 'auto'
            Final connected-component extraction mode.
        estimate_chromatic_affines : bool, default False
            Estimate RNA-derived chromatic corrections during normalization.
        chromatic_affine_config : ChromaticAffineEstimationConfig or None
            U-FISH centroid localization and RANSAC fitting parameters.
        cosine_config : CosineOptimizationConfig or None
            Histogram and cosine normalization parameters.
        ufish_threshold : float, default 0.05
            Strict U-FISH prediction threshold applied in the native frame.
        decode_run_key : str or None, default None
            Optional normalization and output run name.
        """
        self._datastore = datastore
        self._datastore_path = Path(datastore.datastore_path)
        self._num_gpus = num_gpus
        self._verbose = verbose
        self._n_merfish_bits = merfish_bits
        self._barcodes_filtered = False
        self._normalization_loaded = False
        self._blank_fraction_filter_results = None
        self._worker_session: DecodeWorkerSession | None = None
        self._tile_cache: dict[int, _TileImages] = {}
        self._warp_generation = -1
        self._active_gpu_id = 0
        self._cosine_config = cosine_config or CosineOptimizationConfig()
        self._chromatic_affine_config = (
            chromatic_affine_config or ChromaticAffineEstimationConfig()
        )
        self._estimate_chromatic_affines = bool(estimate_chromatic_affines)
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
        self._decode_run_key = datastore._validate_decode_run_key(decode_run_key)
        self._z_crop = z_range is not None
        self._z_range = [0, None] if z_range is None else list(z_range)
        self._z_slice = slice(*self._z_range)

        self._load_codebook()
        self._decoding_matrix = self._normalize_codebook()
        self._barcode_count = self._decoding_matrix.shape[0]

    def _load_codebook(self) -> None:
        """Load MERFISH codewords, excluding single-bit targets."""
        self._df_codebook = self._datastore.codebook.copy()
        self._df_codebook.fillna(0, inplace=True)
        bit_columns = self._df_codebook.columns[1 : self._n_merfish_bits + 1]
        matrix = self._df_codebook[bit_columns].to_numpy()
        if matrix.shape[1] != self._n_merfish_bits or not np.all(
            np.isin(matrix, [0, 1])
        ):
            raise ValueError("Decoding requires a binary MERFISH codebook.")
        # Single-bit targets and targets outside the selected readouts are not
        # MERFISH codewords.
        selected = matrix.sum(axis=1) > 1
        self._df_codebook = self._df_codebook.loc[selected].reset_index(drop=True)
        self._codebook_matrix = matrix[selected].astype(np.int32)
        if not len(self._codebook_matrix) or not np.all(
            self._codebook_matrix.sum(axis=1) == 4
        ):
            raise ValueError("Decoding requires weight-four MERFISH codewords.")
        self._gene_ids = self._df_codebook.iloc[:, 0].tolist()
        self._blank_count = int(
            self._df_codebook["gene_id"]
            .astype("string")
            .str.lower()
            .str.startswith("blank")
            .sum()
        )

    def _normalize_codebook(self) -> np.ndarray:
        """Normalize the codebook to unit L2 magnitude."""
        matrix = self._codebook_matrix.astype(np.float32)
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def _codebook_fingerprint(self) -> str:
        """Return a deterministic fingerprint of active codebook IDs and bits."""
        digest = hashlib.sha256()
        matrix = np.ascontiguousarray(self._codebook_matrix, dtype=np.int8)
        digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
        for gene_id in self._gene_ids:
            encoded = str(gene_id).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, byteorder="little"))
            digest.update(encoded)
        digest.update(matrix.tobytes())
        return digest.hexdigest()

    def _load_cosine_normalization_vectors(self) -> None:
        """Load the learned histogram and cosine divisors."""
        if self._normalization_loaded:
            return
        prescaling, divisors, metadata = (
            self._datastore.load_decode_normalization_vectors(
                self._decode_run_key, include_metadata=True
            )
        )
        if prescaling is None or divisors is None:
            raise ValueError("Fit cosine normalization before decoding.")
        for vector in (prescaling, divisors):
            if (
                vector.shape != (self._n_merfish_bits,)
                or not np.all(np.isfinite(vector))
                or np.any(vector <= 0)
            ):
                raise ValueError(
                    "Cosine divisors must be finite, positive, and match the codebook."
                )
        if metadata is not None:
            fingerprint = metadata.get("codebook_sha256")
            if fingerprint is not None and fingerprint != self._codebook_fingerprint():
                raise ValueError(
                    "The saved cosine normalization uses a different codebook."
                )
            if (
                metadata.get("ufish_threshold", self._ufish_threshold)
                != self._ufish_threshold
            ):
                raise ValueError(
                    "Refit cosine normalization for the requested U-FISH threshold."
                )
        self._histogram_divisors = prescaling
        self._cosine_divisors = divisors
        self._normalization_loaded = True

    def _select_normalization_tiles(
        self, count: int, tile_indices: Sequence[int] | None = None
    ) -> list[int]:
        """Select training tiles containing fiducial signal.

        Parameters
        ----------
        count : int
            Requested number of randomly selected signal-containing tiles.
        tile_indices : Sequence[int] or None, default None
            Explicit candidate tile indices. Inspect all unique candidates.
        """
        if count < 1:
            raise ValueError("The normalization tile count must be at least one.")
        all_tiles = list(range(len(self._datastore.tile_ids)))
        rng = np.random.default_rng(self._cosine_config.random_seed)
        candidates = (
            list(dict.fromkeys(tile_indices))
            if tile_indices is not None
            else rng.permutation(all_tiles).tolist()
        )
        if any(tile < 0 or tile >= len(all_tiles) for tile in candidates):
            raise ValueError("Normalization tile index is outside the datastore.")
        target = (
            len(candidates) if tile_indices is not None else min(count, len(candidates))
        )
        selected = []
        for tile in candidates:
            image = self._datastore.load_local_fiducial_image(
                tile=tile, round=0, return_future=False
            )[self._z_slice]
            with cp.cuda.Device(0):
                if image_has_signal(cp.asarray(image)):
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

    @contextmanager
    def gpu_worker_session(self) -> Iterator["PixelDecoder"]:
        """Reuse GPU workers and registered tiles across fitting and decoding.

        The existing single-GPU path uses the caller's CUDA context. Additional
        GPUs use the established spawned-worker allocation. Standalone fit or
        decode calls manage their own session automatically.

        Yields
        ------
        PixelDecoder
            Decoder with an active GPU worker session.
        """
        if self._worker_session is not None:
            yield self
            return
        if self._num_gpus < 1:
            raise ValueError("Decoding requires at least one GPU.")
        if self._active_gpu_id != 0:
            self._cleanup()
        else:
            self._invalidate_tile_cache()
        self._active_gpu_id = 0
        with _gpu_memory_budget(0):
            session = DecodeWorkerSession(self)
            self._worker_session = session
            try:
                yield self
            except BaseException:
                session.close(abort=True)
                raise
            else:
                session.close()
            finally:
                self._worker_session = None

    def _cache_tile(self) -> None:
        """Retain a tile's images and coordinate metadata for the next pass."""
        if isinstance(self._image_data, np.ndarray):
            # The fallback retains at most one host-backed tile, as in the
            # original host-buffer decoding path.
            for tile, cached in list(self._tile_cache.items()):
                if isinstance(cached.images, np.ndarray):
                    del self._tile_cache[tile]
        self._tile_cache[self._tile_idx] = _TileImages(
            self._image_data,
            self._bit_wavelengths,
            self._pixel_size,
            self._axial_step,
            self._affine,
            self._origin,
            self._spacing,
            self._camera_to_stage_affine,
        )

    def _restore_cached_tile(self, tile: _TileImages) -> None:
        """Restore already registered intensities and physical coordinates.

        Parameters
        ----------
        tile : _TileImages
            Cached data in the current warp generation.
        """
        self._image_data = tile.images
        self._bit_wavelengths = tile.wavelengths
        self._pixel_size = tile.pixel_size
        self._axial_step = tile.axial_step
        self._affine = tile.affine
        self._origin = tile.origin
        self._spacing = tile.spacing
        self._camera_to_stage_affine = tile.camera_affine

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
            if hasattr(self, name):
                delattr(self, name)
        if not keep_image and hasattr(self, "_image_data"):
            del self._image_data

    def _invalidate_tile_cache(self) -> None:
        """Discard registered images when their physical transform changes."""
        self._release_tile_arrays()
        self._tile_cache.clear()

    def _use_host_tile(self, cache: bool) -> None:
        """Release cached GPU arrays and retain the current tile in host memory.

        Parameters
        ----------
        cache : bool
            Retain the host-backed tile for another normalization pass.
        """
        self._release_tile_arrays(keep_image=True)
        self._image_data = cp.asnumpy(self._image_data)
        self._tile_cache.clear()
        cp.get_default_memory_pool().free_all_blocks()
        if cache:
            self._cache_tile()

    def _worker_tile_result(self, request: DecodeStage) -> object:
        """Perform one native operation on the loaded tile.

        Parameters
        ----------
        request : DecodeStage
            Current fit or decode operation and thresholds.
        """
        if request.stage == "histograms":
            return readout_histograms(self._image_data)
        if request.stage == "chromatic":
            # The native fit worker uses the acquisition's auto extraction
            # mode independently of the requested final extraction mode.
            final_3d = self._is_3D
            self._is_3D = self._datastore.microscope_type != "2D"
            try:
                return self._collect_chromatic_pairs()
            finally:
                self._is_3D = final_3d
        if request.stage == "training":
            return self._collect_cosine_training_pixels(
                request.iteration, return_signature=True
            )
        self._barcodes_filtered = False
        self._decode_pixels(request.magnitude_threshold, request.distance_threshold)
        self._extract_barcodes(request.minimum_pixels)
        self.save_decoded_barcodes()
        return None

    @staticmethod
    def _host_stage_result(stage: Stage, value: object) -> object:
        """Transfer a fit result to the existing host-buffer path.

        Parameters
        ----------
        stage : Stage
            Fit operation that produced the result.
        value : object
            Histograms, training traces and assignments, or paired centers.
        """
        if stage == "histograms":
            return [cp.asnumpy(counts) for counts in value]
        if stage == "training":
            traces, assignments, signature = value
            return cp.asnumpy(traces), cp.asnumpy(assignments), signature
        if stage == "chromatic":
            return {key: cp.asnumpy(pairs) for key, pairs in value.items()}
        return value

    def _execute_worker_stage(self, request: DecodeStage) -> dict:
        """Run a stage on the allocated GPU, retaining reusable tile data.

        Parameters
        ----------
        request : DecodeStage
            Operation, assigned tiles and current normalization vectors.
        """
        with cp.cuda.Device(0):
            if self._warp_generation != request.generation:
                self._invalidate_tile_cache()
                self._warp_generation = request.generation
            self._histogram_divisors = request.prescaling
            self._cosine_divisors = request.divisors
            results = {}
            cache = request.stage != "decode"
            host_results = request.output_dir is not None
            for index, tile in enumerate(request.tiles, start=1):
                self._tile_idx = tile
                self._barcodes_filtered = False
                loaded = False
                try:
                    self._load_bit_data(cache=cache)
                    loaded = True
                    value = self._worker_tile_result(request)
                    retry = False
                except Exception as exc:
                    if not _is_gpu_memory_error(exc):
                        raise
                    retry = True
                if retry:
                    # Previous fit results must not occupy the memory needed
                    # by the original host-buffer processing path.
                    if not host_results:
                        results = {
                            key: self._host_stage_result(request.stage, batch)
                            for key, batch in results.items()
                        }
                        host_results = True
                    if loaded:
                        self._use_host_tile(cache)
                    else:
                        self._invalidate_tile_cache()
                        cp.get_default_memory_pool().free_all_blocks()
                        self._read_bit_data(gpu_id=0, return_gpu=False)
                        if cache:
                            self._cache_tile()
                    value = self._worker_tile_result(request)
                if cache:
                    if host_results:
                        value = self._host_stage_result(request.stage, value)
                    if request.output_dir is None:
                        results[tile] = value
                    else:
                        path = request.output_dir / f"tile_{tile:03d}.npz"
                        if request.stage == "histograms":
                            np.savez(path, *value)
                        elif request.stage == "training":
                            traces, assignments, signature = value
                            np.savez(
                                path,
                                traces=traces,
                                assignments=assignments,
                                signature=signature,
                            )
                            del traces, assignments
                        else:
                            np.savez(
                                path,
                                **{str(key): pairs for key, pairs in value.items()},
                            )
                else:
                    self._tile_cache.pop(tile, None)
                    if self._verbose:
                        print(
                            time_stamp(),
                            f"GPU 0: {index}/{len(request.tiles)} tiles decoded.",
                        )
                self._release_tile_arrays()
                del value
            return results

    def _fit_histogram_divisors(self, batches: dict) -> np.ndarray:
        """Combine integer readout histograms in their original tile order.

        Parameters
        ----------
        batches : dict
            Per-tile histograms, in training tile order.
        """
        with cp.cuda.Device(0):
            histograms = [
                cp.zeros(1, dtype=cp.int64) for _ in range(self._n_merfish_bits)
            ]
            for counts_by_bit in batches.values():
                for bit, counts in enumerate(counts_by_bit):
                    counts = cp.asarray(counts)
                    histogram = histograms[bit]
                    if counts.size > histogram.size:
                        histogram = cp.pad(histogram, (0, counts.size - histogram.size))
                    histogram[: counts.size] += counts
                    histograms[bit] = histogram
            return cp.asnumpy(
                histogram_divisors(histograms, self._cosine_config.histogram_quantile)
            )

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
        wavelengths = sorted(
            {
                float(self._datastore.load_local_wavelengths_um(tile=0, bit=bit)[1])
                for bit in self._datastore.bit_ids[: self._n_merfish_bits]
            }
        )
        reference = wavelengths[0]
        config = self._chromatic_affine_config
        spacing = self._datastore.voxel_size_zyx_um
        image_shape = self._datastore.image_shape(
            self._datastore.local_image_path(0, "corrected_data", bit=0)
        )
        estimate_z = image_shape[0] > 1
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
                        min_pairs=config.min_pairs,
                        config=config,
                        residual_threshold_um=threshold,
                        estimate_z=estimate_z,
                    )
                    if residual is not None:
                        matrix = cp.asnumpy(
                            (residual @ cp.asarray(previous)).astype(cp.float32)
                        )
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

    def optimize_normalization_by_decoding(
        self,
        n_random_tiles: int = 5,
        n_iterations: int = 10,
        *,
        tile_indices: Sequence[int] | None = None,
        estimate_chromatic_affines: bool | None = None,
    ) -> None:
        """Learn cosine normalization and optional chromatic corrections.

        Parameters
        ----------
        n_random_tiles : int, default 5
            Target number of signal-containing training tiles.
        n_iterations : int, default 10
            Maximum number of alternating fit iterations.
        tile_indices : Sequence[int] or None, default None
            Explicit training tile candidates, instead of random selection.
        estimate_chromatic_affines : bool or None, default None
            Override the instance's chromatic estimation setting.

        Notes
        -----
        Prescaling uses positive intensity histograms. Training always uses
        XY connected components, independently of final 2D or 3D extraction.
        Convergence requires identical selected training pixels and assignments
        on consecutive passes, no chromatic change, and negligible progress
        under the inner solver's existing objective or projected-gradient
        tolerance.
        """
        if self._num_gpus < 1 or n_iterations < 1:
            raise ValueError(
                "Cosine normalization requires at least one GPU and iteration."
            )
        with self.gpu_worker_session():
            session = self._worker_session
            assert session is not None
            tiles = self._select_normalization_tiles(n_random_tiles, tile_indices)
            config = self._cosine_config
            estimate_chromatic = (
                self._estimate_chromatic_affines
                if estimate_chromatic_affines is None
                else bool(estimate_chromatic_affines)
            )
            self._normalization_loaded = False
            previous_calibration = (
                self._datastore.load_chromatic_affine_transforms_zyx_um()
            )
            try:
                if estimate_chromatic and not optimizer_calibration_is_applicable(
                    previous_calibration
                ):
                    if self._update_chromatic_affines({}):
                        session.invalidate_warps()
                batches = session.run(tiles, "histograms")
                try:
                    self._histogram_divisors = self._fit_histogram_divisors(batches)
                    retry = False
                except Exception as exc:
                    if not _is_gpu_memory_error(exc):
                        raise
                    retry = True
                if retry:
                    batches = {
                        tile: self._host_stage_result("histograms", batch)
                        for tile, batch in batches.items()
                    }
                    self._invalidate_tile_cache()
                    cp.get_default_memory_pool().free_all_blocks()
                    self._histogram_divisors = self._fit_histogram_divisors(batches)
                del batches
                self._cosine_divisors = np.ones(self._n_merfish_bits, dtype=np.float64)
                iterations = []
                previous_signature = None
                iterator = (
                    trange(n_iterations, desc="Cosine normalization")
                    if self._verbose
                    else range(n_iterations)
                )
                for iteration in iterator:
                    chromatic_changed = False
                    if estimate_chromatic:
                        offsets = {}
                        batches = session.run(tiles, "chromatic", iteration=iteration)
                        for tile in tiles:
                            for wavelength, pairs in batches[tile].items():
                                offsets.setdefault(wavelength, []).append(pairs)
                        del batches
                        try:
                            chromatic_changed = self._update_chromatic_affines(offsets)
                            retry = False
                        except Exception as exc:
                            if not _is_gpu_memory_error(exc):
                                raise
                            retry = True
                        if retry:
                            offsets = {
                                wavelength: [cp.asnumpy(batch) for batch in values]
                                for wavelength, values in offsets.items()
                            }
                            self._invalidate_tile_cache()
                            cp.get_default_memory_pool().free_all_blocks()
                            chromatic_changed = self._update_chromatic_affines(offsets)
                        del offsets
                        if chromatic_changed:
                            session.invalidate_warps()
                            previous_signature = None

                    batches = session.run(tiles, "training", iteration=iteration)
                    traces = [batches[tile][0] for tile in tiles]
                    assignments = [batches[tile][1] for tile in tiles]
                    signature = tuple(batches[tile][2] for tile in tiles)
                    del batches
                    assignments_stable = signature == previous_signature
                    diagnostics = {}
                    with cp.cuda.Device(0):
                        try:
                            self._cosine_divisors = cp.asnumpy(
                                fit_cosine_divisors(
                                    self._cosine_divisors,
                                    traces,
                                    assignments,
                                    self._decoding_matrix,
                                    config,
                                    diagnostics=diagnostics,
                                )
                            )
                            retry = False
                        except Exception as exc:
                            if not _is_gpu_memory_error(exc):
                                raise
                            retry = True
                        if retry:
                            # Use the existing streamed optimizer fallback after
                            # releasing resident tile and training allocations.
                            traces = [cp.asnumpy(value) for value in traces]
                            assignments = [cp.asnumpy(value) for value in assignments]
                            self._invalidate_tile_cache()
                            cp.get_default_memory_pool().free_all_blocks()
                            self._cosine_divisors = cp.asnumpy(
                                fit_cosine_divisors(
                                    self._cosine_divisors,
                                    traces,
                                    assignments,
                                    self._decoding_matrix,
                                    config,
                                    diagnostics=diagnostics,
                                )
                            )
                    converged = (
                        assignments_stable
                        and diagnostics["stationary"]
                        and not chromatic_changed
                    )
                    n_pixels = sum(len(value) for value in assignments)
                    del traces, assignments
                    iterations.append(
                        {
                            "sampled_pixels": n_pixels,
                            "cosine_divisors": self._cosine_divisors.tolist(),
                            "assignments_stable": assignments_stable,
                            "selection_sha256": list(signature),
                            "chromatic_changed": chromatic_changed,
                            "objective": diagnostics,
                            "converged": converged,
                        }
                    )
                    previous_signature = signature
                    if self._verbose:
                        print(
                            f"Cosine iteration {iteration + 1}: {n_pixels:,} training pixels"
                        )
                    if converged:
                        break
                self._datastore.save_decode_normalization_vectors(
                    self._decode_run_key,
                    self._histogram_divisors,
                    self._cosine_divisors,
                    metadata={
                        "codebook_sha256": self._codebook_fingerprint(),
                        "ufish_threshold": self._ufish_threshold,
                        "config": asdict(config),
                        "solver": "cupy_projected_bfgs",
                        "training_tiles": tiles,
                        "z_range": self._z_range,
                        "iterations": iterations,
                        "estimate_chromatic_affines": estimate_chromatic,
                        "chromatic_config": asdict(self._chromatic_affine_config)
                        if estimate_chromatic
                        else None,
                    },
                )
            except BaseException:
                if estimate_chromatic:
                    self._datastore.save_chromatic_affine_transforms_zyx_um(
                        previous_calibration
                    )
                    session.invalidate_warps()
                raise
            self._normalization_loaded = True

    def _load_bit_data(self, *, gpu_id: int = 0, cache: bool = False) -> None:
        """Load or reuse masked readouts within the current warp generation.

        Parameters
        ----------
        gpu_id : int, default 0
            CUDA device used to load and warp the readouts.
        cache : bool, default False
            Retain registered data for subsequent fit passes.
        """
        if gpu_id != self._active_gpu_id:
            self._cleanup()
        self._active_gpu_id = gpu_id
        self._release_tile_arrays()
        if self._tile_idx in self._tile_cache:
            self._restore_cached_tile(self._tile_cache[self._tile_idx])
            return
        with cp.cuda.Device(gpu_id):
            resident_options = (
                (True, True, False) if self._tile_cache else (True, False)
            )
            for return_gpu in resident_options:
                try:
                    self._read_bit_data(gpu_id=gpu_id, return_gpu=return_gpu)
                    break
                except Exception as exc:
                    if not return_gpu or not _is_gpu_memory_error(exc):
                        raise
                self._invalidate_tile_cache()
                cp.get_default_memory_pool().free_all_blocks()
            if cache:
                self._cache_tile()

    def _read_bit_data(self, *, gpu_id: int, return_gpu: bool) -> None:
        """Load and warp native masked readouts in the round-one frame.

        Parameters
        ----------
        gpu_id : int
            CUDA device used for interpolation.
        return_gpu : bool
            Retain the full BZYX array on the device when memory permits.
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

        images = None
        wavelengths = []
        for bit_index, bit_id in enumerate(iterable_bits):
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
            wavelengths.append(float(em_wvl))
            with cp.cuda.Device(gpu_id):
                masked_data = cp.where(
                    cp.asarray(feature_predictor_array) > self._ufish_threshold,
                    cp.asarray(readout_array),
                    0,
                ).astype(cp.float32)
            warped_data = warp_bit_image_to_reference(
                masked_data,
                datastore=self._datastore,
                tile=self._tile_idx,
                bit_id=bit_id,
                emission_wavelength_um=em_wvl,
                gpu_id=gpu_id,
                return_gpu=return_gpu,
            )
            cropped = warped_data[self._z_slice, :, :]
            if images is None:
                images = (cp if return_gpu else np).empty(
                    (self._n_merfish_bits, *cropped.shape), dtype=np.float32
                )
            images[bit_index] = cropped
            del (
                feature_predictor_array,
                readout_array,
                masked_data,
                warped_data,
                cropped,
            )

        self._image_data = images
        self._bit_wavelengths = np.asarray(wavelengths)
        if self._decode_mode == "3d" and self._image_data.shape[1] < 2:
            raise ValueError(
                "decode_mode='3d' requires at least two z planes after applying "
                "z_range."
            )
        voxel_size_zyx_um = self._datastore.voxel_size_zyx_um
        self._pixel_size = voxel_size_zyx_um[1]
        self._axial_step = voxel_size_zyx_um[0]

        stage_metadata = self._datastore.load_local_stage_position_zyx_um(
            tile=self._tile_idx, round=0
        )
        stage_origin = None
        camera_to_stage_affine = np.eye(4, dtype=np.float32)
        if stage_metadata is not None:
            stage_origin, camera_to_stage_affine = stage_metadata
            stage_origin = np.asarray(stage_origin, dtype=np.float32)
            camera_to_stage_affine = np.asarray(
                camera_to_stage_affine, dtype=np.float32
            )

        affine, origin, spacing = self._datastore.load_global_coord_xforms_um(
            tile=self._tile_idx
        )
        if affine is None or origin is None or spacing is None:
            if self._is_3D:
                affine = np.eye(4)
                origin = (
                    stage_origin
                    if stage_origin is not None
                    else np.zeros(3, dtype=np.float32)
                )
                spacing = self._datastore.voxel_size_zyx_um
            else:
                affine = np.eye(4)
                if stage_origin is None:
                    origin = np.zeros(3, dtype=np.float32)
                elif stage_origin.size == 2:
                    origin = np.asarray(
                        [0, stage_origin[0], stage_origin[1]], dtype=np.float32
                    )
                else:
                    origin = stage_origin
                spacing = self._datastore.voxel_size_zyx_um

        self._affine = np.asarray(affine, dtype=np.float32)
        self._origin = np.asarray(origin, dtype=np.float32)
        self._spacing = round_spacing_um(spacing).astype(np.float32)
        self._camera_to_stage_affine = camera_to_stage_affine

        del images

    def _default_minimum_pixels(self) -> int:
        """Return the default final component size."""
        return DEFAULT_3D_MINIMUM_PIXELS if self._is_3D else DEFAULT_2D_MINIMUM_PIXELS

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
        magnitude_threshold: float,
        distance_threshold: float,
    ) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
        """Scale and decode one XY plane.

        Parameters
        ----------
        image : numpy.ndarray or cupy.ndarray
            Registered masked readout intensities in BYX order.
        magnitude_threshold : float
            Minimum scaled pixel L2 magnitude.
        distance_threshold : float
            Maximum Euclidean distance between unit vectors.

        Returns
        -------
        tuple of cupy.ndarray
            Scaled BYX intensities, magnitude YX, distance YX, and decoded
            YX codeword indices (-1 for rejected pixels).
        """
        traces = cp.asarray(image, dtype=cp.float32).reshape(self._n_merfish_bits, -1)
        prescaling = cp.asarray(self._histogram_divisors, dtype=cp.float32)
        divisors = cp.asarray(self._cosine_divisors, dtype=cp.float32)
        scaled = (traces / prescaling[:, None]) / divisors[:, None]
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
            keep = (nearest_distances <= distance_threshold) & (
                magnitudes[nonzero] >= magnitude_threshold
            )
            decoded[nonzero[keep]] = indices[keep]

        shape = image.shape[1:]
        return (
            scaled.reshape(image.shape),
            magnitudes.reshape(shape),
            distances.reshape(shape),
            decoded.reshape(shape),
        )

    def _decode_pixels(
        self,
        magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        gpu_id: int = 0,
    ) -> None:
        """Decode all planes using the learned cosine divisors.

        Parameters
        ----------
        magnitude_threshold : float, default 0.75
            Minimum pixel L2 magnitude.
        distance_threshold : float, default 0.5176
            Maximum pixel distance to a unit-normalized codeword.
        gpu_id : int, default 0
            CUDA device index.
        """
        validate_decode_thresholds(magnitude_threshold, distance_threshold)
        shape = self._image_data.shape
        xp = cp if isinstance(self._image_data, cp.ndarray) else np
        with cp.cuda.Device(gpu_id):
            self._scaled_pixel_images = xp.empty(shape, dtype=np.float32)
            self._magnitude_image = xp.empty(shape[1:], dtype=np.float32)
            self._distance_image = xp.empty(shape[1:], dtype=np.float32)
            self._decoded_image = xp.empty(shape[1:], dtype=np.int32)
            iterator = (
                trange(shape[1], desc="decoding", leave=False)
                if self._verbose
                else range(shape[1])
            )
            for z in iterator:
                scaled, magnitudes, distances, decoded = self._decode_plane(
                    self._image_data[:, z], magnitude_threshold, distance_threshold
                )
                if xp is cp:
                    self._scaled_pixel_images[:, z] = scaled
                    self._magnitude_image[z] = magnitudes
                    self._distance_image[z] = distances
                    self._decoded_image[z] = decoded
                else:
                    self._scaled_pixel_images[:, z] = cp.asnumpy(scaled)
                    self._magnitude_image[z] = cp.asnumpy(magnitudes)
                    self._distance_image[z] = cp.asnumpy(distances)
                    self._decoded_image[z] = cp.asnumpy(decoded)
                del scaled, magnitudes, distances, decoded

    def _collect_cosine_training_pixels(
        self, iteration: int, gpu_id: int = 0, *, return_signature: bool = False
    ) -> tuple[cp.ndarray, cp.ndarray] | tuple[cp.ndarray, cp.ndarray, str]:
        """Select histogram-prescaled traces from accepted XY components.

        Parameters
        ----------
        iteration : int
            Zero-based normalization iteration, used for reproducible sampling.
        gpu_id : int, default 0
            CUDA device index.
        return_signature : bool, default False
            Include an exact fingerprint of the selected pixel indices and
            barcode assignments, including any training subsampling.

        Returns
        -------
        cupy.ndarray
            Selected prescaled pixel intensities, pixels by readouts.
        cupy.ndarray
            Zero-based codeword indices of the selected pixels.
        str, optional
            Selection fingerprint when return_signature is True.
        """
        config = self._cosine_config
        traces = []
        assignments = []
        digest = hashlib.sha256() if return_signature else None
        with cp.cuda.Device(gpu_id):
            for z in range(self._image_data.shape[1]):
                image = cp.asarray(self._image_data[:, z])
                _, _, _, decoded = self._decode_plane(
                    image, config.magnitude_threshold, config.distance_threshold
                )
                regions = label(decoded, background=-1, connectivity=2)
                areas = cp.bincount(regions.ravel())
                keep = (areas >= config.min_area) & (areas <= config.max_area)
                keep[0] = False
                indices = cp.flatnonzero(keep[regions.ravel()])
                if (
                    config.max_pixels_per_plane is not None
                    and len(indices) > config.max_pixels_per_plane
                ):
                    rng = np.random.default_rng(
                        [
                            config.random_seed,
                            iteration,
                            self._tile_idx,
                            z + self._z_range[0],
                        ]
                    )
                    indices = indices[
                        cp.asarray(
                            rng.choice(
                                len(indices), config.max_pixels_per_plane, replace=False
                            )
                        )
                    ]
                if digest is not None:
                    digest.update(
                        np.asarray([z, indices.size], dtype=np.int64).tobytes()
                    )
                    digest.update(cp.asnumpy(indices.astype(cp.int64)).tobytes())
                    digest.update(cp.asnumpy(decoded.ravel()[indices]).tobytes())
                if not len(indices):
                    continue
                selected = image.reshape(self._n_merfish_bits, -1)[:, indices].T
                traces.append(selected / cp.asarray(self._histogram_divisors)[None, :])
                assignments.append(decoded.ravel()[indices])
            result = (
                (cp.concatenate(traces, axis=0), cp.concatenate(assignments))
                if traces
                else (cp.empty((0, self._n_merfish_bits)), cp.empty(0, dtype=cp.int32))
            )
            return (*result, digest.hexdigest()) if digest is not None else result

    def _collect_chromatic_pairs(self, gpu_id: int = 0) -> dict[float, cp.ndarray]:
        """Pair native U-FISH centroids for decoded on bits across wavelengths.

        Parameters
        ----------
        gpu_id : int, default 0
            CUDA device index.

        Returns
        -------
        dict[float, cupy.ndarray]
            Source and reference ZYX positions in the chromatic-corrected
            native round, followed by correspondence weight.
        """
        config = self._chromatic_affine_config
        self._decode_pixels(
            self._cosine_config.magnitude_threshold,
            self._cosine_config.distance_threshold,
            gpu_id,
        )
        self._extract_barcodes(config.min_area, gpu_id)
        table = self.decoded_barcodes
        table = table.loc[~table.gene_id.str.lower().str.startswith("blank")]
        if table.empty:
            return {}
        reference = float(self._bit_wavelengths.min())
        pairs = {}
        round_mappings = {}
        round_flows = {}
        radii = (config.patch_radius_z, config.patch_radius_xy, config.patch_radius_xy)
        with cp.cuda.Device(gpu_id):
            spacing = cp.asarray(self._datastore.voxel_size_zyx_um, dtype=cp.float64)
            radius = cp.asarray(radii, dtype=cp.float64)
            positions = cp.asarray(table[["z", "y", "x"]].to_numpy()) * spacing
            on_bits = (
                cp.asarray(
                    table[[f"on_bit_{index + 1}" for index in range(4)]].to_numpy()
                )
                - 1
            )
            wavelengths = cp.asarray(self._bit_wavelengths)[on_bits]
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
                    self._datastore, tile=self._tile_idx, bit_id=bit_id
                )
                if round_id is not None and round_id not in round_flows:
                    round_flows[round_id] = (
                        self._datastore.load_local_sofima_flow_field(
                            tile=self._tile_idx, round=round_id, return_future=False
                        )
                    )
                flow = round_flows.get(round_id)
                round_mappings[bit] = (transform, flow)
                chromatic = cp.asarray(
                    load_optimizer_chromatic_affine(
                        self._datastore, wavelength_um=float(self._bit_wavelengths[bit])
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
                    self._tile_idx, bit_id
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
                intensity = cp.asarray(
                    self._datastore.load_local_readout_image(
                        self._tile_idx, bit_id, return_future=False
                    ),
                    dtype=cp.float32,
                )
                prediction = cp.asarray(
                    self._datastore.load_local_feature_predictor_image(
                        self._tile_idx, bit_id, return_future=False
                    )
                )
                masked = cp.where(prediction > self._ufish_threshold, intensity, 0)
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
                del intensity, prediction, masked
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
                    wavelength = float(self._bit_wavelengths[bit])
                    pairs.setdefault(wavelength, []).append(
                        cp.column_stack((source, target, confidence))
                    )
            return {key: cp.concatenate(value, axis=0) for key, value in pairs.items()}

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
        xp = cp.get_array_module(pixel_space_point)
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

    def _decoded_z_to_source_z(self, decoded_z: pd.Series | np.ndarray) -> pd.Series:
        """
        Map z coordinates from a cropped decoding volume back to source planes.

        Parameters
        ----------
        decoded_z : pandas.Series or numpy.ndarray
            Z coordinate in the decoded image.

        Returns
        -------
        pandas.Series
            Z coordinate in the source image.
        """
        return float(self._z_range[0]) + decoded_z

    def _extract_barcodes(self, minimum_pixels: int, gpu_id: int = 0) -> None:
        """Extract connected-component transcripts from accepted pixels.

        Parameters
        ----------
        minimum_pixels : int
            Inclusive minimum component size, in pixels or voxels.
        gpu_id : int, default 0
            CUDA device index.
        """
        if minimum_pixels < 1 or int(minimum_pixels) != minimum_pixels:
            raise ValueError("minimum_pixels must be a positive integer.")
        with cp.cuda.Device(gpu_id):
            decoded = cp.asarray(self._decoded_image)
            if self._is_3D:
                regions = label(decoded, background=-1, connectivity=3)
            else:
                regions = cp.zeros(decoded.shape, dtype=cp.int32)
                offset = 0
                for z in range(decoded.shape[0]):
                    plane, count = label(
                        decoded[z], background=-1, connectivity=2, return_num=True
                    )
                    regions[z] = cp.where(plane > 0, plane + offset, 0)
                    offset += int(count)

            areas = cp.bincount(regions.ravel())
            keep = areas >= minimum_pixels
            keep[0] = False
            selected = cp.flatnonzero(keep)
            regions[~keep[regions]] = 0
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
                magnitudes = cp.asarray(self._magnitude_image).ravel()[foreground]
                cp.minimum.at(distance_min, component_ids, distances)
                cp.maximum.at(magnitude_max, component_ids, magnitudes)
                cp.maximum.at(codes, component_ids, decoded.ravel()[foreground])
                distance_mean = (component_sum(distances) / area).astype(cp.float32)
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
                    values = cp.asarray(self._scaled_pixel_images[bit]).ravel()[
                        foreground
                    ]
                    bit_means[:, bit] = component_sum(values) / area
            else:
                distance_mean = cp.empty(0, dtype=cp.float32)
                magnitude_mean = cp.empty(0, dtype=cp.float32)
                points = cp.empty((0, 3), dtype=cp.float64)
                eigenvalues = cp.empty((0, 3), dtype=cp.float64)

            on_bits = cp.nonzero(cp.asarray(self._codebook_matrix)[codes])[1].reshape(
                -1, 4
            )
            if self._z_crop:
                points[:, 0] += self._z_range[0]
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
                    f"bit{bit + 1:02d}_mean_intensity": bit_means[:, bit]
                    for bit in range(self._n_merfish_bits)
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
                **{f"on_bit_{index + 1}": on_bits[:, index] + 1 for index in range(4)},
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
            self._df_barcodes = df_barcode
            decoded[regions == 0] = -1
            self._decoded_image = (
                decoded
                if isinstance(self._decoded_image, cp.ndarray)
                else cp.asnumpy(decoded)
            )

    def _save_barcodes(self) -> None:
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
        return cp.asnumpy(self._decoded_image).copy()

    def save_decoded_barcodes(self) -> None:
        """Save decoded barcodes from the most recent decoding/filtering step."""
        self._save_barcodes()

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
        self._df_barcodes_loaded = pd.concat(tables, ignore_index=True)
        required = {"gene_id", "area", "distance_min", "magnitude_mean"}
        if not required.issubset(self._df_barcodes_loaded.columns):
            raise ValueError(
                "Local transcript tables lack decoding features. Re-decode the tiles."
            )
        valid = self._df_barcodes_loaded["gene_id"].notna() & self._df_barcodes_loaded[
            "gene_id"
        ].astype(str).str.strip().ne("")
        self._df_barcodes_loaded = self._df_barcodes_loaded.loc[valid].reset_index(
            drop=True
        )
        self._barcodes_filtered = False

    def _filter_all_barcodes_blank_fraction(
        self,
        target_gross_misid_rate: float = 0.05,
        intensity_bins: Sequence[float] | None = None,
        voxel_number_bins: Sequence[float] | None = None,
        vector_distance_bins: Sequence[float] | None = None,
    ) -> None:
        """
        Filter transcripts using blank-fraction histograms in feature space.

        Parameters
        ----------
        target_gross_misid_rate : float
            Gross misidentification-rate target for blank-fraction filtering.
        intensity_bins : Sequence[float] | None
            Explicit histogram edges for transcript intensity; None derives edges from the data.
        voxel_number_bins : Sequence[float] | None
            Explicit histogram edges for connected-component voxel counts; None derives edges.
        vector_distance_bins : Sequence[float] | None
            Explicit histogram edges for codeword distance; None derives edges.
        """
        required_columns = {"gene_id", "magnitude_mean", "area", "distance_min"}
        missing = sorted(required_columns.difference(self._df_barcodes_loaded.columns))
        if missing:
            raise ValueError(
                "Blank-fraction filtering requires columns: "
                + ", ".join(missing)
                + ". Re-decode transcripts with the exact caller."
            )

        annotated = self._df_barcodes_loaded.copy()
        annotated["voxel_intensity"] = annotated["magnitude_mean"].to_numpy(
            dtype=float, copy=False
        )
        annotated["voxel_number"] = annotated["area"].to_numpy(dtype=float, copy=False)
        annotated["vector_distance"] = annotated["distance_min"].to_numpy(
            dtype=float, copy=False
        )
        annotated["is_blank"] = (
            annotated["gene_id"]
            .astype("string")
            .str.lower()
            .str.startswith("blank", na=False)
            .to_numpy(dtype=bool, copy=False)
        )
        annotated["blank_fraction_bin"] = -1
        annotated["blank_fraction"] = np.nan
        annotated["blank_fraction_keep"] = False

        diagnostics: dict[str, object] = {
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
        else:
            voxel_intensity_values = cp.asarray(
                annotated["voxel_intensity"].to_numpy(dtype=np.float64, copy=False)
            )
            voxel_number_values = cp.asarray(
                annotated["voxel_number"].to_numpy(dtype=np.float64, copy=False)
            )
            vector_distance_values = cp.asarray(
                annotated["vector_distance"].to_numpy(dtype=np.float64, copy=False)
            )
            is_blank_values = cp.asarray(
                annotated["is_blank"].to_numpy(dtype=bool, copy=False)
            )

            features = cp.column_stack(
                (voxel_intensity_values, voxel_number_values, vector_distance_values)
            )
            valid_features = cp.asnumpy(cp.all(cp.isfinite(features), axis=1)).astype(
                bool, copy=False
            )

            if not np.any(valid_features):
                diagnostics["reason"] = "no_valid_features"
            else:
                valid = annotated.loc[valid_features]
                if self._blank_count <= 0:
                    annotated.loc[valid_features, "blank_fraction_keep"] = True
                    diagnostics["reason"] = "no_blank_barcodes"
                elif not np.any(valid["is_blank"].to_numpy(dtype=bool, copy=False)):
                    annotated.loc[valid_features, "blank_fraction_keep"] = True
                    diagnostics["reason"] = "no_blank_transcripts"
                else:
                    intensity_values = valid["voxel_intensity"].to_numpy(
                        dtype=float, copy=False
                    )
                    voxel_count_values = valid["voxel_number"].to_numpy(
                        dtype=float, copy=False
                    )
                    distance_values = valid["vector_distance"].to_numpy(
                        dtype=float, copy=False
                    )

                    if intensity_bins is not None:
                        intensity_edges = np.unique(
                            np.asarray(intensity_bins, dtype=float)
                        )
                        intensity_edges = intensity_edges[np.isfinite(intensity_edges)]
                        if intensity_edges.size < 2:
                            raise ValueError(
                                "Explicit histogram edges must contain at least two finite values."
                            )
                        intensity_edges[-1] = np.nextafter(intensity_edges[-1], np.inf)
                    else:
                        intensity_edges = np.unique(
                            np.quantile(intensity_values, np.linspace(0.0, 1.0, 11))
                        )
                        intensity_edges = intensity_edges[np.isfinite(intensity_edges)]
                        if intensity_edges.size < 2:
                            center = float(np.mean(intensity_values))
                            intensity_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        elif np.allclose(intensity_edges[0], intensity_edges[-1]):
                            center = float(intensity_edges[0])
                            intensity_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        intensity_edges[0] = min(
                            intensity_edges[0], float(np.min(intensity_values))
                        )
                        intensity_edges[-1] = max(
                            intensity_edges[-1], float(np.max(intensity_values))
                        )
                        intensity_edges[-1] = np.nextafter(intensity_edges[-1], np.inf)

                    if voxel_number_bins is not None:
                        voxel_number_edges = np.unique(
                            np.asarray(voxel_number_bins, dtype=float)
                        )
                        voxel_number_edges = voxel_number_edges[
                            np.isfinite(voxel_number_edges)
                        ]
                        if voxel_number_edges.size < 2:
                            raise ValueError(
                                "Explicit histogram edges must contain at least two finite values."
                            )
                        voxel_number_edges[-1] = np.nextafter(
                            voxel_number_edges[-1], np.inf
                        )
                    else:
                        min_value = int(np.floor(np.min(voxel_count_values)))
                        max_value = int(np.ceil(np.max(voxel_count_values)))
                        if max_value - min_value + 1 <= 10:
                            voxel_number_edges = np.arange(
                                min_value - 0.5, max_value + 1.5, 1.0
                            )
                        else:
                            quantiles = np.quantile(
                                voxel_count_values, np.linspace(0.0, 1.0, 11)
                            )
                            quantile_edges = np.unique(
                                np.floor(quantiles).astype(float)
                            )
                            if quantile_edges.size == 0:
                                quantile_edges = np.array(
                                    [float(min_value), float(max_value + 1)]
                                )
                            if quantile_edges[0] > min_value:
                                quantile_edges = np.insert(
                                    quantile_edges, 0, float(min_value)
                                )
                            if quantile_edges[-1] <= max_value:
                                quantile_edges = np.append(
                                    quantile_edges, float(max_value + 1)
                                )
                            voxel_number_edges = quantile_edges - 0.5
                        voxel_number_edges = np.unique(
                            np.asarray(voxel_number_edges, dtype=float)
                        )
                        voxel_number_edges = voxel_number_edges[
                            np.isfinite(voxel_number_edges)
                        ]
                        if voxel_number_edges.size < 2:
                            center = float(np.mean(voxel_count_values))
                            voxel_number_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        elif np.allclose(voxel_number_edges[0], voxel_number_edges[-1]):
                            center = float(voxel_number_edges[0])
                            voxel_number_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        voxel_number_edges[0] = min(
                            voxel_number_edges[0], float(np.min(voxel_count_values))
                        )
                        voxel_number_edges[-1] = max(
                            voxel_number_edges[-1], float(np.max(voxel_count_values))
                        )
                        voxel_number_edges[-1] = np.nextafter(
                            voxel_number_edges[-1], np.inf
                        )

                    if vector_distance_bins is not None:
                        vector_distance_edges = np.unique(
                            np.asarray(vector_distance_bins, dtype=float)
                        )
                        vector_distance_edges = vector_distance_edges[
                            np.isfinite(vector_distance_edges)
                        ]
                        if vector_distance_edges.size < 2:
                            raise ValueError(
                                "Explicit histogram edges must contain at least two finite values."
                            )
                        vector_distance_edges[-1] = np.nextafter(
                            vector_distance_edges[-1], np.inf
                        )
                    else:
                        vector_distance_edges = np.linspace(
                            float(np.min(distance_values)),
                            float(np.max(distance_values)),
                            11,
                        )
                        vector_distance_edges = np.unique(
                            np.asarray(vector_distance_edges, dtype=float)
                        )
                        vector_distance_edges = vector_distance_edges[
                            np.isfinite(vector_distance_edges)
                        ]
                        if vector_distance_edges.size < 2:
                            center = float(np.mean(distance_values))
                            vector_distance_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        elif np.allclose(
                            vector_distance_edges[0], vector_distance_edges[-1]
                        ):
                            center = float(vector_distance_edges[0])
                            vector_distance_edges = np.array(
                                [center - 0.5, center + 0.5], dtype=float
                            )
                        vector_distance_edges[0] = min(
                            vector_distance_edges[0], float(np.min(distance_values))
                        )
                        vector_distance_edges[-1] = max(
                            vector_distance_edges[-1], float(np.max(distance_values))
                        )
                        vector_distance_edges[-1] = np.nextafter(
                            vector_distance_edges[-1], np.inf
                        )

                    diagnostics["intensity_bins"] = intensity_edges
                    diagnostics["voxel_number_bins"] = voxel_number_edges
                    diagnostics["vector_distance_bins"] = vector_distance_edges

                    intensity_edges_cp = cp.asarray(intensity_edges, dtype=cp.float64)
                    voxel_number_edges_cp = cp.asarray(
                        voxel_number_edges, dtype=cp.float64
                    )
                    vector_distance_edges_cp = cp.asarray(
                        vector_distance_edges, dtype=cp.float64
                    )

                    bin_indices = cp.column_stack(
                        (
                            cp.searchsorted(
                                intensity_edges_cp,
                                voxel_intensity_values,
                                side="right",
                            )
                            - 1,
                            cp.searchsorted(
                                voxel_number_edges_cp,
                                voxel_number_values,
                                side="right",
                            )
                            - 1,
                            cp.searchsorted(
                                vector_distance_edges_cp,
                                vector_distance_values,
                                side="right",
                            )
                            - 1,
                        )
                    )

                    in_range = valid_features & cp.asnumpy(
                        cp.all(
                            cp.column_stack(
                                (
                                    cp.isfinite(voxel_intensity_values)
                                    & (bin_indices[:, 0] >= 0)
                                    & (bin_indices[:, 0] < len(intensity_edges_cp) - 1),
                                    cp.isfinite(voxel_number_values)
                                    & (bin_indices[:, 1] >= 0)
                                    & (
                                        bin_indices[:, 1]
                                        < len(voxel_number_edges_cp) - 1
                                    ),
                                    cp.isfinite(vector_distance_values)
                                    & (bin_indices[:, 2] >= 0)
                                    & (
                                        bin_indices[:, 2]
                                        < len(vector_distance_edges_cp) - 1
                                    ),
                                )
                            ),
                            axis=1,
                        )
                    ).astype(bool, copy=False)

                    if not np.any(in_range):
                        diagnostics["reason"] = "no_transcripts_in_histogram_range"
                    else:
                        histogram_shape = (
                            len(intensity_edges) - 1,
                            len(voxel_number_edges) - 1,
                            len(vector_distance_edges) - 1,
                        )
                        all_histogram = cp.zeros(histogram_shape, dtype=cp.int32)
                        blank_histogram = cp.zeros(histogram_shape, dtype=cp.int32)

                        in_range_indices = bin_indices[in_range]
                        cp.add.at(
                            all_histogram,
                            tuple(in_range_indices[:, axis] for axis in range(3)),
                            1,
                        )

                        blank_in_range = in_range & cp.asnumpy(is_blank_values).astype(
                            bool, copy=False
                        )
                        blank_indices = bin_indices[blank_in_range]
                        if blank_indices.size:
                            cp.add.at(
                                blank_histogram,
                                tuple(blank_indices[:, axis] for axis in range(3)),
                                1,
                            )

                        blank_fraction_histogram = cp.full(
                            histogram_shape, cp.nan, dtype=cp.float32
                        )
                        nonempty = all_histogram > 0
                        blank_fraction_histogram[nonempty] = (
                            blank_histogram[nonempty] / all_histogram[nonempty]
                        )

                        in_range_flat_bins = cp.ravel_multi_index(
                            tuple(in_range_indices[:, axis] for axis in range(3)),
                            dims=histogram_shape,
                        )
                        flat_bins = np.full(len(annotated), -1, dtype=np.int64)
                        flat_bins[in_range] = cp.asnumpy(in_range_flat_bins)
                        annotated["blank_fraction_bin"] = flat_bins
                        annotated.loc[in_range, "blank_fraction"] = cp.asnumpy(
                            blank_fraction_histogram.ravel()[in_range_flat_bins]
                        )

                        thresholds = np.unique(
                            cp.asnumpy(blank_fraction_histogram[nonempty])
                        )
                        sweep_rows: list[dict[str, float | int]] = []
                        chosen_threshold = np.nan
                        achieved_rate = np.inf
                        chosen_keep = np.zeros(len(annotated), dtype=bool)
                        target_reached = False

                        blank_fraction_values = annotated["blank_fraction"].to_numpy(
                            dtype=float, copy=False
                        )
                        is_blank_numpy = cp.asnumpy(is_blank_values).astype(
                            bool, copy=False
                        )
                        for threshold in thresholds:
                            keep_mask = in_range & (
                                blank_fraction_values <= float(threshold)
                            )
                            if self._blank_count <= 0 or self._barcode_count <= 0:
                                gross_misid = np.inf
                            else:
                                keep = np.asarray(keep_mask, dtype=bool)
                                if not np.any(keep):
                                    gross_misid = np.inf
                                else:
                                    blank_kept = np.count_nonzero(keep & is_blank_numpy)
                                    total_kept = np.count_nonzero(keep)
                                    gross_misid = (
                                        blank_kept / float(self._blank_count)
                                    ) / (total_kept / float(self._barcode_count))
                            sweep_rows.append(
                                {
                                    "threshold": float(threshold),
                                    "gross_misid_rate": float(gross_misid),
                                    "kept_transcripts": int(
                                        np.count_nonzero(keep_mask)
                                    ),
                                }
                            )

                            if gross_misid <= target_gross_misid_rate:
                                chosen_threshold = float(threshold)
                                achieved_rate = float(gross_misid)
                                chosen_keep = keep_mask.copy()
                                target_reached = True

                        if not sweep_rows:
                            diagnostics["reason"] = "no_nonempty_histogram_bins"
                        else:
                            sweep_df = pd.DataFrame(sweep_rows)
                            if not target_reached:
                                best_idx = int(sweep_df["gross_misid_rate"].argmin())
                                chosen_threshold = float(
                                    sweep_df.loc[best_idx, "threshold"]
                                )
                                achieved_rate = float(
                                    sweep_df.loc[best_idx, "gross_misid_rate"]
                                )
                                chosen_keep = in_range & (
                                    blank_fraction_values <= chosen_threshold
                                )

                            annotated["blank_fraction_keep"] = chosen_keep
                            diagnostics.update(
                                {
                                    "chosen_threshold": chosen_threshold,
                                    "achieved_gross_misid_rate": achieved_rate,
                                    "target_reached": target_reached,
                                    "all_histogram": cp.asnumpy(all_histogram),
                                    "blank_histogram": cp.asnumpy(blank_histogram),
                                    "blank_fraction_histogram": cp.asnumpy(
                                        blank_fraction_histogram
                                    ),
                                    "threshold_sweep": sweep_df,
                                }
                            )

        if self._verbose > 1:
            print("blank fraction filter diagnostics:")
            for key, value in diagnostics.items():
                if isinstance(value, (float, int, str, bool)):
                    print(f"{key}: {value}")
                else:
                    print(
                        f"{key}: {type(value)} with shape {getattr(value, 'shape', 'N/A')}"
                    )
        self._blank_fraction_filter_results = diagnostics
        self._df_filtered_barcodes = annotated[annotated["blank_fraction_keep"]].copy()
        self._df_filtered_barcodes["cell_id"] = -1
        self._barcodes_filtered = True

    @staticmethod
    def _calculate_lr_fdr(
        df: pd.DataFrame,
        threshold: float,
        blank_count: int,
        barcode_count: int,
        verbose: bool = False,
    ) -> float:
        """Calculate LR-filter false discovery rate.

        (# noncoding found ) / (# noncoding in codebook) / (# coding found) / (# coding in codebook)

        Parameters
        ----------
        df : pd.DataFrame
            Dataframe containing decoded spots.
        threshold : float
            Threshold for predicted probability.
        blank_count : int
            Number of blank barcodes.
        barcode_count : int
            Number of barcodes.
        verbose : bool = False
            Verbose output. Default False.

        Returns
        -------
        lr_fdr : float
            False discovery rate for the LR filter.
        """
        blank_mask = (
            df["gene_id"].astype("string").str.lower().str.startswith("blank", na=False)
        )

        if threshold >= 0:
            df["prediction"] = df["predicted_probability"] > threshold

            predicted_positive = df["predicted_probability"] > threshold
            coding = df[(~blank_mask) & predicted_positive].shape[0]
            noncoding = df[blank_mask & predicted_positive].shape[0]
        else:
            coding = df[~blank_mask].shape[0]
            noncoding = df[blank_mask].shape[0]

        if coding > 0:
            lr_fdr = (noncoding / blank_count) / (
                coding / (barcode_count - blank_count)
            )
        else:
            lr_fdr = np.inf

        if verbose > 1:
            print(f"threshold: {threshold}")
            print(f"coding: {coding}")
            print(f"noncoding: {noncoding}")
            print(f"lr_fdr: {lr_fdr}")

        return lr_fdr

    def _filter_all_barcodes_LR(self, lr_fdr_target: float = 0.05) -> None:
        """Filter barcodes using a classifier and LR FDR target.

        Uses a logistic regression classifier to predict whether a barcode is a blank or not.

        Parameters
        ----------
        lr_fdr_target : float, default 0.05
            False discovery rate target for LR filtering.
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import classification_report
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        df_barcodes_to_filter = self._df_barcodes_loaded.copy()
        df_barcodes_to_filter["X"] = ~(
            df_barcodes_to_filter["gene_id"]
            .astype("string")
            .str.lower()
            .str.startswith("blank", na=False)
            .to_numpy(dtype=bool, copy=False)
        )

        if self._is_3D:
            columns = [
                "X",
                "area",
                "signal_mean",
                "s-b_mean",
                "distance_min",
                "magnitude_mean",
                "inertia_tensor_eigvals-0",
                "inertia_tensor_eigvals-1",
                "inertia_tensor_eigvals-2",
            ]
        else:
            columns = [
                "X",
                "area",
                "signal_mean",
                "s-b_mean",
                "distance_min",
                "magnitude_mean",
                "inertia_tensor_eigvals-0",
                "inertia_tensor_eigvals-1",
            ]
        df_true = df_barcodes_to_filter[df_barcodes_to_filter["X"]][columns]
        df_false = df_barcodes_to_filter[~df_barcodes_to_filter["X"]][columns]
        if self._verbose > 1:
            print(f"Number of blanks: {len(df_false)}")
        if len(df_false) > 1:
            df_true_sampled = df_true.sample(n=len(df_false), random_state=42)
            df_combined = pd.concat([df_true_sampled, df_false])
            x = df_combined.drop("X", axis=1)
            y = df_combined["X"]
            X_train, X_test, y_train, y_test = train_test_split(
                x, y, test_size=0.1, random_state=42
            )

            if self._verbose > 1:
                print("preparing training samples")
            X_train_resampled = X_train.copy()
            y_train_resampled = y_train.copy()

            if self._verbose > 1:
                print("scaling features")
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_resampled)
            X_test_scaled = scaler.transform(X_test)

            if self._verbose > 1:
                print("training classifier")
            logistic = LogisticRegression(solver="liblinear", random_state=42)
            logistic.fit(X_train_scaled, y_train_resampled)
            predictions = logistic.predict(X_test_scaled)

            if self._verbose > 1:
                print(classification_report(y_test, predictions))

            if self._verbose > 1:
                print("predicting on full data")

            full_data_scaled = scaler.transform(df_barcodes_to_filter[columns[1:]])
            df_barcodes_to_filter["predicted_probability"] = logistic.predict_proba(
                full_data_scaled
            )[:, 1]

            if self._verbose > 1:
                print("filtering blanks")

            coarse_threshold = 0
            for threshold in np.arange(0, 1, 0.1):
                lr_fdr = self._calculate_lr_fdr(
                    df_barcodes_to_filter,
                    threshold,
                    self._blank_count,
                    self._barcode_count,
                    self._verbose,
                )
                if lr_fdr <= lr_fdr_target:
                    coarse_threshold = threshold
                    break

            fine_threshold = coarse_threshold
            for threshold in np.arange(
                coarse_threshold - 0.1, coarse_threshold + 0.1, 0.01
            ):
                lr_fdr = self._calculate_lr_fdr(
                    df_barcodes_to_filter,
                    threshold,
                    self._blank_count,
                    self._barcode_count,
                    self._verbose,
                )
                if lr_fdr <= lr_fdr_target:
                    fine_threshold = threshold
                    break

            df_above_threshold = df_barcodes_to_filter[
                df_barcodes_to_filter["predicted_probability"] > fine_threshold
            ]
            self._df_filtered_barcodes = df_above_threshold.copy()
            self._df_filtered_barcodes["cell_id"] = -1
            self._barcodes_filtered = True

            if self._verbose > 1:
                print(f"lr_fdr : {lr_fdr}")
                print(f"retained barcodes: {len(self._df_filtered_barcodes)}")

            del df_above_threshold, full_data_scaled
            del (
                logistic,
                predictions,
                X_train,
                X_test,
                y_test,
                y_train,
                X_train_scaled,
                X_test_scaled,
            )
            del df_true, df_false, df_true_sampled, df_combined
            gc.collect()
        else:
            self._df_filtered_barcodes = self._df_barcodes_loaded.copy()
            self._df_filtered_barcodes["cell_id"] = -1
            self._barcodes_filtered = True
            if self._verbose >= 1:
                print("Insufficient Blank barcodes called for filtering.")

    def _assign_cells(self) -> None:
        """Assign cells to barcodes using Cellpose ROIs."""
        rois = self._datastore.load_global_cellpose_roi_zip()
        if rois is None:
            return

        shapely_polygons = []
        for coordinates in rois.values():
            shapely_polygon = Polygon(np.asarray(coordinates)[:, ::-1])
            if shapely_polygon:
                shapely_polygons.append(shapely_polygon)

        rtree_index = rtree.index.Index()
        for polygon_idx, polygon in enumerate(shapely_polygons):
            try:
                rtree_index.insert(polygon_idx, polygon.bounds)
            except rtree.RTreeError as e:
                print(f"Failed to insert polygon into R-tree: {e}")

        def check_point(row: pd.Series):  # noqa
            """Check if point is within a polygon.

            Parameters
            ----------
            row : pd.Series
                Row containing global coordinates.

            Returns
            -------
            cell_id : int
                Cell ID. Returns 0 if not found.
            """
            point = Point(row["global_y"], row["global_x"])

            candidate_ids = list(rtree_index.intersection(point.bounds))
            for candidate_id in candidate_ids:
                if shapely_polygons[candidate_id].contains(point):
                    return candidate_id + 1
            return 0

        self._df_filtered_barcodes["cell_id"] = self._df_filtered_barcodes.apply(
            check_point, axis=1
        )

    def _remove_duplicates_in_tile_overlap(self, radius: float = 0.75) -> None:
        """Remove same-gene duplicates in tile overlap, retaining the lower distance.

        Parameters
        ----------
        radius : float, default 0.75
            3D radius, in microns, for duplicate removal.
        """
        if self._df_barcodes_loaded.empty:
            return
        self._df_barcodes_loaded = self._df_barcodes_loaded.reset_index(drop=True)

        coords = self._df_barcodes_loaded[["global_z", "global_y", "global_x"]].values
        tile_idxs = self._df_barcodes_loaded["tile_idx"].values
        gene_ids = self._df_barcodes_loaded["gene_id"].values
        distance_min = self._df_barcodes_loaded["distance_min"].to_numpy(
            dtype=float, copy=False
        )

        tree = cKDTree(coords)
        pairs = tree.query_pairs(radius)

        rows_to_drop = set()
        distances = []
        for i, j in pairs:
            if tile_idxs[i] != tile_idxs[j] and gene_ids[i] == gene_ids[j]:
                if (distance_min[i], i) <= (distance_min[j], j):
                    rows_to_drop.add(j)
                    distances.append(distance_min[j])
                else:
                    rows_to_drop.add(i)
                    distances.append(distance_min[i])

        self._df_barcodes_loaded = self._df_barcodes_loaded.drop(
            rows_to_drop
        ).reset_index(drop=True)

        avg_distance = np.mean(distances) if distances else 0
        dropped_count = len(rows_to_drop)

        if self._verbose > 1:
            print(
                "Average distance_min of dropped points (overlap): " + str(avg_distance)
            )
            print("Dropped points: " + str(dropped_count))

    def _remove_duplicates_within_tile(
        self,
        radius_xy: float | None = None,
        radius_z: float | None = None,
    ) -> None:
        """Collapse cross-plane near-duplicate detections within each tile.

        Two rows are considered neighbors if and only if:
        1) They belong to the same tile (``tile_idx``),
        2) Their XY separation is within ``radius_xy`` (microns),
        3) They are in different Z planes and their absolute Z separation is
           within ``radius_z`` (microns), and
        4) Their identity matches (``gene_id`` is equal).

        For each connected component (cluster) under this neighbor relation,
        keep exactly one row : the one with the smallest ``distance_min``.
        Ties are broken deterministically by original row index
        (lower index wins).

        Parameters
        ----------
        radius_xy : float or None, default None
            Neighborhood radius in the XY plane, in microns. None uses three
            X pixels to allow lateral centroid drift between adjacent planes.
        radius_z : float or None, default None
            Neighborhood half-extent along Z, in microns. None uses one Z step.

        Modifies
        --------
        self._df_barcodes_loaded : pandas.DataFrame
            Drops non-winning rows per cluster; resets index at the end.

        Notes
        -----
        Expected columns : ``global_z``, ``global_y``, ``global_x``,
        ``tile_idx``, ``gene_id``, ``distance_min``.
        """
        df = self._df_barcodes_loaded
        if df.empty or len(df) < 2:
            return

        spacing = self._datastore.voxel_size_zyx_um
        radius_xy = 3 * spacing[-1] if radius_xy is None else float(radius_xy)
        radius_z = spacing[0] if radius_z is None else float(radius_z)

        # Stable order & deterministic tie-breaks
        df = df.reset_index(drop=True)

        coords = df[["global_z", "global_y", "global_x"]].to_numpy(
            dtype=float, copy=False
        )
        tiles = df["tile_idx"].to_numpy()
        genes = df[
            "gene_id"
        ].to_numpy()  # dtype can be int/str/object; equality works elementwise
        dmin = df["distance_min"].to_numpy(dtype=float, copy=False)

        rows_to_drop: set[int] = set()

        # Union-Find (Disjoint Set)
        def uf_find(parent: np.ndarray, x: int) -> int:
            """
            Find a component representative and compress its parent path.

            Parameters
            ----------
            parent : np.ndarray
                Disjoint-set parent indices, updated by path compression.
            x : int
                Element whose representative is requested.

            Returns
            -------
            int
                Representative element of the connected component.
            """
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def uf_union(parent: np.ndarray, rank: np.ndarray, a: int, b: int) -> None:
            """
            Join two connected components using their tree ranks.

            Parameters
            ----------
            parent : np.ndarray
                Disjoint-set parent indices, updated by path compression.
            rank : np.ndarray
                Disjoint-set tree ranks, updated when components are joined.
            a : int
                First element to join.
            b : int
                Second element to join.
            """
            ra, rb = uf_find(parent, a), uf_find(parent, b)
            if ra == rb:
                return
            if rank[ra] < rank[rb]:
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

        # Process each tile independently
        for t in np.unique(tiles):
            local_idx = np.flatnonzero(tiles == t)
            if local_idx.size < 2:
                continue

            sub = coords[local_idx]
            z_local = sub[:, 0]
            xy_local = sub[:, 1:3]  # (Y, X)
            genes_local = genes[local_idx]

            # 1) XY-near candidate pairs
            tree = cKDTree(xy_local)
            pairs_local = tree.query_pairs(r=radius_xy)
            if not pairs_local:
                continue

            # 2) Filter by cross-plane Z window *and same gene_id*
            filtered_pairs = [
                (i, j)
                for (i, j) in pairs_local
                if (0.0 < abs(z_local[i] - z_local[j]) <= radius_z)
                and (genes_local[i] == genes_local[j])
            ]
            if not filtered_pairs:
                continue

            # 3) Union-Find over local nodes
            n = local_idx.size
            parent = np.arange(n)
            rank = np.zeros(n, dtype=np.int8)
            for i_loc, j_loc in filtered_pairs:
                uf_union(parent, rank, i_loc, j_loc)

            # 4) Gather components
            comps: dict[int, list[int]] = {}
            for i_loc in range(n):
                r = uf_find(parent, i_loc)
                comps.setdefault(r, []).append(i_loc)

            # 5) Keep exactly one best per multi-member component
            for members in comps.values():
                if len(members) < 2:
                    continue
                glob_members = local_idx[np.asarray(members)]
                # Lexicographic: primary key is distance_min, then row index.
                best_global = glob_members[
                    np.lexsort((glob_members, dmin[glob_members]))
                ][0]
                for g in glob_members:
                    if g != best_global:
                        rows_to_drop.add(g)

        if rows_to_drop:
            df = df.drop(index=list(rows_to_drop)).reset_index(drop=True)

        if getattr(self, "_verbose", 0) > 1:
            dropped = (
                dmin[list(rows_to_drop)] if rows_to_drop else np.array([], dtype=float)
            )
            avg = float(dropped.mean()) if dropped.size else 0.0
            print(
                "Average distance_min of dropped points (within-tile, same gene, clusters): "
                + str(avg)
            )
            print("Dropped points: " + str(len(rows_to_drop)))

        self._df_barcodes_loaded = df

    def _display_results(self) -> None:
        """Display masked images, scaled intensities, and retained assignments."""
        from merfish3danalysis.viewer.diagnostics import show_diagnostic_images

        decoded = cp.asnumpy(self._decoded_image)
        show_diagnostic_images(
            {
                "image": cp.asnumpy(self._image_data),
                "scaled pixels": cp.asnumpy(self._scaled_pixel_images),
                "decoded": decoded,
                "magnitude": cp.asnumpy(self._magnitude_image),
                "distance": np.where(
                    decoded >= 0, cp.asnumpy(self._distance_image), np.nan
                ),
            },
            self._datastore.voxel_size_zyx_um,
        )

    def _cleanup(self) -> None:
        """Release the session's images and existing CuPy memory pools."""
        self._invalidate_tile_cache()
        gc.collect()
        with cp.cuda.Device(self._active_gpu_id):
            cp.cuda.Device(self._active_gpu_id).synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

    def decode_one_tile(
        self,
        tile_idx: int = 0,
        gpu_id: int = 0,
        display_results: bool = False,
        return_results: bool = False,
        magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
        minimum_pixels: int | None = None,
        *,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
    ) -> tuple[np.ndarray, ...] | None:
        """Decode one tile using the learned cosine normalization.

        Parameters
        ----------
        tile_idx : int, default 0
            Zero-based tile index.
        gpu_id : int, default 0
            CUDA device index.
        display_results : bool, default False
            Display diagnostic images in NDV.
        return_results : bool, default False
            Return diagnostic arrays.
        magnitude_threshold : float, default 0.75
            Inclusive minimum scaled pixel L2 magnitude.
        minimum_pixels : int or None, default None
            Minimum component size. None selects seven pixels in 2D or
            sixteen voxels in 3D.
        distance_threshold : float, default 0.5176
            Inclusive maximum distance to the nearest unit codeword.

        Returns
        -------
        tuple of numpy.ndarray or None
            Masked readout intensities in BZYX order, scaled BZYX intensities,
            ZYX magnitudes, ZYX distances, and retained ZYX codeword labels
            when return_results is True. Distances outside retained components
            are NaN.
        """
        self._load_cosine_normalization_vectors()
        self._tile_idx = tile_idx
        self._barcodes_filtered = False
        minimum_pixels = (
            self._default_minimum_pixels() if minimum_pixels is None else minimum_pixels
        )
        if self._worker_session is not None:
            self._worker_session.ensure_current_warps()
        with cp.cuda.Device(gpu_id):
            with _gpu_memory_budget(gpu_id):
                self._load_bit_data(gpu_id=gpu_id)
                try:
                    self._decode_pixels(magnitude_threshold, distance_threshold, gpu_id)
                    self._extract_barcodes(minimum_pixels, gpu_id)
                    retry = False
                except Exception as exc:
                    if not _is_gpu_memory_error(exc):
                        raise
                    retry = True
                if retry:
                    self._use_host_tile(cache=False)
                    self._decode_pixels(magnitude_threshold, distance_threshold, gpu_id)
                    self._extract_barcodes(minimum_pixels, gpu_id)
        if display_results:
            self._display_results()
        if return_results:
            decoded = cp.asnumpy(self._decoded_image)
            return (
                cp.asnumpy(self._image_data),
                cp.asnumpy(self._scaled_pixel_images),
                cp.asnumpy(self._magnitude_image),
                np.where(decoded >= 0, cp.asnumpy(self._distance_image), np.nan),
                decoded,
            )
        return None

    def decode_all_tiles(
        self,
        assign_to_cells: bool = True,
        magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
        minimum_pixels: int | None = None,
        *,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        filter_method: Literal["blank_fraction", "lr"] = "blank_fraction",
        target_gross_misid_rate: float = 0.05,
        lr_fdr_target: float = 0.05,
    ) -> None:
        """Decode all tiles and filter the collapsed transcripts.

        Parameters
        ----------
        assign_to_cells : bool, default True
            Assign transcripts to segmented cells.
        magnitude_threshold : float, default 0.75
            Inclusive minimum scaled pixel L2 magnitude.
        minimum_pixels : int or None, default None
            Minimum component size, using the 2D or 3D default when None.
        distance_threshold : float, default 0.5176
            Inclusive maximum pixel distance to a unit codeword.
        duplicate_radius_xy : float or None, default None
            Within-tile duplicate XY radius in microns. None uses three pixels.
        duplicate_radius_z : float or None, default None
            Within-tile duplicate Z radius in microns. None uses one Z step.
        filter_method : {'blank_fraction', 'lr'}, default 'blank_fraction'
            Transcript filter applied after duplicate removal.
        target_gross_misid_rate : float, default 0.05
            Gross misidentification-rate target for blank-fraction filtering.
        lr_fdr_target : float, default 0.05
            False discovery rate target for logistic-regression filtering.
        """
        if self._num_gpus < 1:
            raise ValueError("Decoding requires at least one GPU.")
        validate_decode_thresholds(magnitude_threshold, distance_threshold)
        minimum_pixels = (
            self._default_minimum_pixels() if minimum_pixels is None else minimum_pixels
        )
        self._validate_filter_configuration(
            filter_method, target_gross_misid_rate, lr_fdr_target
        )
        self._load_cosine_normalization_vectors()
        tiles = list(range(len(self._datastore.tile_ids)))
        with self.gpu_worker_session():
            assert self._worker_session is not None
            self._worker_session.run(
                tiles,
                "decode",
                magnitude_threshold=magnitude_threshold,
                distance_threshold=distance_threshold,
                minimum_pixels=minimum_pixels,
            )
        self.optimize_filtering(
            assign_to_cells=assign_to_cells,
            duplicate_radius_xy=duplicate_radius_xy,
            duplicate_radius_z=duplicate_radius_z,
            filter_method=filter_method,
            target_gross_misid_rate=target_gross_misid_rate,
            lr_fdr_target=lr_fdr_target,
        )

    @staticmethod
    def _validate_filter_configuration(
        filter_method: Literal["blank_fraction", "lr"],
        target_gross_misid_rate: float,
        lr_fdr_target: float,
    ) -> None:
        """Validate that the selected downstream filter uses the matching target.

        Parameters
        ----------
        filter_method : Literal['blank_fraction', 'lr']
            Transcript filtering method : blank_fraction or lr.
        target_gross_misid_rate : float
            Gross misidentification-rate target for blank-fraction filtering.
        lr_fdr_target : float
            False-discovery-rate target for logistic-regression filtering.
        """
        if filter_method == "blank_fraction":
            if lr_fdr_target != 0.05:
                raise ValueError(
                    "lr_fdr_target only applies when filter_method='lr'. "
                    "Use target_gross_misid_rate with filter_method='blank_fraction'."
                )
            return

        if filter_method == "lr":
            if target_gross_misid_rate != 0.05:
                raise ValueError(
                    "target_gross_misid_rate only applies when "
                    "filter_method='blank_fraction'. Use lr_fdr_target with "
                    "filter_method='lr'."
                )
            return

        raise ValueError("filter_method must be one of 'blank_fraction' or 'lr'.")

    def _apply_filter_method(
        self,
        filter_method: Literal["blank_fraction", "lr"],
        target_gross_misid_rate: float,
        lr_fdr_target: float,
    ) -> None:
        """Apply one supported downstream transcript filter to loaded barcodes.

        Parameters
        ----------
        filter_method : Literal['blank_fraction', 'lr']
            Transcript filtering method : blank_fraction or lr.
        target_gross_misid_rate : float
            Gross misidentification-rate target for blank-fraction filtering.
        lr_fdr_target : float
            False-discovery-rate target for logistic-regression filtering.
        """
        if self._verbose > 1:
            print(f"apply filter_method={filter_method}")

        if filter_method == "blank_fraction":
            self._filter_all_barcodes_blank_fraction(
                target_gross_misid_rate=float(target_gross_misid_rate)
            )
            return

        if filter_method == "lr":
            self._filter_all_barcodes_LR(lr_fdr_target=float(lr_fdr_target))
            return

        raise ValueError("filter_method must be one of 'blank_fraction' or 'lr'.")

    def optimize_filtering(
        self,
        assign_to_cells: bool = True,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        filter_method: Literal["blank_fraction", "lr"] = "blank_fraction",
        target_gross_misid_rate: float = 0.05,
        lr_fdr_target: float = 0.05,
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
        filter_method : {'blank_fraction', 'lr'}, default 'blank_fraction'
            Transcript filter applied after duplicate removal.
        target_gross_misid_rate : float, default 0.05
            Gross misidentification-rate target for blank-fraction filtering.
        lr_fdr_target : float, default 0.05
            False discovery rate target for logistic-regression filtering.
        """
        self._validate_filter_configuration(
            filter_method, target_gross_misid_rate, lr_fdr_target
        )
        self._load_all_barcodes()
        if not self._is_3D:
            self._remove_duplicates_within_tile(
                radius_xy=duplicate_radius_xy, radius_z=duplicate_radius_z
            )
        if len(self._datastore.tile_ids) > 1:
            self._remove_duplicates_in_tile_overlap()
        self._apply_filter_method(filter_method, target_gross_misid_rate, lr_fdr_target)
        if assign_to_cells:
            self._assign_cells()
        self._save_barcodes()
        if self._verbose:
            print(f"Number of retained barcodes: {len(self._df_filtered_barcodes)}")
