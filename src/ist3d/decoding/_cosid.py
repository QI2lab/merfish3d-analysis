"""Perform GPU-accelerated cosine pixel decoding for MERFISH data."""

import gc
import hashlib
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Literal

import cupy as cp
import numpy as np
import pandas as pd
from cucim.skimage.measure import label
from cuvs.distance import pairwise_distance
from tqdm.auto import tqdm, trange

from ist3d.PixelDecoder import PixelDecoder
from ist3d.utils.chromatic import (
    ChromaticAffineEstimationConfig as ChromaticAffineEstimationConfig,
)
from ist3d.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    fit_cosine_divisors,
    histogram_divisors,
    readout_histograms,
    validate_decode_thresholds,
)
from ist3d.utils.cosine import (
    CosineOptimizationConfig as CosineOptimizationConfig,
)
from ist3d.utils.dataio import time_stamp
from ist3d.utils.decode_warping import (
    optimizer_calibration_is_applicable,
    warp_bit_image_to_reference,
)
from ist3d.utils.decoder_workers import (
    DecodeStage,
    DecodeWorkerSession,
    Stage,
)
from ist3d.utils.imageprocessing import image_has_signal
from ist3d.utils.rlgc import _gpu_memory_budget, _is_gpu_memory_error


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


class _CoSiDDecoder(PixelDecoder):
    """Retain the native GPU cosine normalization and pixel-calling algorithm."""

    def _initialize_decoder(
        self,
        excluded_gene_ids: Sequence[str] | None,
        normalization_features: Literal["all", "cells"] | None,
        cosine_config: CosineOptimizationConfig | None,
    ) -> None:
        """Initialize histogram and cosine normalization.

        Parameters
        ----------
        excluded_gene_ids : Sequence[str] or None
            Gene exclusions for ist3d-iterative; must be empty.
        normalization_features : {'all', 'cells'} or None
            Training population for ist3d-iterative; must be None.
        cosine_config : CosineOptimizationConfig or None
            CoSiD normalization parameters.
        """
        if excluded_gene_ids or normalization_features is not None:
            raise ValueError("CoSiD uses its native training selection.")
        self._normalization_loaded = False
        self._worker_session: DecodeWorkerSession | None = None
        self._tile_cache: dict[int, _TileImages] = {}
        self._warp_generation = -1
        self._active_gpu_id = 0
        self._cosine_config = cosine_config or CosineOptimizationConfig()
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

    def _load_cosine_normalization_vectors(self) -> None:
        """Load the learned histogram and cosine divisors."""
        if self._normalization_loaded:
            return
        prescaling, divisors, metadata = (
            self._datastore.load_decode_normalization_vectors(
                self._decode_run_key, "cosid", include_metadata=True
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
        self._cleanup()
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
        cp.get_default_pinned_memory_pool().free_all_blocks()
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
                self._cleanup()
                self._warp_generation = request.generation
            self._histogram_divisors = request.prescaling
            self._cosine_divisors = request.divisors
            results = {}
            fit_stage = request.stage != "decode"
            cache = fit_stage
            host_results = request.output_dir is not None
            limit = cp.get_default_memory_pool().get_limit()
            for index, tile in enumerate(request.tiles, start=1):
                self._tile_idx = tile
                self._barcodes_filtered = False
                loaded = False
                try:
                    self._load_bit_data(cache=cache)
                    loaded = True
                    if (
                        cache
                        and limit
                        and isinstance(self._image_data, cp.ndarray)
                        and self._image_data.nbytes * len(request.tiles) > limit
                    ):
                        # The assigned registered volumes cannot all fit on this
                        # GPU. Stream them rather than repeatedly evicting the cache.
                        self._tile_cache.clear()
                        cache = False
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
                        self._cleanup()
                        self._read_bit_data(gpu_id=0, return_gpu=False)
                        if cache:
                            self._cache_tile()
                    value = self._worker_tile_result(request)
                if fit_stage:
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
            if not cache:
                self._cleanup()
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

    def _fit_normalization(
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
                    self._cleanup()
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
                            self._cleanup()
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
                            self._cleanup()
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
                    "cosid",
                    self._histogram_divisors,
                    self._cosine_divisors,
                    metadata={
                        "codebook_sha256": self._codebook_fingerprint(),
                        "ufish_threshold": self._ufish_threshold,
                        "config": asdict(config),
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
                self._cleanup()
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
        self._load_tile_coordinates()

        del images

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
        return self._chromatic_pairs_from_barcodes(
            self._tile_idx, self.decoded_barcodes, gpu_id=gpu_id
        )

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
                points[:, 0] = self._decoded_z_to_source_z(points[:, 0])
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

    def _display_results(self) -> None:
        """Display masked images, scaled intensities, and retained assignments."""
        from ist3d.viewer.diagnostics import show_diagnostic_images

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

    def _decode_one_tile(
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

    def _decode_all_tiles(
        self,
        assign_to_cells: bool = True,
        magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
        minimum_pixels: int | None = None,
        *,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        target_gross_misid_rate: float = 0.05,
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
        target_gross_misid_rate : float, default 0.05
            Gross misidentification-rate target for blank-fraction filtering.
        """
        if self._num_gpus < 1:
            raise ValueError("Decoding requires at least one GPU.")
        validate_decode_thresholds(magnitude_threshold, distance_threshold)
        minimum_pixels = (
            self._default_minimum_pixels() if minimum_pixels is None else minimum_pixels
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
            target_gross_misid_rate=target_gross_misid_rate,
        )
