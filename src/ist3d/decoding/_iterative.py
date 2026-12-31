"""Foreground/background normalization and soft-decision pixel decoding."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from random import sample
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
from tqdm.auto import tqdm, trange

from ist3d import istDecode
from ist3d._gpu import _available_gpu_bytes, run_gpu_workers
from ist3d.decode import _decode_tiles

if TYPE_CHECKING:
    from collections.abc import Sequence

    import cupy as cp

    from ist3d.decode import _FieldCache
    from ist3d.utils.cosine import CosineOptimizationConfig


class _IterativeDecoder(istDecode):
    """Decode pixels with iterative median-based normalization."""

    def _initialize_decoder(
        self,
        excluded_gene_ids: Sequence[str] | None,
        cosine_config: CosineOptimizationConfig | None,
    ) -> None:
        """Initialize foreground and background normalization.

        Parameters
        ----------
        excluded_gene_ids : Sequence[str] or None
            Codewords suppressed during optimization.
        cosine_config : CosineOptimizationConfig or None
            CoSiD-only settings; must be None.
        """
        if cosine_config is not None:
            raise ValueError("cosine_config requires decoder='cosid'.")
        (
            self._optimization_excluded_gene_ids,
            self._excluded_codeword_indices,
        ) = self._resolve_excluded_gene_ids(excluded_gene_ids)
        self._normalization: tuple[cp.ndarray, cp.ndarray] | None = None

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

        requested = dict.fromkeys(str(value).strip() for value in excluded_gene_ids)
        requested.pop("", None)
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

        resolved = tuple(gene for gene in index_by_gene if gene in requested)
        return resolved, excluded_indices

    @staticmethod
    def _normalization_tail_median(
        images: Sequence[np.ndarray | cp.ndarray],
        percentile: float,
        *,
        background: cp.ndarray | None = None,
    ) -> cp.ndarray | int:
        """Pool pixels beyond each tile's percentile and return their median.

        Parameters
        ----------
        images : sequence of numpy.ndarray or cupy.ndarray
            U-FISH-gated ZYX intensities for one bit per tile.
        percentile : float
            Per-tile cutoff percentile, from 0 to 100.
        background : cupy.ndarray or None, default None
            None selects the lower tail for background estimation. A scalar
            background is subtracted before clipping at zero and selecting
            the upper tail for foreground normalization.
        """
        import cupy as cp

        lower = background is None
        tails = []
        for image in images:
            if not image.size:
                continue
            pixels = cp.asarray(image, dtype=cp.float32).reshape(-1)
            if not lower:
                pixels = pixels - background
                pixels[pixels < 0] = 0
            cutoff = cp.percentile(pixels, percentile)
            tails.append(pixels[pixels < cutoff] if lower else pixels[pixels > cutoff])
            del pixels

        if tails:
            pooled = cp.concatenate(tails, axis=0)
            if pooled.size:
                return cp.median(pooled)
        return 0 if lower else 1

    def _global_normalization_vectors(
        self,
        low_percentile_cut: float = 10.0,
        high_percentile_cut: float = 90.0,
        gpu_id: int = 0,
        tile_indices: Sequence[int] | None = None,
        cache: _FieldCache | None = None,
    ) -> None:
        """Calculate global normalization and background vectors.

        Parameters
        ----------
        low_percentile_cut : float, default 10.0
            Lower percentile cut for background estimation.
        high_percentile_cut : float, default 90.0
            Upper percentile cut for normalization estimation.
        gpu_id : int, default = 0
            CUDA device index used for this operation.
        tile_indices : Sequence[int], optional
            Explicit tile indices to use. If omitted, up to five random tiles
            are sampled from the datastore.
        cache : dict or None, default None
            Store registered fields for the subsequent single-GPU fit when
            the images and percentile workspace fit together.
        """
        import cupy as cp

        with cp.cuda.Device(gpu_id):
            if tile_indices is None:
                tile_indices = range(self._datastore.num_tiles)
                if len(tile_indices) > 5:
                    tile_indices = sample(tile_indices, 5)

            normalization_vector = cp.ones(
                len(self._datastore.bit_ids), dtype=cp.float32
            )
            background_vector = cp.zeros(len(self._datastore.bit_ids), dtype=cp.float32)

            bits = tqdm(
                self._datastore.bit_ids,
                desc="Global normalization",
                leave=False,
                disable=None if self._verbose else True,
            )
            for bit_idx, bit_id in enumerate(bits):
                all_images = []
                for tile in tile_indices:
                    tile_id = self._datastore.tile_ids[tile]
                    image = self._load_registered_bit(tile_id, bit_id, gpu_id)[
                        self._z_slice
                    ]
                    if cache is not None and bit_idx < self._n_merfish_bits:
                        if bit_idx == 0:
                            shape = (self._n_merfish_bits, *image.shape)
                            # Allow for an uncached field during refinement.
                            stacks = 1 if len(cache) + 1 == len(tile_indices) else 2
                            if self._fits_on_gpu(
                                shape, stacks * self._n_merfish_bits * image.nbytes
                            ):
                                cache[tile] = cp.empty(shape, dtype=cp.float32)
                        if tile in cache:
                            cache[tile][bit_idx] = image
                            image = cache[tile][bit_idx]
                    # Reserve space for percentile selection and the next readout.
                    all_images.append(
                        image
                        if 6 * image.nbytes <= _available_gpu_bytes()
                        else cp.asnumpy(image)
                    )
                    del image

                background_vector[bit_idx] = self._normalization_tail_median(
                    all_images, low_percentile_cut
                )

                normalization_vector[bit_idx] = self._normalization_tail_median(
                    all_images,
                    high_percentile_cut,
                    background=background_vector[bit_idx],
                )

            self._datastore.save_decode_normalization_vectors(
                self._decode_run_key,
                "global",
                cp.asnumpy(normalization_vector),
                cp.asnumpy(background_vector),
                decode_mode=self._effective_decode_mode,
                metadata={"ufish_threshold": self._ufish_threshold},
            )

            self._normalization = normalization_vector, background_vector

    def _iterative_normalization_vectors(
        self, barcodes: pd.DataFrame, iteration: int
    ) -> None:
        """Calculate iterative normalization and background vectors.

        Parameters
        ----------
        barcodes : pandas.DataFrame
            Training transcripts with on-bit indices and readout intensities.
        iteration : int
            Zero-based refinement step. The first step starts from global scales.
        """
        import cupy as cp

        genes = barcodes["gene_id"].astype("string")
        coding = barcodes.loc[~genes.str.lower().str.startswith("blank")]
        if coding.empty:
            if iteration:
                return
            normalization, background = (
                cp.asnumpy(vector[: self._n_merfish_bits]).round(1)
                for vector in self._normalization
            )
        else:
            intensities = coding[self._bit_columns]
            on_bits = coding[self._on_bit_columns].to_numpy(dtype=int) - 1
            active = np.zeros(intensities.shape, dtype=bool)
            np.put_along_axis(active, on_bits, True, axis=1)

            # Estimate foreground and background separately for each readout.
            normalization = (
                intensities.where(active).median().to_numpy(dtype=np.float32).round(1)
            )
            background = (
                intensities.mask(active).median().to_numpy(dtype=np.float32).round(1)
            )
            normalization = np.nan_to_num(normalization, nan=1.0)
            normalization[normalization == 0] = 1
            background = np.nan_to_num(background)

        self._datastore.save_decode_normalization_vectors(
            self._decode_run_key,
            "iterative",
            normalization,
            background,
            decode_mode=self._effective_decode_mode,
            metadata={
                "excluded_gene_ids": list(self._optimization_excluded_gene_ids),
                "ufish_threshold": self._ufish_threshold,
            },
        )
        self._normalization = cp.asarray(normalization), cp.asarray(background)

    def _scale_traces(self, traces: cp.ndarray) -> cp.ndarray:
        """Subtract background, scale each readout and clip to the unit interval.

        Parameters
        ----------
        traces : cupy.ndarray
            Float32 intensities in bit by pixel order.
        """
        import cupy as cp

        if self._normalization is None:
            return cp.clip(traces, 0, 1)
        scale, background = self._normalization
        bits = self._n_merfish_bits
        return cp.clip((traces - background[:bits, None]) / scale[:bits, None], 0, 1)

    def _prepare_normalization_state(
        self,
        normalization_method: Literal["iterative", "global", "none"],
        *,
        gpu_id: int = 0,
    ) -> None:
        """Load the requested normalization vectors for pixel decoding.

        Parameters
        ----------
        normalization_method : Literal['iterative', 'global', 'none']
            Normalization vectors to load.
        gpu_id : int
            CUDA device index used for decoding and normalization.
        """
        import cupy as cp

        self._normalization = None
        if normalization_method == "none":
            return
        if normalization_method not in {"global", "iterative"}:
            raise ValueError(
                "normalization_method must be 'iterative', 'global', or 'none'."
            )

        scale, background, metadata = self._datastore.load_decode_normalization_vectors(
            self._decode_run_key, normalization_method
        )
        if scale is None or not self._normalization_matches(metadata):
            if normalization_method == "global":
                self._global_normalization_vectors(gpu_id=gpu_id)
                return
            if scale is None:
                raise ValueError("Run iterative optimization before decoding this run.")
            raise ValueError(
                "Cached iterative normalization uses a different U-FISH threshold. "
                "Re-run ist3d-decode without --skip-optimization."
            )
        if any(
            v.ndim != 1 or v.size < self._n_merfish_bits or not np.isfinite(v).all()
            for v in (scale, background)
        ) or np.any(scale <= 0):
            raise ValueError(
                "Cached normalization vectors must be finite one-dimensional "
                "arrays covering every bit, with positive normalization values."
            )
        with cp.cuda.Device(gpu_id):
            self._normalization = cp.asarray(scale), cp.asarray(background)

    def _fit_normalization(
        self,
        tiles: Sequence[int],
        n_iterations: int,
        estimate_chromatic: bool,
        cache: _FieldCache,
        options: dict,
        excluded_gene_ids: Sequence[str] | None,
    ) -> None:
        """Refine foreground and background estimates with decoded transcripts.

        Parameters
        ----------
        tiles : sequence of int
            Signal-containing training tiles.
        n_iterations : int
            Number of refinement rounds.
        estimate_chromatic : bool
            Update chromatic corrections from decoded transcripts during fitting.
        cache : dict
            Registered fields retained between passes on one GPU.
        options : dict
            Training pixel and connected-component limits.
        excluded_gene_ids : sequence of str or None
            Codewords suppressed after nearest-neighbor assignment during fitting.
        """
        (
            self._optimization_excluded_gene_ids,
            excluded_codeword_indices,
        ) = self._resolve_excluded_gene_ids(excluded_gene_ids)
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

        previous_exclusions = self._excluded_codeword_indices
        self._excluded_codeword_indices = excluded_codeword_indices
        self._fitting_transcripts = True
        try:
            self._global_normalization_vectors(
                tile_indices=tiles,
                cache=cache if self._num_gpus == 1 else None,
            )
            for iteration in trange(
                n_iterations,
                desc="Iterative normalization",
                leave=False,
                disable=None if self._verbose else True,
            ):
                # Count each transcript once across adjacent training planes.
                calls = self._remove_duplicates_within_tile(
                    self._training_barcodes(tiles, cache, iteration, options),
                    radius_xy=self._datastore.voxel_size_zyx_um[-1],
                )
                if estimate_chromatic:
                    correspondences = {}
                    for tile, table in calls.groupby("tile_idx", sort=False):
                        matches = self._chromatic_pairs_from_barcodes(
                            cast("int", tile), table
                        )
                        for wavelength, pairs in matches.items():
                            correspondences.setdefault(wavelength, []).append(pairs)
                    if self._update_chromatic_affines(correspondences):
                        cache.clear()
                self._iterative_normalization_vectors(calls, iteration)
                del calls
        finally:
            self._fitting_transcripts = False
            self._excluded_codeword_indices = previous_exclusions

    def _training_barcodes(
        self,
        tiles: Sequence[int],
        cache: _FieldCache,
        iteration: int,
        options: dict,
    ) -> pd.DataFrame:
        """Measure training transcripts in tile order.

        Parameters
        ----------
        tiles : sequence of int
            Selected zero-based training tiles.
        cache : dict
            Registered fields retained on one GPU between iterations.
        iteration : int
            Zero uses global scaling. Later iterations use the latest fit.
        options : dict
            Training pixel and connected-component limits.
        """
        if self._num_gpus > 1:
            with tempfile.TemporaryDirectory() as temp_dir:
                run_gpu_workers(
                    _decode_tiles,
                    tiles,
                    self._num_gpus,
                    self._datastore.datastore_path,
                    dict(
                        self._worker_settings(),
                        excluded_gene_ids=self._optimization_excluded_gene_ids,
                    ),
                    dict(
                        options,
                        normalization_method="iterative" if iteration else "global",
                    ),
                    0,
                    Path(temp_dir),
                )
                tables = sorted(Path(temp_dir).glob("*.parquet"))
                return pd.concat(map(pd.read_parquet, tables), ignore_index=True)

        tables = []
        for tile in sorted(tiles):
            self._load_fit_tile(tile, len(tiles), cache)
            self._decode_loaded_tile(**options)
            tables.append(self._df_barcodes)
            self._release_tile_arrays()
        return pd.concat(tables, ignore_index=True)
