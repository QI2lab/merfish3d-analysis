"""Decode and filter MERFISH transcripts.

Contributions: Shepherd.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import typer

from ist3d import istDatastore, istDecode
from ist3d.decode import DEFAULT_MINIMUM_PIXELS, DecoderMethod
from ist3d.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
    CosineOptimizationConfig,
)
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


def _load_optimization_exclusions_file(path: Path) -> list[str]:
    """Load one codebook gene ID per line from a UTF-8 text file.

    Parameters
    ----------
    path : Path
        UTF-8 file containing one excluded codebook gene ID per line.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise typer.BadParameter(
            f"Could not read optimization exclusions file {path}: {error}",
            param_hint="--optimization-exclusions-file",
        ) from error

    gene_ids = [
        line for line in map(str.strip, lines) if line and not line.startswith("#")
    ]
    if not gene_ids:
        raise typer.BadParameter(
            "Optimization exclusions file contains no gene IDs. Provide one "
            "codebook gene_id per line; blank lines and lines beginning with "
            "'#' are ignored.",
            param_hint="--optimization-exclusions-file",
        )
    return gene_ids


def default_simulation_magnitude_threshold(axial_spacing_um: float) -> float:
    """Return the final magnitude cutoff for a simulated acquisition.

    Parameters
    ----------
    axial_spacing_um : float
        Distance between acquired planes in micrometers.

    Returns
    -------
    float
        Minimum scaled pixel magnitude for the final decode.
    """
    # At 1.5 µm, emitters between focal planes have weaker pixel traces.
    return 0.20 if axial_spacing_um == 1.5 else DEFAULT_DECODE_MAGNITUDE_THRESHOLD


def _decode_command(*, simulation: bool) -> Callable:
    """Build one Typer command with acquisition-specific defaults.

    Parameters
    ----------
    simulation : bool
        Select the StatPhysBio sampling, fit and assignment defaults.
    """

    def decode_pixels(
        root_path: Path,
        num_gpus: int = 1,
        minimum_pixels_per_RNA: int = DEFAULT_MINIMUM_PIXELS,
        *,
        decoder: DecoderMethod = "iterative",
        maximum_pixels_per_RNA: int | None = None,
        magnitude_threshold: float | None = None,
        normalization_method: Literal["iterative", "global", "none"] = "iterative",
        normalization_features: Literal["all", "cells"] | None = None,
        optimization_exclusions_file: Path | None = None,
        distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
        ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
        normalization_tiles: int = 1 if simulation else 20,
        normalization_iterations: int = 10,
        histogram_quantile: float = CosineOptimizationConfig.histogram_quantile,
        fit_magnitude_threshold: float = CosineOptimizationConfig.magnitude_threshold,
        fit_distance_threshold: float = CosineOptimizationConfig.distance_threshold,
        fit_min_area: int = CosineOptimizationConfig.min_area,
        fit_max_area: int = CosineOptimizationConfig.max_area,
        fit_max_pixels_per_plane: int
        | None = CosineOptimizationConfig.max_pixels_per_plane,
        penalty_entropy: float = CosineOptimizationConfig.penalty_entropy,
        penalty_l2: float = CosineOptimizationConfig.penalty_l2,
        fit_seed: int = CosineOptimizationConfig.random_seed,
        estimate_chromatic_affines: bool = False,
        duplicate_radius_xy: float | None = None,
        duplicate_radius_z: float | None = None,
        target_gross_misid_rate: float = 0.05,
        merfish_bits: int | None = None,
        skip_optimization: bool = False,
        reprocess_existing: bool = False,
        decode_mode: Literal["auto", "2d", "3d"] = "auto",
        decode_run_key: str | None = None,
        assign_to_cells: bool = not simulation,
    ) -> None:
        """Decode and filter transcripts using the selected ist3d decoder.

        Parameters
        ----------
        root_path : pathlib.Path
            Experiment or datastore directory.
        num_gpus : int, default 1
            Number of GPUs.
        minimum_pixels_per_RNA : int, default 5
            Smallest final XY area in pixels or 3D volume in voxels.
        decoder : {'iterative', 'cosid'}, default 'iterative'
            Normalization strategy.
        maximum_pixels_per_RNA : int or None, default None
            Largest final component in pixels or voxels. None has no upper bound.
        magnitude_threshold : float or None, default None
            Minimum final magnitude. Defaults to 0.75, or 0.20 for simulations at 1.5 µm.
        normalization_method : {'iterative', 'global', 'none'}, default 'iterative'
            ist3d-iterative normalization source.
        normalization_features : {'all', 'cells'} or None, default None
            Iterative fit population. None uses cells when available, otherwise all features.
        optimization_exclusions_file : pathlib.Path or None, default None
            ist3d-iterative gene IDs excluded during normalization, one per line.
        distance_threshold : float, default 0.5177
            Maximum final distance to a unit codeword.
        ufish_threshold : float, default 0.05
            Strict U-FISH cutoff for normalization, decoding and chromatic localization.
        normalization_tiles : int, default 20 (1 for simulations)
            Number of signal-containing training tiles.
        normalization_iterations : int, default 10
            Number of refinement rounds. CoSiD may converge earlier.
        histogram_quantile : float, default 0.9
            Quantile of positive integer intensity bins for prescaling.
        fit_magnitude_threshold : float, default 1.0
            Minimum magnitude of a training pixel.
        fit_distance_threshold : float, default 0.5177
            Maximum distance of a training pixel.
        fit_min_area : int, default 5
            Minimum training component size in pixels or voxels.
        fit_max_area : int, default 12
            Maximum training component size in pixels or voxels.
        fit_max_pixels_per_plane : int or None, default 100000
            Maximum number of training pixels sampled per plane.
        penalty_entropy : float, default 2.0
            Relative-divisor negative-entropy penalty.
        penalty_l2 : float, default 0.01
            Squared penalty on divisors departing from one.
        fit_seed : int, default 0
            Random seed for normalization sampling.
        estimate_chromatic_affines : bool, default False
            Fit chromatic corrections with the shared U-FISH centroid estimator.
        duplicate_radius_xy : float or None, default None
            Within-tile collapse radius in XY microns. None uses three pixels.
        duplicate_radius_z : float or None, default None
            Within-tile collapse radius in Z microns. None uses one Z step.
        target_gross_misid_rate : float, default 0.05
            Target gross misidentification rate for blank-fraction filtering.
        merfish_bits : int or None
            Number of MERFISH bits. None uses the datastore's bit count.
        skip_optimization : bool, default False
            Reuse completed normalization vectors.
        reprocess_existing : bool, default False
            Collapse and filter existing local transcripts without pixel decoding.
        decode_mode : {'auto', '2d', '3d'}, default 'auto'
            Final connected-component extraction mode.
        decode_run_key : str or None
            Optional normalization and decoded-output run name.
        assign_to_cells : bool, default True (False for simulations)
            Assign transcripts to existing segmentation outlines when available.
        """
        if optimization_exclusions_file is not None:
            if decoder != "iterative":
                raise typer.BadParameter(
                    "Optimization exclusions require the ist3d-iterative decoder.",
                    param_hint="--optimization-exclusions-file",
                )
            if skip_optimization or reprocess_existing:
                raise typer.BadParameter(
                    "Exclusions cannot be used with --skip-optimization or --reprocess-existing.",
                    param_hint="--optimization-exclusions-file",
                )
        datastore = istDatastore(resolve_datastore_path(root_path))
        if magnitude_threshold is None:
            magnitude_threshold = (
                default_simulation_magnitude_threshold(datastore.voxel_size_zyx_um[0])
                if simulation
                else DEFAULT_DECODE_MAGNITUDE_THRESHOLD
            )
        cosine_config = None
        if decoder == "cosid":
            cosine_config = CosineOptimizationConfig(
                histogram_quantile=histogram_quantile,
                max_pixels_per_plane=fit_max_pixels_per_plane,
                penalty_entropy=penalty_entropy,
                penalty_l2=penalty_l2,
            )
        processor = istDecode(
            datastore=datastore,
            decoder=decoder,
            merfish_bits=datastore.num_bits if merfish_bits is None else merfish_bits,
            num_gpus=num_gpus,
            decode_mode=decode_mode,
            decode_run_key=decode_run_key,
            ufish_threshold=ufish_threshold,
            estimate_chromatic_affines=estimate_chromatic_affines,
            normalization_features=normalization_features,
            cosine_config=cosine_config,
        )
        excluded_gene_ids = None
        if optimization_exclusions_file is not None:
            excluded_gene_ids = _load_optimization_exclusions_file(
                datastore.datastore_path / optimization_exclusions_file
            )
            try:
                processor._resolve_excluded_gene_ids(excluded_gene_ids)
            except ValueError as error:
                raise typer.BadParameter(
                    str(error), param_hint="--optimization-exclusions-file"
                ) from error
        filtering = {
            "assign_to_cells": assign_to_cells,
            "duplicate_radius_xy": duplicate_radius_xy,
            "duplicate_radius_z": duplicate_radius_z,
            "target_gross_misid_rate": target_gross_misid_rate,
        }
        if reprocess_existing:
            processor.optimize_filtering(**filtering)
            return
        if not skip_optimization:
            processor.optimize_normalization_by_decoding(
                n_random_tiles=normalization_tiles,
                n_iterations=normalization_iterations,
                minimum_pixels=fit_min_area,
                maximum_pixels=fit_max_area,
                magnitude_threshold=fit_magnitude_threshold,
                distance_threshold=fit_distance_threshold,
                random_seed=fit_seed,
                excluded_gene_ids=excluded_gene_ids,
            )
        processor.decode_all_tiles(
            magnitude_threshold=magnitude_threshold,
            distance_threshold=distance_threshold,
            minimum_pixels=minimum_pixels_per_RNA,
            maximum_pixels=maximum_pixels_per_RNA,
            normalization_method=normalization_method,
            **filtering,
        )

    return decode_pixels


decode_pixels = app.command()(_decode_command(simulation=False))


def main() -> None:
    """Run the ist3d decoding CLI."""
    app()


if __name__ == "__main__":
    main()
