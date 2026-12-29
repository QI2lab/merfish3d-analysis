"""Decode and filter MERFISH transcripts.

Contributions: Shepherd.
"""

from pathlib import Path
from typing import Literal

import typer

from ist3d.cli.qi2lab_microscopes.pixeldecode import (
    _default_qi2lab_magnitude_threshold,
)
from ist3d.cli.qi2lab_microscopes.pixeldecode import (
    decode_pixels as decode_qi2lab_pixels,
)
from ist3d.PixelDecoder import (
    DEFAULT_DECODE_LOWPASS_SIGMA,
    DecoderMethod,
)
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
    CosineOptimizationConfig,
)
from ist3d.utils.cosine import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD as COSID_DECODE_MAGNITUDE_THRESHOLD,
)
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)

SIMULATION_3D_DEFAULT_MAGNITUDE_THRESHOLD = (0.9, 10.0)


def default_cosid_magnitude_threshold(axial_spacing_um: float) -> float:
    """Return the final CoSiD magnitude cutoff for a simulated acquisition.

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
    return 0.20 if axial_spacing_um == 1.5 else COSID_DECODE_MAGNITUDE_THRESHOLD


def _default_simulation_magnitude_threshold(
    datastore: qi2labDataStore,
) -> tuple[float, float]:
    """
    Return the sampling-aware default magnitude threshold for simulations.

    Parameters
    ----------
    datastore : qi2labDataStore
        Datastore supplying microscope type and native ZYX voxel spacing in microns.

    Returns
    -------
    tuple[float, float]
        Accepted magnitude interval selected from the simulation sampling presets.
    """
    if datastore.microscope_type != "2D":
        return SIMULATION_3D_DEFAULT_MAGNITUDE_THRESHOLD

    return _default_qi2lab_magnitude_threshold(datastore, decode_mode="2d")


@app.command()
def decode_pixels(
    root_path: Path,
    num_gpus: int = 1,
    minimum_pixels_per_RNA: int | None = None,
    *,
    decoder: DecoderMethod = "iterative",
    magnitude_threshold: tuple[float, float] | None = None,
    cosid_magnitude_threshold: float | None = None,
    lowpass_sigma: tuple[float, float, float] = DEFAULT_DECODE_LOWPASS_SIGMA,
    normalization_method: Literal["iterative", "global", "none"] = "iterative",
    normalization_features: Literal["all", "cells"] | None = None,
    distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
    ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
    normalization_tiles: int = 1,
    normalization_iterations: int | None = None,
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
) -> None:
    """Decode and filter transcripts using the selected ist3d decoder.

    Parameters
    ----------
    root_path : pathlib.Path
        Experiment or datastore directory.
    num_gpus : int, default 1
        Number of GPUs.
    minimum_pixels_per_RNA : int or None
        Minimum final component size. None uses seven pixels in 2D or
        sixteen voxels in 3D.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    magnitude_threshold : tuple[float, float] or None, default None
        ist3d-iterative magnitude interval. None uses the acquisition sampling preset.
    cosid_magnitude_threshold : float or None, default None
        Minimum final CoSiD magnitude. None selects 0.20 at 1.5 µm and
        0.75 at the other published spacings. The fit cutoff is independent.
    lowpass_sigma : tuple[float, float, float], default (3, 1, 1)
        ist3d-iterative Gaussian ZYX standard deviations in pixels.
    normalization_method : {'iterative', 'global', 'none'}, default 'iterative'
        ist3d-iterative normalization source.
    normalization_features : {'all', 'cells'} or None, default None
        Iterative fit population. None uses cells when available, otherwise all features.
    distance_threshold : float, default 0.5176
        CoSiD final distance cutoff; ist3d-iterative retains the fixed HW4/HD4 cutoff.
    ufish_threshold : float, default 0.05
        Strict U-FISH mask threshold for CoSiD and shared chromatic localization.
    normalization_tiles : int, default 1
        Number of signal-containing training tiles.
    normalization_iterations : int or None, default None
        Fit iterations; defaults to 3 for ist3d-iterative and 10 for CoSiD.
    histogram_quantile : float, default 0.9
        Quantile of positive integer intensity bins for prescaling.
    fit_magnitude_threshold : float, default 1.0
        Minimum magnitude of a training pixel.
    fit_distance_threshold : float, default 0.5176
        Maximum distance of a training pixel.
    fit_min_area : int, default 5
        Minimum XY training component area, in pixels.
    fit_max_area : int, default 12
        Maximum XY training component area, in pixels.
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
        Collapse and filter previously decoded transcripts.
    decode_mode : {'auto', '2d', '3d'}, default 'auto'
        Final connected-component extraction mode.
    decode_run_key : str or None
        Optional normalization and decoded-output run name.
    """
    if decoder == "iterative":
        if magnitude_threshold is None:
            datastore = qi2labDataStore(
                resolve_datastore_path(root_path), validate=False
            )
            magnitude_threshold = _default_simulation_magnitude_threshold(datastore)
        if normalization_iterations is None:
            normalization_iterations = 3
    if cosid_magnitude_threshold is None:
        if decoder == "cosid":
            datastore = qi2labDataStore(
                resolve_datastore_path(root_path), validate=False
            )
            cosid_magnitude_threshold = default_cosid_magnitude_threshold(
                datastore.voxel_size_zyx_um[0]
            )
        else:
            cosid_magnitude_threshold = COSID_DECODE_MAGNITUDE_THRESHOLD
    decode_qi2lab_pixels(
        root_path=root_path,
        num_gpus=num_gpus,
        minimum_pixels_per_RNA=minimum_pixels_per_RNA,
        decoder=decoder,
        magnitude_threshold=magnitude_threshold,
        cosid_magnitude_threshold=cosid_magnitude_threshold,
        lowpass_sigma=lowpass_sigma,
        normalization_method=normalization_method,
        normalization_features=normalization_features,
        distance_threshold=distance_threshold,
        ufish_threshold=ufish_threshold,
        normalization_tiles=normalization_tiles,
        normalization_iterations=normalization_iterations,
        histogram_quantile=histogram_quantile,
        fit_magnitude_threshold=fit_magnitude_threshold,
        fit_distance_threshold=fit_distance_threshold,
        fit_min_area=fit_min_area,
        fit_max_area=fit_max_area,
        fit_max_pixels_per_plane=fit_max_pixels_per_plane,
        penalty_entropy=penalty_entropy,
        penalty_l2=penalty_l2,
        fit_seed=fit_seed,
        estimate_chromatic_affines=estimate_chromatic_affines,
        duplicate_radius_xy=duplicate_radius_xy,
        duplicate_radius_z=duplicate_radius_z,
        target_gross_misid_rate=target_gross_misid_rate,
        merfish_bits=merfish_bits,
        skip_optimization=skip_optimization,
        reprocess_existing=reprocess_existing,
        decode_mode=decode_mode,
        decode_run_key=decode_run_key,
        assign_to_cells=False,
    )


def main() -> None:
    """Run the simulation decoding CLI."""
    app()


if __name__ == "__main__":
    main()
