"""
Decode and filter MERFISH transcripts.

Contributions: Shepherd.
"""

from pathlib import Path
from typing import Literal

import typer

from merfish3danalysis.PixelDecoder import (
    ChromaticAffineEstimationConfig,
    CosineOptimizationConfig,
    PixelDecoder,
)
from merfish3danalysis.qi2labDataStore import qi2labDataStore
from merfish3danalysis.utils.cosine import (
    DEFAULT_DECODE_DISTANCE_THRESHOLD,
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
)
from merfish3danalysis.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


def _validate_filter_arguments(
    filter_method: Literal["blank_fraction", "lr"],
    target_gross_misid_rate: float,
    lr_fdr_target: float,
) -> None:
    """
    Validate that the selected filter uses the matching control parameter.

    Parameters
    ----------
    filter_method : {'blank_fraction', 'lr'}
        Transcript filtering method.
    target_gross_misid_rate : float
        Gross misidentification-rate target for blank-fraction filtering.
    lr_fdr_target : float
        False-discovery-rate target for LR filtering.

    """
    if filter_method == "blank_fraction":
        if lr_fdr_target != 0.05:
            raise typer.BadParameter(
                "--lr-fdr-target only applies with --filter-method lr. "
                "Use --target-gross-misid-rate with --filter-method "
                "blank_fraction."
            )
        return

    if filter_method == "lr":
        if target_gross_misid_rate != 0.05:
            raise typer.BadParameter(
                "--target-gross-misid-rate only applies with "
                "--filter-method blank_fraction. Use --lr-fdr-target with "
                "--filter-method lr."
            )
        return

    raise typer.BadParameter("filter_method must be one of 'blank_fraction' or 'lr'.")


@app.command()
def decode_pixels(
    root_path: Path,
    num_gpus: int = 1,
    minimum_pixels_per_RNA: int | None = None,
    *,
    magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
    ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
    normalization_tiles: int = 20,
    normalization_iterations: int = 10,
    histogram_quantile: float = 0.9,
    fit_magnitude_threshold: float = 1.0,
    fit_distance_threshold: float = DEFAULT_DECODE_DISTANCE_THRESHOLD,
    fit_min_area: int = 5,
    fit_max_area: int = 12,
    fit_max_pixels_per_plane: int | None = 100_000,
    penalty_entropy: float = 2.0,
    penalty_l2: float = 0.01,
    fit_seed: int = 0,
    estimate_chromatic_affines: bool = False,
    chromatic_min_area: int = 5,
    chromatic_patch_radius_xy: int = 3,
    chromatic_patch_radius_z: int = 3,
    chromatic_min_pairs: int = 20,
    chromatic_residual_threshold_um: float = 0.35,
    chromatic_residual_threshold_z_spacing_fraction: float = 0.5,
    chromatic_max_iterations: int = 6,
    chromatic_scale_regularization: float = 0.0,
    chromatic_robust_z_mad_multiplier: float = 3.0,
    chromatic_robust_z_mad_scale: float = 1.4826,
    chromatic_ransac_seed: int = 1729,
    chromatic_ransac_min_iterations: int = 64,
    chromatic_ransac_max_iterations: int = 512,
    chromatic_ransac_sample_size: int = 3,
    duplicate_radius_xy: float | None = None,
    duplicate_radius_z: float | None = None,
    filter_method: Literal["blank_fraction", "lr"] = "blank_fraction",
    target_gross_misid_rate: float = 0.05,
    lr_fdr_target: float = 0.05,
    merfish_bits: int | None = None,
    skip_optimization: bool = False,
    reprocess_existing: bool = False,
    decode_mode: Literal["auto", "2d", "3d"] = "auto",
    decode_run_key: str | None = None,
) -> None:
    """Perform cosine pixel decoding and transcript filtering.

    Parameters
    ----------
    root_path : pathlib.Path
        Experiment or datastore directory.
    num_gpus : int, default 1
        Number of GPUs.
    minimum_pixels_per_RNA : int or None
        Minimum final component size. None uses the extraction-mode default.
    magnitude_threshold : float, default 0.75
        Minimum final scaled pixel magnitude.
    distance_threshold : float, default 0.5176
        Maximum final pixel distance to the unit codebook.
    ufish_threshold : float, default 0.05
        Strict native-frame U-FISH mask threshold.
    normalization_tiles : int, default 20
        Number of signal-containing training tiles.
    normalization_iterations : int, default 10
        Maximum number of cosine fitting iterations.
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
        Fit chromatic corrections during cosine normalization.
    chromatic_min_area : int, default 5
        Minimum XY component area for radial localization.
    chromatic_patch_radius_xy : int, default 3
        U-FISH matching and centroid support radius in lateral pixels.
    chromatic_patch_radius_z : int, default 3
        U-FISH matching and centroid support radius in Z planes.
    chromatic_min_pairs : int, default 20
        Minimum paired localizations required for a wavelength fit.
    chromatic_residual_threshold_um : float, default 0.35
        RANSAC inlier distance in physical microns.
    chromatic_residual_threshold_z_spacing_fraction : float, default 0.5
        Minimum 3D inlier distance as a fraction of Z sampling.
    chromatic_max_iterations : int, default 6
        Maximum residual rejection and refit iterations.
    chromatic_scale_regularization : float, default 0.0
        Squared penalty on radial XY scale departing from one.
    chromatic_robust_z_mad_multiplier : float, default 3.0
        Maximum axial deviation in scaled median absolute deviations.
    chromatic_robust_z_mad_scale : float, default 1.4826
        MAD-to-standard-deviation scale factor.
    chromatic_ransac_seed : int, default 1729
        Seed for RANSAC correspondence sampling.
    chromatic_ransac_min_iterations : int, default 64
        Minimum number of consensus proposals.
    chromatic_ransac_max_iterations : int, default 512
        Maximum number of consensus proposals.
    chromatic_ransac_sample_size : int, default 3
        Number of correspondence pairs per proposal.
    duplicate_radius_xy : float or None, default None
        Within-tile collapse radius in XY microns. None uses three pixels.
    duplicate_radius_z : float or None, default None
        Within-tile collapse radius in Z microns. None uses one Z step.
    filter_method : {'blank_fraction', 'lr'}, default 'blank_fraction'
        Transcript filter applied after duplicate collapse.
    target_gross_misid_rate : float, default 0.05
        Target gross misidentification rate for blank-fraction filtering.
    lr_fdr_target : float, default 0.05
        Target false discovery rate for logistic-regression filtering.
    merfish_bits : int or None
        Number of MERFISH bits. None uses the datastore's bit count.
    skip_optimization : bool, default False
        Reuse a completed cosine normalization fit.
    reprocess_existing : bool, default False
        Collapse and filter existing local transcripts without pixel decoding.
    decode_mode : {'auto', '2d', '3d'}, default 'auto'
        Final connected-component extraction mode.
    decode_run_key : str or None
        Optional normalization and decoded-output run name.
    """
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path)
    _validate_filter_arguments(filter_method, target_gross_misid_rate, lr_fdr_target)
    decoder = PixelDecoder(
        datastore=datastore,
        merfish_bits=datastore.num_bits if merfish_bits is None else merfish_bits,
        num_gpus=num_gpus,
        decode_mode=decode_mode,
        decode_run_key=decode_run_key,
        ufish_threshold=ufish_threshold,
        estimate_chromatic_affines=estimate_chromatic_affines,
        cosine_config=CosineOptimizationConfig(
            histogram_quantile=histogram_quantile,
            magnitude_threshold=fit_magnitude_threshold,
            distance_threshold=fit_distance_threshold,
            min_area=fit_min_area,
            max_area=fit_max_area,
            max_pixels_per_plane=fit_max_pixels_per_plane,
            penalty_entropy=penalty_entropy,
            penalty_l2=penalty_l2,
            random_seed=fit_seed,
        ),
        chromatic_affine_config=ChromaticAffineEstimationConfig(
            min_area=chromatic_min_area,
            patch_radius_xy=chromatic_patch_radius_xy,
            patch_radius_z=chromatic_patch_radius_z,
            min_pairs=chromatic_min_pairs,
            residual_threshold_um=chromatic_residual_threshold_um,
            residual_threshold_z_spacing_fraction=chromatic_residual_threshold_z_spacing_fraction,
            max_iterations=chromatic_max_iterations,
            scale_regularization=chromatic_scale_regularization,
            robust_z_mad_multiplier=chromatic_robust_z_mad_multiplier,
            robust_z_mad_scale=chromatic_robust_z_mad_scale,
            ransac_seed=chromatic_ransac_seed,
            ransac_min_iterations=chromatic_ransac_min_iterations,
            ransac_max_iterations=chromatic_ransac_max_iterations,
            ransac_sample_size=chromatic_ransac_sample_size,
        ),
    )
    if reprocess_existing:
        decoder.optimize_filtering(
            duplicate_radius_xy=duplicate_radius_xy,
            duplicate_radius_z=duplicate_radius_z,
            filter_method=filter_method,
            target_gross_misid_rate=target_gross_misid_rate,
            lr_fdr_target=lr_fdr_target,
        )
        return
    with decoder.gpu_worker_session():
        if not skip_optimization:
            decoder.optimize_normalization_by_decoding(
                n_random_tiles=normalization_tiles,
                n_iterations=normalization_iterations,
            )
        decoder.decode_all_tiles(
            magnitude_threshold=magnitude_threshold,
            distance_threshold=distance_threshold,
            minimum_pixels=minimum_pixels_per_RNA,
            duplicate_radius_xy=duplicate_radius_xy,
            duplicate_radius_z=duplicate_radius_z,
            filter_method=filter_method,
            target_gross_misid_rate=target_gross_misid_rate,
            lr_fdr_target=lr_fdr_target,
        )


def main() -> None:
    """Run the qi2lab decoding CLI."""
    app()


if __name__ == "__main__":
    main()
