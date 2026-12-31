"""Fit and decode both ist3d methods independently on one FISHsim field."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from ist3d import istDatastore, istDecode
from ist3d.utils.cosine import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
    CosineOptimizationConfig,
)
from ist3d.utils.dataio import resolve_datastore_path


def decode_field(
    ds: istDatastore,
    settings: Path | None = None,
    *,
    magnitude_threshold: float = DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    normalization_run: str | None = None,
    cosid_only: bool = False,
) -> None:
    """Decode one single-plane validation field with a three-pixel minimum.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed FISHsim field with the selected u-fish model.
    settings : pathlib.Path or None, default None
        Ranked ufish_summary.csv from tune.py. The first row sets the fit
        magnitude, penalties and u-fish threshold. None uses the package fit.
    magnitude_threshold : float
        Minimum scaled magnitude for final decoding, independent of fitting.
    normalization_run : str or None, default None
        Reuse a named CoSiD fit on the same images and U-FISH responses. None refits.
    cosid_only : bool, default False
        Skip the iterative comparison.
    """
    config = CosineOptimizationConfig()
    threshold = DEFAULT_UFISH_THRESHOLD
    if settings is not None:
        best = pd.read_csv(settings, nrows=1).iloc[0]
        config = CosineOptimizationConfig(
            penalty_l2=float(best.l2),
            penalty_entropy=float(best.entropy),
            magnitude_threshold=float(best.fit_magnitude),
        )
        threshold = float(best.ufish_threshold)
    methods = ("cosid",) if cosid_only else ("iterative", "cosid")
    for method in methods:
        decoder = istDecode(
            ds,
            decoder=method,
            decode_mode="2d",
            decode_run_key=method,
            cosine_config=config if method == "cosid" else None,
            ufish_threshold=threshold,
        )
        if method == "cosid" and normalization_run is not None:
            prescaling, divisors, metadata = ds.load_decode_normalization_vectors(
                normalization_run, "cosid"
            )
            if (
                metadata is None
                or CosineOptimizationConfig(**metadata["config"]) != config
            ):
                raise ValueError(
                    "The saved CoSiD fit differs from the selected settings."
                )
            if metadata["ufish_threshold"] != threshold:
                raise ValueError("The saved fit uses a different U-FISH threshold.")
            ds.save_decode_normalization_vectors(
                "cosid",
                "cosid",
                prescaling,
                divisors,
                decode_mode="2d",
                metadata=metadata,
            )
        else:
            decoder.optimize_normalization_by_decoding(
                n_random_tiles=1, magnitude_threshold=config.magnitude_threshold
            )
        decoder.decode_one_tile(
            minimum_pixels=3, magnitude_threshold=magnitude_threshold
        )
        decoder.save_decoded_barcodes()
        decoder.optimize_filtering(assign_to_cells=False)


def decode_paper(ds: istDatastore) -> None:
    """Fit the synthetic profiles and retain single-pixel components for scoring.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed single-plane FISHsim field.
    """
    decoder = istDecode(
        ds, decoder="iterative", decode_mode="2d", decode_run_key="iterative-paper"
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=1, n_iterations=3, minimum_pixels=1
    )
    decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=1)

    decoder = istDecode(
        ds,
        decoder="cosid",
        decode_mode="2d",
        decode_run_key="cosid-paper",
        cosine_config=CosineOptimizationConfig(
            min_area=2, max_area=12, penalty_l2=0.001, penalty_entropy=0.01
        ),
    )
    decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    decoder.decode_all_tiles(
        assign_to_cells=False, minimum_pixels=1, magnitude_threshold=1.0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--paper", action="store_true", help="Use the synthetic benchmark settings."
    )
    parser.add_argument(
        "--cosid-only", action="store_true", help="Skip iterative decoding."
    )
    parser.add_argument(
        "--cosid-settings", type=Path, help="Ranked ufish_summary.csv from tune.py."
    )
    parser.add_argument(
        "--magnitude-threshold",
        type=float,
        help="Final magnitude cutoff for both methods.",
    )
    parser.add_argument(
        "--normalization-run",
        help="Saved CoSiD fit for these same readouts and u-fish responses.",
    )
    args = parser.parse_args()
    if args.paper and (
        args.cosid_only
        or args.cosid_settings
        or args.normalization_run
        or args.magnitude_threshold is not None
    ):
        parser.error("--paper uses its own fitting and decoding settings.")
    folder = args.folder
    ds = istDatastore(resolve_datastore_path(folder))
    if not ds.datastore_state["LocalRegistered"]:
        raise RuntimeError("Run preprocess.py first.")
    if args.paper:
        decode_paper(ds)
        sys.exit(0)
    decode_field(
        ds,
        args.cosid_settings,
        magnitude_threshold=(
            DEFAULT_DECODE_MAGNITUDE_THRESHOLD
            if args.magnitude_threshold is None
            else args.magnitude_threshold
        ),
        normalization_run=args.normalization_run,
        cosid_only=args.cosid_only,
    )
