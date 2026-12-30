"""Fit and decode both ist3d methods independently on one FISHsim field."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from ist3d import istDatastore
from ist3d.PixelDecoder import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    CosineOptimizationConfig,
    PixelDecoder,
)
from ist3d.utils.cosine import DEFAULT_UFISH_THRESHOLD
from ist3d.utils.dataio import resolve_datastore_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))


FISHSIM_COSID_MAGNITUDE = 0.20


def decode_cosid(
    ds: istDatastore,
    settings: Path | None = None,
    *,
    magnitude_threshold: float = FISHSIM_COSID_MAGNITUDE,
    normalization_run: str | None = None,
) -> None:
    """Decode one single-plane validation field with a three-pixel minimum.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed FISHsim field with the selected u-fish model.
    settings : pathlib.Path or None, default None
        Ranked ufish_summary.csv from tune.py. The first row sets the fit
        magnitude, penalties and u-fish threshold. None uses the package fit.
    magnitude_threshold : float, default 0.20
        Minimum scaled magnitude for final decoding, independent of fitting.
    normalization_run : str or None, default None
        Reuse a named fit on the same images and u-fish responses. None refits.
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
    decoder = PixelDecoder(
        ds,
        decoder="cosid",
        decode_mode="2d",
        decode_run_key="cosid",
        cosine_config=config,
        ufish_threshold=threshold,
    )
    if normalization_run is None:
        decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    else:
        prescaling, divisors, metadata = ds.load_decode_normalization_vectors(
            normalization_run, "cosid", include_metadata=True
        )
        if metadata is None or CosineOptimizationConfig(**metadata["config"]) != config:
            raise ValueError("The saved CoSiD fit differs from the selected settings.")
        if metadata["ufish_threshold"] != threshold:
            raise ValueError("The saved fit uses a different u-fish threshold.")
        ds.save_decode_normalization_vectors(
            "cosid", "cosid", prescaling, divisors, decode_mode="2d", metadata=metadata
        )
    decoder.decode_one_tile(
        tile_idx=0, minimum_pixels=3, magnitude_threshold=magnitude_threshold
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
    from decode import IterativeDistances

    decoder = IterativeDistances(
        ds, decoder="iterative", decode_mode="2d", decode_run_key="iterative-paper"
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=1, n_iterations=3, minimum_pixels=1
    )
    decoder.measure(0, 1, DEFAULT_DECODE_MAGNITUDE_THRESHOLD)
    ds.save_local_decoded_spots(
        decoder.decoded_barcodes, 0, decode_run_key="iterative-paper"
    )
    decoder._cleanup()
    decoder.optimize_filtering(assign_to_cells=False)

    decoder = PixelDecoder(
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
        "--cosid-magnitude-threshold",
        type=float,
        help="Final magnitude cutoff for three-pixel CoSiD (default 0.20).",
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
        or args.cosid_magnitude_threshold is not None
    ):
        parser.error("--paper uses its own fitting and decoding settings.")
    folder = args.folder
    ds = istDatastore(resolve_datastore_path(folder))
    if not ds.datastore_state["LocalRegistered"]:
        raise RuntimeError("Run preprocess.py first.")
    if args.paper:
        decode_paper(ds)
        sys.exit(0)
    if not args.cosid_only:
        print(f"{folder.name} ist3d-iterative", flush=True)
        decoder = PixelDecoder(
            ds, decoder="iterative", decode_mode="2d", decode_run_key="iterative"
        )
        decoder.optimize_normalization_by_decoding(
            n_random_tiles=1, n_iterations=3, minimum_pixels=3
        )
        decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=3)
    print(f"{folder.name} ist3d-cosid", flush=True)
    decode_cosid(
        ds,
        args.cosid_settings,
        magnitude_threshold=(
            FISHSIM_COSID_MAGNITUDE
            if args.cosid_magnitude_threshold is None
            else args.cosid_magnitude_threshold
        ),
        normalization_run=args.normalization_run,
    )
