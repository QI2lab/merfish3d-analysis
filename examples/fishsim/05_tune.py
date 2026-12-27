"""Rank CoSiD settings by simulated transcript F1."""

import argparse
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pandas as pd
from scoring import SCENARIOS, operating_points, score_field, sweep

from ist3d.PixelDecoder import CosineOptimizationConfig, PixelDecoder
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.cosine import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    DEFAULT_UFISH_THRESHOLD,
)
from ist3d.utils.rlgc import _gpu_memory_budget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparison"))

UFISH_THRESHOLDS = (
    0.001,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.5,
)


def tune(
    folder: Path,
    *,
    three_pixel: bool = False,
    selected: pd.Series | None = None,
    ufish_threshold: float = DEFAULT_UFISH_THRESHOLD,
) -> pd.DataFrame:
    """Fit and score CoSiD settings on a single synthetic image.

    Parameters
    ----------
    folder : Path
        Preprocessed scenario with simulated emitters.
    three_pixel : bool, default False
        Score three-pixel calls at the full ist3d cutoff. Otherwise use the
        paper training settings and sweep component mean distance.
    selected : pandas.Series or None, default None
        Best settings from the preceding stage. None fits the penalty grid.
    ufish_threshold : float, default 0.05
        Retain readout intensities above this U-FISH response.
    """
    from penalties import GRID, train

    ds = qi2labDataStore(folder / "qi2labdatastore", validate=False)
    if three_pixel:
        config = CosineOptimizationConfig()
        magnitude = DEFAULT_DECODE_MAGNITUDE_THRESHOLD
    else:
        metadata = ds.load_decode_normalization_metadata("cosid-paper", "cosid")
        if metadata is None:
            raise FileNotFoundError(f"Run 03_decode.py --paper on {folder} first.")
        config = CosineOptimizationConfig(**metadata["config"])
        magnitude = config.magnitude_threshold
    fit_thresholds = (config.magnitude_threshold,)
    decode_thresholds = (magnitude,)
    grid = GRID if selected is None else ((selected.l2, selected.entropy),)
    if selected is not None and "fit_magnitude" in selected:
        fit_thresholds = (selected.fit_magnitude,)
        decode_thresholds = (selected.decode_magnitude,)
    elif selected is not None:
        fit_thresholds = (0.5, 0.75, 1.0, 1.25, 1.5)
        decode_thresholds = tuple(i / 4 for i in range(9))
    decoder = PixelDecoder(
        ds,
        decoder="cosid",
        decode_mode="2d",
        cosine_config=config,
        ufish_threshold=ufish_threshold,
        verbose=0,
    )
    truth = pd.read_csv(
        folder / "emitters.tsv.gz", sep="\t", usecols=["x", "y", "target"]
    )
    results = []
    with _gpu_memory_budget(0):
        decoder._tile_idx = 0
        decoder._load_bit_data()
        try:
            # Refit the positive histogram from the current U-FISH predictions.
            decoder._histogram_divisors = decoder._fit_histogram_divisors(
                {0: decoder._collect_fit_tile("histograms", 0)}
            )
            for fit in fit_thresholds:
                decoder._cosine_config = replace(config, magnitude_threshold=fit)
                vectors = train(decoder, grid=grid)
                for pair, cutoff in product(vectors, decode_thresholds):
                    decoder._cosine_divisors = vectors[pair]
                    decoder._decode_loaded_tile(
                        magnitude_threshold=cutoff,
                        distance_threshold=config.distance_threshold,
                        minimum_pixels=3 if three_pixel else 1,
                    )
                    # Single XY field, no blank barcodes or overlapping tiles.
                    calls = decoder.decoded_barcodes
                    if three_pixel:
                        points = pd.DataFrame([score_field(calls, truth)]).assign(
                            point="full", calls=len(calls)
                        )
                    else:
                        points = operating_points(sweep(calls, truth))
                    if selected is not None:
                        points["fit_magnitude"] = fit
                        points["decode_magnitude"] = cutoff
                    if three_pixel:
                        points["ufish_threshold"] = ufish_threshold
                    points.insert(0, "entropy", pair[1])
                    points.insert(0, "l2", pair[0])
                    points.insert(0, "scenario", folder.name)
                    results.append(points)
        finally:
            decoder._cleanup()
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--three-pixel", action="store_true", help="Rank full three-pixel calls by F1."
    )
    mode.add_argument(
        "--magnitudes",
        action="store_true",
        help="Refine the best three-pixel penalty pair.",
    )
    mode.add_argument(
        "--ufish", action="store_true", help="Refit at each U-FISH response threshold."
    )
    args = parser.parse_args()
    root = args.root
    three_pixel = args.three_pixel or args.magnitudes or args.ufish
    output = root / ("cosid-tuning" if three_pixel else "paper")
    output.mkdir(exist_ok=True)
    selected = None
    thresholds = (DEFAULT_UFISH_THRESHOLD,)
    parameters = ["point", "l2", "entropy"]
    scores_file, summary_file = "penalties.csv", "penalty_summary.csv"
    if args.magnitudes or args.ufish:
        scores_file, summary_file = "magnitudes.csv", "magnitude_summary.csv"
        previous = "magnitude_summary.csv" if args.ufish else "penalty_summary.csv"
        ranking = pd.read_csv(output / previous)
        if "matcher" in ranking:
            ranking = ranking.loc[ranking.matcher == "one-to-one"]
        parameters += ["fit_magnitude", "decode_magnitude"]
        if args.ufish:
            scores_file, summary_file = "ufish_thresholds.csv", "ufish_summary.csv"
            parameters.append("ufish_threshold")
            thresholds = UFISH_THRESHOLDS
            # Prefer the larger final cutoff when the F1 scores tie.
            ranking = ranking.sort_values("decode_magnitude", ascending=False)
        selected = ranking.loc[ranking["F1 Score"].idxmax()]
    tables = []
    for name in SCENARIOS:
        for threshold in thresholds:
            print(f"Fitting {name}, U-FISH > {threshold}", flush=True)
            try:
                tables.append(
                    tune(
                        root / name,
                        three_pixel=three_pixel,
                        selected=selected,
                        ufish_threshold=threshold,
                    )
                )
            except ValueError as error:
                if (
                    not args.ufish
                    or "No pixels met the cosine normalization training criteria"
                    not in str(error)
                ):
                    raise
                print(f"Skipping {name} at {threshold}. {error}", flush=True)
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(output / scores_file, index=False)
    # A threshold must support fitting on every paper scenario.
    if args.ufish:
        n = table.groupby("ufish_threshold").scenario.transform("nunique")
        table = table[n == len(SCENARIOS)]
    summary = (
        table.groupby(parameters, as_index=False)[["Precision", "Recall", "F1 Score"]]
        .mean()
        .sort_values(["point", "F1 Score"], ascending=[True, False])
    )
    summary.to_csv(output / summary_file, index=False)
    print(summary.groupby("point").head(1).to_string(index=False))
