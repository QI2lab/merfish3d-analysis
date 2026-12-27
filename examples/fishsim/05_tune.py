"""Refit CoSiD on each simulated field over the standard penalty grid."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scoring import SCENARIOS, operating_points, sweep

from ist3d.PixelDecoder import CosineOptimizationConfig, PixelDecoder
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.cosine import DEFAULT_DECODE_MAGNITUDE_THRESHOLD
from ist3d.utils.rlgc import _gpu_memory_budget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparison"))


def tune(folder: Path, *, three_pixel: bool = False) -> pd.DataFrame:
    """Fit and score each penalty pair on a single synthetic image.

    Parameters
    ----------
    folder : Path
        Preprocessed scenario with simulated emitters.
    three_pixel : bool, default False
        Score three-pixel calls at the full ist3d cutoff. Otherwise use the
        paper training settings and sweep component mean distance.
    """
    from penalties import train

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
    decoder = PixelDecoder(
        ds, decoder="cosid", decode_mode="2d", cosine_config=config, verbose=0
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
            vectors = train(decoder)
            for (l2, entropy), vector in vectors.items():
                decoder._cosine_divisors = vector
                decoder._decode_loaded_tile(
                    magnitude_threshold=magnitude,
                    distance_threshold=config.distance_threshold,
                    minimum_pixels=3 if three_pixel else 1,
                )
                # Single XY field, no blank barcodes or overlapping tiles.
                calls = decoder.decoded_barcodes
                if three_pixel:
                    calls["distance_mean"] = config.distance_threshold
                    points = sweep(calls, truth).assign(point="full")
                else:
                    points = operating_points(sweep(calls, truth))
                points.insert(0, "entropy", entropy)
                points.insert(0, "l2", l2)
                points.insert(0, "scenario", folder.name)
                results.append(points)
        finally:
            decoder._cleanup()
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--three-pixel", action="store_true", help="Rank full three-pixel calls by F1."
    )
    args = parser.parse_args()
    root = args.root
    output = root / ("cosid-tuning" if args.three_pixel else "paper")
    output.mkdir(exist_ok=True)
    tables = []
    for name in SCENARIOS:
        print(f"Fitting {name}", flush=True)
        tables.append(tune(root / name, three_pixel=args.three_pixel))
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(output / "penalties.csv", index=False)
    summary = (
        table.groupby(["matcher", "point", "l2", "entropy"], as_index=False)[
            ["Precision", "Recall", "F1 Score"]
        ]
        .mean()
        .sort_values(["matcher", "point", "F1 Score"], ascending=[True, True, False])
    )
    summary.to_csv(output / "penalty_summary.csv", index=False)
    print(summary.groupby(["matcher", "point"]).head(1).to_string(index=False))
