"""Refit CoSiD on each simulated field over the standard penalty grid."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scoring import SCENARIOS, operating_points, sweep

from ist3d.PixelDecoder import CosineOptimizationConfig, PixelDecoder
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.rlgc import _gpu_memory_budget

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparison"))


def tune(folder: Path) -> pd.DataFrame:
    """Fit and score each penalty pair on a single synthetic image.

    Parameters
    ----------
    folder : Path
        Scenario with a completed cosid-paper run and simulated emitters.
    """
    from penalties import train

    ds = qi2labDataStore(folder / "qi2labdatastore", validate=False)
    hist, _, metadata = ds.load_decode_normalization_vectors(
        "cosid-paper", "cosid", include_metadata=True
    )
    if hist is None:
        raise FileNotFoundError(f"Run 03_decode.py --paper on {folder} first.")
    config = CosineOptimizationConfig(**metadata["config"])
    decoder = PixelDecoder(
        ds, decoder="cosid", decode_mode="2d", cosine_config=config, verbose=0
    )
    # Histogram scaling is independent of the penalties. Each fit starts at unity.
    decoder._histogram_divisors = hist
    truth = pd.read_csv(folder / "emitters.tsv.gz", sep="\t")
    results = []
    with _gpu_memory_budget(0):
        vectors = train(decoder, [0])
        decoder._tile_idx = 0
        decoder._load_bit_data()
        try:
            for (l2, entropy), vector in vectors.items():
                decoder._cosine_divisors = vector
                decoder._decode_loaded_tile(
                    magnitude_threshold=config.magnitude_threshold,
                    distance_threshold=config.distance_threshold,
                    minimum_pixels=1,
                )
                # Single XY field, no blank barcodes or overlapping tiles.
                curve = sweep(decoder.decoded_barcodes, truth)
                points = operating_points(curve)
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
    root = parser.parse_args().root
    output = root / "paper"
    output.mkdir(exist_ok=True)
    tables = []
    for name in SCENARIOS:
        print(f"Fitting {name}", flush=True)
        tables.append(tune(root / name))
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
