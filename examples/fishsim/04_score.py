"""Score exact-gene recovery within one XY pixel on the ten FISHsim fields."""

import argparse
from pathlib import Path

import pandas as pd
from scoring import SCENARIOS, operating_points, score_field, sweep

from ist3d.qi2labDataStore import qi2labDataStore


def score(root: Path, paper: bool) -> pd.DataFrame:
    """Save one-to-one scores and return the reported operating points.

    Parameters
    ----------
    root : Path
        Directory containing the FISHsim fields.
    paper : bool
        Sweep single-pixel-inclusive runs or score the three-pixel defaults once.
    """
    output = root / "paper" if paper else root
    output.mkdir(exist_ok=True)
    curves = []
    results = []
    for name in SCENARIOS:
        folder = root / name
        truth = pd.read_csv(folder / "emitters.tsv.gz", sep="\t")
        ds = qi2labDataStore(folder / "qi2labdatastore", validate=False)
        for method in ("iterative", "cosid"):
            key = f"{method}-paper" if paper else method
            calls = ds.load_global_filtered_decoded_spots(decode_run_key=key)
            if calls is None:
                raise FileNotFoundError(f"Missing {key} calls in {folder}.")
            if not paper:
                scores = score_field(calls, truth)
                results.append(
                    {"scenario": name, "decoder": f"ist3d-{method}", **scores}
                )
                continue
            curve = sweep(calls, truth)
            curve.insert(0, "decoder", f"ist3d-{method}")
            curve.insert(0, "scenario", name)
            curves.append(curve)
            results.append(operating_points(curve))
    if paper:
        pd.concat(curves, ignore_index=True).to_parquet(output / "thresholds.parquet")
        table = pd.concat(results, ignore_index=True)
    else:
        table = pd.DataFrame(results)
    table.to_csv(output / "recovery.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--paper", action="store_true", help="Sweep component mean distance."
    )
    args = parser.parse_args()
    results = score(args.root, args.paper)
    print(results.to_string(index=False, float_format="{:.4f}".format))
