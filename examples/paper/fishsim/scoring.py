"""One-to-one transcript recovery for single-plane FISHsim images."""

import argparse
from pathlib import Path

import pandas as pd
from download_config import SCENARIOS

from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius


def score_field(calls: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Match same-gene calls to emitters within one XY pixel.

    Parameters
    ----------
    calls : pandas.DataFrame
        Local ist3d centroids in pixels with gene_id, y and x.
    truth : pandas.DataFrame
        FISHsim emitters with target, x (TIFF row) and y (TIFF column).
    """
    scores, *_ = calculate_F1_with_radius(
        calls[["y", "x"]], calls.gene_id, truth[["x", "y"]], truth.target, 1.0
    )
    return scores


def score(root: Path) -> pd.DataFrame:
    """Score all three decoders against the same seed-zero emitters.

    Parameters
    ----------
    root : pathlib.Path
        Simulation output containing both PSF windows and both U-FISH models.
    """
    rows = []
    for window in ("defocused", "focused"):
        base = root / window
        for name in SCENARIOS:
            folder = base / name
            truth = pd.read_csv(folder / "emitters.tsv.gz", sep="\t")
            native = pd.read_csv(folder / "serval/synthetic/fov_000_spots.csv.gz")
            serval = native.loc[native.area >= 3].rename(columns={"target": "gene_id"})
            field = {"window": window, "scenario": name, "split": "validation"}
            rows.append(
                {
                    **field,
                    "method": "Serval-CoSiD",
                    "model": "",
                    **score_field(serval, truth),
                }
            )
            for model in ("ufish", "ufish-fine-tuned"):
                ds = istDatastore(
                    resolve_datastore_path(base / model / name), validate=False
                )
                for key in ("iterative", "cosid"):
                    calls = ds.load_global_filtered_decoded_spots(decode_run_key=key)
                    if calls is None:
                        raise FileNotFoundError(
                            f"Missing {key} calls for {window}/{model}/{name}"
                        )
                    rows.append(
                        {
                            **field,
                            "method": f"ist3d-{key}",
                            "model": model,
                            **score_field(calls, truth),
                        }
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    score(root).to_csv(root / "recovery.csv", index=False)
