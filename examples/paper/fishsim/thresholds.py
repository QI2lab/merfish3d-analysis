"""Score optional FISHsim distance sweeps on a single model's validation fields."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scoring import SCENARIOS, score_field

from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius


def sweep(calls: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Score all distinct inclusive component mean-distance thresholds.

    Parameters
    ----------
    calls : pandas.DataFrame
        Local ist3d centroids in pixels with gene_id and distance_mean.
    truth : pandas.DataFrame
        FISHsim emitters. The exported x is the TIFF row and y is the column.
    """
    coords = calls[["y", "x"]].to_numpy()
    positions = truth[["x", "y"]].to_numpy()
    genes = calls.gene_id.to_numpy()
    targets = truth.target.to_numpy()
    # Preserve an inclusive float32 boundary when the CSV is read as float64.
    limits, rank = np.unique(
        calls.distance_mean.to_numpy(dtype=np.float64), return_inverse=True
    )
    if not np.isfinite(limits).all() or not len(limits):
        raise ValueError("Expected nonempty calls with finite component distances.")
    pairs = cKDTree(coords).sparse_distance_matrix(
        cKDTree(positions), 1.0, output_type="coo_matrix"
    )
    same = genes[pairs.row] == targets[pairs.col]
    i, j = pairs.row[same], pairs.col[same]
    n = np.bincount(rank).cumsum()

    # A connected group containing a single prediction or emitter gives one
    # match at its first threshold. Only ambiguous groups require rematching.
    size = len(calls) + len(truth)
    graph = coo_matrix((np.ones(len(i), bool), (i, j + len(calls))), (size, size))
    count, labels = connected_components(graph, directed=False)
    pred, ref = np.split(labels, [len(calls)])
    first = np.full(count, len(limits))
    np.minimum.at(first, pred[i], rank[i])
    increments = np.bincount(first, minlength=len(limits) + 1)[:-1]
    ambiguous = (np.bincount(pred, minlength=count) > 1) & (
        np.bincount(ref, minlength=count) > 1
    )
    for group in np.flatnonzero(ambiguous):
        indices = np.flatnonzero(pred == group)
        actual = ref == group
        previous = 1
        for k in np.unique(rank[indices]):
            selected = indices[rank[indices] <= k]
            scores, *_ = calculate_F1_with_radius(
                coords[selected],
                genes[selected],
                positions[actual],
                targets[actual],
                1.0,
            )
            matches = scores["True Positives"]
            increments[k] += matches - previous
            previous = matches
    tp = increments.cumsum()
    return pd.DataFrame(
        {
            "distance": limits,
            "calls": n,
            "Precision": tp / n,
            "Recall": tp / len(truth),
            "F1 Score": 2 * tp / (n + len(truth)),
            "True Positives": tp,
            "False Positives": n - tp,
            "False Negatives": len(truth) - tp,
        }
    )


def operating_points(curve: pd.DataFrame) -> pd.DataFrame:
    """Return the full set and the least restrictive maximum-F1 cutoff.

    Parameters
    ----------
    curve : pandas.DataFrame
        Distance sweep for one field and decoder, ordered by increasing cutoff.
    """
    best = curve.iloc[::-1]["F1 Score"].idxmax()
    return pd.concat(
        [
            curve.tail(1).assign(point="full"),
            curve.loc[[best]].assign(point="best"),
        ],
        ignore_index=True,
    )


def score(root: Path, paper: bool) -> pd.DataFrame:
    """Save one-to-one scores and return the reported operating points.

    Parameters
    ----------
    root : Path
        Model directory under a PSF window containing ten validation datastores.
    paper : bool
        Sweep single-pixel-inclusive runs or score the three-pixel defaults once.
    """
    output = root / "paper" if paper else root
    output.mkdir(exist_ok=True)
    curves = []
    results = []
    for name in SCENARIOS:
        folder = root / name
        truth = pd.read_csv(root.parent / name / "emitters.tsv.gz", sep="\t")
        ds = istDatastore(resolve_datastore_path(folder), validate=False)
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
    parser.add_argument(
        "root", type=Path, help="Model directory inside one PSF window."
    )
    parser.add_argument(
        "--paper", action="store_true", help="Sweep component mean distance."
    )
    args = parser.parse_args()
    results = score(args.root, args.paper)
    print(results.to_string(index=False, float_format="{:.4f}".format))
