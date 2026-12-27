"""One-to-one transcript recovery for single-plane FISHsim images."""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ist3d.utils.metrics import calculate_F1_with_radius

# Supplementary Table 1 stops at scenario 10. The repository also lists an eleventh.
SCENARIOS = tuple(f"scenario{i}" for i in range(1, 11))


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
