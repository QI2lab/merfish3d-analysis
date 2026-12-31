"""Same-gene spatial matching for simulated transcript coordinates."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree


def calculate_F1_with_radius(
    ist3d_coords: ArrayLike,
    ist3d_gene_ids: ArrayLike,
    gt_coords: ArrayLike,
    gt_gene_ids: ArrayLike,
    radius: float,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Match same-gene transcripts one-to-one, closest pairs first.

    Parameters
    ----------
    ist3d_coords : ArrayLike
        Decoded positions, one 2D or 3D point per row.
    ist3d_gene_ids : ArrayLike
        Decoded transcript gene identifiers.
    gt_coords : ArrayLike
        Ground-truth positions in the same axis order and units.
    gt_gene_ids : ArrayLike
        Ground-truth gene identifiers.
    radius : float
        Inclusive Euclidean distance in the input coordinate units.

    Returns
    -------
    tuple[dict, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Metrics, true-positive coordinates, false-positive coordinates, and
        false-negative coordinates.
    """
    ist3d_coords = np.asarray(ist3d_coords, float)
    gt_coords = np.asarray(gt_coords, float)
    # Categorical and numeric IDs must compare to the same labels in text files.
    ist3d_gene_ids = np.asarray(ist3d_gene_ids).astype(str)
    gt_gene_ids = np.asarray(gt_gene_ids).astype(str)

    pair_q_idx_all: list[np.ndarray] = []
    pair_g_idx_all: list[np.ndarray] = []
    pair_dist_all: list[np.ndarray] = []

    for gene in np.intersect1d(ist3d_gene_ids, gt_gene_ids):
        q_idx = np.flatnonzero(ist3d_gene_ids == gene)
        g_idx = np.flatnonzero(gt_gene_ids == gene)

        dist_coo = cKDTree(ist3d_coords[q_idx]).sparse_distance_matrix(
            cKDTree(gt_coords[g_idx]), max_distance=radius, output_type="coo_matrix"
        )

        if dist_coo.nnz == 0:
            continue

        pair_q_idx_all.append(q_idx[dist_coo.row])
        pair_g_idx_all.append(g_idx[dist_coo.col])
        pair_dist_all.append(dist_coo.data)

    q_used = np.zeros(len(ist3d_coords), dtype=bool)
    g_used = np.zeros(len(gt_coords), dtype=bool)
    matched_q = []
    if pair_dist_all:
        # Stable ordering preserves the candidate order at equal distances.
        order = np.argsort(np.concatenate(pair_dist_all), kind="stable")
        queries = np.concatenate(pair_q_idx_all)[order]
        targets = np.concatenate(pair_g_idx_all)[order]
        for qi, gi in zip(queries, targets, strict=True):
            if not q_used[qi] and not g_used[gi]:
                q_used[qi] = g_used[gi] = True
                matched_q.append(qi)

    tp = len(matched_q)
    fp = len(ist3d_coords) - tp
    fn = len(gt_coords) - tp
    if tp:
        precision = tp / len(ist3d_coords)
        recall = tp / len(gt_coords)
        f1 = 2 * precision * recall / (precision + recall)
    else:
        precision = recall = f1 = 0.0 if fp or fn else 1.0

    results = {
        "F1 Score": f1,
        "Precision": precision,
        "Recall": recall,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
    }
    return (
        results,
        ist3d_coords[matched_q] if tp else np.empty((0, 3)),
        ist3d_coords[~q_used] if len(ist3d_coords) else np.empty((0, 3)),
        gt_coords[~g_used] if len(gt_coords) else np.empty((0, 3)),
    )
