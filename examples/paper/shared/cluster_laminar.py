"""Cluster the registered Laminar-B bins jointly across each specimen's call sets."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

SAMPLES = {"4T1-cell-culture": "cells", "4T1-tissue": "tissue", "Zhuang-MOp": "z"}
# Colors in descending order of occupied bin count across the specimen.
COLORS = {
    "cells": "FFC648 9782F1 41C899 F65F8C B7D966 C7B6CD E78740 B77354 "
    "6886BB C977C6 858692 F4EBC9 6DA382 F25243 727F95 F1A0D1",
    "tissue": "41C899 F65F8C FFC648 9782F1 B7D966 6886BB E78740 C977C6 "
    "C7B6CD B77354 858692 F4EBC9 6DA382 F25243 727F95 F1A0D1 "
    "D44BBD AA85C4 ABC165 F0EB86 C4D0BC CF9780 8A925E DF6D7E",
    "z": "FFC648 F65F8C 858692 9782F1 41C899 B7D966 6886BB B77354 "
    "C7B6CD C977C6 E78740 F4EBC9 F25243 727F95 E1BDDC B883AE "
    "A2A274 F9F2E9 A6DA9C DBA07B D44BBD 6DA382 F5EF5A E18B8B "
    "BCA5ED 9C8070 D1A326 D19559 D294CF FFB389 918968 C76150 "
    "DCF5C5 C9CE98 AF5173 AA85C4 9BA887 DBB59C EBEC87 97ABBB "
    "B6A796 CE9667 F7C1B4 DF7365 E2A3EF F8E2DB AD91DA CD9E96",
}


def call_sets(tag: str) -> list[str]:
    """Return the graph input order shared by the maps and insets.

    Parameters
    ----------
    tag : str
        Manuscript sample prefix, cells, tissue or z.
    """
    names = []
    for area in (3, 2) if tag == "z" else (3,):
        names.extend(
            [
                f"ist3d-iterative/{area}-pixels",
                f"ist3d-cosid/{area}-pixels",
                f"Serval-CoSiD/{area}-pixels/full",
                f"Serval-CoSiD/{area}-pixels/cutoff",
            ]
        )
    if tag == "z":
        names.append("MERlin/2-pixels")
    return names


def _query(directory: Path, brain: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center and normalize occupied bins within each section of one call set.

    Parameters
    ----------
    directory : Path
        Directory containing the field and its saved 16 µm query.
    brain : bool
        Use the six motor cortex sections at 16 µm. Each 4T1 sample uses 8 µm.
    """
    if brain:
        import h5py

        with h5py.File(directory / "bins.h5ad") as bins:
            xy = bins["obsm/lattice"][:].astype(np.int32)
            counts = bins["obs/n_transcripts"][:]
            vectors = bins["obsm/X_laminar"][:].astype(np.float64)
        # Section boundaries pass through the gaps in the registered mosaic.
        x, y = (xy * 16 + 8).T
        section = 3 * (y >= -800) + (x > -2700) + (x > np.where(y >= -800, 1200, 2900))
        for label in np.unique(section):
            mask = section == label
            vectors[mask] -= vectors[mask].mean(axis=0)
    else:
        from laminar import Field

        units = Field.load(directory / "field.npz").query(bins=8)
        xy = units.obsm["lattice"].astype(np.int32)
        counts = units.obs.n_transcripts.to_numpy()
        vectors = units.obsm["X_laminar"].astype(np.float64)
        vectors -= vectors.mean(axis=0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError(f"Invalid centered Laminar vectors in {directory}")
    vectors /= norms
    return xy, counts.astype(np.int32), vectors.astype(np.float32)


def partition(vectors: np.ndarray, jobs: int) -> np.ndarray:
    """Partition a shared cosine neighbor graph using the manuscript Leiden settings.

    Parameters
    ----------
    vectors : numpy.ndarray
        Centered unit vectors in manifest order, one row per occupied bin.
    jobs : int
        Neighbor search workers used for this specimen.
    """
    import anndata as ad
    import scanpy as sc

    units = ad.AnnData(shape=(len(vectors), 0))
    units.obsm["X_centered"] = vectors
    sc.settings.n_jobs = jobs
    sc.pp.neighbors(
        units, use_rep="X_centered", metric="cosine", n_neighbors=15, random_state=0
    )
    sc.tl.leiden(
        units,
        adjacency=units.obsp["connectivities"],
        resolution=0.3,
        random_state=0,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    return units.obs["leiden"].astype(int).to_numpy()


def cluster(root: Path) -> None:
    """Write cluster IDs, counts and a common palette on the registered XY grid.

    Parameters
    ----------
    root : Path
        Sample directory written by prepare_laminar.py and embed_laminar.py.
    """
    tag = SAMPLES[root.name]
    brain = tag == "z"
    pitch = 16 if brain else 8
    # PyNNDescent partitions work by thread. Set the manuscript thread count
    # before importing Laminar or Scanpy, both of which initialize Numba.
    jobs = 16 if brain else 8
    os.environ["NUMBA_NUM_THREADS"] = str(jobs)
    index = pd.read_csv(root / "index.csv")
    if index.directory.to_list() != call_sets(tag):
        raise ValueError(f"Unexpected call sets or graph input order in {root}")
    positions, counts, blocks = [], [], []
    for row in index.itertuples(index=False):
        xy, n, vectors = _query(root / row.directory, brain)
        if n.sum() != row.genes or vectors.shape != (len(n), 1024):
            raise ValueError(f"Laminar query disagrees with index for {row.directory}")
        positions.append(xy)
        counts.append(n)
        blocks.append(vectors)
    vectors = np.concatenate(blocks)
    del blocks
    print(
        f"{root.name} — Leiden on {len(vectors):,} occupied {pitch} µm bins", flush=True
    )
    labels = partition(vectors, jobs)
    del vectors

    # Preserve the manuscript's tie order for equally abundant clusters.
    order = np.argsort(-np.bincount(labels), kind="quicksort" if brain else "stable")
    colors = COLORS[tag].split()
    if len(order) > len(colors):
        raise ValueError("The partition exceeds the manuscript palette.")
    keys = ["#" + colors[k] for k in np.argsort(order)]
    palette = np.array([to_rgb("black"), *map(to_rgb, keys)], dtype=np.float32)
    table = pd.DataFrame({"cluster": np.arange(1, len(palette)), "hex": keys})
    low = np.min([xy.min(axis=0) for xy in positions], axis=0)
    high = np.max([xy.max(axis=0) for xy in positions], axis=0)
    shape = tuple((high - low + 1)[::-1])
    arrays = {"origin": low * pitch, "pitch_um": np.int32(pitch), "palette": palette}
    start = 0
    for i, (xy, n) in enumerate(zip(positions, counts, strict=True)):
        x, y = (xy - low).T
        ids = np.zeros(shape, dtype=np.uint16)
        totals = np.zeros(shape, dtype=np.int32)
        ids[y, x] = labels[start : start + len(n)] + 1
        totals[y, x] = n
        if np.count_nonzero(ids) != len(n) or not np.array_equal(ids > 0, totals > 0):
            raise ValueError(f"Invalid occupied bins in {index.directory.iloc[i]}")
        arrays[f"cluster{i}"] = ids
        arrays[f"counts{i}"] = totals
        table[f"map_{i}"] = np.bincount(ids.ravel(), minlength=len(palette))[1:]
        start += len(n)
    np.savez_compressed(root / f"{tag}.npz", **arrays)
    table.to_csv(root / f"{root.name}_clusters.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Sample directory containing index.csv")
    cluster(parser.parse_args().root)
