"""Compare Laminar directions and original transcript counts on matched XY grids."""

import argparse
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SIZES = (8, 16, 32, 64, 128)
ITERATIVE = "ist3d-iterative"
COSID = "ist3d-cosid"
SERVAL = "Serval-CoSiD"
CUTOFF = "Serval-CoSiD cutoff"
MERLIN = "MERlin"


def query_field(source: Path, labels: Path, total: int) -> tuple:
    """Pool the saved field and original gene identities at five physical scales.

    Parameters
    ----------
    source : pathlib.Path
        Directory with the 8 µm field and reference 16 µm queries.
    labels : pathlib.Path
        Verified nonblank calls in the original embedding order.
    total : int
        Nonblank transcript count at the selected endpoint.
    """
    import laminar

    field = laminar.Field.load(source / "field.npz")
    assert field.n_transcripts == field.n_embedded == total
    assert field.lattice_um == 8 and field.d == 1024
    assert field.meta["offsets"] == 8 and field.meta["precision"] == "float32"
    assert field.model_info["model"] == "Elihei/laminar-b"
    assert field.model_info["weights_version"] == "1.0"
    calls = pd.read_parquet(labels)
    assert len(calls) == total
    for axis in ("x", "y"):
        np.testing.assert_array_equal(
            calls[f"global_{axis}"].to_numpy(np.float32), getattr(field, axis)
        )
    # Laminar groups out-of-vocabulary genes under <unk>. Retain the original
    # codebook labels for counting only, leaving the embedding sums unchanged.
    genes = pd.Index(calls.gene_id.unique()).astype(str).sort_values()
    assert not genes.str.lower().str.startswith("blank").any()
    ids = genes.get_indexer(calls.gene_id)
    assert ids.min() >= 0
    field.attach_counts(
        ids + 3, field.gene_names[:3] + list(genes), field.unk, field.model_info
    )
    expected = np.bincount(ids)
    del calls, ids
    grids = {}
    for width in SIZES:
        units = field.query(bins=width)
        assert units.uns["laminar"]["exact"] and units.var_names.equals(genes)
        coords = units.obsm["lattice"]
        directions = units.obsm["X_laminar"]
        counts = units.X.toarray()
        np.testing.assert_array_equal(counts.sum(0, dtype=np.int64), expected)
        np.testing.assert_array_equal(
            counts.sum(1, dtype=np.int64), units.obs.n_transcripts
        )
        np.testing.assert_allclose(
            np.einsum("ij,ij->i", directions, directions), 1, atol=2e-6
        )
        if width == 16:
            with h5py.File(source / "bins.h5ad") as ref:
                np.testing.assert_array_equal(coords, ref["obsm/lattice"][:])
                np.testing.assert_array_equal(
                    units.obs.n_transcripts, ref["obs/n_transcripts"][:]
                )
                np.testing.assert_array_equal(directions, ref["obsm/X_laminar"][:])
        index = pd.MultiIndex.from_arrays(coords.T, names=("x", "y"))
        assert index.is_unique
        grids[width] = (index, directions, counts)
        del units
    return genes, grids


def embedding_r(a: np.ndarray, b: np.ndarray, i: np.ndarray, j: np.ndarray) -> float:
    """Return the centered correlation of two aligned embedding matrices.

    Parameters
    ----------
    a : numpy.ndarray
        Unit regional embeddings for the first method.
    b : numpy.ndarray
        Unit regional embeddings for the second method.
    i : numpy.ndarray
        Matched lattice row indices in a.
    j : numpy.ndarray
        Corresponding lattice row indices in b.
    """
    n = len(i)
    mean_a = np.zeros(a.shape[1])
    mean_b = np.zeros(b.shape[1])
    aa = bb = ab = 0.0
    # Accumulate moments by row block to avoid copying both full 1024-D fields.
    for start in range(0, n, 4096):
        stop = start + 4096
        x = a[i[start:stop]].astype(np.float64)
        y = b[j[start:stop]].astype(np.float64)
        mean_a += x.sum(0) / n
        mean_b += y.sum(0) / n
        aa += np.einsum("ij,ij->", x, x)
        bb += np.einsum("ij,ij->", y, y)
        ab += np.einsum("ij,ij->", x, y)
    aa -= n * (mean_a @ mean_a)
    bb -= n * (mean_b @ mean_b)
    ab -= n * (mean_a @ mean_b)
    return ab / np.sqrt(aa * bb) if aa > 0 and bb > 0 else np.nan


def count_r(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Return density and gene-wise spatial Pearson correlations.

    Parameters
    ----------
    x : numpy.ndarray
        Counts by bin and gene in the first method.
    y : numpy.ndarray
        Counts by bin and gene in the second method.
    """
    density = np.corrcoef(x.sum(axis=1), y.sum(axis=1))[0, 1]
    n = len(x)
    sx = x.sum(0, dtype=np.float64)
    sy = y.sum(0, dtype=np.float64)
    xx = n * np.einsum("ij,ij->j", x, x, dtype=np.float64) - sx * sx
    yy = n * np.einsum("ij,ij->j", y, y, dtype=np.float64) - sy * sy
    xy = n * np.einsum("ij,ij->j", x, y, dtype=np.float64) - sx * sy
    values = np.full(len(sx), np.nan)
    np.divide(xy, np.sqrt(xx * yy), out=values, where=(xx > 0) & (yy > 0))
    return density, values


def compare(a: tuple, b: tuple, common: pd.MultiIndex | None) -> tuple:
    """Measure agreement on shared sites or the two-map count union.

    Parameters
    ----------
    a : tuple
        Lattice, regional embeddings and count matrix for the first decoder.
    b : tuple
        Corresponding arrays for the second decoder.
    common : pandas.MultiIndex or None
        Shared nonempty XY bins. None selects the pairwise union, with zero
        counts for missing sites and no imputation of embedding directions.
    """
    ia, va, ca = a
    ib, vb, cb = b
    overlap = len(ia.intersection(ib, sort=False))
    coverage = {
        "bins_a": len(ia),
        "bins_b": len(ib),
        "bins_both": overlap,
        "bins_either": len(ia) + len(ib) - overlap,
    }
    if common is None:
        index = ia.union(ib, sort=False)
        x, y = (np.zeros((len(index), ca.shape[1]), dtype=np.float32) for _ in range(2))
        x[index.get_indexer(ia)] = ca
        y[index.get_indexer(ib)] = cb
        r = np.nan
    else:
        i, j = ia.get_indexer(common), ib.get_indexer(common)
        assert i.min() >= 0 and j.min() >= 0
        r = embedding_r(va, vb, i, j)
        x, y = ca[i], cb[j]
    density, values = count_r(x, y)
    quartiles = np.nanpercentile(values, [25, 50, 75])
    return {
        "bins": len(x),
        **coverage,
        "embedding_r": r,
        "median_gene_r": quartiles[1],
        "gene_r_q25": quartiles[0],
        "gene_r_q75": quartiles[2],
        "genes_defined": np.isfinite(values).sum(),
        "genes_total": len(values),
        "density_r": density,
    }, values


def read_sample(base: Path) -> tuple:
    """Read the five exact grid queries for each registered field.

    Parameters
    ----------
    base : Path
        Sample directory containing the Laminar outputs and spatial calls.
    """
    expected = pd.read_csv(base / "index.csv", index_col="directory")
    grids = {size: {} for size in SIZES}
    genes = None
    for name, row in expected.iterrows():
        method, area, *extra = name.split("/")
        if extra == ["cutoff"]:
            method = CUTOFF
        minimum = int(area.split("-")[0])
        print(base.name, method, minimum, flush=True)
        symbols, results = query_field(
            base / name, base / name / "calls.parquet", row.genes
        )
        if genes is None:
            genes = symbols
        if not genes.equals(symbols):
            raise ValueError(
                "The same gene panel is required for every spatial comparison."
            )
        for width, values in results.items():
            grids[width][method, minimum] = values
    return genes, grids


def shared(data: dict, keys: list) -> pd.MultiIndex:
    """Intersect the occupied XY sites of selected fields.

    Parameters
    ----------
    data : dict
        Grid queries keyed by method and minimum area.
    keys : list
        Fields defining the comparison footprint.
    """
    index = data[keys[0]][0]
    for key in keys[1:]:
        index = index.intersection(data[key][0], sort=False)
    return index


def comparisons(data: dict, minimum: int) -> Iterator[tuple]:
    """Select the same tissue locations for each comparison.

    Parameters
    ----------
    data : dict
        All full and cutoff fields of one sample and scale.
    minimum : int
        Inclusive area minimum in pixels for the non-reference decoders.
    """
    full = [key for key in data if key[0] != CUTOFF]
    methods = [(method, minimum) for method in (ITERATIVE, COSID, SERVAL)]
    reference = (MERLIN, 2)
    main = methods + ([reference] if reference in data else [])
    cutoff = (CUTOFF, minimum)
    with_cutoff = [*main, cutoff]
    yield "full", shared(data, full), combinations(main, 2)
    yield "cutoff_control", shared(data, [*full, cutoff]), combinations(with_cutoff, 2)
    yield "pair_union", None, combinations(with_cutoff, 2)


def score(sample: str, genes: pd.Index, grids: dict, directory: Path) -> None:
    """Write correlations, shared coverage and individual gene scores.

    Parameters
    ----------
    sample : str
        Experimental sample identifier.
    genes : pandas.Index
        Gene symbols in count-column order.
    grids : dict
        Matched field queries by bin side length in µm.
    directory : pathlib.Path
        Destination of the summary and per-gene CSV files.
    """
    brain = sample == "Zhuang-MOp"
    summary, values = [], []
    for width, all_sites in grids.items():
        regions = {"whole": all_sites}
        if brain:
            # Fixed bounds of the lower-middle section shown in the two enlargements.
            section = {}
            for key, (index, v, c) in all_sites.items():
                x, y = (
                    (index.get_level_values(d).to_numpy() + 0.5) * width
                    for d in ("x", "y")
                )
                keep = (x >= 104) & (x < 2744) & (y >= -4032) & (y < -1200)
                section[key] = (index[keep], v[keep], c[keep])
            regions["lower_middle"] = section
        for region, data in regions.items():
            for minimum in (2, 3) if brain else (3,):
                for support, common, pairs in comparisons(data, minimum):
                    for a, b in pairs:
                        key = {
                            "sample": sample,
                            "region": region,
                            "minimum_pixels": minimum,
                            "bin_um": width,
                            "support": support,
                            "method_a": a[0],
                            "method_b": b[0],
                        }
                        stats, individual = compare(data[a], data[b], common)
                        summary.append({**key, **stats})
                        values.append(
                            pd.DataFrame(
                                {**key, "gene": genes, "pearson_r": individual}
                            )
                        )
        print(sample, width, "µm", len(summary), "comparisons", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(
        directory / "summary.csv", index=False, float_format="%.9g"
    )
    pd.concat(values, ignore_index=True).to_csv(
        directory / "per_gene.csv", index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Sample directory containing index.csv")
    root = parser.parse_args().root
    genes, grids = read_sample(root)
    score(root.name, genes, grids, root / "spatial")
