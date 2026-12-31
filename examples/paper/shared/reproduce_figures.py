"""Redraw the paper's plots from measured arrays and tables in Source_data.zip."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import plot_laminar
import plot_laminar_spatial
import plot_psf
from cluster_laminar import SAMPLES, call_sets
from figure_style import apply_style
from figures import COMPARISONS, GRIDS, comparison, grid, pairwise


def reproduce(source: Path, output: Path) -> None:
    """Render the measured arrays and tables with the same plots used by new runs.

    Parameters
    ----------
    source : Path
        Paper source data archive with joint Leiden assignments, crops and calls.
    output : Path
        Destination for the PDFs, ONGs and individual PSF panels.
    """
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive, TemporaryDirectory() as tmp:
        root = Path(tmp)
        with archive.open("processed_psf.npy") as stream:
            plot_psf.plot(np.load(stream), output)
        for tag, name in COMPARISONS.items():
            counts = pd.read_csv(archive.open(f"{tag}_gene_counts.csv"), index_col=0)
            comparison(
                tag,
                pd.read_csv(archive.open(f"{tag}_curves.csv")),
                counts,
                pd.read_csv(archive.open(f"{tag}_sizes.csv"), index_col=0),
                pairwise(counts),
                output / f"{name}_recovery",
            )
        for tag, name in GRIDS.items():
            grid(
                pd.read_csv(archive.open(f"{tag}_grid.csv")),
                output / f"{name}_penalties",
            )
        plot_laminar_spatial.render(pd.read_csv(archive.open("spatial.csv")), output)
        for sample, tag in SAMPLES.items():
            index = pd.read_csv(archive.open(f"{sample}_map_index.csv"))
            if index.directory.to_list() != call_sets(tag):
                raise ValueError(f"Unexpected map order in {sample}.")
            archive.extract(f"{tag}.npz", root)
            if tag != "cells":
                for j in range(1 if tag == "z" else 2):
                    archive.extract(f"crop_{tag}_{j}.npz", root)
                for i, name in enumerate(index.directory):
                    if not name.endswith("/cutoff"):
                        archive.extract(f"calls_{tag}_{i}.npz", root)
            print(f"Rendering {sample} Leiden maps", flush=True)
            plot_laminar.render(root, tag, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to Source_data.zip")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    apply_style()
    reproduce(args.source, args.output)
