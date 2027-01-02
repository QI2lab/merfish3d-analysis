"""Embed the nonblank XY calls for one experimental sample using Laminar-B."""

import argparse
from pathlib import Path

import anndata as ad
import laminar
import numpy as np
import pandas as pd
import torch
from laminar import store


def embed(model: laminar.Laminar, directory: Path, count: int, pitch: int) -> None:
    """Save the native field and the bin embeddings used for Leiden clustering.

    Parameters
    ----------
    model : laminar.Laminar
        Frozen Laminar-B encoder.
    directory : pathlib.Path
        Output directory containing registered transcript positions in µm.
    count : int
        Number of nonblank calls in the original sweep.
    pitch : int
        Side length of the specimen's square query bins in µm.
    """
    path = directory / "field.npz"
    bins = directory / f"bins_{pitch}um.h5ad"
    source = directory / "calls.parquet"
    print(directory, flush=True)
    if not path.exists():
        tx = model.read(source)
        assert tx.n == count
        print("Unknown gene symbols:", tx.unmapped, flush=True)
        # Use the same precision on GPUs without native bfloat16 support.
        field = model.embed(tx, precision="float32")
        assert field.n_embedded == field.n_transcripts == count
        field.save(directory / ".field.npz").replace(path)
        del field, tx
    if not bins.exists():
        field = laminar.Field.load(path)
        assert field.n_embedded == field.n_transcripts == count
        units = field.query(bins=pitch)
        assert units.obs.n_transcripts.sum() == count
        assert np.isfinite(units.obsm["X_laminar"]).all()
        units.write_h5ad(directory / ".bins.h5ad", compression="lzf")
        (directory / ".bins.h5ad").replace(bins)
    saved = ad.read_h5ad(bins, backed="r")
    assert saved.obs.n_transcripts.sum() == count
    assert saved.obsm["X_laminar"].shape == (saved.n_obs, 1024)
    print(f"Saved {count:,} calls in {saved.n_obs:,} bins", flush=True)
    saved.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Sample directory containing index.csv")
    root = parser.parse_args().root
    plan = pd.read_csv(root / "index.csv")
    if root.name == "Zhuang-MOp":
        # The coordinate extent near zero requires a wider float32 boundary search.
        store.SPAN_STEPS = 4096
    encoder = laminar.Laminar.from_pretrained("Elihei/laminar-b", device="cuda")
    for row in plan.itertuples(index=False):
        embed(
            encoder,
            root / row.directory,
            row.genes,
            16 if root.name == "Zhuang-MOp" else 8,
        )
        torch.cuda.empty_cache()
