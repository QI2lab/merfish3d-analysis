"""One-to-one transcript recovery for single-plane FISHsim images."""

import argparse
from pathlib import Path

import pandas as pd
from download_config import SCENARIOS

from ist3d import istDatastore, istDecode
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


def decode_field(ds: istDatastore, method: str, truth: pd.DataFrame) -> dict:
    """Fit, decode and score one aligned field with the package defaults.

    Parameters
    ----------
    ds : istDatastore
        Registered single-plane field with bundled U-FISH predictions.
    method : str
        Iterative or CoSiD normalization.
    truth : pandas.DataFrame
        Emitters from the corresponding seed-zero simulation.
    """
    decoder = istDecode(ds, decoder=method, decode_run_key=method)
    decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    decoder.decode_one_tile()
    decoder.save_decoded_barcodes()
    decoder.optimize_filtering(assign_to_cells=False)
    return score_field(
        ds.load_global_filtered_decoded_spots(decode_run_key=method), truth
    )


def score(root: Path, minimum_pixels: int = 3) -> pd.DataFrame:
    """Score all three decoders against the same seed-zero emitters.

    Parameters
    ----------
    root : pathlib.Path
        Simulation output containing both PSF windows.
    minimum_pixels : int, default 3
        Smallest final Serval component area in XY pixels.
    """
    rows = []
    for window in ("focused", "defocused"):
        base = root / window
        for name in SCENARIOS:
            folder = base / name
            truth = pd.read_csv(folder / "emitters.tsv.gz", sep="\t")
            native = pd.read_csv(folder / "serval/synthetic/fov_000_spots.csv.gz")
            serval = native.loc[native.area >= minimum_pixels].rename(
                columns={"target": "gene_id"}
            )
            field = {"window": window, "scenario": name}
            ds = istDatastore(resolve_datastore_path(base / "ufish" / name))
            for method, label in (
                ("iterative", "ist3d-iterative"),
                ("cosid", "ist3d-CoSiD"),
            ):
                print(window, name, label, flush=True)
                try:
                    result = decode_field(ds, method, truth)
                except ValueError as error:
                    # A defocused field can supply no fit pixels. Leave its score undefined.
                    if window != "defocused" or not any(
                        reason in str(error)
                        for reason in (
                            "No pixels met the cosine normalization training criteria",
                            "has no positive histogram bins",
                            "No normalization tiles contain fiducial signal",
                        )
                    ):
                        raise
                    result = {"error": str(error)}
                rows.append({**field, "method": label, **result})
            rows.append(
                {**field, "method": "Serval-CoSiD", **score_field(serval, truth)}
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    score(root).to_csv(root / "recovery.csv", index=False)
