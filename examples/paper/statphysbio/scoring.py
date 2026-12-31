"""Score the three simulation pipelines against the same ground truth."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ist3d import istDatastore, istDecode
from ist3d.cli.statphysbio_simulation.calculate_F1 import calculate_F1
from ist3d.utils.dataio import resolve_datastore_path


def score_serval(source: Path, path: Path, minimum_pixels: int = 2) -> dict:
    """Collapse adjacent-plane calls and use the same matcher as ist3d.

    Parameters
    ----------
    source : Path
        Simulation spacing directory containing the converted acquisition.
    path : Path
        Plane-wise Serval spot table for the field.
    minimum_pixels : int, default 2
        Smallest final Serval component area in XY pixels.
    """
    ds = istDatastore(resolve_datastore_path(source / "sim_acquisition"))
    table = (
        pd.read_csv(path)
        .query("area >= @minimum_pixels")
        .rename(
            columns={
                "target": "gene_id",
                "fov": "tile_idx",
                "min_distance": "distance_min",
            }
        )
    )
    affine, origin, spacing = ds.load_global_coord_xforms_um(0)
    _, camera = ds.load_local_stage_position_zyx_um(0, 0)
    table[["global_z", "global_y", "global_x"]] = istDecode._warp_pixel(
        table[["z", "y", "x"]].to_numpy(float), spacing, origin, affine, camera
    )
    decoder = istDecode(ds, merfish_bits=ds.num_bits, num_gpus=0, verbose=0)
    # Include every adjacent pair despite floating-point subtraction at large Z.
    planes = ds.load_local_corrected_image(0, round=0, return_future=None).shape[0]
    radius = np.diff(np.arange(planes) * spacing[0]).max()
    calls = decoder._remove_duplicates_within_tile(
        table, radius_xy=3 * spacing[2], radius_z=radius
    )
    ds.save_global_filtered_decoded_spots(calls, decode_run_key="serval")
    return calculate_F1(
        source, search_radius=max(1.0, float(spacing[0])), decode_run_key="serval"
    )


def score(root: Path) -> pd.DataFrame:
    """Collect the two ist3d runs and score Serval for each released volume.

    Parameters
    ----------
    root : Path
        Output root containing six converted simulation directories.
    """
    rows = []
    for sample in ("flat", "cells"):
        for spacing in ("0.315", "1.0", "1.5"):
            source = root / f"example_16bit_{sample}" / spacing
            scores = pd.read_csv(source / "decoder_scores.csv").to_dict("records")
            folder = source / "serval/default"
            scores.append(
                {
                    "method": "Serval-CoSiD",
                    "seconds": float((folder / "seconds.txt").read_text()),
                    **score_serval(source, folder / "fov_000_spots.csv.gz"),
                }
            )
            rows.extend(
                dict(sample=sample, dz_um=float(spacing), **result) for result in scores
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    score(root).to_csv(root / "recovery.csv", index=False)
