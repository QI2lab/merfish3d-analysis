"""Score Serval components and compare simulation recovery across axial spacings."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ist3d import istDatastore
from ist3d.cli.statphysbio_simulation.calculate_F1 import calculate_F1
from ist3d.PixelDecoder import PixelDecoder
from ist3d.utils.dataio import resolve_datastore_path


def score_serval(source: Path, path: Path, key: str) -> dict:
    """Collapse adjacent-plane calls and use the same matcher as ist3d.

    Parameters
    ----------
    source : Path
        Simulation spacing directory containing the converted acquisition.
    path : Path
        Plane-wise Serval spot table for the field.
    key : str
        Separate datastore run name for these calls.
    """
    ds = istDatastore(
        resolve_datastore_path(source / "sim_acquisition"), validate=False
    )
    table = (
        pd.read_csv(path)
        .query("area >= 3")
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
    table[["global_z", "global_y", "global_x"]] = PixelDecoder._warp_pixel(
        table[["z", "y", "x"]].to_numpy(float), spacing, origin, affine, camera
    )
    decoder = PixelDecoder(ds, merfish_bits=ds.num_bits, num_gpus=0, verbose=0)
    decoder._df_barcodes_loaded = table
    # Include every adjacent pair despite floating-point subtraction at large Z.
    planes = ds.image_shape(ds.local_image_path(0, "corrected_data", round=0))[0]
    radius = np.diff(np.arange(planes) * spacing[0]).max()
    decoder._remove_duplicates_within_tile(radius_xy=3 * spacing[2], radius_z=radius)
    ds.save_global_filtered_decoded_spots(
        decoder._df_barcodes_loaded, decode_run_key=key
    )
    return calculate_F1(
        source, search_radius=max(1.0, float(spacing[0])), decode_run_key=key
    )


def compare(root: Path, upstream: bool) -> None:
    """Plot available simulation cases and save the underlying counts and scores.

    Parameters
    ----------
    root : Path
        Extracted directory containing the cells and flat simulations.
    upstream : bool
        Read the unmodified Serval objective runs.
    """
    folder = "serval-upstream" if upstream else "serval"
    rows = []
    for sample in ("cells", "flat"):
        for spacing in ("0.315", "1.0", "1.5"):
            source = root / f"example_16bit_{sample}" / spacing
            if not (source / "decoder_scores.csv").exists():
                continue
            scores = pd.read_csv(source / "decoder_scores.csv").to_dict("records")
            for path in sorted((source / folder).glob("*/fov_000_spots.csv.gz")):
                key = f"{folder}-{path.parent.name}"
                scores.append({"method": key, **score_serval(source, path, key)})
            rows.extend(
                dict(sample=sample, dz_um=float(spacing), **score) for score in scores
            )
    if not rows:
        raise FileNotFoundError(
            "Run run_decoders.py on at least one simulation spacing first."
        )
    data = pd.DataFrame(rows)
    output = root / ("recovery-upstream" if upstream else "recovery")
    data.to_csv(output.with_suffix(".csv"), index=False)
    samples = list(data.groupby("sample", sort=False))
    fig, axes = plt.subplots(
        len(samples),
        3,
        figsize=(13, 4 * len(samples)),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for row, (sample, values) in zip(axes, samples, strict=True):
        row[0].set_ylabel("Cells" if sample == "cells" else "Uniform")
        for ax, metric in zip(row, ("Precision", "Recall", "F1 Score"), strict=True):
            for i, (method, series) in enumerate(values.groupby("method", sort=False)):
                ax.plot(
                    series.dz_um,
                    series[metric],
                    ["o-", "s--", "^:", "D-.", "v-"][i],
                    color=str(i * 0.12),
                    lw=2.5,
                    ms=8,
                    mfc="white",
                    label=method,
                )
            ax.set(
                ylim=(-0.02, 1.03),
                xticks=[0.315, 1.0, 1.5],
                xlabel="Axial spacing (µm)",
                title=metric,
            )
    handles = {line.get_label(): line for ax in axes[:, 0] for line in ax.lines}
    fig.legend(handles.values(), handles.keys(), loc="outside right center")
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    compare(args.root, args.upstream)
