"""Score the seven component mean-distance thresholds after fixed pixel decoding."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from decode import run_key

from ist3d import istDatastore, istDecode
from ist3d.utils.cosine import DEFAULT_DECODE_DISTANCE_THRESHOLD
from ist3d.utils.dataio import resolve_datastore_path

DISTANCES = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, DEFAULT_DECODE_DISTANCE_THRESHOLD)
WORLD = ["global_z", "global_y", "global_x"]


def reference(path: Path, targets: pd.Index) -> pd.Series:
    """Align nonblank targets to XP2474 TPM or the Fang motor-cortex FPKM table.

    Parameters
    ----------
    path : Path
        Original XP2474 CSV or Figure 2 source XLSX.
    targets : pandas.Index
        All genes and blanks in codebook order.
    """
    genes = targets[~targets.str.lower().str.startswith("blank")]
    if path.suffix == ".xlsx":
        table = pd.read_excel(
            path, sheet_name="Figure 2d", usecols=[0, 2], names=["gene", "fpkm"]
        )
        # The source workbook stored March1 as an Excel date.
        table["gene"] = table.gene.replace({datetime(2024, 3, 1): "March1"})
        values = table.set_index("gene").fpkm.reindex(genes).dropna()
        if len(values) != 232:
            raise ValueError("Expected 232 matched motor-cortex genes.")
        return values
    table = pd.read_csv(path, usecols=["gene_symbol", "bulk_exp"])
    values = (
        table[table.gene_symbol.isin(genes)]
        .set_index("gene_symbol")
        .bulk_exp.reindex(genes)
    )
    if values.isna().any():
        raise ValueError("XP2474 must cover every nonblank gene in the panel.")
    return values


def metrics(counts: pd.Series, expression: pd.Series) -> dict:
    """Return the pooled counts, blank-normalized FDR and reference correlation.

    Parameters
    ----------
    counts : pandas.Series
        One count per codeword, including zeros.
    expression : pandas.Series
        Independent sequencing measurements indexed by matched gene.
    """
    blank = counts.index.str.lower().str.startswith("blank")
    n = int(counts.sum())
    b = int(counts[blank].sum())
    matched = counts.loc[expression.index]
    return {
        "transcripts": n,
        "gene_transcripts": n - b,
        "blank_transcripts": b,
        "estimated_fdr_percentage": 100 * b * len(counts) / (n * blank.sum())
        if n
        else np.nan,
        "pearson_r": matched.corr(expression) if matched.nunique() > 1 else np.nan,
    }


def registered(ds: istDatastore, tile: int, pixels: np.ndarray) -> np.ndarray:
    """Apply the tile camera and global transforms to a ZYX pixel array.

    Parameters
    ----------
    ds : istDatastore
        Registered sample.
    tile : int
        Zero-based field index.
    pixels : numpy.ndarray
        Local ZYX coordinates in pixels.
    """
    affine, origin, spacing = ds.load_global_coord_xforms_um(tile)
    _, camera = ds.load_local_stage_position_zyx_um(tile, 0)
    # Compose in the stored precision before rounding registered coordinates to 0.01 µm.
    return np.round(istDecode._warp_pixel(pixels, spacing, origin, affine @ camera), 2)


def components(
    ds: istDatastore, sample: str, method: str, output: Path, area: int
) -> pd.DataFrame:
    """Read native components and place Serval centroids in micrometers.

    Parameters
    ----------
    ds : istDatastore
        Shared datastore with native-to-world transforms.
    sample : str
        Acquisition profile.
    method : str
        Decoder name or Serval output directory name.
    output : Path
        Working directory containing all three runs.
    area : int
        Minimum component size in pixels.
    """
    tables = []
    columns = ["gene_id", "tile_idx", "area", "distance_min", "distance_mean", *WORLD]
    fields = range(ds.num_tiles)
    if sample == "zhuang" and method.startswith("serval"):
        fields = json.loads((output / "fields.json").read_text())["eligible"]
    targets = ds.codebook["gene_id"]
    for tile in fields:
        if method.startswith("serval"):
            path = output / method / f"fov_{tile:03d}_spots.csv.gz"
            table = pd.read_csv(
                path,
                usecols=[
                    "target",
                    "fov",
                    "z",
                    "y",
                    "x",
                    "area",
                    "min_distance",
                    "mean_distance",
                ],
            )
            table = table.loc[table.area >= area].rename(
                columns={
                    "target": "gene_id",
                    "fov": "tile_idx",
                    "min_distance": "distance_min",
                    "mean_distance": "distance_mean",
                }
            )
            pixels = table[["z", "y", "x"]].to_numpy(dtype=float)
            if sample == "zhuang":
                table[WORLD] = registered(ds, tile, pixels)
            else:
                table[WORLD] = pixels * ds.voxel_size_zyx_um
            frame = table[
                columns if sample == "zhuang" else [*columns, "z", "y", "x"]
            ].copy()
        else:
            key = run_key(sample, method, area)
            table = ds.load_local_decoded_spots(tile, decode_run_key=key)
            if "distance_mean" not in table:
                table = table.rename(columns={"mean_distance": "distance_mean"})
            frame = table[[*columns, "magnitude_mean"]].copy()
        frame["gene_id"] = pd.Categorical(frame.gene_id, categories=targets)
        tables.append(frame)
    return pd.concat(tables, ignore_index=True)


def retained(
    decoder: istDecode, table: pd.DataFrame, serval: bool, overlap: bool
) -> pd.DataFrame:
    """Apply the native ist3d collapse and blank filter to a cutoff subset.

    Parameters
    ----------
    decoder : istDecode
        Datastore-bound decoder for physical radii and blank frequencies.
    table : pandas.DataFrame
        Components passing the selected mean distance.
    serval : bool
        Apply only the requested duplicate collapse to Serval predictions.
    overlap : bool
        Also collapse same-gene detections across overlapping tiles.
    """
    # optimize_filtering reloads every local table. Operate on the selected rows here.
    decoder._df_barcodes_loaded = table.reset_index(drop=True)
    decoder._barcodes_filtered = False
    decoder._remove_duplicates_within_tile()
    if overlap:
        decoder._remove_duplicates_in_tile_overlap()
    if serval:
        return decoder._df_barcodes_loaded
    decoder._filter_all_barcodes_blank_fraction(target_gross_misid_rate=0.05)
    return decoder._df_filtered_barcodes


def sweep(
    sample: str,
    output: Path,
    bulk: Path,
    area: int,
    upstream: bool,
    merlin: Path | None,
) -> None:
    """Save curves, full-cutoff gene counts and component sizes for plotting.

    Parameters
    ----------
    sample : str
        Culture, tissue or Zhuang.
    output : Path
        Directory containing the completed method outputs.
    bulk : Path
        Sequencing reference for this panel.
    area : int
        Minimum XY component area in pixels.
    upstream : bool
        Compare to the unmodified upstream Serval objective.
    merlin : Path or None
        Optional deposited Zhuang calls with no component distances or areas.
    """
    ds = istDatastore(resolve_datastore_path(output))
    targets = pd.Index(ds.codebook["gene_id"], name="gene_id")
    expression = reference(bulk, targets)
    rows, sizes = [], {}
    genes = pd.DataFrame(index=targets)
    methods = ["iterative", "cosid", "serval-upstream" if upstream else "serval"]
    for method in methods:
        serval = method.startswith("serval")
        decoder = istDecode(
            ds, merfish_bits=ds.num_bits, decode_mode="2d", num_gpus=0, verbose=0
        )
        calls = components(ds, sample, method, output, area)
        for limit in DISTANCES:
            selected = (
                calls
                if limit == DISTANCES[-1]
                else calls.loc[calls.distance_mean <= limit]
            )
            final = retained(
                decoder, selected, serval, not serval or sample == "zhuang"
            )
            counts = final.gene_id.value_counts().reindex(targets, fill_value=0)
            if counts.sum() != len(final):
                raise ValueError("Unknown codeword in the transcript table.")
            rows.append(
                dict(
                    method=method,
                    max_mean_distance=limit,
                    **metrics(counts, expression),
                )
            )
        genes[method] = counts
        bins = [area - 1, *range(area, 4), 7, 15, np.inf]
        sizes[method] = np.histogram(final.area, bins=np.array(bins) + 0.5)[0]
        del decoder, calls, selected, final
    if merlin is not None:
        counts = pd.Series(0, index=targets, dtype="int64")
        for chunk in pd.read_csv(
            merlin, usecols=["target_molecule_name"], chunksize=500000
        ):
            freq = chunk.target_molecule_name.value_counts()
            counts.loc[freq.index] += freq
        genes["merlin"] = counts
        rows.append(
            dict(
                method="merlin", max_mean_distance=np.nan, **metrics(counts, expression)
            )
        )
    directory = output / (f"area{area}-upstream" if upstream else f"area{area}")
    directory.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / "sweep.csv", index=False)
    genes.loc[~targets.str.lower().str.startswith("blank")].to_csv(
        directory / "counts.csv"
    )
    labels = [*(f"{i} px" for i in range(area, 4)), "4-7 px", "8-15 px", ">15 px"]
    pd.DataFrame(sizes, index=labels).to_csv(directory / "sizes.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["culture", "tissue", "zhuang"])
    parser.add_argument("output", type=Path)
    parser.add_argument("bulk", type=Path)
    parser.add_argument("--area", type=int, choices=[2, 3], default=3)
    parser.add_argument("--merlin", type=Path)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    sweep(args.sample, args.output, args.bulk, args.area, args.upstream, args.merlin)
