"""Place nonblank experimental calls in one registered XY frame for Laminar."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from laminar_insets import MOP_TILES, TISSUE_WINDOWS
from sweep import WORLD, components, registered, retained

from ist3d import istDatastore
from ist3d.PixelDecoder import PixelDecoder
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.local_registration import round_to_world_affine_zyx_um

SAMPLES = {
    "culture": "4T1-cell-culture",
    "tissue": "4T1-tissue",
    "zhuang": "Zhuang-MOp",
}
METHODS = {
    "iterative": "ist3d-iterative",
    "cosid": "ist3d-cosid",
    "serval": "Serval-CoSiD",
    "merlin": "MERlin",
}


def registered_merlin(ds: istDatastore, source: Path) -> pd.DataFrame:
    """Transform each deposited FOV from stage XY to registered XY in micrometers.

    Parameters
    ----------
    ds : istDatastore
        Globally registered motor cortex.
    source : Path
        Released mouse_sample1_raw directory.
    """
    metadata = source / "additional_files"
    positions = np.loadtxt(metadata / "fov_positions/mouse1_sample1.txt", delimiter=",")
    xy_um = json.loads((metadata / "microscope.json").read_text())["microns_per_pixel"]
    calls = pd.read_csv(
        source / "zhuang_decoded_codewords/spots_mouse1sample1.csv",
        usecols=[*WORLD, "target_molecule_name"],
        dtype={"target_molecule_name": "category"},
    ).rename(columns={"target_molecule_name": "gene_id"})
    z = calls.global_z.to_numpy()
    # The deposit orders planes within each FOV and has no field-ID column.
    boundaries = np.r_[0, np.flatnonzero(np.diff(z) < 0) + 1, len(z)]
    if len(boundaries) - 1 != ds.num_tiles or len(positions) != ds.num_tiles:
        raise ValueError("The deposited FOV blocks do not match the converted sample.")
    xy = calls[["global_x", "global_y"]].to_numpy(copy=True)
    for tile, stage in enumerate(positions):
        start, stop = boundaries[tile : tile + 2]
        local = (xy[start:stop] - stage) / xy_um
        if z[start] != 0 or not np.all((local >= 0) & (local < 2048)):
            raise ValueError(f"MERlin block outside the footprint of field {tile}.")
        pixels = np.column_stack(
            (z[start:stop] / ds.voxel_size_zyx_um[0], local[:, ::-1])
        )
        xy[start:stop] = registered(ds, tile, pixels)[:, 2:0:-1]
    calls[["global_x", "global_y"]] = xy
    return calls


def projection(ds: istDatastore, source: Path, tile: int, root: Path) -> None:
    """Save a native maximum projection and its registered XY edges for a map inset.

    Parameters
    ----------
    ds : istDatastore
        Preprocessed tissue or motor cortex.
    source : Path
        Release directory for aligned Zhuang DAPI images.
    tile : int
        Zero-based comparison field.
    root : Path
        Laminar output directory for this sample.
    """
    if root.name == "Zhuang-MOp":
        org = pd.read_csv(
            source / "additional_files/data_organization_raw.csv",
            encoding="latin1",
            index_col="channelName",
        )
        first, last = map(int, org.at["DAPI", "frames"].strip("[]").split(":"))
        stack = tifffile.imread(
            source / f"mouse1_sample1_raw/aligned_images{tile}.tif",
            key=list(range(first, last + 1)),
        )
        transform = np.eye(4)
    else:
        r, c = ds.segmentation_sources["nucleus"]
        stack = ds.load_local_deconvolved_image(
            tile, round=r, channel=c, return_future=False
        )
        transform = ds.load_local_round_transform_zyx_um(tile, r)
    affine, origin, spacing = ds.load_global_coord_xforms_um(tile)
    _, camera = ds.load_local_stage_position_zyx_um(tile, 0)
    world = round_to_world_affine_zyx_um(origin, camera, affine, transform)
    if not np.allclose(world[:3, :3], np.diag(np.diag(world[:3, :3]))):
        raise ValueError("A rotated nuclear image requires resampling before display.")
    ny, nx = stack.shape[-2:]
    edges = np.array([[0, -0.5, -0.5], [0, ny - 0.5, nx - 0.5]])
    corners = (edges * spacing + origin) @ world[:3, :3].T + world[:3, 3]
    np.savez(
        root / f"nuclei_fov{tile:03d}.npz",
        nuclei=stack.max(axis=0),
        extent=corners[:, [2, 1]].T.ravel(),
    )


def prepare(sample: str, source: Path, output: Path, upstream: bool) -> None:
    """Export the full comparison and the best available Serval cutoff.

    Parameters
    ----------
    sample : str
        Culture, tissue or Zhuang.
    source : Path
        Original release directory.
    output : Path
        Datastore and completed sweep directory.
    upstream : bool
        Use the unmodified upstream Serval objective.
    """
    ds = istDatastore(resolve_datastore_path(output))
    suffix = "-upstream" if upstream else ""
    root = output / ("laminar" + suffix) / SAMPLES[sample]
    brain = sample == "zhuang"
    rows = []
    for area in [3, 2] if brain else [3]:
        directory = output / f"area{area}{suffix}"
        curves = pd.read_csv(directory / "sweep.csv")
        counts = pd.read_csv(directory / "counts.csv", index_col=0)
        for name, curve in curves.groupby("method", sort=False):
            method = name.removesuffix("-upstream")
            if method == "merlin" and area != 2:
                continue
            variants = {"": curve.iloc[-1]}
            if method == "merlin":
                calls = registered_merlin(ds, source)
            else:
                calls = components(ds, sample, name, output, area)
                decoder = PixelDecoder(
                    ds,
                    merfish_bits=ds.num_bits,
                    num_gpus=0,
                    verbose=0,
                    decode_mode="2d",
                )
            serval = method == "serval"
            if serval:
                valid = curve[curve.estimated_fdr_percentage <= 5]
                choice = (
                    valid.gene_transcripts.idxmax()
                    if len(valid)
                    else curve.estimated_fdr_percentage.idxmin()
                )
                variants = {"full": curve.iloc[-1], "cutoff": curve.loc[choice]}
            for variant, point in variants.items():
                if method == "merlin":
                    kept = calls
                    stage = "registered"
                else:
                    selected = (
                        calls
                        if variant != "cutoff"
                        else calls[calls.distance_mean <= point.max_mean_distance]
                    )
                    kept = retained(decoder, selected, serval, not serval or brain)
                    stage = "filtered"
                    if serval:
                        stage = "spatially_collapsed" if brain else "z_collapsed"
                        if not brain:
                            # Preserve local distances through the Serval within-FOV collapse.
                            for tile, idx in kept.groupby("tile_idx").groups.items():
                                pixels = kept.loc[idx, ["z", "y", "x"]].to_numpy(
                                    dtype=float
                                )
                                kept.loc[idx, WORLD] = registered(ds, int(tile), pixels)
                genes = kept.loc[
                    ~kept.gene_id.str.lower().str.startswith("blank"),
                    ["global_x", "global_y", "gene_id"],
                ].copy()
                if (
                    len(genes) != point.gene_transcripts
                    or len(kept) != point.transcripts
                ):
                    raise ValueError(
                        "Recomputed calls differ from the selected sweep endpoint."
                    )
                if variant != "cutoff":
                    np.testing.assert_array_equal(
                        genes.gene_id.value_counts().reindex(
                            counts.index, fill_value=0
                        ),
                        counts[name],
                    )
                genes["gene_id"] = genes.gene_id.cat.remove_unused_categories()
                path = Path(METHODS[method]) / f"{area}-pixels" / variant
                (root / path).mkdir(exist_ok=True, parents=True)
                genes.to_parquet(root / path / "calls.parquet", index=False)
                rows.append(
                    {
                        "directory": str(path),
                        "stage": stage,
                        "distance": point.max_mean_distance,
                        "fdr_percent": point.estimated_fdr_percentage,
                        "genes": len(genes),
                        "blanks": len(kept) - len(genes),
                    }
                )
                del kept, genes
            if method != "merlin":
                del decoder, selected
            del calls
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)
    for tile in {"culture": (), "tissue": TISSUE_WINDOWS, "zhuang": MOP_TILES}[sample]:
        projection(ds, source, tile, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=SAMPLES)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", action="store_true")
    args = parser.parse_args()
    prepare(args.sample, args.source, args.output, args.upstream)
