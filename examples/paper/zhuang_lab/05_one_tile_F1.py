"""
Decode one tile with ist3d and compare its transcripts with MERlin.

Contributor: Shepherd.
"""

import json
from pathlib import Path
from typing import Literal

import pandas as pd
import typer

from ist3d import istDatastore, istDecode
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius

app = typer.Typer(pretty_exceptions_enable=False)


def decode_pixels(
    root_path: Path,
    minimum_pixels: int = 3,
    *,
    decoder: Literal["iterative", "cosid"] = "iterative",
) -> None:
    """Inspect one field with the comparison's normalization and chromatic fit.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment or datastore directory.
    minimum_pixels : int, default 3
        Minimum XY area of the saved comparison in pixels.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    """
    datastore_path = resolve_datastore_path(root_path)
    datastore = istDatastore(datastore_path)
    pixel_decoder = istDecode(
        datastore=datastore,
        decoder=decoder,
        merfish_bits=datastore.num_bits,
        decode_run_key=f"{decoder}-{minimum_pixels}px",
    )

    tile_idx = 0
    calibration = datastore_path.parent / f"{decoder}-chromatic.json"
    previous = datastore.load_chromatic_affine_transforms_zyx_um()
    try:
        datastore.save_chromatic_affine_transforms_zyx_um(
            json.loads(calibration.read_text())
        )
        _image, _scaled, mag, distance, decoded = pixel_decoder.decode_one_tile(
            tile_idx=tile_idx, return_results=True, minimum_pixels=minimum_pixels
        )
    finally:
        datastore.save_chromatic_affine_transforms_zyx_um(previous)
    file_name = datastore_path.parent / (
        "mop/mouse_sample1_raw/zhuang_decoded_codewords/spots_mouse1sample1.csv"
    )
    df_RNA = pd.read_csv(file_name)

    x_min = 3804.87
    x_max = x_min + 2048 * 0.1085
    y_min = 1366.11
    y_max = y_min + 2048 * 0.1085

    mask = df_RNA["global_x"].between(x_min + 10, x_max) & df_RNA["global_y"].between(
        y_min + 10, y_max
    )
    df_RNA_filtered = df_RNA[mask].copy()

    df_RNA_filtered = df_RNA_filtered[
        ~df_RNA_filtered["target_molecule_name"].str.startswith("Blank-")
    ]
    merlin_coords = df_RNA_filtered[["global_z", "global_x", "global_y"]].to_numpy(
        copy=True
    )
    merlin_gene_ids = df_RNA_filtered["target_molecule_name"].to_numpy()
    merlin_coords[:, 1] = merlin_coords[:, 1] - x_min
    merlin_coords[:, 2] = merlin_coords[:, 2] - y_min

    merlin_coords[:, 1] = merlin_coords[:, 1] / 0.1085
    merlin_coords[:, 2] = merlin_coords[:, 2] / 0.1085
    merlin_coords[:, 0] = merlin_coords[:, 0] / 1.5

    fiducial_image = datastore.load_local_fiducial_image(
        tile=tile_idx, round=0, return_future=False
    )

    decoded_spots = pixel_decoder.decoded_barcodes
    ist3d_coords = decoded_spots[["z", "y", "x"]].to_numpy()
    ist3d_gene_ids = decoded_spots["gene_id"].to_numpy()

    results, _, _, _ = calculate_F1_with_radius(
        ist3d_coords, ist3d_gene_ids, merlin_coords, merlin_gene_ids, 15.0
    )

    print(f"F1 score: {results['F1 Score']}")

    from ist3d.viewer.diagnostics import show_diagnostic_images

    show_diagnostic_images(
        {
            "decoded": decoded,
            "fiducial": fiducial_image,
            "magnitude": mag,
            "distance": distance,
        },
        [1, 1, 1],
        points=(
            ("MERlin", merlin_coords, "cyan", "o"),
            ("ist3d", ist3d_coords, "orange", "s"),
        ),
        units="px",
    )


@app.command()
def main(
    root_path: Path,
    decoder: Literal["iterative", "cosid"] = "iterative",
    minimum_pixels: int = 3,
) -> None:
    """Decode and compare one Zhuang tile with MERLIN.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment or datastore directory used for the single-tile comparison.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    minimum_pixels : int, default 3
        Minimum XY area of the saved comparison in pixels.
    """
    root_path = root_path.expanduser().resolve()
    decode_pixels(root_path, minimum_pixels, decoder=decoder)


if __name__ == "__main__":
    app()
