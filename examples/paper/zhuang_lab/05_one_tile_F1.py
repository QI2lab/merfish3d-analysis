"""
Decode using qi2lab GPU decoder and (re)-segment cells based on decoded RNA.

Contributor: Shepherd.
"""

from pathlib import Path
from typing import Literal

import pandas as pd
import typer

from ist3d.PixelDecoder import PixelDecoder
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius

app = typer.Typer(pretty_exceptions_enable=False)


def decode_pixels(
    root_path: Path,
    minimum_pixels_per_RNA: int = 7,
    *,
    decoder: Literal["iterative", "cosid"] = "iterative",
    magnitude_threshold: float | tuple[float, float] | None = None,
) -> None:
    """Perform pixel decoding.

    Parameters
    ----------
    root_path : Path
        path to experiment
    minimum_pixels_per_RNA : int
        minimum pixels with same barcode ID required to call a spot. Default = 7.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    magnitude_threshold : float or tuple or None, default None
        CoSiD minimum or ist3d-iterative magnitude range.
    """
    # initialize datastore
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path, validate=False)
    merfish_bits = 22

    # initialize decodor class
    if magnitude_threshold is None:
        magnitude_threshold = (0.2, 10.0) if decoder == "iterative" else 0.75
    pixel_decoder = PixelDecoder(
        datastore=datastore,
        decoder=decoder,
        decode_mode="2d",  # Required for the 1.5 micron axial spacing.
        merfish_bits=merfish_bits,
        num_gpus=1,
        verbose=1,
    )

    tile_idx = 0

    _image, _scaled, mag, distance, decoded = pixel_decoder.decode_one_tile(
        tile_idx=tile_idx,
        display_results=False,
        return_results=True,
        magnitude_threshold=magnitude_threshold,
        minimum_pixels=minimum_pixels_per_RNA,
    )
    file_name = root_path / (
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
    qi2lab_coords = decoded_spots[["tile_z", "tile_y", "tile_x"]].to_numpy()
    qi2lab_gene_ids = decoded_spots["gene_id"].to_numpy()

    results, _, _, _ = calculate_F1_with_radius(
        qi2lab_coords, qi2lab_gene_ids, merlin_coords, merlin_gene_ids, 15.0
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
            ("qi2lab", qi2lab_coords, "orange", "s"),
        ),
        units="px",
    )


@app.command()
def main(root_path: Path, decoder: Literal["iterative", "cosid"] = "iterative") -> None:
    """Decode and compare one Zhuang tile with MERLIN.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment or datastore directory used for the single-tile comparison.
    decoder : {'iterative', 'cosid'}, default 'iterative'
        Decoding strategy.
    """
    root_path = root_path.expanduser().resolve()
    decode_pixels(root_path=root_path, decoder=decoder)


if __name__ == "__main__":
    app()
