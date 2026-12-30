"""Convert a released 4T1 acquisition to a new ist3d datastore."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tifffile import memmap
from tqdm import tqdm

from ist3d import istDatastore
from ist3d.storage import DEFAULT_DATASTORE_DIR
from ist3d.utils.imageprocessing import estimate_and_apply_illumination
from ist3d.utils.psf import (
    QI2LAB_DEFAULT_IMMERSION_RI,
    QI2LAB_EMISSION_WAVELENGTHS_UM,
    generate_qi2lab_psf,
)

CULTURE = Path(__file__).resolve().parents[1] / "4t1_cell_culture"
COLORS = (473, 561, 650)


def acquisition(source: Path, tissue: bool) -> tuple:
    """Read the released codebook, round order and interleaved TIFF page indices.

    Parameters
    ----------
    source : Path
        Extracted release containing the CSV files.
    tissue : bool
        Include the separate nuclear and cell stains from tissue round nine.
    """
    name = "codebook.csv" if tissue else "codebook_0_C1E1_codebook.csv"
    book = pd.read_csv(source / name).drop(
        columns=["id", "barcode_id"], errors="ignore"
    )
    book = book.rename(columns={"name": "gene_id", "gene_name": "gene_id"})
    org = pd.read_csv(source / "dataorganization.csv").set_index("readoutName")
    bits = list(book.columns[1:])
    z = np.fromstring(org.loc[bits[0], "zPos"].strip("[]"), sep=" ")
    if len(bits) != 16 or not np.allclose(np.diff(z), 1.0):
        raise ValueError("Expected the 16-bit 4T1 panel at 1 µm spacing.")
    order = np.zeros((9 if tissue else 8, 3), dtype=int)
    order[:, 0] = np.arange(1, len(order) + 1)
    pages = np.empty((*order.shape, len(z)), dtype=int)
    pages[:, 0] = np.arange(0, 3 * len(z), 3)
    stains = {}
    for name in bits + (["Nucleus", "Cell"] if tissue else []):
        row = org.loc[name]
        r, c = int(row.imagingRound) - 1, COLORS.index(int(row.color))
        pages[r, c] = np.fromstring(row.frame.strip("[]"), dtype=int, sep=" ")
        if name in bits:
            order[r, c] = bits.index(name) + 1
        else:
            stains[name.lower()] = (r, c)
    if not np.all(np.sort(pages.reshape(len(order), -1)) == np.arange(3 * len(z))):
        raise ValueError("Missing or repeated TIFF pages in dataorganization.csv.")
    return book, order, pages, stains


def convert(source: Path, output: Path, tissue: bool) -> None:
    """Write camera-corrected native ZYX stacks and estimate illumination.

    Parameters
    ----------
    source : Path
        Release directory containing metadata and TIFFs.
    output : Path
        Working directory for a new ist3d datastore.
    tissue : bool
        Use the tissue layout and stage positions in micrometers.
    """
    book, order, pages, stains = acquisition(source, tissue)
    positions = np.loadtxt(source / "positions.csv", delimiter=",", ndmin=2)
    if tissue:
        images = source / "MERFISH_Tissue_raw_unaligned_images/merlin_data"
        scope = json.loads((source / "microscope.json").read_text())
        xy = float(scope["microns_per_pixel"])
    else:
        images = source
        xy = 0.174129  # Measured culture mosaic uses the tissue XY calibration.
        pose = json.loads((CULTURE / "stage.json").read_text())
        positions = (
            np.array(
                [pose["fov_origins_yx_px"][str(i)][::-1] for i in range(len(positions))]
            )
            * xy
        )
        scope = json.loads((source / "microscope_parameters.json").read_text())
        scope.update(pose["orientation"])
    if scope["transpose"] or not (scope["flip_horizontal"] and scope["flip_vertical"]):
        raise ValueError("Unexpected 4T1 camera orientation.")
    path = output / DEFAULT_DATASTORE_DIR
    if path.exists():
        raise FileExistsError(path)
    output.mkdir(parents=True, exist_ok=True)
    ds = istDatastore(path)
    ds.channels_in_data = ["fiducial_473", "readout_561", "readout_650"]
    ds.num_tiles = len(positions)
    ds.codebook = book
    ds.experiment_order = order
    if stains:
        ds.segmentation_sources = stains
    ds.microscope_type = "2D"
    ds.camera_model = "Photometrics Prime 95B 25 mm"
    ds.e_per_ADU = 1 / 1.33
    ds.voxel_size_zyx_um = [1.0, xy, xy]
    ds.na = 1.4
    ds.ri = QI2LAB_DEFAULT_IMMERSION_RI
    width, height = scope["image_dimensions"]
    ds.binning = None
    ds.tile_overlap = (
        None if tissue else float(np.median(pose["overlap_px_range"]) / width)
    )
    spacing = tuple(ds.voxel_size_zyx_um)
    wavelengths = list(
        zip((0.473, 0.561, 0.647), QI2LAB_EMISSION_WAVELENGTHS_UM, strict=True)
    )
    ds.channel_psfs = [
        generate_qi2lab_psf(
            z_depth=pages.shape[-1],
            voxel_size_zyx_um=spacing,
            emission_wavelength_um=em,
            na=ds.na,
            immersion_ri=ds.ri,
        )
        for _, em in wavelengths
    ]
    ds.datastore_state = {"Calibrations": True}
    # The camera affine follows the native stage translation. Keep the TIFF axes.
    camera = np.diag([1.0, -xy / spacing[1], -xy / spacing[2], 1.0])
    camera[1:3, 3] = (np.array([height, width]) - 1) * xy
    for tile, (x, y) in enumerate(tqdm(positions, desc="4T1 FOVs")):
        origin = np.linalg.solve(camera[:3, :3], [0, y, x])
        ds.initialize_tile(tile)
        with ds.batch_updates():
            for r, channels in enumerate(pages):
                raw = memmap(
                    images / f"merFISH_merged_{r + 1:02d}_{tile:03d}.tiff", mode="r"
                )
                if raw.shape != (channels.size, height, width):
                    raise ValueError(
                        f"Unexpected TIFF dimensions for FOV {tile}, round {r + 1}."
                    )
                ds.save_local_stage_position_zyx_um(origin, camera, tile, r)
                for c, indices in enumerate(channels):
                    data = (raw[indices].astype(np.float32) - 100) * ds.e_per_ADU
                    ds.save_local_corrected_image(
                        data.clip(0, 65535).astype(np.uint16),
                        tile=tile,
                        round=r,
                        channel=c,
                        psf_idx=c,
                        gain_correction=True,
                        hotpixel_correction=False,
                        shading_correction=False,
                    )
                    ds.save_local_wavelengths_um(
                        wavelengths[c], tile=tile, round=r, channel=c
                    )
                    del data
    with ds.batch_updates():
        shading = estimate_and_apply_illumination(
            ds, output_path=output / "illuminations.ome.tif"
        )
    ds.channel_shading_maps = shading
    ds.datastore_state = {"Corrected": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=("culture", "tissue"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output, args.sample == "tissue")
