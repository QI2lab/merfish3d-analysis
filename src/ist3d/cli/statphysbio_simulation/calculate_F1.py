"""
Calculate F1-score using known ground truth.

Contributions: Shepherd.
"""

from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import typer

from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius

if TYPE_CHECKING:
    from tensorstore import TensorStore

app = typer.Typer()
app.pretty_exceptions_enable = False


@app.command()
def calculate_F1(
    root_path: Path,
    search_radius: float = 1.0,
    decode_run_key: str | None = None,
    gt_path: Path | None = None,
) -> dict:
    """Calculate F1 using ground truth.

    Score the full local axial voxel support, from zero to the number of
    planes times the Z spacing, in micrometers.

    Parameters
    ----------
    root_path : Path
        Experiment directory containing ``GT_spots.csv`` and the datastore.
    search_radius : float, default 1.0
        Euclidean same-gene matching radius in micrometers.
    decode_run_key : str or None
        Optional named decode run to score; None selects the default output.
    gt_path : Path or None
        Ground-truth CSV path; None selects ``root_path / "GT_spots.csv"``.

    Returns
    -------
    results : dict
        F1 score, precision, recall, and match counts.
    """
    # initialize datastore
    datastore_path = resolve_datastore_path(root_path / "sim_acquisition")
    datastore = istDatastore(datastore_path)
    gene_ids = datastore.codebook["gene_id"].to_numpy()
    decoded_spots = datastore.load_global_filtered_decoded_spots(
        decode_run_key=decode_run_key
    )
    if decoded_spots is None:
        raise FileNotFoundError(
            f"Filtered codewords not found for run {decode_run_key!r}."
        )
    if gt_path is None:
        gt_path = root_path / "GT_spots.csv"
    gt_spots = pd.read_csv(gt_path)
    image = cast(
        "TensorStore",
        datastore.load_local_corrected_image(0, round=0, return_future=None),
    )
    planes, height, width = image.shape
    z_step, pixel_size, _ = datastore.voxel_size_zyx_um

    # Decoded coordinates are in world micrometers. The simulation's centered
    # ground truth must undergo the same stage and affine mapping before matching.
    affine, origin, spacing = datastore.load_global_coord_xforms_um(tile=0)
    _, camera = datastore.load_local_stage_position_zyx_um(tile=0, round=0)
    local_to_world = np.asarray(affine) @ np.asarray(camera)
    qi2lab_coords = decoded_spots[["global_z", "global_y", "global_x"]].to_numpy()
    local_coords = (
        np.column_stack((qi2lab_coords, np.ones(len(qi2lab_coords))))
        @ np.linalg.inv(local_to_world).T
    )[:, :3] - origin
    # Compare voxel centers; the half-plane shift follows the transformed Z axis.
    qi2lab_coords = qi2lab_coords + local_to_world[:3, 0] * spacing[0] / 2
    qi2lab_gene_ids = decoded_spots["gene_id"].to_numpy()

    # Extract coordinates and gene_ids from ground truth
    gt_coords = gt_spots[
        ["Z", "X", "Y"]
    ].to_numpy()  # note the transpose, simulation GT is swapped X & Y

    # The simulation origin is the center of the camera's pixel grid.
    gt_coords = gt_coords + np.array([0, height - 1, width - 1]) * (pixel_size / 2)
    gt_gene_ids = gene_ids[(gt_spots["Gene_label"].to_numpy(dtype=int) - 1)]

    # Include the full first and last voxels, beyond their center coordinates.
    z_min_um = 0.0
    z_max_um = planes * z_step
    decoded_z_centers = local_coords[:, 0] + spacing[0] / 2
    qi2lab_keep = (decoded_z_centers >= z_min_um) & (decoded_z_centers <= z_max_um)
    gt_keep = (gt_coords[:, 0] >= z_min_um) & (gt_coords[:, 0] <= z_max_um)
    gt_coords = (gt_coords + origin) @ local_to_world[:3, :3].T + local_to_world[:3, 3]

    results, _, _, _ = calculate_F1_with_radius(
        qi2lab_coords[qi2lab_keep],
        qi2lab_gene_ids[qi2lab_keep],
        gt_coords[gt_keep],
        gt_gene_ids[gt_keep],
        search_radius,
    )

    print("F1 Score Results:")
    print(results)
    return results


def main() -> None:
    """Run the F1 calculation CLI."""
    app()


if __name__ == "__main__":
    main()
