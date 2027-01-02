"""
Compare cell-assigned ist3d transcripts with deposited MERlin calls.

Match ist3d ZXY coordinates to MERlin ZYX coordinates for this acquisition.

Contributors: Shepherd, Codex.
"""

from pathlib import Path
from pprint import pp

import pandas as pd
import typer

from ist3d import istDatastore
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.metrics import calculate_F1_with_radius

app = typer.Typer(pretty_exceptions_enable=False)


def load_ist3d_transcripts_within_cells(
    specified_dir: Path, decode_run_key: str
) -> pd.DataFrame:
    """Load filtered decoded features and keep only transcripts assigned to cells.

    Parameters
    ----------
    specified_dir : Path
        Experiment, datastore, Parquet, or gzipped CSV path containing decoded spots.
    decode_run_key : str
        Named area comparison when reading a datastore.
    """
    if specified_dir.is_file():
        if specified_dir.suffixes[-2:] == [".csv", ".gz"]:
            transcripts_df = pd.read_csv(specified_dir)
        else:
            transcripts_df = pd.read_parquet(specified_dir)
    else:
        datastore = istDatastore(resolve_datastore_path(specified_dir))
        transcripts_df = datastore.load_global_filtered_decoded_spots(
            decode_run_key=decode_run_key
        )
        if transcripts_df is None:
            raise FileNotFoundError("Filtered decoded features not found in datastore.")

    required_columns = {
        "gene_id",
        "global_z",
        "global_y",
        "global_x",
        "cell_id",
    }
    missing_columns = sorted(required_columns - set(transcripts_df.columns))
    if missing_columns:
        raise ValueError(
            f"Missing required columns in {specified_dir}: {missing_columns}"
        )

    transcripts_df = transcripts_df.copy()
    transcripts_df["cell_id"] = pd.to_numeric(
        transcripts_df["cell_id"], errors="coerce"
    )
    transcripts_df = transcripts_df.loc[transcripts_df["cell_id"] > 0].copy()
    transcripts_df = transcripts_df.loc[
        ~transcripts_df["gene_id"].astype(str).str.lower().str.startswith("blank")
    ].copy()

    return transcripts_df


def calculate_F1(
    specified_dir: Path,
    merlin_path: Path,
    search_radius: float,
    decode_run_key: str,
) -> dict:
    """Calculate F1 using filtered decoded spots and MERLIN ground truth.

    Parameters
    ----------
    specified_dir : Path
        Experiment, datastore, or decoded-spots table path.
    merlin_path : Path
        MERLIN reference CSV containing global coordinates and molecule names.
    search_radius : float
        Maximum distance in microns between matching transcripts.
    decode_run_key : str
        Named decoder and component area to compare with MERlin.
    """
    ist3d_spots = load_ist3d_transcripts_within_cells(specified_dir, decode_run_key)
    ist3d_coords = ist3d_spots[["global_z", "global_x", "global_y"]].to_numpy()
    ist3d_gene_ids = ist3d_spots["gene_id"].to_numpy()

    merlin_spots = pd.read_csv(merlin_path)
    merlin_coords = merlin_spots[["global_z", "global_y", "global_x"]].to_numpy()
    merlin_gene_ids = merlin_spots["target_molecule_name"].to_numpy()

    results, _, _, _ = calculate_F1_with_radius(
        ist3d_coords, ist3d_gene_ids, merlin_coords, merlin_gene_ids, search_radius
    )

    print(f"Number of ist3d transcripts within cells: {len(ist3d_spots)}")
    print(f"Number of Zhuang spots: {len(merlin_spots)}")

    return results


@app.command()
def main(root_path: Path, decode_run_key: str = "iterative-3px") -> None:
    """Compare Zhuang decoded spots with MERLIN using a 3 µm search radius.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment directory containing the datastore and MERLIN reference.
    decode_run_key : str, default "iterative-3px"
        Named area comparison from the paired decode.
    """
    root_path = root_path.expanduser().resolve()
    merlin_spots_path = root_path / Path(
        r"mop/mouse_sample1_raw/zhuang_decoded_codewords/spots_mouse1sample1.csv"
    )
    results = calculate_F1(root_path, merlin_spots_path, 3.0, decode_run_key)
    pp(results)


if __name__ == "__main__":
    app()
