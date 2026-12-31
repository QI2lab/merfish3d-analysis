"""Preprocess one simulation and score the two named ist3d runs."""

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from ist3d.cli.statphysbio_simulation.calculate_F1 import calculate_F1
from ist3d.cli.statphysbio_simulation.convert_simulation_to_experiment import (
    convert_simulation,
)
from ist3d.cli.statphysbio_simulation.convert_to_datastore import convert_data
from ist3d.cli.statphysbio_simulation.decode import decode_pixels
from ist3d.cli.statphysbio_simulation.register_and_deconvolve import (
    preprocess_simulation,
)
from ist3d.storage import DEFAULT_DATASTORE_DIR


def run(source: Path) -> None:
    """Preprocess one spacing and time each method including shared preprocessing.

    Parameters
    ----------
    source : Path
        Spacing directory containing aligned_1.tiff and GT_spots.csv.
    """
    dz = float(
        pd.read_csv(source / "scan_metadata.csv").iloc[0]["axial_step_size [micron]"]
    )
    acquisition = source / "sim_acquisition"
    if (acquisition / DEFAULT_DATASTORE_DIR).exists():
        raise FileExistsError("Use a fresh simulation directory for the comparison.")
    convert_simulation(source)
    convert_data(acquisition)
    start = perf_counter()
    preprocess_simulation(acquisition)
    preprocessing = perf_counter() - start
    rows = []
    for method in ("iterative", "cosid"):
        start = perf_counter()
        decode_pixels(
            acquisition,
            decoder=method,
            decode_run_key=method,
            minimum_pixels_per_RNA=9 if dz < 0.5 else 3,
            decode_mode="3d" if dz < 0.5 else "2d",
        )
        seconds = preprocessing + perf_counter() - start
        score = calculate_F1(source, search_radius=max(dz, 1.0), decode_run_key=method)
        rows.append({"method": f"ist3d-{method}", "seconds": seconds, **score})
    pd.DataFrame(rows).to_csv(source / "decoder_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source)
