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


def preprocess(source: Path) -> float:
    """Convert a simulation and return the preprocessing time in seconds.

    Parameters
    ----------
    source : Path
        Spacing directory containing aligned_1.tiff and GT_spots.csv.
    """
    acquisition = source / "sim_acquisition"
    if (acquisition / DEFAULT_DATASTORE_DIR).exists():
        raise FileExistsError("Use a fresh simulation directory for the comparison.")
    convert_simulation(source)
    convert_data(acquisition)
    start = perf_counter()
    preprocess_simulation(acquisition)
    return perf_counter() - start


def decode(source: Path, preprocessing: float) -> None:
    """Score both methods including shared preprocessing in each runtime.

    Parameters
    ----------
    source : Path
        Simulation directory containing the registered acquisition.
    preprocessing : float
        Wall time in seconds for registration, deconvolution and U-FISH.
    """
    dz = float(
        pd.read_csv(source / "scan_metadata.csv").iloc[0]["axial_step_size [micron]"]
    )
    acquisition = source / "sim_acquisition"
    rows = []
    for method in ("iterative", "cosid"):
        start = perf_counter()
        decode_pixels(acquisition, decoder=method, decode_run_key=method)
        seconds = preprocessing + perf_counter() - start
        score = calculate_F1(source, search_radius=max(dz, 1.0), decode_run_key=method)
        name = "ist3d-CoSiD" if method == "cosid" else "ist3d-iterative"
        rows.append({"method": name, "seconds": seconds, **score})
    pd.DataFrame(rows).to_csv(source / "decoder_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    decode(source, preprocess(source))
