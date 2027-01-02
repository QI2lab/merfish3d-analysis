"""Measure ist3d parameter sensitivity on the two simulation families."""

import argparse
import sys
from itertools import product
from pathlib import Path

import pandas as pd
from paper_table import write_table

from ist3d import istDatastore, istDecode
from ist3d.cli.statphysbio_simulation.calculate_F1 import calculate_F1
from ist3d.decode import default_magnitude_threshold
from ist3d.utils.cosine import CosineOptimizationConfig
from ist3d.utils.dataio import resolve_datastore_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fishsim"))
from scoring import SCENARIOS, score_field


def tune(source: Path, method: str, *, fishsim: bool) -> pd.DataFrame:
    """Vary one setting at a time, pairing the two CoSiD penalties.

    Parameters
    ----------
    source : Path
        Spacing directory or focused FISHsim scenario containing ground truth.
    method : str
        Iterative or CoSiD normalization.
    fishsim : bool
        Use focused emitter positions and the one-pixel XY matching radius.
    """
    if fishsim:
        truth = pd.read_csv(source / "emitters.tsv.gz", sep="\t")
        acquisition = source.parent / "ufish" / source.name
    else:
        acquisition = source / "sim_acquisition"
    ds = istDatastore(resolve_datastore_path(acquisition))
    key = f"tuning-{method}"
    rows = []

    def measure(decoder: istDecode, **options: float) -> dict:
        """Decode one field and apply the same filtering and matcher as the main run.

        Parameters
        ----------
        decoder : istDecode
            Fitted decoder with a separate tuning run name.
        **options : dict
            Overrides for the final component and pixel cutoffs.
        """
        decoder.decode_one_tile(**options)
        decoder.save_decoded_barcodes()
        decoder.optimize_filtering(assign_to_cells=False)
        if fishsim:
            return score_field(
                ds.load_global_filtered_decoded_spots(decode_run_key=key), truth
            )
        return calculate_F1(
            source, search_radius=max(float(source.name), 1.0), decode_run_key=key
        )

    magnitude = default_magnitude_threshold(method)
    alternatives = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75, 1.0)
    parameters = {
        "Final magnitude": (
            "magnitude_threshold",
            [magnitude, *(v for v in alternatives if v != magnitude)],
        ),
        "Final size": ("minimum_pixels", [3, 2, 4, 5, 7, 9]),
        "Distance": ("distance_threshold", [0.5177, 0.45, 0.5, 0.55]),
        "Fit magnitude": ("magnitude_threshold", [0.75, 0.5, 1.0, 1.5]),
        "Fit minimum": ("minimum_pixels", [5, 2, 3, 7]),
        "Fit maximum": ("maximum_pixels", [12, 8, 16]),
        "U-FISH": ("ufish_threshold", [0.125, 0.05, 0.1, 0.15, 0.2, 0.25]),
    }
    if method == "cosid":
        pairs = list(product((0.01, 0.005, 0.002, 0.001), (2, 1, 0.5, 0.1, 0.01)))
        parameters["L₂ / entropy"] = ("penalties", pairs)
    decoder = istDecode(ds, decoder=method, decode_run_key=key, verbose=0)
    decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    baseline = measure(decoder)
    for name, (option, values) in parameters.items():
        print(source.name, method, name, flush=True)
        for index, value in enumerate(values):
            if index == 0:
                scores = baseline
            elif name in ("Final magnitude", "Final size", "Distance"):
                scores = measure(decoder, **{option: value})
            else:
                settings, fit = {}, {}
                if option == "penalties":
                    settings["cosine_config"] = CosineOptimizationConfig(
                        penalty_l2=value[0], penalty_entropy=value[1]
                    )
                elif option == "ufish_threshold":
                    settings[option] = value
                else:
                    fit[option] = value
                decoder = istDecode(
                    ds, decoder=method, decode_run_key=key, verbose=0, **settings
                )
                try:
                    decoder.optimize_normalization_by_decoding(n_random_tiles=1, **fit)
                except ValueError as error:
                    if (
                        "No pixels met the cosine normalization training criteria"
                        not in str(error)
                    ):
                        raise
                    scores = {"error": str(error)}
                else:
                    scores = measure(decoder)
            rows.append(
                {
                    "decoder": "ist3d-CoSiD"
                    if method == "cosid"
                    else "ist3d-iterative",
                    "field": source.name
                    if fishsim
                    else f"{source.parent.name}/{source.name}",
                    "parameter": name,
                    "value": " / ".join(map(str, value))
                    if isinstance(value, tuple)
                    else str(value),
                    "default": index == 0,
                    **scores,
                }
            )
    return pd.DataFrame(rows)


def summarize(root: Path, trials: pd.DataFrame, *, fishsim: bool) -> None:
    """Rank complete settings by mean F1 with equal weight per field.

    Parameters
    ----------
    root : Path
        Simulation results directory.
    trials : pandas.DataFrame
        Per-field measurements for both ist3d methods.
    fishsim : bool
        Label the ten focused scenarios instead of the six StatPhysBio volumes.
    """
    rows = []
    for (method, parameter), trials_for_parameter in trials.groupby(
        ["decoder", "parameter"], sort=False
    ):
        means = trials_for_parameter.groupby("value", sort=False)["F1 Score"].agg(
            ["count", "mean"]
        )
        valid = means.loc[means["count"] == (10 if fishsim else 6), "mean"]
        default = trials_for_parameter.loc[trials_for_parameter.default, "value"].iloc[
            0
        ]
        best = valid.idxmax()
        rows.append(
            [
                method,
                parameter,
                default,
                f"{valid[default]:.4f}",
                best,
                f"{valid[best]:.4f}",
            ]
        )
    table = pd.DataFrame(
        rows,
        columns=["Decoder", "Parameter", "Default", "Default F₁", "Best", "Best F₁"],
    )
    groups = tuple(table.index[table.Decoder.ne(table.Decoder.shift())][1:])
    table.loc[table.Decoder.duplicated(), "Decoder"] = ""
    sample = "FISHsim" if fishsim else "StatPhysBio"
    fields = "ten focused fields" if fishsim else "six volumes"
    write_table(
        root.parent / "tables" / f"{sample}_tuning",
        trials,
        table,
        "llrrrr",
        f"ist3d parameter tuning on {sample} simulations",
        f"F₁ scores are arithmetic means across the {fields}. "
        "Each row varies one setting around the defaults, with the CoSiD penalties varied jointly. "
        "Fit sizes are XY pixels. Final size counts pixels in 2D or voxels in 3D. "
        "Only settings that fit every field are ranked. Ties favor the default.",
        rules=groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    fishsim = root.name == "fishsim"
    fields = (
        [root / "focused" / scenario for scenario in SCENARIOS]
        if fishsim
        else [
            root / f"example_16bit_{s}" / dz
            for s in ("flat", "cells")
            for dz in ("0.315", "1.0", "1.5")
        ]
    )
    tables = []
    for source in fields:
        for method in ("iterative", "cosid"):
            path = source / f"tuning-{method}.csv"
            if not path.is_file():
                tune(source, method, fishsim=fishsim).to_csv(path, index=False)
            tables.append(pd.read_csv(path, dtype={"value": str}))
    summarize(root, pd.concat(tables, ignore_index=True), fishsim=fishsim)
