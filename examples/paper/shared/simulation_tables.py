"""Prepare the F1 and full scoring tables from measured simulation results."""

import argparse
from pathlib import Path

import pandas as pd
from paper_table import write_table

from ist3d.decode import default_magnitude_threshold


def ist3d_cutoffs() -> str:
    """Describe the final pixel gates used in both simulations."""
    return (
        "Both ist3d decoders used a U-FISH cutoff of 0.125. "
        f"The minimum final magnitude was {default_magnitude_threshold('iterative')} "
        f"for ist3d-iterative and {default_magnitude_threshold('cosid')} for ist3d-CoSiD. "
    )


def statphysbio(scores: pd.DataFrame, output: Path) -> None:
    """Report uniform and cell-distributed recovery by axial spacing.

    Parameters
    ----------
    scores : pandas.DataFrame
        Matched counts, scores and measured times for all six volumes.
    output : Path
        Destination for the two manuscript tables.
    """
    data = scores.rename(
        columns={
            "method": "decoder",
            "sample": "distribution",
            "dz_um": "spacing_um",
            "Precision": "precision",
            "Recall": "recall",
            "F1 Score": "f1",
        }
    )
    data["distribution"] = data.distribution.replace("flat", "uniform")
    data["match_radius_um"] = data.spacing_um.clip(lower=1.0)
    data = data[
        [
            "decoder",
            "distribution",
            "spacing_um",
            "match_radius_um",
            "precision",
            "recall",
            "f1",
            "seconds",
        ]
    ]
    data = data.sort_values("decoder", key=lambda s: pd.factorize(s)[0], kind="stable")
    names = {"uniform": "Uniform", "cells": "Cell-distributed"}
    conditions = [
        f"{name}, {dz} µm" for name in names.values() for dz in (0.315, 1.0, 1.5)
    ]
    data.index = (
        data.distribution.map(names) + ", " + data.spacing_um.astype(str) + " µm"
    )
    main = data.pivot(columns="decoder", values="f1").loc[
        conditions, data.decoder.unique()
    ]
    main = main.rename_axis("Condition").reset_index()
    display = main.copy()
    display[main.columns[1:]] = main.iloc[:, 1:].map("{:.3f}".format)
    caption = (
        "Each volume contained 1,200 uniformly distributed RNAs or 600 RNAs distributed among cells. "
        "The corresponding scoring sets contained 1,199 and 599 RNAs. "
        "The 16-bit codebook contained 130 RNA codewords and 10 blanks, with Hamming weight 4 and minimum Hamming distance 4. "
        "Each of eight imaging rounds encoded two bits at 580 and 640 nm. "
        "The simulated microscope paired an 80\N{MULTIPLICATION SIGN} objective (NA 1.4) with a camera "
        "(6.5 µm pixel pitch, 500 ADU offset, 1.0 e⁻/ADU gain). "
        "All decoders used a distance threshold of 0.5177. "
        "Both ist3d decoders required three voxels at 0.315 µm spacing and three pixels at 1.0 and 1.5 µm. "
        f"{ist3d_cutoffs()}"
        "The L₂ and entropy penalties were 0.01 and 2 for ist3d-CoSiD. "
        "Corrected Serval-CoSiD used a three-pixel minimum, a minimum magnitude of 1 and zero penalties."
    )
    write_table(
        output / "StatPhysBio_F1",
        main,
        display,
        "lccc",
        "F₁ scores for StatPhysBio MERFISH simulations at three axial spacings",
        caption,
        rules=(3,),
    )
    full = data.drop(columns="match_radius_um").copy()
    full["decoder"] = data.decoder.mask(data.decoder.duplicated(), "")
    full["distribution"] = data.distribution.map(names).mask(
        data.duplicated(["decoder", "distribution"]), ""
    )
    for col in ("precision", "recall", "f1"):
        full[col] = data[col].map("{:.3f}".format)
    full["seconds"] = data.seconds.map("{:.1f}".format)
    full.columns = [
        "Decoder",
        "Distribution",
        "Spacing (µm)",
        "Precision",
        "Recall",
        "F₁",
        "Time (s)",
    ]
    write_table(
        output / "StatPhysBio_full",
        data,
        full,
        "llrrrrr",
        "Precision, recall, F₁ scores and processing times for StatPhysBio MERFISH simulations",
        caption + " Processing times exclude conversion and scoring.",
        rules=(6, 12),
    )


def fishsim(scores: pd.DataFrame, output: Path) -> None:
    """Pair defocused and focused measurements by scenario and method.

    Parameters
    ----------
    scores : pandas.DataFrame
        Matched counts and scores for the twenty FISHsim fields.
    output : Path
        Destination for the two manuscript tables.
    """
    scenarios = [
        "Baseline",
        "Reduced contrast",
        "Low photon count",
        "Very low contrast",
        "Uniform photon count",
        "8% bit dropout",
        "15% bit dropout",
        "5% bit addition",
        "Mixed degradation",
        "Combined degradation",
    ]
    scores["calls"] = scores["True Positives"] + scores["False Positives"]
    scores["scenario"] = scores.scenario.str.removeprefix("scenario").astype(int)
    scores = scores.rename(
        columns={
            "method": "decoder",
            "Precision": "precision",
            "Recall": "recall",
            "F1 Score": "f1",
        }
    )
    methods = scores.decoder.unique()
    frame = scores.set_index(["decoder", "scenario", "window"])
    main = pd.DataFrame(
        {"Condition": [f"{i}. {name}" for i, name in enumerate(scenarios, 1)]}
    )
    display = main.copy()
    full, rows = [], []
    for method in methods:
        pairs, formatted = [], []
        for i, name in enumerate(scenarios, 1):
            focused = frame.loc[method, i, "focused"]
            defocused = frame.loc[method, i, "defocused"]
            record = {"decoder": method, "scenario": i, "condition": name}
            row = [method if i == 1 else "", str(i), name]
            for key in ("precision", "recall", "f1", "calls"):
                a, b = focused[key], defocused[key]
                record[f"{key}_focused"] = a
                record[f"{key}_defocused"] = b
                fmt = ",.0f" if key == "calls" else ".3f"
                value = "N/A" if pd.isna(b) else format(b, fmt)
                row.append(f"{a:{fmt}} ({value})")
                if key == "f1":
                    pairs.append(f"{'N/A' if pd.isna(b) else b} / {a}")
                    formatted.append(f"{value} / {a:.3f}")
            rows.append(row)
            full.append(record)
        main[method] = pairs
        display[method] = formatted
    caption = (
        "Each single-plane field contained 10,000 RNAs randomly distributed within 100 distinct cells. "
        "The published defocused simulations sampled emitter positions 1.27\N{EN DASH}1.40 µm from the PSF focal plane. "
        "The focused simulations sampled emitter positions from \N{MINUS SIGN}0.07 to +0.06 µm relative to focus. "
        "The 16-bit codebook contained 134 RNA codewords and no blanks, with Hamming weight 4 and minimum Hamming distance 4. "
        "Each of eight imaging rounds encoded two bits at emission wavelengths of 650 and 750 nm. "
        "The reference microscope paired a 60\N{MULTIPLICATION SIGN} oil-immersion objective (NA 1.4) with an sCMOS camera "
        "(11 µm pixel pitch, 100 ADU offset, 1.33 e⁻/ADU gain). "
        "All three decoders ran independently on each field with a minimum spot area of 3 pixels and a distance threshold of 0.5177. "
        f"{ist3d_cutoffs()}"
        "The L₂ and entropy penalties were 0.01 and 2 for ist3d-CoSiD. "
        "Corrected Serval-CoSiD used a minimum magnitude of 1 and penalties of 0.001 and 0.01."
    )
    if scores.f1.isna().any():
        caption += " N/A indicates insufficient signal to fit normalization."
    write_table(
        output / "FISHsim_F1",
        main,
        display,
        "lccc",
        "F₁ scores for FISHsim simulation re-analysis",
        "Each entry gives defocused / focused. " + caption,
    )
    data = pd.DataFrame(full)
    columns = ["decoder", "scenario", "condition"]
    columns.extend(
        f"{k}_{w}"
        for w in ("focused", "defocused")
        for k in ("precision", "recall", "f1", "calls")
    )
    table = pd.DataFrame(
        rows,
        columns=["Decoder", "No.", "Scenario", "Precision", "Recall", "F₁", "Calls"],
    )
    write_table(
        output / "FISHsim_full",
        data[columns],
        table,
        "lrlrrrr",
        "Transcript recovery in FISHsim simulations using the focused PSF, with defocused results in parentheses",
        caption,
        rules=(10, 20),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    render = {"statphysbio": statphysbio, "fishsim": fishsim}[root.name]
    render(pd.read_csv(root / "recovery.csv"), root.parent / "tables")
