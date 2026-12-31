"""Plot whole-sample spatial correlations across decoders and Serval cutoffs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import EDGE, FULL, INTERMEDIATE, PAD, apply_style, letter, save
from figures import LABELS, series
from laminar_spatial import COSID, CUTOFF, ITERATIVE, MERLIN, SERVAL, SIZES

SAMPLES = [
    ("4T1-cell-culture", 3, "4T1 cells"),
    ("4T1-tissue", 3, "4T1 tissue"),
    ("Zhuang-MOp", 2, "Zhuang, 2 px"),
    ("Zhuang-MOp", 3, "Zhuang, 3 px"),
]
METRICS = ["embedding_r", "median_gene_r", "density_r"]
METHODS = (ITERATIVE, COSID, SERVAL, MERLIN)
PAIRS = [(ITERATIVE, COSID), (ITERATIVE, SERVAL), (COSID, SERVAL)]
PAIR_GRAYS = ("#515151", "#8b8b8b", "#111111")


def trace(table: pd.DataFrame, a: str, b: str) -> np.ndarray:
    """Select one unordered decoder pair at the five physical bin widths.

    Parameters
    ----------
    table : pandas.DataFrame
        One sample, minimum area and spatial support.
    a, b : str
        Decoder names in the spatial summary.
    """
    selected = table.loc[
        ((table.method_a == a) & (table.method_b == b))
        | ((table.method_a == b) & (table.method_b == a))
    ].sort_values("bin_um")
    if tuple(selected.bin_um) != SIZES:
        raise ValueError(f"Expected one score per bin width for {a} and {b}.")
    return selected[METRICS].to_numpy().T


def plot(data: pd.DataFrame, kind: str, output: Path) -> None:
    """Compare decoders at full distance, reduced Serval distance or against MERlin.

    Parameters
    ----------
    data : pandas.DataFrame
        Whole-sample spatial summaries for the selected specimens.
    kind : str
        Full comparison, cutoff control or MERlin reference.
    output : Path
        Output path without extension.
    """
    groups = []
    delta = kind == "cutoff_control"
    labels = [LABELS[key] for key in ("iterative", "cosid", "serval", "merlin")]
    for sample, minimum, title in SAMPLES:
        table = data.loc[
            (data["sample"] == sample)
            & (data.minimum_pixels == minimum)
            & (data.support == ("cutoff_control" if delta else "full"))
        ]
        if table.empty:
            continue
        if kind == "merlin":
            if sample != "Zhuang-MOp":
                continue
            lines = [
                (j, labels[j], trace(table, m, MERLIN))
                for j, m in enumerate(METHODS[:3])
            ]
        elif delta:
            # Compare both cutoffs on exactly the same occupied sites.
            indices = (0, 1, 3) if sample == "Zhuang-MOp" else (0, 1)
            lines = [
                (
                    j,
                    labels[j],
                    trace(table, METHODS[j], CUTOFF) - trace(table, METHODS[j], SERVAL),
                )
                for j in indices
            ]
        else:
            lines = [
                (
                    j,
                    f"{labels[METHODS.index(a)]} / {labels[METHODS.index(b)]}",
                    trace(table, a, b),
                )
                for j, (a, b) in enumerate(PAIRS)
            ]
        groups.append((title, lines))

    width = INTERMEDIATE if kind == "merlin" else FULL
    span = (width - 41 - 8 + 16) / (2 if kind == "merlin" else 4)
    plot_h = (span - 16) * (0.51 if kind == "merlin" else 0.66)
    row_h = 2 * PAD + 4.75 + plot_h + 4.75
    height = 3 * row_h + 11 + 20 + 18
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=180)
    shift = span * ((2 if kind == "merlin" else 4) - len(groups)) / 2
    for row, metric in enumerate(("Embedding", "Median gene", "Density")):
        values = np.array([v[row] for _, curves in groups for _, _, v in curves])
        if delta:
            step = 0.05 if np.ptp(values) > 0.13 else 0.02
            lo = np.floor((values.min() - 0.005) / step) * step
            hi = np.ceil((values.max() + 0.005) / step) * step
            ticks = np.arange(lo, hi + 0.0001, step)
            if len(ticks) > 6:
                ticks = ticks[::2] if np.any(abs(ticks[::2]) < 1e-7) else ticks[1::2]
        else:
            lo = min([0.4, 0.2, 0.6][row], np.floor(values.min() * 10) / 10)
            hi = 1.0
            ticks = np.linspace(lo, hi, [4, 5, 5][row])
        for col, (title, curves) in enumerate(groups):
            top = height - PAD - row * row_h - (11 if row else 0)
            y = top - 4.75 - plot_h - (11 if row == 0 else 0)
            left = shift + 41 + span * col
            ax = fig.add_axes(
                [left / width, y / height, (span - 16) / width, plot_h / height]
            )
            letter(fig, shift + EDGE if col == 0 else left, top)
            handles, keys = [], []
            if delta:
                ax.axhline(0, color="#777777", lw=0.65, ls=(0, (2, 3)))
            for j, key, measurements in curves:
                line = series(ax, np.arange(len(SIZES)), measurements[row], j)
                if kind == "full":
                    line.set_color(PAIR_GRAYS[j])
                handles.append(line)
                keys.append(key)
            ax.set_xlim(-0.23, 4.23)
            ax.set_ylim(lo, hi + 0.015 * (hi - lo))
            ax.set_xticks(np.arange(len(SIZES)), SIZES)
            ax.set_yticks(ticks)
            if delta:
                ax.set_yticklabels(
                    [
                        "0"
                        if abs(t) < 1e-8
                        else f"{t:.2f}".replace("-", "\N{MINUS SIGN}")
                        for t in ticks
                    ]
                )
            if row == 0:
                ax.set_title(title, fontsize=7.75, pad=5)
            if row == 2:
                ax.set_xlabel("Bin width (µm)", labelpad=2.1)
            else:
                ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_ylabel(metric + (r" $\Delta r$" if delta else " $r$"))
            else:
                ax.tick_params(labelleft=False)
    fig.legend(
        handles,
        keys,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.5, 11 / height),
        fontsize=7.1,
        columnspacing=1.75,
    )
    save(fig, output, chart=True)


def render(data: pd.DataFrame, output: Path) -> None:
    """Draw the combined or sample-specific spatial comparisons.

    Parameters
    ----------
    data : pandas.DataFrame
        Spatial scores from one or more acquisitions.
    output : Path
        Destination for the spatial figures.
    """
    whole = data.loc[data.region == "whole"]
    samples = whole["sample"].unique()
    complete = set(samples) == {s for s, _, _ in SAMPLES}
    # Separate --only runs can share the same figures directory.
    suffix = "" if complete else "_" + "_".join(samples)
    plot(whole, "full", output / f"spatial_agreement{suffix}")
    plot(whole, "cutoff_control", output / f"spatial_cutoff{suffix}")
    if (whole["sample"] == "Zhuang-MOp").any():
        plot(whole, "merlin", output / "spatial_MERlin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples", nargs="+", type=Path, help="Laminar sample directories"
    )
    parser.add_argument("--output", type=Path, help="Combined plot directory")
    args = parser.parse_args()
    apply_style()
    root = args.output or args.samples[0] / "spatial"
    root.mkdir(exist_ok=True, parents=True)
    render(
        pd.concat([pd.read_csv(path / "spatial/summary.csv") for path in args.samples]),
        root,
    )
