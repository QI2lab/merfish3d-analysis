"""Plot spatial agreement across physical bin widths."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from laminar_spatial import (
    COSID,
    CUTOFF,
    ITERATIVE,
    MERLIN,
    SERVAL,
    SIZES,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

SAMPLES = [
    ("4T1-cell-culture", 3, "4T1 culture"),
    ("4T1-tissue", 3, "4T1 tissue"),
    ("Zhuang-MOp", 2, "Zhuang · 2 px"),
    ("Zhuang-MOp", 3, "Zhuang · 3 px"),
]
METRICS = ["embedding_r", "median_gene_r", "density_r"]
AXES = ["Embedding", "Median gene", "Density"]
STYLES = [("#000000", "-", "o"), ("#303030", "--", "s"), ("#505050", ":", "^")]
PAIRS = [(ITERATIVE, COSID), (ITERATIVE, SERVAL), (COSID, SERVAL)]


def series(table: pd.DataFrame, a: str, b: str) -> np.ndarray:
    """Select an unordered decoder pair at the five bin widths.

    Parameters
    ----------
    table : pandas.DataFrame
        Results from one sample, area and spatial support.
    a, b : str
        Decoder labels.
    """
    keep = table.method_a.isin([a, b]) & table.method_b.isin([a, b])
    selected = table.loc[keep].sort_values("bin_um")
    assert tuple(selected.bin_um) == SIZES
    return selected[METRICS].to_numpy().T


def plot(data: pd.DataFrame, support: str, output: Path) -> None:
    """Plot the full sets, matched Serval changes or MERlin reference.

    Parameters
    ----------
    data : pandas.DataFrame
        Whole-sample spatial agreement scores.
    support : str
        Full comparison, cutoff control or coordinate control.
    output : pathlib.Path
        Output path without a suffix.
    """
    groups = []
    labels = []
    for sample, minimum, title in SAMPLES:
        table = data.loc[
            (data["sample"] == sample)
            & (data.minimum_pixels == minimum)
            & (data.support == ("full" if support == "merlin" else support))
        ]
        if table.empty:
            continue
        if support == "merlin":
            if sample != "Zhuang-MOp":
                continue
            labels = [ITERATIVE, COSID, SERVAL]
            groups.append((title, [series(table, m, MERLIN) for m in labels]))
        elif support == "cutoff_control":
            labels = [ITERATIVE, COSID]
            if sample == "Zhuang-MOp":
                labels.append(MERLIN)
            groups.append(
                (
                    title,
                    [
                        series(table, m, CUTOFF) - series(table, m, SERVAL)
                        for m in labels
                    ],
                )
            )
        else:
            labels = [f"{a}\nvs {b}" for a, b in PAIRS]
            groups.append((title, [series(table, a, b) for a, b in PAIRS]))

    delta = support == "cutoff_control"
    ncols = len(groups)
    fig, axes = plt.subplots(
        3,
        ncols,
        figsize=(3.9 * ncols + 4.95, 10.7),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    fig.subplots_adjust(
        left=1.63 / fig.get_figwidth(),
        right=1 - 3.32 / fig.get_figwidth(),
        bottom=0.115,
        top=0.935,
        hspace=0.20,
        wspace=0.13,
    )
    for column, (title, lines) in enumerate(groups):
        for row, ax in enumerate(axes[:, column]):
            if row == 0:
                ax.set_title(title, pad=15)
            if column == 0:
                symbol = r"$\Delta r$" if delta else r"$r$"
                ax.set_ylabel(f"{AXES[row]} {symbol}", labelpad=9)
            if row == 2:
                ax.set_xlabel("Bin width (µm)", labelpad=9)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SIZES, labels=[str(w) for w in SIZES])
            ax.set_xlim(6.65, 157)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=6, pad=6)
            if delta:
                ax.axhline(0, linewidth=1.5, color="#aaa", zorder=0)
            for values, (color, style, marker) in zip(lines, STYLES, strict=False):
                ax.plot(
                    SIZES,
                    values[row],
                    linestyle=style,
                    color=color,
                    marker=marker,
                    markerfacecolor="white",
                    markersize=8.5,
                )
    for row in range(3):
        axis = axes[row, 0]
        values = np.array([v[row] for _, curves in groups for v in curves])
        if delta:
            lo, hi = min(0, values.min()), max(0, values.max())
            pad = max((hi - lo) * 0.12, 0.01)
            axis.set_ylim(lo - pad, hi + pad)
            axis.yaxis.set_major_locator(MaxNLocator(5))
        else:
            step = (
                0.02 if values.min() >= 0.9 else (0.1 if values.min() >= 0.5 else 0.2)
            )
            low = np.floor((values.min() - 0.015) / step) * step
            if row == 1:
                low = min(low, 0)
            axis.set_ylim(low, 1 + (1 - low) * 0.05)
            axis.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    handles = [
        Line2D(
            [],
            [],
            color=color,
            ls=style,
            marker=marker,
            markersize=9,
            markerfacecolor="white",
            label=label,
        )
        for label, (color, style, marker) in zip(labels, STYLES, strict=False)
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.997, 0.52),
        frameon=True,
        edgecolor="black",
        fancybox=False,
        framealpha=1,
        handlelength=2.1,
        fontsize=16,
        labelspacing=1.15,
        borderpad=0.8,
    )
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples", nargs="+", type=Path, help="One or more Laminar sample directories"
    )
    parser.add_argument("--output", type=Path, help="Combined plot directory")
    args = parser.parse_args()
    root = args.output or args.samples[0] / "spatial"
    root.mkdir(exist_ok=True, parents=True)
    all_data = pd.concat(
        [pd.read_csv(path / "spatial/summary.csv") for path in args.samples]
    )
    whole = all_data.loc[all_data.region == "whole"]
    with plt.rc_context(
        {
            "font.size": 17,
            "axes.titlesize": 19,
            "axes.labelsize": 19,
            "pdf.fonttype": 42,
            "lines.linewidth": 3.2,
            "lines.markeredgewidth": 2.3,
            "axes.linewidth": 2.0,
            "xtick.major.width": 2.0,
            "ytick.major.width": 2.0,
            "patch.linewidth": 1.6,
        }
    ):
        for support, name in [
            ("full", "full"),
            ("cutoff_control", "serval_cutoff"),
            ("merlin", "merlin"),
        ]:
            if support != "merlin" or (whole["sample"] == "Zhuang-MOp").any():
                plot(whole, support, root / name)
