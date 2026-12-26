"""Plot the decoder comparison and, optionally, the held-out CoSiD results."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

LABELS = {
    "iterative": "ist3d-iterative",
    "cosid": "ist3d-cosid",
    "serval": "Serval-CoSiD",
    "serval-upstream": "Serval-CoSiD (upstream)",
    "merlin": "MERlin",
}
STYLE = {"iterative": ("black", "-"), "cosid": ("0.15", "--"), "serval": ("0.29", ":")}
HATCHES = ("++", "//", "xx", "..", "\\\\")


def comparison(directory: Path) -> None:
    """Draw full-cutoff component areas, distance sweeps and pairwise gene counts.

    Parameters
    ----------
    directory : Path
        Output of sweep.py for one area and Serval objective.
    """
    curves = pd.read_csv(directory / "sweep.csv")
    counts = pd.read_csv(directory / "counts.csv", index_col=0)
    sizes = pd.read_csv(directory / "sizes.csv", index_col=0)
    rows = 3 if "merlin" in counts else 2
    fig, axes = plt.subplots(rows, 3, figsize=(21, 6 * rows), layout="constrained")
    pearson, fdr, bar = axes[0]
    for method, table in curves.groupby("method", sort=False):
        for ax, field, marker in [
            (pearson, "pearson_r", "o"),
            (fdr, "estimated_fdr_percentage", "s"),
        ]:
            x = table.transcripts / 1e6
            if method == "merlin":
                ax.plot(x, table[field], "kx", ms=18, mew=3, label=LABELS[method])
            else:
                color, line = STYLE[method.removesuffix("-upstream")]
                ax.plot(
                    x,
                    table[field],
                    ls=line,
                    color=color,
                    lw=3.5,
                    marker=marker,
                    ms=9,
                    mfc="white",
                    mew=2.5,
                    label=LABELS[method],
                )
    pearson.set(ylabel="Pearson correlation", ylim=(0, 1))
    fdr.set(ylabel="Estimated FDR (%)", ylim=(0, None))
    for ax in (pearson, fdr):
        ax.set(xlabel="Transcripts (millions)", xlim=(0, None))
    bottom = np.zeros(len(sizes.columns))
    for (label, values), hatch in zip(
        sizes.iterrows(), HATCHES[-len(sizes) :], strict=True
    ):
        height = values.to_numpy() / 1e6
        bar.bar(
            range(len(values)),
            height,
            bottom=bottom,
            color="white",
            edgecolor="black",
            linewidth=2,
            hatch=hatch,
            label=label,
        )
        bottom += height
    bar.set_xticks(
        range(len(sizes.columns)),
        [LABELS[m] for m in sizes.columns],
        rotation=16,
        ha="right",
    )
    bar.set_ylabel("Transcripts (millions)")
    fig.legend(
        handles=[*pearson.lines, *bar.containers],
        loc="outside right center",
        edgecolor="black",
    )
    positive = counts.where(counts > 0)
    ticks = 10.0 ** np.arange(
        np.floor(np.log10(positive.min().min())),
        np.ceil(np.log10(positive.max().max())) + 1,
    )
    fits = []
    for ax, (x, y) in zip(axes[1:].flat, combinations(counts.columns, 2), strict=True):
        pair = positive[[x, y]].dropna()
        log = np.log10(pair)
        slope, offset = np.polyfit(log[x], log[y], 1)
        r = log[x].corr(log[y])
        fits.append(
            {
                "x_method": x,
                "y_method": y,
                "genes": len(pair),
                "log10_slope": slope,
                "log10_intercept": offset,
                "pearson_r_log10": r,
                "pearson_r_raw": counts[x].corr(counts[y]),
            }
        )
        ax.loglog(
            pair[x],
            pair[y],
            "kx" if y == "merlin" else "ko",
            ms=12 if y == "merlin" else 6,
            mew=2,
        )
        limits = ticks[[0, -1]]
        ax.plot(limits, 10**offset * limits**slope, "k--", lw=3)
        ax.set(
            xticks=ticks,
            yticks=ticks,
            xlim=limits,
            ylim=limits,
            xlabel=f"{LABELS[x]} (transcripts)",
            ylabel=f"{LABELS[y]} (transcripts)",
        )
        ax.text(0.04, 0.96, f"$r = {r:.4f}$", transform=ax.transAxes, va="top")
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_box_aspect(1)
    pd.DataFrame(fits).to_csv(directory / "pairwise.csv", index=False)
    fig.savefig(directory / "comparison.pdf")
    fig.savefig(directory / "comparison.png", dpi=240)
    plt.close(fig)


def grid(source: Path, output: Path) -> None:
    """Plot held-out supported calls, estimated FDR and reference correlation.

    Parameters
    ----------
    source : Path
        Measured penalty-grid TSV for this sample and area.
    output : Path
        Destination for the square PDF.
    """
    table = pd.read_csv(source, sep="\t")
    x = sorted(table.l2.unique())
    y = sorted(table.entropy.unique())
    fig, ax = plt.subplots(figsize=(16, 16))
    fig.subplots_adjust(left=0.11, right=0.79, bottom=0.10, top=0.98)
    keys = ["Outside AUC\ncriterion", "Within AUC\ncriterion", "Selected"]
    styles = [
        {"linestyle": "--", "linewidth": 2, "edgecolor": "0.4"},
        {"linewidth": 2, "edgecolor": "black"},
        {"linewidth": 6, "edgecolor": "black"},
    ]
    for row in table.itertuples():
        i, j = x.index(row.l2), y.index(row.entropy)
        ax.add_patch(
            Rectangle(
                (i - 0.48, j - 0.48),
                0.96,
                0.96,
                fill=False,
                **styles[2 if row.selected else row.auc_eligible],
            )
        )
        ax.text(
            i,
            j,
            f"{row.supported_estimated_true:.0f}, {row.fdr_percent:.3f},\n{row.pearson_r:.4f}",
            ha="center",
            va="center",
            fontsize=17,
        )
    ax.set(
        xticks=range(len(x)),
        xticklabels=x,
        yticks=range(len(y)),
        yticklabels=y,
        xlim=(-0.5, len(x) - 0.5),
        ylim=(-0.5, len(y) - 0.5),
        aspect="equal",
        xlabel=r"$\ell_2$ coefficient",
        ylabel="Entropy coefficient",
    )
    ax.spines[:].set_visible(False)
    handles = [
        Patch(fill=False, label=k, **s) for k, s in zip(keys, styles, strict=True)
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--penalties", type=Path)
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.linewidth": 2,
            "hatch.linewidth": 1.5,
            "pdf.fonttype": 42,
        }
    )
    comparison(args.directory)
    if args.penalties:
        grid(args.penalties, args.directory / "optimization.pdf")
