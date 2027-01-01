"""Draw the experimental recovery, pseudobulk and penalty figures."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figure_style import EDGE, FULL, PAD, apply_style, letter, save
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import StrMethodFormatter

LABELS = {
    "iterative": "ist3d-iterative",
    "cosid": "ist3d-CoSiD",
    "serval": "Serval-CoSiD",
    "merlin": "MERlin",
}
COLORS = ("#005ca6", "#008451", "#262a30", "#902515")
MARKERS = ("o", "s", "^", "x")
STYLES = ("-", (0, (4, 2)), (0, (1.5, 1.4)), (0, (4, 1.6, 1.2, 1.6)))
SIZE_COLORS = {
    "2 px": "#5434a3",
    "3 px": "#af347b",
    "4-7 px": "#f05d5e",
    "8-15 px": "#ee8847",
    ">15 px": "#f2c755",
}
COMPARISONS = {
    "cells": "4T1_cells",
    "tissue": "4T1_tissue",
    "z": "Zhuang_{area}px",
}
# Recovered codewords in millions, Pearson r and FDR in percent with tick intervals.
LIMITS = {
    ("cells", 2): (3.4, 0.8, (0.92, 1), 0.02, 45, 10),
    ("cells", 3): (1.81, 0.4, (0.92, 1), 0.02, 7.5, 2),
    ("tissue", 2): (4.84, 1, (0.940, 0.968), 0.005, 14, 3),
    ("tissue", 3): (4.84, 1, (0.940, 0.968), 0.005, 14, 3),
    ("z", 2): (30, 6, (0.20, 0.45), 0.05, 45, 10),
    ("z", 3): (18, 4, (0.20, 0.45), 0.05, 8, 2),
}


def series(ax: plt.Axes, x: np.ndarray, y: np.ndarray, index: int) -> Line2D:
    """Draw a decoder series with its marker and line style.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Quantitative panel.
    x, y : numpy.ndarray
        Paired measurements in plotted units.
    index : int
        Decoder or pair index in the legend.
    """
    reference = index == 3 and len(x) == 1
    return ax.plot(
        x,
        y,
        ls="" if reference else STYLES[index],
        marker=MARKERS[index],
        ms=6.0 if reference else 3.6,
        markerfacecolor="white",
        markeredgewidth=1.5 if reference else 1.0,
        color=COLORS[index],
        clip_on=False,
        zorder=4 + index,
    )[0]


def pairwise(counts: pd.DataFrame) -> pd.DataFrame:
    """Fit log₁₀ gene counts at the full cutoff for each decoder pair.

    Parameters
    ----------
    counts : pandas.DataFrame
        Nonblank counts indexed by gene, with one column per decoder.
    """
    rows = []
    for x, y in combinations(counts, 2):
        log = np.log10(counts.loc[(counts[x] > 0) & (counts[y] > 0), [x, y]])
        slope, offset = np.polyfit(log[x], log[y], 1)
        rows.append(
            {
                "x_method": x,
                "y_method": y,
                "genes": len(log),
                "log10_slope": slope,
                "log10_intercept": offset,
                "pearson_r_log10": log[x].corr(log[y]),
                "pearson_r_raw": counts[x].corr(counts[y]),
            }
        )
    return pd.DataFrame(rows)


def comparison(
    tag: str,
    area: int,
    curves: pd.DataFrame,
    counts: pd.DataFrame,
    sizes: pd.DataFrame,
    pairs: pd.DataFrame,
    path: Path,
) -> None:
    """Plot detection, RNA-seq correlation, spot areas and pseudobulk agreement.

    Parameters
    ----------
    tag : str
        Culture (cells), tissue or motor cortex (z).
    area : int
        Minimum XY spot area in pixels.
    curves : pandas.DataFrame
        Retained calls, correlations and blank-based FDR by distance.
    counts : pandas.DataFrame
        Full-cutoff gene counts in decoder order.
    sizes : pandas.DataFrame
        Full-cutoff counts including blanks by component area, excluding MERlin.
    pairs : pandas.DataFrame
        Pairwise regression coefficients and correlations.
    path : Path
        Output path without extension.
    """
    rows = 3 if tag == "z" else 2
    span = FULL / 3
    inner = span - 49
    plot_h = inner * 1.40 / 1.85
    row_h = 2 * PAD + 4.75 + plot_h + 24.5
    legend_h = 12.5
    height = row_h * rows + legend_h
    fig = plt.figure(figsize=(FULL / 72, height / 72), dpi=180)
    axes = []
    for r in range(rows):
        top = height - r * row_h - PAD - (legend_h if r else 0)
        for col in range(3):
            x = span * col
            axes.append(
                fig.add_axes(
                    [
                        (x + 38) / FULL,
                        (top - 4.75 - plot_h) / height,
                        inner / FULL,
                        plot_h / height,
                    ]
                )
            )
            letter(fig, x + EDGE, top)

    xmax, xstep, yr, ystep, fmax, fstep = LIMITS[tag, area]
    for i, (key, title) in enumerate(
        [
            ("pearson_r", "Pearson $r$"),
            ("estimated_fdr_percentage", "Estimated FDR (%)"),
        ]
    ):
        ax = axes[i]
        lines = []
        for j, method in enumerate(counts):
            part = curves.loc[curves.method == method]
            lines.append(
                series(ax, part.transcripts.to_numpy() / 1e6, part[key].to_numpy(), j)
            )
        ax.set_xlim(0, xmax)
        ax.set_xticks(np.arange(0, xmax + 0.001, xstep))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlabel("Recovered codewords (millions)")
        ax.set_ylabel(title)
        if i == 0:
            ax.set_ylim(*yr)
            ax.set_yticks(np.arange(yr[0], yr[1] + 0.0001, ystep))
        else:
            ax.axhline(5, ls=(0, (3, 3)), lw=0.65, color="#828282", zorder=0)
            ax.set_ylim(0, fmax)
            ax.set_yticks(np.arange(0, fmax + 0.0001, fstep))

    ax = axes[2]
    base = np.zeros(3)
    keys = []
    for category, heights in sizes.iterrows():
        color = SIZE_COLORS[category]
        ax.bar(
            np.arange(3), heights / 1e6, width=0.69, bottom=base, color=color, ec="none"
        )
        base += heights.to_numpy() / 1e6
        keys.append(
            Patch(
                fc=color, label=category.replace("-", "\N{EN DASH}").replace(" px", "")
            )
        )
    ax.set_ylim(0, xmax)
    ax.set_yticks(np.arange(0, xmax + 0.001, xstep))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_xlim(-0.55, 2.55)
    ax.set_xticks(np.arange(3), ["ist3d\niterative", "ist3d\nCoSiD", "Serval\nCoSiD"])
    ax.tick_params(axis="x", length=0, pad=4, labelsize=7.0)
    ax.set_ylabel("Recovered codewords (millions)")
    y = 1 - (row_h + legend_h / 2) / height
    fig.legend(
        lines,
        [LABELS[m] for m in counts],
        ncol=len(lines),
        loc="center",
        bbox_to_anchor=(1 / 3, y),
        columnspacing=1.34,
        fontsize=7.1,
    )
    fig.legend(
        handles=keys,
        ncol=len(keys),
        loc="center",
        bbox_to_anchor=(5 / 6, y),
        columnspacing=0.77,
        handlelength=0.86,
        handletextpad=0.34,
        fontsize=7.3,
    )

    end = 7 if tag == "tissue" else 6
    for ax, row in zip(axes[3:], pairs.itertuples(), strict=True):
        x, y = row.x_method, row.y_method
        keep = (counts[x] > 0) & (counts[y] > 0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.scatter(
            counts.loc[keep, x],
            counts.loc[keep, y],
            s=5.1,
            color="#696969",
            lw=0,
            alpha=0.84,
        )
        line = np.array([counts.loc[keep, x].min(), counts.loc[keep, x].max()])
        ax.plot(
            line,
            10**row.log10_intercept * line**row.log10_slope,
            color="black",
            ls=(0, (3.5, 2)),
            lw=1.05,
            path_effects=[withStroke(linewidth=1.9, foreground="white")],
        )
        ax.set_xlim(10**1.95, 10 ** (end + 0.05))
        ax.set_ylim(ax.get_xlim())
        ax.set_xticks(10 ** np.arange(2, end + 1))
        ax.set_yticks(10 ** np.arange(2, end + 1))
        ax.minorticks_off()
        ax.tick_params(axis="both", labelsize=7.75)
        ax.set_xlabel(f"{LABELS[x]}\ntranscripts per gene")
        ax.set_ylabel(f"{LABELS[y]}\ntranscript per gene")
        ax.text(
            0.055,
            0.94,
            f"$r$ = {row.pearson_r_log10:.3f}",
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=7.6,
        )
    save(fig, path, chart=True)


def grid(table: pd.DataFrame, path: Path) -> None:
    """Display held-out measurements, eligibility dots and the selected pair.

    Parameters
    ----------
    table : pandas.DataFrame
        Validation results for each L₂ and entropy penalty pair.
    path : Path
        Output path without extension.
    """
    span = FULL / 3
    inner = span - 49
    plot_h = inner * 1.8 / 1.9
    height = PAD * 2 + plot_h + 65
    fig = plt.figure(figsize=(FULL / 72, height / 72), dpi=180)
    cmap = LinearSegmentedColormap.from_list("intensity", ["0.63", "0.965"])
    x = np.sort(table.l2.unique())
    y = np.sort(table.entropy.unique())
    metrics = [
        ("supported_estimated_true", "Supported calls", 0),
        ("fdr_percent", "Estimated FDR (%)", 3),
        ("pearson_r", "Pearson $r$", 4),
    ]
    for i, (key, label, places) in enumerate(metrics):
        left = span * i + 35.5
        ax = fig.add_axes(
            [left / FULL, (PAD + 65) / height, inner / FULL, plot_h / height]
        )
        letter(fig, span * i + EDGE, height - PAD)
        values = table.pivot(index="entropy", columns="l2", values=key).reindex(
            index=y, columns=x
        )
        im = ax.imshow(
            values, origin="lower", interpolation="none", aspect="auto", cmap=cmap
        )
        ax.set_xticks(np.arange(len(x)), [f"{v:g}" for v in x])
        ax.set_yticks(np.arange(len(y)), [f"{v:g}" for v in y])
        ax.tick_params(length=0, pad=3)
        ax.set_xlabel(r"$\ell_2$ penalty ($\alpha$)", fontsize=7.75)
        if i == 0:
            ax.set_ylabel(r"Entropy penalty ($\beta$)")
        ax.spines[:].set_visible(False)
        for j in np.arange(0.5, len(x) - 1):
            ax.axvline(j, color="white", lw=1.0)
        for j in np.arange(0.5, len(y) - 1):
            ax.axhline(j, color="white", lw=1.0)
        for row in table.itertuples():
            col = int(np.searchsorted(x, row.l2))
            r = int(np.searchsorted(y, row.entropy))
            value = values.iat[r, col]
            ax.text(
                col,
                r - 0.08,
                f"{value:.{places}f}",
                ha="center",
                va="center",
                fontsize=6.8,
            )
            if row.auc_eligible:
                ax.plot(col, r + 0.246, "o", ms=2.6, mec="none", mfc="black")
            if row.selected:
                ax.add_patch(
                    Rectangle(
                        (col - 0.452, r - 0.44),
                        0.904,
                        0.88,
                        ec="black",
                        fill=False,
                        lw=1.35,
                        zorder=4,
                    )
                )
        bar = fig.add_axes(
            [left / FULL, (PAD + 23.7) / height, inner / FULL, 6.3 / height]
        )
        cb = fig.colorbar(im, cax=bar, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, width=0.55, pad=1.8, labelsize=7.0)
        ticks = np.linspace(values.min().min(), values.max().max(), 3)
        cb.set_ticks(ticks, labels=[f"{v:.{places}f}" for v in ticks])
        cb.set_label(label, labelpad=2.6)
    save(fig, path, chart=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", choices=COMPARISONS, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--penalties", type=Path)
    args = parser.parse_args()
    apply_style()
    penalties = pd.read_csv(args.penalties, sep="\t") if args.penalties else None
    for area in (3, 2):
        directory = args.directory / f"{area}pixels"
        output = (args.output or args.directory) / directory.name
        output.mkdir(parents=True, exist_ok=True)
        name = COMPARISONS[args.tag].format(area=area)
        counts = pd.read_csv(directory / "counts.csv", index_col=0)
        pairs = pairwise(counts)
        pairs.to_csv(directory / "pairwise.csv", index=False)
        comparison(
            args.tag,
            area,
            pd.read_csv(directory / "sweep.csv"),
            counts,
            pd.read_csv(directory / "sizes.csv", index_col=0),
            pairs,
            output / f"{name}_recovery",
        )
        if penalties is not None:
            grid(penalties.loc[penalties.area == area], output / f"{name}_penalties")
