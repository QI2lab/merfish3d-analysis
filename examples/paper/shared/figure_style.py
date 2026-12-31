"""Print dimensions, lettering and output formats shared by the paper figures."""

import os
from pathlib import Path
from string import ascii_uppercase

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import _mathtext, font_manager

# Physical measurements in points.
FULL = 17.4 * 72 / 2.54
INTERMEDIATE = 11.4 * 72 / 2.54
PAD = 11.5
EDGE = 5.5


def apply_style() -> None:
    """Load the paper's Arial faces and set print sizes in the plotting process."""
    mpl.rcdefaults()
    if directory := os.environ.get("IST3D_FIGURE_FONTS"):
        faces = set(font_manager.findSystemFonts(fontpaths=[directory]))
        for face in sorted(faces):
            font_manager.fontManager.addfont(face)
        # Prefer the supplied edition if the system has a different Arial.
        font_manager.fontManager.ttflist.sort(key=lambda font: font.fname not in faces)
    for weight in ("normal", "bold"):
        for style in ("normal", "italic"):
            font = font_manager.FontProperties(
                family="Arial", weight=weight, style=style
            )
            try:
                path = font_manager.findfont(font, fallback_to_default=False)
                face = font_manager.ttfFontProperty(font_manager.get_font(path))
                if face.style != style or (face.weight >= 600) != (weight == "bold"):
                    raise ValueError
            except ValueError as error:
                raise ValueError(
                    "Set IST3D_FIGURE_FONTS to a directory with the regular, bold, "
                    "italic and bold italic Arial TrueType faces used in the paper."
                ) from error

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 7.5,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "mathtext.tt": "Arial",
            "mathtext.cal": "Arial:italic",
            "mathtext.bfit": "Arial:italic:bold",
            "mathtext.fallback": None,
            "pdf.fonttype": 42,
            "pdf.compression": 7,
            "savefig.pad_inches": 0,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.labelpad": 2.3,
            "axes.linewidth": 0.65,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.5,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "legend.borderpad": 0,
            "legend.handletextpad": 0.55,
            "legend.columnspacing": 1.8,
            "legend.handlelength": 2.2,
            "legend.borderaxespad": 0,
            "lines.linewidth": 1.25,
        }
    )
    for axis in ("xtick", "ytick"):
        mpl.rcParams.update(
            {
                f"{axis}.labelsize": 7,
                f"{axis}.major.pad": 2.5,
                f"{axis}.major.width": 0.55,
                f"{axis}.major.size": 2.7,
            }
        )
    # Matplotlib has no rcParam for the size of log tick exponents.
    _mathtext.SHRINK_FACTOR = 0.8


def letter(fig: plt.Figure, x: float, top: float) -> None:
    """Letter panels in reading order above the left edge.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure at final print dimensions.
    x, top : float
        Left and top panel edges in points from the lower left.
    """
    w, h = fig.get_size_inches() * 72
    fig.text(
        x / w,
        (top + PAD / 2 - 0.25) / h,
        ascii_uppercase[len(fig.texts)],
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        zorder=200,
    )


def canvas(
    columns: int, aspects: list[float], footer: float = 0, dpi: int = 800
) -> tuple[plt.Figure, list]:
    """Place image panels on a full-width print grid.

    Parameters
    ----------
    columns : int
        Images per row.
    aspects : list of float
        Height-to-width ratio of each row.
    footer : float, default 0
        Space below the last row for the color bar, in inches.
    dpi : int, default 800
        Raster resolution in pixels per inch.
    """
    side = FULL / columns - 2 * EDGE
    height = side * sum(aspects) + 2 * PAD * len(aspects) + footer * 72
    fig = plt.figure(figsize=(FULL / 72, height / 72), dpi=dpi)
    fig.suppressComposite = True
    top = height
    rows = []
    for aspect in aspects:
        top -= PAD
        row = []
        for col in range(columns):
            left = col * FULL / columns + EDGE
            ax = fig.add_axes(
                [
                    left / FULL,
                    (top - side * aspect) / height,
                    side / FULL,
                    side * aspect / height,
                ]
            )
            ax.set_axis_off()
            letter(fig, left, top)
            row.append(ax)
        rows.append(row)
        top -= side * aspect + PAD
    return fig, rows


def save(fig: plt.Figure, path: Path, *, chart: bool = False) -> None:
    """Write the PDF and print PNG for one figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Lettered figure at the final print size.
    path : Path
        Output path without extension.
    chart : bool, default False
        Export quantitative panels at 800 dpi with a PDF title.
    """
    metadata = {"Title": path.name.replace("_", " ")} if chart else None
    fig.savefig(path.with_suffix(".pdf"), metadata=metadata)
    fig.savefig(
        path.with_suffix(".png"),
        dpi=800 if chart else fig.dpi,
        pil_kwargs={"compress_level": 5} if chart else None,
    )
    plt.close(fig)


if __name__ == "__main__":
    apply_style()
