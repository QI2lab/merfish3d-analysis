"""Plot joint Leiden maps and registered nuclear insets."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cluster_laminar import SAMPLES
from figure_style import apply_style, canvas, save
from laminar_insets import prepare_insets
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from spot_layer import SpotLayer, save_overlay

# Outer edges of the complete 16 µm bins, then the displayed XY bounds in µm.
ZHUANG_EXTENT = (96, -4160, 2752, -1200)
ZHUANG_SECTION = (104, -4160, 2744, -1200)
SECTION_ASPECT = 2960 / 2640


def scale_bar(ax: plt.Axes, length: float) -> None:
    """Draw a white bar at the lower right in world coordinates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Image panel with final XY limits in µm.
    length : float
        Physical bar length in µm.
    """
    x, y = ax.get_xlim(), ax.get_ylim()
    right = x[1] - 0.052 * (x[1] - x[0])
    bottom = y[0] + 0.065 * (y[1] - y[0])
    ax.plot(
        [right - length, right],
        [bottom, bottom],
        scalex=False,
        scaley=False,
        color="white",
        lw=0.98,
        solid_capstyle="butt",
        zorder=9,
        path_effects=[withStroke(linewidth=1.82, foreground="black", alpha=0.95)],
    )


def zhuang_section(image: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Extract the lower central section, padding unoccupied edges in black.

    Parameters
    ----------
    image : numpy.ndarray
        YX RGB field on the 16 µm lattice with increasing world Y.
    origin : numpy.ndarray
        Lower-left XY edge of the whole mosaic in µm.
    """
    low, high = (np.reshape(ZHUANG_EXTENT, (2, 2)) - origin) // 16
    section = np.zeros((*((high - low)[::-1]), 3), dtype=image.dtype)
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high, image.shape[1::-1])
    if x1 <= x0 or y1 <= y0:
        raise ValueError("The registered mosaic does not cover the Zhuang section.")
    section[y0 - low[1] : y1 - low[1], x0 - low[0] : x1 - low[0]] = image[y0:y1, x0:x1]
    return section


def map_image(
    ax: plt.Axes,
    values: np.ndarray,
    maps: Mapping[str, np.ndarray],
    section: bool = False,
) -> None:
    """Draw whole lattice cells and clip the section at its registered XY limits.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Image panel at print size.
    values : numpy.ndarray
        YX RGB values from the joint Leiden palette.
    maps : Mapping
        Registered maps including the XY origin and bin pitch in µm.
    section : bool, default False
        Enlarge the lower central Zhuang section.
    """
    x, y = maps["origin"]
    pitch = int(maps["pitch_um"])
    if section:
        values = zhuang_section(values, maps["origin"])
        x, y = ZHUANG_EXTENT[:2]
    ny, nx = values.shape[:2]
    extent = (x, x + pitch * nx, y, y + pitch * ny)
    factor = max(1, int(ax.get_position().width * ax.figure.get_figwidth() * 800 / nx))
    ax.imshow(
        values.repeat(factor, axis=0).repeat(factor, axis=1),
        interpolation="none",
        origin="lower",
        extent=extent,
        resample=False,
    )
    if section:
        ax.set(xlim=ZHUANG_SECTION[::2], ylim=ZHUANG_SECTION[1::2])
    scale_bar(ax, 500 if section else (2000 if pitch == 16 else 200))


def overview(maps: dict, rows: list[list[int]], path: Path) -> None:
    """Compare the decoder maps for one specimen.

    Parameters
    ----------
    maps : dict
        Registered Leiden maps and specimen palette.
    rows : list of list of int
        Map indices from the sample manifest, in panel order.
    path : Path
        Figure path without extension.
    """
    ny, nx = maps["cluster0"].shape
    fig, axes = canvas(len(rows[0]), [ny / nx] * len(rows))
    for order, panels in zip(rows, axes, strict=True):
        for panel, k in zip(panels, order, strict=True):
            map_image(panel, maps["palette"][maps[f"cluster{k}"]], maps)
    save(fig, path)


def point_labels(points: np.ndarray, maps: dict, index: int) -> np.ndarray:
    """Look up the containing bin of each registered transcript without interpolation.

    Parameters
    ----------
    points : numpy.ndarray
        Nonblank transcript XY coordinates in µm.
    maps : dict
        Aligned cluster grids, origin and pitch for one sample.
    index : int
        Zero-based call set in the sample manifest.
    """
    grid = maps[f"cluster{index}"]
    xy = np.floor((points - maps["origin"]) / maps["pitch_um"]).astype(int)
    if np.any(xy < 0) or np.any(xy >= grid.shape[::-1]):
        raise ValueError("Inset transcript outside the registered map.")
    labels = grid[xy[:, 1], xy[:, 0]]
    if np.any(labels == 0):
        raise ValueError("Inset transcript in an unoccupied bin.")
    return labels


def overlays(root: Path, maps: dict, tag: str, order: list[int], path: Path) -> None:
    """Draw the registered overview above each nuclear projection and its calls.

    Parameters
    ----------
    root : Path
        Directory with crop and point files.
    maps : dict
        Registered cluster maps and sample palette.
    tag : str
        Sample prefix, tissue or z.
    order : list of int
        Indices of the full call sets in column order.
    path : Path
        Figure path without extension.
    """
    brain = tag == "z"
    regions = []
    for i in range(1 if brain else 2):
        with np.load(root / f"crop_{tag}_{i}.npz") as crop:
            regions.append(
                {key: crop[key] for key in ("window", "crop", "extent", "limits")}
            )
    ny, nx = maps["cluster0"].shape
    fig, axes = canvas(
        len(order),
        [SECTION_ASPECT if brain else ny / nx, *([1] * len(regions))],
        dpi=1100 if brain else 800,
    )
    for col, k in enumerate(order):
        top = axes[0][col]
        map_image(top, maps["palette"][maps[f"cluster{k}"]], maps, section=brain)
        with np.load(root / f"calls_{tag}_{k}.npz") as calls:
            for j, region in enumerate(regions):
                x, y, right, upper = region["window"]
                top.add_patch(
                    Rectangle(
                        (x, y),
                        right - x,
                        upper - y,
                        fill=False,
                        lw=0.95,
                        ec=("white", "#ff8a00")[j],
                        path_effects=[withStroke(linewidth=1.95, foreground="black")],
                    )
                )
                ax = axes[j + 1][col]
                ax.imshow(
                    region["crop"],
                    origin="lower",
                    extent=region["extent"],
                    cmap="gray",
                    vmin=region["limits"][0],
                    vmax=region["limits"][1],
                    interpolation="spline36",
                    interpolation_stage="data",
                )
                xy = calls[f"points{j}"]
                labels = point_labels(xy, maps, k)
                ax.add_artist(SpotLayer(xy, labels, maps["palette"], brain))
                ax.set(xlim=(x, right), ylim=(y, upper))
                scale_bar(ax, 50 if brain else 25)
    save_overlay(fig, path)


def render(root: Path, tag: str, output: Path) -> None:
    """Draw the Leiden maps and nuclear insets for one specimen.

    Parameters
    ----------
    root : Path
        Directory containing the cluster, count, crop and point arrays.
    tag : str
        Manuscript sample prefix, cells, tissue or z.
    output : Path
        Destination directory for print PNGs and PDFs.
    """
    with np.load(root / f"{tag}.npz") as data:
        maps = dict(data)
    for first, area in ((0, 3), (4, 2)):
        directory = output / f"{area}pixels"
        directory.mkdir(exist_ok=True)
        order = [first, first + 1, first + 2]
        if tag == "z":
            # Both area comparisons share the deposited MERlin reference.
            order.append(8)
            rows = [order[:2], order[2:]]
            name = f"Zhuang_{area}px"
        else:
            rows = [order]
            name = f"4T1_{tag}"
        overview(maps, rows, directory / f"{name}_maps")
        if tag != "cells":
            overlays(root, maps, tag, order, directory / f"{name}_nuclei")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Sample directory with joint Leiden maps"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    apply_style()
    tag = SAMPLES[args.root.name]
    if tag != "cells":
        prepare_insets(args.root, tag)
    output = args.output or args.root
    output.mkdir(exist_ok=True, parents=True)
    render(args.root, tag, output)
