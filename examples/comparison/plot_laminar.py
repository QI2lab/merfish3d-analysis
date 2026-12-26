"""Plot native Laminar fields and signed Serval count differences."""

import argparse
from io import BytesIO
from pathlib import Path

import h5py
import laminar
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from PIL import Image
from scipy.ndimage import map_coordinates

BACKGROUND = "#10151b"
# Original lower-middle section, including its 128 µm bottom margin, in world XY.
ZHUANG_SECTION = (104, -4160, 2744, -1200)
SCALE_UM = {"4T1-cell-culture": 200, "4T1-tissue": 200, "Zhuang-MOp": 2000}
# One interval per decade, with a linear range from -1 to +1 transcript.
TICKS = [-10, -1, 0, 1, 10, 100, 1000]
NORM = SymLogNorm(linthresh=1, linscale=0.9, vmin=TICKS[0], vmax=TICKS[-1])
CMAP = LinearSegmentedColormap.from_list(
    "count_difference",
    ["#8cfbfa", "#2188bb", BACKGROUND, "#562576", "#c13a71", "#fe9650", "#fff49a"],
    N=601,
)


def sample_colors(root: Path, directories: list[str]) -> dict:
    """Reuse the sample projection fitted to all original 16 µm queries.

    Parameters
    ----------
    root : pathlib.Path
        Sample directory.
    directories : list of str
        Relative paths of the full and cutoff fields.
    """
    path = root / "colors.npz"
    if not path.exists():
        vectors = []
        for directory in directories:
            with h5py.File(root / directory / "bins.h5ad", "r") as f:
                vectors.append(f["obsm/X_laminar"][:])
        np.savez(path, **laminar.pl.fit_colors(np.concatenate(vectors)))
    with np.load(path) as colors:
        return dict(colors)


def native_maps(root: Path, index: pd.DataFrame) -> tuple[dict, dict, np.ndarray]:
    """Place field colors and Serval counts on the same native XY lattice.

    Parameters
    ----------
    root : pathlib.Path
        Sample directory with registered XY coordinates in µm.
    index : pandas.DataFrame
        Transcript totals indexed by relative field directory.
    """
    colors = sample_colors(root, list(index.index))
    images, counts, origins = {}, {}, {}
    for name, row in index.iterrows():
        field = laminar.Field.load(root / name / "field.npz")
        assert field.lattice_um == 8 and field.n_embedded == row.genes
        fig, ax = plt.subplots()
        laminar.pl.field(field, ax=ax, basis=colors, scale_bar=False)
        image = ax.images[0]
        rgba = np.asarray(image.get_array())
        origins[name] = np.array(image.get_extent()[::2], dtype=int) // 8
        images[name] = np.where(
            rgba[:, :, 3:] > 0, rgba[:, :, :3], to_rgb(BACKGROUND)
        ).astype(np.float32)
        if name.startswith("Serval-CoSiD/"):
            x, y = origins[name]
            counts[name] = np.zeros(rgba.shape[:2], dtype=np.int32)
            counts[name][field.bin_iy - y, field.bin_ix - x] = field.bin_n
            assert counts[name].sum() == row.genes
        plt.close(fig)
        del field

    # A cutoff can remove an entire edge row. Align the two grids in world coordinates.
    low = np.min(list(origins.values()), axis=0)
    high = np.max([origins[k] + im.shape[1::-1] for k, im in images.items()], axis=0)
    nx, ny = high - low
    for name, im in images.items():
        x, y = origins[name] - low
        region = np.s_[y : y + im.shape[0], x : x + im.shape[1]]
        images[name] = np.full((ny, nx, 3), to_rgb(BACKGROUND), dtype=np.float32)
        images[name][region] = im
        if name in counts:
            aligned = np.zeros((ny, nx), dtype=np.int32)
            aligned[region] = counts[name]
            counts[name] = aligned
    return images, counts, low * 8


def _scale_bar(ax: plt.Axes, width_um: float, length_um: float) -> None:
    """Draw a white bar six points from the lower-right panel edges.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Image panel at its final aspect ratio.
    width_um : float
        Horizontal field of view in micrometers.
    length_um : float
        Physical bar length in micrometers.
    """
    bounds = ax.get_position()
    w, h = ax.figure.get_size_inches() * (bounds.width, bounds.height) * 72
    right, y = 1 - 6 / w, 7.5 / h
    ax.plot(
        [right - length_um / width_um, right],
        [y, y],
        transform=ax.transAxes,
        color="white",
        linewidth=3,
        solid_capstyle="butt",
        path_effects=[withStroke(linewidth=3.6, foreground=BACKGROUND)],
        zorder=5,
    )


def save_figure(path: Path, rows: list, scale_um: int) -> None:
    """Save native panel images with a power-of-ten scale for signed count differences.

    Parameters
    ----------
    path : pathlib.Path
        Figure path without the file extension.
    rows : list
        Rows of XY maps in display order, with a signed count map last if present.
    scale_um : int
        Length of the horizontal scale bar in µm.
    """
    ny, nx = rows[0][0].shape[:2]
    nrows, ncols = len(rows), len(rows[0])
    # Overviews retain the magnification of the original three-column layout.
    dpi = 900
    width = int(7.5 * dpi)
    gap = dpi // 3  # 24 pt of white space for the manuscript panel labels.
    columns = 3 if ncols == 1 else ncols
    factor = max(1, int((width / columns - gap) // nx))
    w, h = nx * factor, ny * factor
    difference = rows[0][-1].ndim == 2
    if ncols == 1:
        width = w
    pitch = min(width / ncols, w + gap * 1.45)
    left_margin = (width - (ncols - 1) * pitch - w) / 2
    pt = dpi / 72
    margin = 28 * pt if difference else gap
    foot = 24 * pt if difference else 0
    height = nrows * h + (nrows - 1) * gap + foot + 2 * margin
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.suppressComposite = True
    panels = [(r, c, a) for r, row in enumerate(rows) for c, a in enumerate(row)]
    for r, c, a in panels:
        left = left_margin + c * pitch
        bottom = margin + foot + (nrows - 1 - r) * (h + gap)
        ax = fig.add_axes((left / width, bottom / height, w / width, h / height))
        ax.set_axis_off()
        settings = {"cmap": CMAP, "norm": NORM} if a.ndim == 2 else {}
        if factor > 1:
            a = a.repeat(factor, axis=0).repeat(factor, axis=1)
        image = ax.imshow(
            a, origin="lower", interpolation="none", resample=False, **settings
        )
        _scale_bar(ax, 8 * nx, scale_um)
    if difference:
        # Center the same two-inch scale under the difference column in each sample.
        cax = fig.add_axes(
            (
                (left + w / 2 - dpi) / width,
                (margin + 14.5 * pt) / height,
                2 * dpi / width,
                4 * pt / height,
            )
        )
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=TICKS)
        bar.set_ticklabels(
            [r"$-10^1$", r"$-10^0$", "0", r"$10^0$", r"$10^1$", r"$10^2$", r"$10^3$"]
        )
        bar.outline.set_visible(False)
        bar.solids.set_edgecolor("face")
        bar.solids.set_rasterized(False)
        bar.ax.minorticks_off()
        bar.ax.tick_params(labelsize=9, pad=11.8, length=2.5, width=0.65)
        plt.setp(bar.ax.get_xticklabels(), verticalalignment="baseline")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path.with_suffix(".pdf"), dpi=dpi)
    fig.savefig(path.with_suffix(".png"), dpi=dpi)
    plt.close(fig)


def _nuclear_crop(
    path: Path, window: tuple[int, int, int, int], tiff: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop one registered nuclear projection at native pixel edges.

    Parameters
    ----------
    path : pathlib.Path
        Native 16-bit nuclear projection and registered XY extents in µm.
    window : tuple of int
        Region bounds (x0, y0, x1, y1) in tissue coordinates in µm.
    tiff : pathlib.Path
        Grayscale crop for inspection on the native sampling grid.
    """
    with np.load(path) as stain:
        nuclei, extent = stain["nuclei"], stain["extent"]
    # Include partial pixels at the box edges in either camera orientation.
    shape = np.array(nuclei.shape[::-1])
    pitch = (extent[1::2] - extent[::2]) / shape
    edges = (np.reshape(window, (2, 2)) - extent[::2]) / pitch
    start = np.floor(edges.min(axis=0)).astype(int)
    stop = np.ceil(edges.max(axis=0)).astype(int)
    assert np.all(start >= 0) and np.all(stop <= shape)
    crop = nuclei[start[1] : stop[1], start[0] : stop[0]]
    bounds = extent[::2] + np.array([start, stop]) * pitch
    # TIFF rows start at the top. PDF panels use the measured pixel edges directly.
    display = crop[::-1] if pitch[1] > 0 else crop
    if pitch[0] < 0:
        display = display[:, ::-1]
    Image.fromarray(display).save(
        tiff, compression="tiff_adobe_deflate", dpi=tuple(25400 / abs(pitch))
    )
    return crop, bounds.T.ravel(), np.percentile(nuclei, (1, 99.8))


def _save_nuclear_pdf(fig: plt.Figure, path: Path) -> None:
    """Preserve 16-bit nuclear images under the vector transcript overlays.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Tissue panels with native grayscale crops and registered image extents.
    path : pathlib.Path
        Output PDF.
    """
    from pypdf import PdfWriter
    from pypdf.generic import (
        ArrayObject,
        BooleanObject,
        FloatObject,
        NameObject,
        NumberObject,
    )

    # Matplotlib exports eight-bit images. Retain its placements and restore
    # each native 16-bit crop with a shared display window per region.
    with BytesIO() as buf:
        fig.savefig(buf, format="pdf", dpi=fig.dpi)
        pdf = PdfWriter(clone_from=buf)
    pdf.pdf_header = "%PDF-1.5"
    objects = pdf.pages[0]["/Resources"]["/XObject"]
    images = (ref.get_object() for ref in objects.values())
    streams = (im for im in images if im["/Subtype"] == "/Image")
    artists = (artist for ax in fig.axes for artist in ax.images)
    for im, artist in zip(streams, artists, strict=True):
        crop = np.asarray(artist.get_array())
        if crop.ndim != 2:
            continue
        assert (im["/Height"], im["/Width"]) == crop.shape
        limits = artist.get_clim()
        im.set_data(crop[::-1].astype(">u2").tobytes())
        im.pop("/DecodeParms", None)
        im[NameObject("/ColorSpace")] = NameObject("/DeviceGray")
        im[NameObject("/BitsPerComponent")] = NumberObject(16)
        im[NameObject("/Interpolate")] = BooleanObject(True)
        im[NameObject("/Decode")] = ArrayObject(
            [FloatObject((v - limits[0]) / np.ptp(limits)) for v in (0, 65535)]
        )
    pdf.compress_identical_objects()
    pdf.write(path)


def render_tissue_nuclei(root: Path, projection: Path) -> None:
    """Show registered nuclear projections beneath the full transcript sets.

    Parameters
    ----------
    root : pathlib.Path
        4T1 tissue or Zhuang motor cortex Laminar results directory.
    projection : pathlib.Path
        Registered FOV 278 DAPI projection for Zhuang or 4T1 FOV 30 beside FOV 53.
    """
    names = pd.read_csv(root / "index.csv").directory
    colors = sample_colors(root, names.tolist())
    full = names[~names.str.endswith("/cutoff")]
    if root.name == "Zhuang-MOp":
        window = (888, -1552, 1088, -1352)
        region = _nuclear_crop(projection, window, root / "nuclei_roi.tif")
        for minimum in (2, 3):
            # The registered two-pixel MERlin reference is common to both panels.
            columns = full[
                full.str.contains(f"/{minimum}-pixels") | full.str.startswith("MERlin/")
            ]
            _render_overlay(
                root,
                columns.tolist(),
                colors,
                [(window, *region)],
                f"section_nuclei_{minimum}px",
            )
        return

    regions = []
    for x, y, path, tiff in (
        (67104, 41064, projection, "nuclei_roi.tif"),
        (
            67664,
            42472,
            projection.with_name("nuclei_fov053.npz"),
            "nuclei_roi_upper_right.tif",
        ),
    ):
        window = (x, y, x + 240, y + 240)
        regions.append((window, *_nuclear_crop(path, window, root / tiff)))
    _render_overlay(root, full.tolist(), colors, regions, "comparison_nuclei")


def _render_overlay(
    root: Path, full: list[str], colors: dict, regions: list, filename: str
) -> None:
    """Render the same nuclear crop and scale under each column of Laminar calls.

    Parameters
    ----------
    root : pathlib.Path
        Directory containing this sample's registered Laminar fields.
    full : list of str
        Full-call field directories in column order.
    colors : dict
        Shared Laminar color projection for this sample.
    regions : list
        World XY windows in µm, grayscale crops, pixel edges and display limits.
    filename : str
        Output filename without the PDF or PNG extension.
    """
    zhuang = root.name == "Zhuang-MOp"
    # Keep the raster panels at least as wide as the native nuclear crops.
    dpi = 1350 if zhuang else 900
    width, gap = int(7.5 * dpi), dpi // 3
    columns = len(full)
    for col, name in enumerate(full):
        field = laminar.Field.load(root / name / "field.npz")
        nx, ny = int(np.ptp(field.bin_ix)) + 1, int(np.ptp(field.bin_iy)) + 1
        if zhuang:
            x0, y0, x1, y1 = ZHUANG_SECTION
            nx, ny = (x1 - x0) // 8, (y1 - y0) // 8
        if col == 0:
            factor = (width // columns - gap) // nx
            w, h = nx * factor, ny * factor
            top_y = gap + len(regions) * (w + gap)
            height = top_y + h + gap
            fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
            fig.suppressComposite = True
        left = ((col + 0.5) * width / columns - w / 2) / width
        top = fig.add_axes((left, top_y / height, w / width, h / height))
        laminar.pl.field(field, ax=top, basis=colors, scale_bar=False, axes=True)
        top.set_axis_off()
        image = top.images[0]
        rgba = np.asarray(image.get_array())
        rgb = np.where(rgba[:, :, 3:] > 0, rgba[:, :, :3], to_rgb(BACKGROUND))
        if zhuang:
            origin = np.array(image.get_extent()[::2], dtype=int)
            rgb = zhuang_section(rgb, origin)
            image.set_extent((x0, x1, y0, y1))
            top.set(xlim=(x0, x1), ylim=(y0, y1))
        image.set_data(rgb.repeat(factor, axis=0).repeat(factor, axis=1))
        image.set_interpolation("none")
        _scale_bar(top, nx * field.lattice_um, 500 if zhuang else SCALE_UM[root.name])
        for row, (window, crop, extent, limits) in enumerate(regions, 1):
            side = window[2] - window[0]
            top.add_patch(
                Rectangle(
                    window[:2],
                    side,
                    side,
                    fill=False,
                    edgecolor="white",
                    linewidth=1.35,
                    path_effects=[withStroke(linewidth=1.85, foreground=BACKGROUND)],
                )
            )
            bottom = top_y - row * (w + gap)
            zoom = fig.add_axes((left, bottom / height, w / width, w / height))
            zoom.imshow(
                crop,
                origin="lower",
                extent=extent,
                cmap="gray",
                vmin=limits[0],
                vmax=limits[1],
                interpolation="none",
            )
            laminar.pl.transcripts(
                field,
                ax=zoom,
                basis=colors,
                window=window,
                size=0.25 if zhuang else 2.0,
                axes=True,
                scale_bar=False,
            )
            calls = zoom.collections[-1]
            calls.set_alpha(0.8)
            if zhuang:
                # Laminar stores empty bins as transparent black. Interpolate at
                # each transcript and divide by the weight of occupied bins.
                xy = (calls.get_offsets() - origin) / field.lattice_um - 0.5
                values = np.column_stack(
                    [
                        map_coordinates(channel, xy.T[::-1], order=1, mode="nearest")
                        for channel in np.moveaxis(rgba, -1, 0)
                    ]
                )
                calls.set_facecolors(values[:, :3] / values[:, 3:])
                calls.set_edgecolors("#999999")
            else:
                brightness = calls.get_facecolors()[:, :3] @ [0.299, 0.587, 0.114]
                calls.set_edgecolors(np.where(brightness > 0.5, "black", "white"))
            calls.set_linewidth(0.075 if zhuang else 0.18)
            calls.set_rasterized(False)
            calls.set_antialiased(True)
            zoom.set_axis_off()
            _scale_bar(zoom, side, 25)
            print(name, window, len(calls.get_offsets()), "transcripts", flush=True)
        del field
    _save_nuclear_pdf(fig, root / f"{filename}.pdf")
    for ax in fig.axes:
        for image in ax.images:
            if image.get_array().ndim == 2:
                image.set_interpolation("spline36")
                image.set_interpolation_stage("data")
    fig.savefig(root / f"{filename}.png", dpi=dpi)
    plt.close(fig)


def zhuang_section(image: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Frame the isolated motor cortex section on the registered 8 µm grid.

    Parameters
    ----------
    image : numpy.ndarray
        Native Y, X, RGB field with increasing world Y.
    origin : numpy.ndarray
        Lower-left XY edge of the field in µm.
    """
    (x0, y0), (x1, y1) = (np.reshape(ZHUANG_SECTION, (2, 2)) - origin) // 8
    # Each field omits a different number of empty grid rows at the bottom.
    section = np.full((y1 - y0, x1 - x0, 3), to_rgb(BACKGROUND), dtype=image.dtype)
    section[-y0:] = image[:y1, x0:x1]
    return section


def render(root: Path) -> None:
    """Compare the full call sets, then full and near-5% Serval counts.

    Parameters
    ----------
    root : pathlib.Path
        Sample directory with the final Laminar fields and sweep index.
    """
    index = pd.read_csv(root / "index.csv", index_col="directory")
    images, counts, origin = native_maps(root, index)
    scale = SCALE_UM[root.name]
    for name, image in images.items():
        save_figure(root / name / "overview", [[image]], scale)

    serval_rows = []
    zhuang = root.name == "Zhuang-MOp"
    for minimum in [3, 2] if zhuang else [3]:
        area = f"{minimum}-pixels"
        full = f"Serval-CoSiD/{area}/full"
        cutoff = f"Serval-CoSiD/{area}/cutoff"
        delta = counts[full] - counts[cutoff]
        assert delta.sum() == index.at[full, "genes"] - index.at[cutoff, "genes"]
        ist3d = [images[f"ist3d-iterative/{area}"], images[f"ist3d-cosid/{area}"]]
        if zhuang:
            # Only the two-pixel MERlin calls were deposited.
            rows = [ist3d, [images[full], images["MERlin/2-pixels"]]]
            save_figure(root / f"comparison_{minimum}px", rows, scale)
            zoom = [[zhuang_section(image, origin) for image in row] for row in rows]
            save_figure(root / f"section_{minimum}px", zoom, 500)
        else:
            save_figure(root / "comparison", [[*ist3d, images[full]]], scale)
        serval_rows.append([images[full], images[cutoff], delta])
        print(
            root.name,
            area,
            delta.shape,
            int(delta.sum()),
            int(delta.min()),
            int(delta.max()),
            flush=True,
        )
    save_figure(root / "serval_comparison", serval_rows, scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Sample directory containing index.csv")
    root = parser.parse_args().root
    render(root)
    if root.name == "4T1-tissue":
        render_tissue_nuclei(root, root / "nuclei_fov030.npz")
    elif root.name == "Zhuang-MOp":
        render_tissue_nuclei(root, root / "nuclei_fov278.npz")
