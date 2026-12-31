"""Blend opaque, cluster-colored transcript layers over native nuclear projections."""

from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import RendererAgg
from numba import njit
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    BooleanObject,
    DecodedStreamObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
)


@njit(cache=True)
def _lighten(
    dst: np.ndarray,
    xy: np.ndarray,
    labels: np.ndarray,
    palette: np.ndarray,
    radius: float,
) -> None:
    """Paint circles in transcript order and apply Lighten at fourfold sampling.

    Parameters
    ----------
    dst : numpy.ndarray
        Opaque RGBA inset, updated in place.
    xy : numpy.ndarray
        Transcript centers in pixels from the upper left.
    labels : numpy.ndarray
        Positive cluster IDs in paint order.
    palette : numpy.ndarray
        Cluster RGB values in [0, 1] with black at index zero.
    radius : float
        Marker radius in output pixels.
    """
    h, w = dst.shape[:2]
    mask = np.zeros((h * 4, w * 4), np.uint8)
    r = radius * 4
    for k in range(len(labels)):
        x, y = xy[k] * 4
        for v in range(max(int(y - r), 0), min(int(y + r + 1), h * 4)):
            for u in range(max(int(x - r), 0), min(int(x + r + 1), w * 4)):
                if (u + 0.5 - x) ** 2 + (v + 0.5 - y) ** 2 < r * r:
                    mask[v, u] = labels[k]
    for row in range(h):
        for col in range(w):
            for j in range(3):
                gray = float(dst[row, col, j])
                value = 0.0
                for dy in range(4):
                    for dx in range(4):
                        code = mask[4 * row + dy, 4 * col + dx]
                        value += max(gray, 255.0 * palette[code, j])
                dst[row, col, j] = round(value / 16)


class SpotLayer(Artist):
    """Draw one registered transcript layer with the PDF Lighten blend.

    Parameters
    ----------
    xy : numpy.ndarray
        Transcript centers in registered XY micrometers.
    labels : numpy.ndarray
        Cluster of the bin containing each transcript.
    palette : numpy.ndarray
        Per-specimen RGB lookup table.
    brain : bool
        Use the motor cortex marker size.
    """

    def __init__(
        self, xy: np.ndarray, labels: np.ndarray, palette: np.ndarray, brain: bool
    ) -> None:
        """Set the layer below the scale bar and above the nuclear image.

        Parameters
        ----------
        xy : numpy.ndarray
            Registered XY points in micrometers.
        labels : numpy.ndarray
            Cluster IDs in the same order as the points.
        palette : numpy.ndarray
            RGB colors indexed by cluster ID.
        brain : bool
            Draw 0.36 pt circles for motor cortex or √2 pt circles for 4T1.
        """
        super().__init__()
        self.xy = xy
        self.labels = labels
        self.palette = palette
        self.brain = brain
        self.set_zorder(1)

    def draw(self, renderer: RendererAgg) -> None:
        """Composite the region in the print PNG before drawing the scale bar.

        Parameters
        ----------
        renderer : matplotlib.backends.backend_agg.RendererAgg
            Raster backend at the final resolution.
        """
        canvas = np.asarray(renderer.buffer_rgba())
        x0, y0, x1, y1 = np.rint(self.axes.bbox.extents).astype(int)
        points = self.axes.transData.transform(self.xy)
        points[:, 0] -= x0
        points[:, 1] = y1 - points[:, 1]
        target = canvas[len(canvas) - y1 : len(canvas) - y0, x0:x1]
        diameter = 0.36 if self.brain else np.sqrt(2)
        _lighten(
            target,
            points,
            self.labels,
            self.palette,
            renderer.points_to_pixels(diameter) / 2,
        )
        self.stale = False


def _vector_groups(pdf: PdfWriter, layers: list[SpotLayer]) -> None:
    """Isolate each vector layer so overlapping points keep the last point's hue.

    Parameters
    ----------
    pdf : pypdf.PdfWriter
        Matplotlib PDF with one scatter collection per inset.
    layers : list of SpotLayer
        Transcript layers in PDF drawing order.
    """
    page = pdf.pages[0]
    resources = page["/Resources"]
    objects = resources["/XObject"]
    resources["/ExtGState"][NameObject("/SpotLighten")] = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/ExtGState"),
            NameObject("/BM"): NameObject("/Lighten"),
        }
    )
    # Matplotlib has no isolated blend groups. Its PDF backend names the
    # repeated scatter markers /P0, /P1, ... and clips each to its panel.
    # The final PDF removed the outline and scaled the original MOp
    # marker to 0.36 pt after Matplotlib rounded its Bezier coordinates.
    circle = objects["/P0"]
    path = circle.get_data()
    if not path.endswith(b"B\n"):
        raise ValueError("Unexpected Matplotlib marker path.")
    circle.set_data(path[:-2] + b"f\n")
    scale = 0.36 / (0.5 * 200 / 512) if layers[0].brain else 1
    circle[NameObject("/Matrix")] = ArrayObject(
        [FloatObject(v) for v in (scale, 0, 0, scale, 0, 0)]
    )
    raw = page["/Contents"].get_data()
    for i, layer in reversed(list(enumerate(layers))):
        marker = NameObject(f"/P{i}")
        if objects[marker] is not circle:
            raise ValueError("Expected one shared marker per specimen.")
        token = f"{marker} Do".encode()
        start = raw.rindex(b" re W n", 0, raw.index(token)) + len(b" re W n")
        end = raw.rindex(token) + len(token)
        drawing = raw[start:end]
        if drawing.count(token) != len(layer.xy):
            raise ValueError("PDF marker count differs from the registered calls.")
        x, y, w, h = map(float, raw[:start].rsplit(b" q ", 1)[1].split()[:4])
        group = NameObject(f"/Spots{i}")
        form = DecodedStreamObject()
        form.set_data(drawing)
        form = form.flate_encode()
        form.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Form"),
                NameObject("/BBox"): ArrayObject(
                    [FloatObject(v) for v in (x, y, x + w, y + h)]
                ),
                NameObject("/Group"): DictionaryObject(
                    {
                        NameObject("/S"): NameObject("/Transparency"),
                        NameObject("/I"): BooleanObject(True),
                        NameObject("/CS"): NameObject("/DeviceRGB"),
                    }
                ),
                NameObject("/Resources"): DictionaryObject(
                    {
                        NameObject("/XObject"): DictionaryObject(
                            {marker: objects.raw_get(marker)}
                        )
                    }
                ),
            }
        )
        objects[group] = pdf._add_object(form)
        del objects[marker]
        raw = raw[:start] + f" /SpotLighten gs {group} Do".encode() + raw[end:]
    page["/Contents"].set_data(raw)


def save_overlay(fig: plt.Figure, path: Path) -> None:
    """Save the print PNG and a vector PDF with native 16-bit nuclear images.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Overview and inset panels in row-major order.
    path : Path
        Manuscript output path without the extension.
    """
    fig.savefig(path.with_suffix(".png"), dpi=fig.dpi)
    layers = []
    crops = []
    for ax in fig.axes:
        for layer in list(ax.artists):
            if isinstance(layer, SpotLayer):
                layers.append(layer)
                layer.remove()
                ax.scatter(
                    *layer.xy.T,
                    s=0.25 * (200 / 512) ** 2 if layer.brain else 2,
                    facecolors=layer.palette[layer.labels],
                    edgecolors="#191919" if layer.brain else "#181818",
                    linewidths=0.055 * 200 / 512 if layer.brain else 0.12,
                    alpha=1,
                    rasterized=False,
                )
                image = ax.images[0]
                crop = np.asarray(image.get_array())
                crops.append((crop, image.get_clim()))
                # Matplotlib exports eight-bit images. Reserve the same XY
                # extent with a small raster, then embed the full native crop.
                image.set_data(crop[::10, ::10])
                image.set_interpolation("none")

    with BytesIO() as buf:
        fig.savefig(buf, format="pdf", dpi=fig.dpi)
        pdf = PdfWriter(clone_from=buf)
    plt.close(fig)
    objects = pdf.pages[0]["/Resources"]["/XObject"]
    images = [
        ref.get_object()
        for ref in objects.values()
        if ref.get_object()["/Subtype"] == "/Image"
    ]
    for image, (crop, limits) in zip(images[-len(crops) :], crops, strict=True):
        image.set_data(crop[::-1].astype(">u2").tobytes())
        image.pop("/DecodeParms", None)
        image[NameObject("/Height")] = NumberObject(crop.shape[0])
        image[NameObject("/Width")] = NumberObject(crop.shape[1])
        image[NameObject("/ColorSpace")] = NameObject("/DeviceGray")
        image[NameObject("/BitsPerComponent")] = NumberObject(16)
        image[NameObject("/Interpolate")] = BooleanObject(True)
        image[NameObject("/Decode")] = ArrayObject(
            [FloatObject((v - limits[0]) / np.ptp(limits)) for v in (0, 65535)]
        )
    # Compact duplicate projections and markers before building PDF forms.
    pdf.compress_identical_objects()
    with BytesIO() as buf:
        pdf.write(buf)
        pdf = PdfWriter(clone_from=buf)
    pdf.pdf_header = "%PDF-1.7"
    _vector_groups(pdf, layers)
    pdf.write(path.with_suffix(".pdf"))
