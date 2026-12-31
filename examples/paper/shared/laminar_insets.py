"""Prepare registered nuclear images and nonblank calls for the Laminar insets."""

from pathlib import Path

import numpy as np
from cluster_laminar import call_sets

TISSUE_WINDOWS = {30: (67104, 41064), 53: (67664, 42472)}
MOP_TILES = (320, 321, 322, 323, 335, 336, 337, 338, 339)
MOP_WINDOW = np.array([1680, -2656, 2192, -2144], dtype=np.int32)


def tissue_crop(path: Path, xy: tuple[int, int]) -> dict[str, np.ndarray]:
    """Crop a 240 µm tissue square at the native pixel edges.

    Parameters
    ----------
    path : Path
        Nuclear projection and registered XY extent for field 30 or 53.
    xy : tuple of int
        Lower-left corner in registered micrometers.
    """
    with np.load(path) as stain:
        nuclei, extent = stain["nuclei"], stain["extent"]
    window = np.array([*xy, xy[0] + 240, xy[1] + 240])
    # Both camera axes can run opposite to the corresponding world axes.
    shape = np.array(nuclei.shape[::-1])
    pitch = (extent[1::2] - extent[::2]) / shape
    edges = (window.reshape(2, 2) - extent[::2]) / pitch
    start = np.floor(edges.min(axis=0)).astype(int)
    stop = np.ceil(edges.max(axis=0)).astype(int)
    if np.any(start < 0) or np.any(stop > shape):
        raise ValueError(f"Nuclear inset falls outside {path}")
    crop = nuclei[start[1] : stop[1], start[0] : stop[0]]
    bounds = extent[::2] + np.array([start, stop]) * pitch
    return {
        "window": window,
        "crop": crop,
        "extent": bounds.T.ravel(),
        "limits": np.percentile(nuclei, (1, 99.8)),
    }


def mop_crop(root: Path) -> dict[str, np.ndarray]:
    """Mosaic native DAPI projections using the closest field center in overlaps.

    Parameters
    ----------
    root : Path
        Laminar directory with nine registered motor cortex projections.
    """
    with np.load(root / "nuclei_fov336.npz") as ref:
        extent = ref["extent"]
        shape = np.array(ref["nuclei"].shape[::-1])
    pitch = (extent[1::2] - extent[::2]) / shape
    if not np.allclose(pitch, 0.1085):
        raise ValueError("Expected the registered 0.1085 µm DAPI grid.")
    rect = (MOP_WINDOW.reshape(2, 2) - extent[::2]) / pitch
    lo, hi = np.floor(rect[0]).astype(int), np.ceil(rect[1]).astype(int)
    edges = extent[::2] + np.stack([lo, hi]) * pitch
    x, y = [
        origin + (np.arange(size) + 0.5) * step
        for origin, size, step in zip(edges[0], hi - lo, pitch, strict=True)
    ]
    crop = np.zeros((len(y), len(x)), np.uint16)
    best = np.full(crop.shape, np.inf, dtype=np.float32)
    fields = np.zeros_like(crop)
    extents = []
    for tile in MOP_TILES:
        with np.load(root / f"nuclei_fov{tile:03d}.npz") as field:
            frame, bounds = field["nuclei"], field["extent"]
        extents.append(bounds)
        step = (bounds[1::2] - bounds[::2]) / shape
        if not np.allclose(step, pitch) or frame.shape != tuple(shape[::-1]):
            raise ValueError(f"Inconsistent DAPI sampling in field {tile}")
        ux, uy = (x - bounds[0]) / step[0], (y - bounds[2]) / step[1]
        sx = slice(*np.searchsorted(ux, [0, shape[0]]))
        sy = slice(*np.searchsorted(uy, [0, shape[1]]))
        distance = (
            (uy[sy, None] - shape[1] / 2) ** 2 + (ux[None, sx] - shape[0] / 2) ** 2
        ).astype(np.float32)
        use = distance < best[sy, sx]
        pixels = frame[np.ix_(uy[sy].astype(int), ux[sx].astype(int))]
        crop[sy, sx][use] = pixels[use]
        fields[sy, sx][use] = tile
        best[sy, sx][use] = distance[use]
    return {
        "window": MOP_WINDOW,
        "crop": crop,
        "extent": edges.T.ravel(),
        "limits": np.percentile(crop[fields != 0], [1, 99.8]),
        "field_yx": fields,
        "field_ids": np.array(MOP_TILES),
        "field_extents": np.array(extents),
    }


def prepare_insets(root: Path, tag: str) -> None:
    """Save the nuclear crops and the calls inside each half-open XY window.

    Parameters
    ----------
    root : Path
        Sample directory with registered projections and native Laminar fields.
    tag : str
        Manuscript sample prefix, tissue or z.
    """
    if tag == "z":
        regions = [mop_crop(root)]
    else:
        regions = [
            tissue_crop(root / f"nuclei_fov{tile:03d}.npz", xy)
            for tile, xy in TISSUE_WINDOWS.items()
        ]
    for j, region in enumerate(regions):
        np.savez_compressed(root / f"crop_{tag}_{j}.npz", **region)
    for i, directory in enumerate(call_sets(tag)):
        if directory.endswith("/cutoff"):
            continue
        # Read only transcript coordinates from the field in embedding order.
        with np.load(root / directory / "field.npz") as field:
            x, y = field["x"], field["y"]
        points = {}
        for j, region in enumerate(regions):
            x0, y0, x1, y1 = region["window"]
            keep = (x >= x0) & (y >= y0) & (x < x1) & (y < y1)
            points[f"points{j}"] = np.column_stack((x[keep], y[keep])).astype(
                np.float64
            )
        np.savez_compressed(root / f"calls_{tag}_{i}.npz", **points)
