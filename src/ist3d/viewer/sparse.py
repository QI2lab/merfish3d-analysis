"""Sparse VisPy geometry helpers for datastore viewer overlays."""

from typing import Any

import numpy as np
from matplotlib.colors import to_rgba

from ist3d.viewer.colors import transcript_color_hex
from ist3d.viewer.models import (
    SparseLineLayer,
    SparseOverlayPayload,
    SparsePointLayer,
)


def selected_point_data(
    layer: SparsePointLayer,
    z_index: int,
    use_3d: bool,
    project_z: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return VisPy marker positions and colors for one point layer.

    Parameters
    ----------
    layer : SparsePointLayer
        Point layer to render.
    z_index : int
        Current Z index for 2D rendering.
    use_3d : bool
        Whether to return X, Y, Z positions instead of X, Y positions.
    project_z : bool
        Whether to project all Z planes into one 2D view.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, float]
        Marker positions, RGBA colors, and marker size.
    """
    if not layer.selected_genes or layer.index.coords_sorted.size == 0:
        return _empty_positions(use_3d), np.empty((0, 4), dtype=np.float32), 0.0

    selected_genes = tuple(str(gene) for gene in layer.selected_genes)
    genes = layer.index.genes_sorted.astype(str, copy=False)
    keep = np.isin(genes, selected_genes)
    if not use_3d and not project_z:
        keep &= layer.index.z_sorted == int(z_index)
    if not keep.any():
        return _empty_positions(use_3d), np.empty((0, 4), dtype=np.float32), 0.0

    coords = layer.index.coords_sorted[keep]
    # VisPy uses XY pixel coordinates. Only the Z step needs scaling.
    positions = coords[:, [2, 1, 0] if use_3d else [2, 1]].astype(np.float32)
    if use_3d:
        z_step, pixel_size, _ = layer.spacing_zyx_um
        positions[:, 2] *= z_step / pixel_size
    visible_genes = genes[keep]
    colors = np.empty((len(coords), 4), dtype=np.float32)
    for value, gene in enumerate(selected_genes, start=1):
        colors[visible_genes == gene] = to_rgba(
            transcript_color_hex(value, len(selected_genes))
        )
    return positions, colors, float(layer.marker_size)


def selected_line_data(
    layer: SparseLineLayer,
    z_index: int,
    use_3d: bool,
    project_z: bool = False,
) -> tuple[np.ndarray, str, int, np.ndarray]:
    """
    Return VisPy line segment positions for one polyline layer.

    Parameters
    ----------
    layer : SparseLineLayer
        Line layer to render.
    z_index : int
        Current Z index for 2D rendering.
    use_3d : bool
        Whether to return X, Y, Z positions instead of X, Y positions.
    project_z : bool
        Whether to project all Z planes into one 2D view.

    Returns
    -------
    tuple[numpy.ndarray, str, int, numpy.ndarray]
        Vertex positions, color, line width, and explicit segment connectivity.
    """
    if not layer.z_aware:
        lines = ((z_index, points) for points in layer.polylines)
    elif not use_3d and project_z:
        lines = ((z_index, points) for points in layer.max_polylines_yx)
    elif not use_3d and layer.z_polylines_by_index is not None:
        lines = (
            (z_index, points) for points in layer.z_polylines_by_index.get(z_index, ())
        )
    else:
        # Show a 3D outline halfway through its Z interval.
        lines = (
            ((start + end) / 2, points)
            for start, end, points in layer.polylines
            if use_3d or int(start) <= z_index <= int(end)
        )

    z_step, pixel_size, _ = layer.spacing_zyx_um
    positions = []
    connects = []
    offset = 0
    for plane, points in lines:
        count = len(points)
        if count < 2:
            continue
        vertices = np.empty((count, 3 if use_3d else 2), dtype=np.float32)
        vertices[:, :2] = points[:, ::-1]
        if use_3d:
            vertices[:, 2] = plane * z_step / pixel_size
        positions.append(vertices)
        # Connect consecutive vertices only within this outline.
        indices = np.arange(offset, offset + count, dtype=np.uint32)
        connects.append(np.column_stack((indices[:-1], indices[1:])))
        offset += count

    vertices = np.concatenate(positions) if positions else _empty_positions(use_3d)
    segments = (
        np.concatenate(connects) if connects else np.empty((0, 2), dtype=np.uint32)
    )
    return vertices, layer.color, layer.width, segments


class SparseVispyOverlay:
    """Own sparse VisPy marker and line visuals for one NDV canvas."""

    def __init__(self) -> None:
        """Initialize an empty sparse overlay manager."""
        self._array_viewer: Any | None = None
        self._point_visuals: list[Any] = []
        self._line_visuals: list[Any] = []
        self._point_data_cache: dict[
            tuple[int, int, bool, bool], tuple[np.ndarray, np.ndarray, float]
        ] = {}
        self._line_data_cache: dict[
            tuple[int, int, bool, bool], tuple[np.ndarray, str, int, np.ndarray]
        ] = {}
        self._visual_ndim: int | None = None
        self.payload = SparseOverlayPayload()

    def attach(self, array_viewer: Any) -> None:
        """
        Attach sparse visuals to an NDV ArrayViewer.

        Parameters
        ----------
        array_viewer : Any
            NDV ArrayViewer instance.
        """
        if array_viewer is self._array_viewer:
            return
        self.clear()
        self._array_viewer = array_viewer

    def clear(self) -> None:
        """Remove all sparse visuals from the current canvas."""
        self._clear_visuals()
        self.payload = SparseOverlayPayload()
        self._array_viewer = None

    def set_payload(
        self,
        payload: SparseOverlayPayload,
    ) -> None:
        """
        Replace the sparse payload and clear payload-derived caches.

        Parameters
        ----------
        payload : SparseOverlayPayload
            Sparse overlay payload.
        """
        if payload is not self.payload:
            self._point_data_cache.clear()
            self._line_data_cache.clear()
        self.payload = payload

    def update(self, z_index: int, use_3d: bool, project_z: bool = False) -> None:
        """
        Refresh sparse visuals for the current Z index and dimensionality.

        Parameters
        ----------
        z_index : int
            Current Z index for 2D rendering.
        use_3d : bool
            Whether sparse geometry should be rendered in 3D.
        project_z : bool
            Whether sparse geometry should be projected across Z.
        """
        if self._array_viewer is None:
            return
        canvas_controller = self._array_viewer._canvas
        view = canvas_controller._view
        canvas = canvas_controller._canvas
        if canvas_controller is None or view is None:
            return

        self._sync_visual_mode(canvas_controller, view, use_3d)
        self._sync_visual_counts()
        self._update_point_visuals(view, z_index, use_3d, project_z)
        self._update_line_visuals(view, z_index, use_3d, project_z)

        if canvas is not None:
            canvas.update()

    def _sync_visual_mode(
        self, canvas_controller: Any, view: Any, use_3d: bool
    ) -> None:
        """
        Synchronize VisPy canvas dimensionality and camera state.

        Parameters
        ----------
        canvas_controller : Any
            NDV canvas controller.
        view : Any
            VisPy scene view.
        use_3d : bool
            Whether sparse geometry is 3D.
        """
        ndim = 3 if use_3d else 2
        ndim_changed = self._visual_ndim != ndim
        if self._visual_ndim is not None and ndim_changed:
            self._clear_visuals()
        if ndim_changed:
            with np.errstate(invalid="ignore"):
                canvas_controller.set_ndim(ndim)
            _configure_sparse_camera(view, use_3d)
        self._visual_ndim = ndim

    def _update_point_visuals(
        self,
        view: Any,
        z_index: int,
        use_3d: bool,
        project_z: bool,
    ) -> None:
        """
        Update all transcript point visuals.

        Parameters
        ----------
        view : Any
            VisPy scene view.
        z_index : int
            Current Z index.
        use_3d : bool
            Whether sparse geometry is 3D.
        project_z : bool
            Whether sparse geometry is max-projected.
        """
        for layer_index, (visual, layer) in enumerate(
            zip(self._point_visuals, self.payload.points, strict=True)
        ):
            positions, colors, marker_size = self._cached_point_data(
                layer_index,
                layer,
                z_index,
                use_3d,
                project_z,
            )
            visual.parent = view.scene
            visual.set_data(
                positions,
                face_color=colors,
                edge_color=colors,
                size=marker_size,
                symbol="disc",
                edge_width=0,
            )
            visual.order = 150

    def _update_line_visuals(
        self,
        view: Any,
        z_index: int,
        use_3d: bool,
        project_z: bool,
    ) -> None:
        """
        Update all sparse line visuals.

        Parameters
        ----------
        view : Any
            VisPy scene view.
        z_index : int
            Current Z index.
        use_3d : bool
            Whether sparse geometry is 3D.
        project_z : bool
            Whether sparse geometry is max-projected.
        """
        for layer_index, (visual, layer) in enumerate(
            zip(self._line_visuals, self.payload.lines, strict=True)
        ):
            positions, color, width, connect = self._cached_line_data(
                layer_index,
                layer,
                z_index,
                use_3d,
                project_z,
            )
            visual.parent = view.scene
            visual.set_data(pos=positions, color=color, width=width, connect=connect)
            visual.order = 140

    def _sync_visual_counts(self) -> None:
        """Resize marker and line visuals to match the sparse payload."""
        from vispy import scene

        while len(self._point_visuals) > len(self.payload.points):
            visual = self._point_visuals.pop()
            visual.parent = None
        while len(self._point_visuals) < len(self.payload.points):
            self._point_visuals.append(
                scene.visuals.Markers(
                    scaling="fixed",
                    antialias=1,
                    spherical=True,
                )
            )

        count = len(self.payload.lines)
        while len(self._line_visuals) > count:
            visual = self._line_visuals.pop()
            visual.parent = None
        while len(self._line_visuals) < count:
            self._line_visuals.append(scene.visuals.Line(method="gl", antialias=True))

    def _cached_point_data(
        self,
        layer_index: int,
        layer: SparsePointLayer,
        z_index: int,
        use_3d: bool,
        project_z: bool,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Return cached marker positions and colors for one sparse point layer.

        Parameters
        ----------
        layer_index : int
            Point layer index.
        layer : SparsePointLayer
            Sparse point layer.
        z_index : int
            Current Z index.
        use_3d : bool
            Whether sparse geometry is 3D.
        project_z : bool
            Whether sparse geometry is max-projected.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, float]
            Marker positions, RGBA colors, and marker size.
        """
        cache_z = -1 if use_3d or project_z else int(z_index)
        key = (layer_index, cache_z, use_3d, project_z)
        if key not in self._point_data_cache:
            self._point_data_cache[key] = selected_point_data(
                layer,
                z_index,
                use_3d,
                project_z,
            )
        return self._point_data_cache[key]

    def _cached_line_data(
        self,
        layer_index: int,
        layer: SparseLineLayer,
        z_index: int,
        use_3d: bool,
        project_z: bool,
    ) -> tuple[np.ndarray, str, int, np.ndarray]:
        """
        Return cached line vertices and connectivity for one sparse line layer.

        Parameters
        ----------
        layer_index : int
            Line layer index.
        layer : SparseLineLayer
            Sparse line layer.
        z_index : int
            Current Z index.
        use_3d : bool
            Whether sparse geometry is 3D.
        project_z : bool
            Whether sparse geometry is max-projected.

        Returns
        -------
        tuple[numpy.ndarray, str, int, numpy.ndarray]
            Vertices, color, width, and connectivity.
        """
        cache_z = -1 if use_3d or project_z else int(z_index)
        key = (layer_index, cache_z, use_3d, project_z)
        if key not in self._line_data_cache:
            self._line_data_cache[key] = selected_line_data(
                layer,
                z_index,
                use_3d,
                project_z,
            )
        return self._line_data_cache[key]

    def _clear_visuals(self) -> None:
        """Remove existing visuals while preserving the payload and viewer."""
        for visual in [
            *self._point_visuals,
            *self._line_visuals,
        ]:
            visual.parent = None
        self._point_visuals.clear()
        self._line_visuals.clear()
        self._point_data_cache.clear()
        self._line_data_cache.clear()
        self._visual_ndim = None


def _configure_sparse_camera(view: Any, use_3d: bool) -> None:
    """
    Use orthographic projection for scientific sparse 3D overlays.

    Parameters
    ----------
    view : Any
        VisPy scene view.
    use_3d : bool
        Whether sparse geometry is 3D.
    """
    if not use_3d:
        return
    camera = getattr(view, "camera", None)
    if camera is None:
        return
    if hasattr(camera, "fov"):
        camera.fov = 0.0
    if hasattr(camera, "depth_value"):
        camera.depth_value = 1e6


def _empty_positions(use_3d: bool) -> np.ndarray:
    """
    Return an empty VisPy position array.

    Parameters
    ----------
    use_3d : bool
        Whether the array should have three columns.

    Returns
    -------
    numpy.ndarray
        Empty position array.
    """
    return np.empty((0, 3 if use_3d else 2), dtype=np.float32)
