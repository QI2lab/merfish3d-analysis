"""Datastore-backed cache repository for viewer display builders."""

from typing import TYPE_CHECKING, Any

from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import pandas as pd

    from ist3d.qi2labDataStore import qi2labDataStore
    from ist3d.viewer.overlays import PointOverlayIndex

import numpy as np

from ist3d.viewer.overlays import build_transcript_index


class ViewerDataRepository:
    """Cache datastore reads needed by viewer display builders."""

    def __init__(self) -> None:
        """Initialize an empty repository."""
        self.datastore: qi2labDataStore | None = None
        self._transcript_tables: dict[tuple[Any, ...], pd.DataFrame | None] = {}
        self._cellpose_boundaries: Any | None = None
        self._cellpose_boundaries_loaded = False
        self._point_indices: dict[tuple[Any, ...], PointOverlayIndex] = {}

    def set_datastore(self, datastore: "qi2labDataStore") -> None:
        """
        Set the active datastore and clear cached derived data.

        Parameters
        ----------
        datastore : qi2labDataStore
            Source datastore.
        """
        self.datastore = datastore
        self._transcript_tables.clear()
        self._cellpose_boundaries = None
        self._cellpose_boundaries_loaded = False
        self._point_indices.clear()

    def require_datastore(self) -> "qi2labDataStore":
        """Return the active datastore, raising if none has been selected."""
        if self.datastore is None:
            raise ValueError("Select a datastore first.")
        return self.datastore

    def transcript_index(
        self,
        *,
        source: str,
        shape_zyx: tuple[int, int, int],
        origin_zyx_um: ArrayLike,
        spacing_zyx_um: ArrayLike,
        tile_transform: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        proseg_run_name: str | None,
        selected_genes: tuple[str, ...],
    ) -> "PointOverlayIndex":
        """
        Return a cached transcript coordinate index.

        Parameters
        ----------
        source : str
            Transcript source name.
        shape_zyx : tuple[int, int, int]
            Target Z, Y, X canvas shape.
        origin_zyx_um : ArrayLike
            Global image origin in microns.
        spacing_zyx_um : ArrayLike
            Z, Y, X voxel spacing in microns.
        tile_transform : tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray] or None
            Tile affine, origin, and spacing for local views.
        proseg_run_name : str or None
            Selected Proseg run name.
        selected_genes : tuple[str, ...]
            Transcript genes selected for display.

        Returns
        -------
        PointOverlayIndex
            Cached transcript coordinate index.
        """
        key = (
            source,
            proseg_run_name,
            tuple(sorted(selected_genes)),
            shape_zyx,
            self._array_key(origin_zyx_um),
            self._array_key(spacing_zyx_um),
            self._tile_transform_key(tile_transform),
        )
        if key in self._point_indices:
            return self._point_indices[key]
        table = self.transcript_table(source, proseg_run_name, selected_genes)
        if source != "datastore":
            table = self._filter_table_by_genes(table, selected_genes)
        affine = None
        if tile_transform is not None:
            affine, origin_zyx_um, spacing_zyx_um = tile_transform
        index = build_transcript_index(
            table,
            shape_zyx,
            origin_zyx_um,
            spacing_zyx_um,
            source=source,
            affine_zyx_um=affine,
        )
        self._point_indices[key] = index
        return index

    def transcript_table(
        self,
        source: str,
        proseg_run_name: str | None,
        selected_genes: tuple[str, ...] = (),
    ) -> "pd.DataFrame | None":
        """
        Load and cache the selected transcript table.

        Parameters
        ----------
        source : str
            Transcript source name.
        proseg_run_name : str or None
            Selected Proseg run name.
        selected_genes : tuple[str, ...], default=()
            Transcript genes selected for display.

        Returns
        -------
        pandas.DataFrame or None
            Transcript table for the selected source.
        """
        datastore = self.require_datastore()
        options = {}
        if source == "datastore":
            genes = tuple(sorted(selected_genes))
            key = (source, genes)
            load = datastore.load_global_filtered_decoded_spots
            if genes:
                options = {
                    "gene_ids": genes,
                    "columns": ("global_z", "global_y", "global_x", "gene_id"),
                }
        elif source == "proseg":
            run_name = "default" if proseg_run_name is None else proseg_run_name
            key = (source, run_name)
            load = datastore.load_proseg_transcripts_3d
            options = {"run_name": run_name}
        elif source == "baysor":
            key = (source,)
            load = datastore.load_baysor_molecules_3d
        else:
            raise ValueError(f"Unknown transcript source: {source}")
        if key not in self._transcript_tables:
            self._transcript_tables[key] = load(**options)
        return self._transcript_tables[key]

    def tile_transform(
        self, tile: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """
        Load one tile's global coordinate transform.

        Parameters
        ----------
        tile : str
            Tile identifier.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray] or None
            Tile affine, origin, and spacing, or ``None`` when unavailable.
        """
        affine, origin, spacing = self.require_datastore().load_global_coord_xforms_um(
            tile=tile
        )
        if affine is None or origin is None or spacing is None:
            return None
        return (
            np.asarray(affine, dtype=float),
            np.asarray(origin, dtype=float),
            np.asarray(spacing, dtype=float),
        )

    def cellpose_boundaries(self) -> Any:
        """
        Return cached global Cellpose boundary vectors.

        Returns
        -------
        Any
            Cellpose boundary mapping, or ``None`` when unavailable.
        """
        if self._cellpose_boundaries_loaded:
            return self._cellpose_boundaries
        datastore = self.require_datastore()
        boundaries = datastore.load_global_cellpose_boundaries()
        self._cellpose_boundaries = boundaries
        self._cellpose_boundaries_loaded = True
        return self._cellpose_boundaries

    @staticmethod
    def _filter_table_by_genes(
        table: "pd.DataFrame | None", selected_genes: tuple[str, ...]
    ) -> "pd.DataFrame | None":
        """Filter the transcript table by gene_id or gene when genes are selected.

        Parameters
        ----------
        table : pandas.DataFrame or None
            Transcript table.
        selected_genes : tuple[str, ...]
            Selected transcript genes.
        """
        if table is None or len(selected_genes) == 0:
            return table
        column = "gene_id" if "gene_id" in table.columns else "gene"
        if column not in table.columns:
            return table
        return table[table[column].astype(str).isin(selected_genes)]

    @staticmethod
    def _array_key(values: ArrayLike | None) -> tuple[float, ...] | None:
        """Flatten numeric values into a cache key, preserving None.

        Parameters
        ----------
        values : Any
            Numeric values or ``None``.
        """
        if values is None:
            return None
        return tuple(float(value) for value in np.asarray(values, dtype=float).ravel())

    @staticmethod
    def _tile_transform_key(
        tile_transform: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> (
        tuple[
            tuple[float, ...] | None,
            tuple[float, ...] | None,
            tuple[float, ...] | None,
        ]
        | None
    ):
        """Return cache keys for the tile affine, origin, and spacing.

        Parameters
        ----------
        tile_transform : tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray] or None
            Tile affine, origin, and spacing.
        """
        if tile_transform is None:
            return None
        affine, origin, spacing = tile_transform
        return (
            ViewerDataRepository._array_key(affine),
            ViewerDataRepository._array_key(origin),
            ViewerDataRepository._array_key(spacing),
        )
