"""Read external segmentation outputs through the datastore."""

import json

import numpy as np
import pandas as pd
import pytest
from roifile import ImagejRoi, roiwrite
from shapely.geometry import Polygon, mapping

from ist3d import istDatastore


@pytest.mark.unit
def test_cellpose_boundaries_prefer_the_saved_roi_selection(
    image_datastore: istDatastore,
) -> None:
    """Use an outline until the Cellpose selection is saved, even if empty.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition receiving global XY outlines and ImageJ ROIs.
    """
    store = image_datastore
    assert store.load_global_cellpose_boundaries() is None
    outline = Polygon([(1, 1), (3, 1), (3, 3), (1, 1)])
    feature = {
        "type": "Feature",
        "properties": {"cell_id": 7},
        "geometry": mapping(outline),
    }
    path = store.cellpose_outlines_path
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    boundaries = store.load_global_cellpose_boundaries()
    assert boundaries is not None
    np.testing.assert_array_equal(boundaries[7], outline.exterior.coords)

    roi = ImagejRoi.frompoints([[5, 1], [7, 1], [7, 3]])
    roiwrite(store.cellpose_global_rois_path, [roi])
    boundaries = store.load_global_cellpose_boundaries()
    assert boundaries is not None
    np.testing.assert_array_equal(boundaries[1], roi.coordinates())
    roiwrite(store.cellpose_global_rois_path, [], mode="w")
    assert store.load_global_cellpose_boundaries() == {}


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_proseg_transcripts_and_outlines_by_run(
    image_datastore: istDatastore, proseg_exports: tuple[Polygon, Polygon]
) -> None:
    """Read matching transcripts and the largest boundary ring in each run.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with genes A and B.
    proseg_exports : tuple of Polygon
        Main XY outline for each Proseg run.
    """
    store = istDatastore(image_datastore.datastore_path)
    assert store.list_proseg_3d_runs() == ["default", "fdr.75"]
    for run, gene, x, outline in (
        (None, "A", 2, proseg_exports[0]),
        ("fdr.75", "B", 5, proseg_exports[1]),
    ):
        transcripts = store.load_proseg_transcripts_3d(run)
        assert transcripts is not None
        assert transcripts.to_dict("records") == [
            {"gene": gene, "x": x, "y": 4, "z": 1}
        ]
        cells = store.load_proseg_cell_polygons_3d(run)
        assert cells is not None and set(cells) == {7}
        np.testing.assert_array_equal(cells[7], outline.exterior.coords)


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_baysor_tables_without_proseg(
    image_datastore: istDatastore, baysor_exports: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    """Keep the Baysor assignment and geometry tables separate from Proseg.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with Baysor as the only external segmentation.
    baysor_exports : tuple of pandas.DataFrame
        Molecules and boundary polygons before the external Parquet export.
    """
    store = istDatastore(image_datastore.datastore_path)
    assert store.baysor_3d_available()
    assert store.load_proseg_cell_polygons_3d() is None
    assert store.load_proseg_transcripts_3d() is None
    molecules, cells = baysor_exports
    assert molecules.equals(store.load_baysor_molecules_3d())
    assert cells.equals(store.load_baysor_cell_boundaries_3d())
