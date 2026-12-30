"""Tests for viewer loader and overlay helpers."""

import gzip
import json
from collections.abc import Iterator
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from matplotlib import colormaps
from ndv.views import process_events

from ist3d.utils.decode_warping import (
    compose_optional_warp_transform_zyx_um,
)
from ist3d.viewer.colors import transcript_color_hex
from ist3d.viewer.datastore import load_datastore_for_viewer
from ist3d.viewer.display import ViewerDisplayModel
from ist3d.viewer.models import (
    ChannelStack,
    DisplayContext,
    LazyGlobalChannelData,
    SparseLineLayer,
    SparseOverlayPayload,
    SparsePointLayer,
    TranscriptRefreshRequest,
    WarpChainOptions,
    warp_chain_label,
)
from ist3d.viewer.overlays import (
    PointOverlayIndex,
    PolylineGeometry,
    ZPolylineGeometry,
    build_transcript_index,
    cell_boundary_polylines_for_tile,
    global_cell_boundary_geometry,
    load_global_image_channels,
)
from ist3d.viewer.repository import ViewerDataRepository
from ist3d.viewer.sparse import (
    SparseVispyOverlay,
    selected_line_data,
    selected_point_data,
)
from ist3d.viewer.warping import (
    load_local_warped_image_channels,
    selected_warp_label,
)

if TYPE_CHECKING:
    from qtpy.QtWidgets import QApplication

    from ist3d import istDatastore
    from ist3d.viewer.controller import DatastoreViewerWindow
    from ist3d.viewer.view import DatastoreNdvView


@pytest.fixture
def view(qt_app: "QApplication") -> Iterator["DatastoreNdvView"]:
    """Open a datastore view for one test.

    Parameters
    ----------
    qt_app : QApplication
        Offscreen Qt application.
    """
    from ist3d.viewer.view import DatastoreNdvView

    view = DatastoreNdvView()
    yield view
    view.close()
    qt_app.processEvents()


@pytest.fixture
def window(qt_app: "QApplication") -> Iterator["DatastoreViewerWindow"]:
    """Show a controller until the test finishes.

    Parameters
    ----------
    qt_app : QApplication
        Offscreen Qt application.
    """
    from ist3d.viewer.controller import DatastoreViewerWindow

    window = DatastoreViewerWindow()
    window.show()
    qt_app.processEvents()
    yield window
    window.close()
    qt_app.processEvents()


@pytest.mark.integration
def test_local_viewer_displays_native_sharded_processing_products(image_datastore):
    """The local viewer retains pixels and channel order across stored products.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    z, y, x = np.indices((4, 12, 16), dtype=np.float32)
    radius = (z - 2) ** 2 + ((y - 6) / 2) ** 2 + ((x - 8) / 2) ** 2
    feature = np.exp(-radius).astype(np.float32)
    fiducial = (100 + 3000 * np.exp(-radius / 2)).astype(np.uint16)
    fiducial_decon = (3000 * feature).astype(np.uint16)
    readout = (50 + 1000 * np.exp(-radius / 2)).astype(np.uint16)
    readout_decon = (1000 * feature).astype(np.uint16)
    layout = {"chunks": (2, 6, 8), "shards": (4, 12, 16)}
    datastore.save_local_corrected_image(fiducial, tile=0, round=1, **layout)
    datastore.save_local_deconvolved_image(fiducial_decon, tile=0, round=1, **layout)
    datastore.save_local_corrected_image(readout, tile=0, bit=1, **layout)
    datastore.save_local_deconvolved_image(readout_decon, tile=0, bit=1, **layout)
    datastore.save_local_feature_predictor_image(
        feature, tile=0, bit=1, source_image="decon_data", **layout
    )

    displayed = load_local_warped_image_channels(
        datastore,
        tile="tile0000",
        fiducial_round_ids=["round002"],
        fiducial_sources=["corrected", "decon"],
        bit_ids=["bit002"],
        bit_sources=["corrected", "decon", "feature"],
        options=WarpChainOptions(False, False),
    )

    assert displayed.warnings == []
    assert displayed.stack.labels == [
        "tile0000:round002 native fiducial corrected",
        "tile0000:round002 native fiducial decon",
        "tile0000:bit002 native corrected",
        "tile0000:bit002 native decon",
        "tile0000:bit002 native feature predictor",
    ]
    np.testing.assert_array_equal(
        displayed.stack.data,
        np.stack([fiducial, fiducial_decon, readout, readout_decon, feature]),
    )


@pytest.mark.unit
def test_global_viewer_uses_fused_scene_world_coordinates(image_datastore):
    """Global viewer uses fused scene world coordinates.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    pixels = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    datastore.save_global_fused_image(
        pixels,
        affine_zyx_um=np.eye(4),
        origin_zyx_um=[10, 20, 30],
        spacing_zyx_um=[0.4, 0.2, 0.2],
    )

    result = load_global_image_channels(datastore, include_segmentation=False)
    np.testing.assert_allclose(result.origin_zyx_um, [10, 20, 30])
    np.testing.assert_allclose(result.spacing_zyx_um, [0.4, 0.2, 0.2])
    np.testing.assert_allclose(result.stack.data.coords["z_um"], [10, 10.4, 10.8, 11.2])
    np.testing.assert_array_equal(result.stack.data[0, :, :, :], pixels)


@pytest.mark.integration
def test_ndv_transcript_and_boundary_align_with_fused_image(
    image_datastore: "istDatastore", window: "DatastoreViewerWindow"
) -> None:
    """Align a decoded spot and Cellpose boundary with fused and native images.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    window : DatastoreViewerWindow
        Viewer controller for both display grids.
    """
    from roifile import ImagejRoi, roiwrite

    from ist3d.utils.cellpose_rois import global_rois

    datastore = image_datastore
    pixels = np.zeros((3, 4, 5), dtype=np.uint16)
    pixels[1, 2, 3] = 500
    origin = np.array([10, 20, 30])
    spacing = np.array([2, 0.5, 0.5])
    datastore.save_global_fused_image(pixels, np.eye(4), origin, spacing)
    # Both grids place pixel ZYX (1, 2, 3) at (12, 21, 31.5) micrometers.
    datastore.voxel_size_zyx_um = [1, 0.25, 0.25]
    datastore.save_local_corrected_image(pixels, tile=0, round=0)
    datastore.save_global_coord_xforms_um(
        np.eye(4), [11, 20.5, 30.75], datastore.voxel_size_zyx_um, tile=0
    )
    datastore.save_global_filtered_decoded_spots(
        pd.DataFrame(
            {
                "global_z": [12.0],
                "global_y": [21.0],
                "global_x": [31.5],
                "gene_id": ["gene"],
            }
        )
    )
    roi = ImagejRoi.frompoints([[3, 2], [4, 2], [4, 3], [3, 3]])
    datastore.cellpose_global_rois_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(
        datastore.cellpose_global_rois_path,
        global_rois([roi], spacing, origin, np.eye(4), min_cell_area_um2=0),
    )

    window._finish_display_worker(load_datastore_for_viewer(datastore.datastore_path))
    window.view_mode_combo.setCurrentText("Global fused")
    window.global_fused_image_checkbox.setChecked(True)
    window.cellpose_boundaries_checkbox.setChecked(True)
    window.datastore_transcripts_checkbox.setChecked(True)
    window._select_all_transcripts()
    fused = window.display_model.build_global(
        window._global_display_request(window._viewer_state())
    )
    window.view_mode_combo.setCurrentText("Local native")
    window.fiducial_corrected.setChecked(True)
    window.bit_feature.setChecked(False)
    local = window.display_model.build_local(
        window._local_display_request(window._viewer_state())
    )

    view = window.view
    for result, reuse_window in ((fused, False), (local, True), (local, False)):
        view.show_stack(
            result.stack,
            spacing_zyx_um=result.spacing_zyx_um,
            origin_zyx_um=result.origin_zyx_um,
            reuse_window=reuse_window,
        )
        view.set_sparse_payload(result.sparse_payload)
        view._apply_sparse_overlay_update()
        process_events()
        viewer = view.array_viewer
        assert viewer is not None
        if result is fused:
            coords = viewer.data_wrapper.coords
            np.testing.assert_array_equal(
                [coords[axis][0] for axis in ("z_um", "y_um", "x_um")], origin
            )
        assert result.stack.data[0, 1, 2, 3] == 500
        assert result.sparse_payload is not None
        (points,) = result.sparse_payload.points
        np.testing.assert_allclose(points.index.coords_sorted, [[1, 2, 3]])

        # Compare the rendered positions after NDV and VisPy apply their transforms.
        image = next(
            h._visual
            for h in viewer._canvas._elements.values()
            if hasattr(h, "_visual")
        )
        image_position = image.transform.map([3, 2, 0, 1])[:2]
        marker = view._sparse_overlay._point_visuals[0]
        marker_position = marker.transform.map([*marker._data["a_position"][0], 1])[:2]
        np.testing.assert_allclose(marker_position, image_position)
        boundary = view._sparse_overlay._line_visuals[0]
        boundary_position = boundary.transform.map([*boundary._pos[0], 0, 1])[:2]
        np.testing.assert_allclose(boundary_position, image_position)


@pytest.mark.unit
def test_empty_cellpose_roi_zip_does_not_restore_legacy_outlines(image_datastore):
    """Empty Cellpose ROI zip does not restore legacy outlines.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from roifile import roiwrite

    datastore = image_datastore
    datastore.save_global_coord_xforms_um(np.eye(4), np.zeros(3), np.ones(3), tile=0)
    roi_path = datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(roi_path, [], mode="w")
    outline_path = datastore.cellpose_outlines_path
    outline_path.parent.mkdir(parents=True, exist_ok=True)
    outline_path.write_text(
        json.dumps(
            {
                "features": [
                    {
                        "properties": {"cell_id": 1},
                        "geometry": {"coordinates": [[[1, 1], [3, 1], [3, 3], [1, 1]]]},
                    }
                ]
            }
        )
    )
    assert datastore.load_global_cellpose_outlines()
    repository = ViewerDataRepository()
    repository.set_datastore(datastore)
    assert repository.cellpose_boundaries() == {}
    local = cell_boundary_polylines_for_tile(datastore, "tile0000", (1, 10, 10))
    global_geometry = global_cell_boundary_geometry(
        datastore, (1, 10, 10), np.zeros(3), np.ones(3)
    )
    assert local is not None and not local.polylines_yx
    assert global_geometry is not None and not global_geometry.polylines_yx


@pytest.mark.unit
def test_lazy_global_channel_data_supports_list_channel_indexing() -> None:
    """Lazy global image stacks support NumPy-style list channel indexing."""
    fused = np.arange(4, dtype=np.uint16).reshape(1, 2, 2)
    image_channel = fused + 10
    data = LazyGlobalChannelData(
        fused_zyx=fused,
        image_channels=(image_channel,),
        coords={"c": range(2)},
    )

    selected = data[[1, 0], :, :, :]

    assert selected.shape == (2, 1, 2, 2)
    np.testing.assert_array_equal(selected[0], image_channel)
    np.testing.assert_array_equal(selected[1], fused)


@pytest.mark.unit
def test_warp_chain_labels_and_optional_affine_composition() -> None:
    """Viewer warp-chain labels and affine toggles reflect selected components."""
    round_transform = np.eye(4, dtype=np.float32)
    round_transform[1, 3] = 2.0
    chromatic_transform = np.eye(4, dtype=np.float32)
    chromatic_transform[2, 3] = 4.0

    affine_only = compose_optional_warp_transform_zyx_um(
        round_transform_zyx_um=round_transform,
        chromatic_transform_zyx_um=None,
    )
    full = compose_optional_warp_transform_zyx_um(
        round_transform_zyx_um=round_transform,
        chromatic_transform_zyx_um=chromatic_transform,
    )

    np.testing.assert_allclose(affine_only, round_transform)
    np.testing.assert_allclose(
        full, np.linalg.inv(chromatic_transform) @ round_transform
    )
    assert warp_chain_label(WarpChainOptions(False, False)) == "native"
    assert warp_chain_label(WarpChainOptions(True, True)) == "affine+sofima"
    assert selected_warp_label("tile0008", "bit003", WarpChainOptions()) == (
        "tile0008:bit003 warped affine+sofima"
    )


@pytest.mark.unit
def test_transcript_color_hex_returns_distinct_hex_colors() -> None:
    """Transcript color key values are hex colors and vary by selected value."""
    first_color = transcript_color_hex(1, 3)
    second_color = transcript_color_hex(2, 3)
    expected_first_color = "#" + "".join(
        f"{round(channel * 255):02x}" for channel in colormaps["turbo"](0.0)[:3]
    )

    assert first_color.startswith("#")
    assert len(first_color) == 7
    assert second_color.startswith("#")
    assert len(second_color) == 7
    assert first_color != second_color
    assert first_color == expected_first_color


@pytest.mark.unit
def test_show_stack_sets_image_and_cell_boundary_colors(
    view,
) -> None:
    """Viewer LUT labels apply only to image-backed NDV channels.

    Parameters
    ----------
    view : DatastoreNdvView
        Offscreen datastore view.
    """
    from qtpy import QtWidgets

    labels = [
        "global polyDT max projection",
        "global Cellpose mask",
    ]
    view.show_stack(
        ChannelStack(np.zeros((2, 1, 2, 2), dtype=np.uint16), labels),
        spacing_zyx_um=np.ones(3),
        origin_zyx_um=None,
    )
    process_events()
    for index, label in enumerate(labels):
        model = view.array_viewer.display_model.luts[index]
        assert model.cmap.name == "matlab:gray"
        assert model.name == label
        assert any(
            widget.text() == label
            for widget in view.array_viewer.widget().findChildren(QtWidgets.QCheckBox)
        )


@pytest.mark.integration
@pytest.mark.parametrize("project_z", [False, True])
@pytest.mark.parametrize("include_fused_image", [False, True])
def test_global_viewer_retains_projection_labels_on_fused_grid(
    image_datastore, view, project_z, include_fused_image
):
    """NDV retains the fused grid and labels in volume and projection views.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    view : DatastoreNdvView
        Offscreen datastore view.
    project_z : bool
        Display the fused maximum-Z projection.
    include_fused_image : bool
        Include the fused fiducial volume in the display.
    """
    import tensorstore as ts
    from scipy.ndimage import gaussian_filter, label
    from skimage.data import binary_blobs

    datastore = image_datastore
    objects = binary_blobs(length=32, n_dim=3, rng=0, volume_fraction=0.08)
    fluorescence = gaussian_filter(objects.astype(np.float32), sigma=(1, 1.5, 1))
    pixels = (100 + 50000 * fluorescence).astype(np.uint16)
    projection = pixels.max(axis=0)
    masks, _ = label(projection > 6000)
    masks = masks.astype(np.uint32)
    origin = [10, 20, 30]
    spacing = datastore.voxel_size_zyx_um
    datastore.save_global_fused_image(pixels, np.eye(4), origin, spacing)
    datastore.save_global_fiducial_projection(projection, np.eye(4), origin, spacing)
    datastore.save_global_cellpose_segmentation_image(masks)

    displayed = load_global_image_channels(
        datastore,
        include_fused_image=include_fused_image,
        max_project_fused_image=project_z,
    )
    z_size = 1 if project_z else pixels.shape[0]
    assert displayed.stack.data.shape == (2, z_size, *pixels.shape[1:])
    assert isinstance(displayed.stack.data.image_channels[0], ts.TensorStore)
    assert displayed.stack.labels[1] == "global Cellpose mask"
    np.testing.assert_allclose(displayed.origin_zyx_um, origin)
    np.testing.assert_allclose(displayed.spacing_zyx_um, spacing)
    np.testing.assert_allclose(
        displayed.stack.data.coords["y_um"][:3], [20, 20.4, 20.8]
    )
    np.testing.assert_allclose(
        displayed.stack.data.coords["x_um"][:3], [30, 30.4, 30.8]
    )

    expected_image = projection[None] if project_z else pixels
    if include_fused_image:
        assert isinstance(displayed.stack.data.fused_zyx, ts.TensorStore)
    else:
        expected_image = np.zeros_like(expected_image)
    np.testing.assert_array_equal(
        displayed.stack.data[0, :, 4:20, 6:24], expected_image[:, 4:20, 6:24]
    )
    np.testing.assert_array_equal(
        displayed.stack.data[1, :, 4:20, 6:24],
        np.broadcast_to(masks[4:20, 6:24], (z_size, 16, 18)),
    )
    np.testing.assert_array_equal(displayed.stack.data[1, z_size - 1], masks)
    assert displayed.stack.data[1, 0].dtype == masks.dtype

    view.show_stack(
        displayed.stack,
        spacing_zyx_um=displayed.spacing_zyx_um,
        origin_zyx_um=displayed.origin_zyx_um,
    )
    process_events()
    coords = view.array_viewer.data_wrapper.coords
    np.testing.assert_allclose(coords["y_um"][:3], [20, 20.4, 20.8])
    np.testing.assert_allclose(coords["x_um"][:3], [30, 30.4, 30.8])
    image_lut = view.array_viewer.display_model.luts[0]
    assert image_lut.clims.min == 0
    assert image_lut.clims.max == np.iinfo(pixels.dtype).max
    assert view.array_viewer.display_model.luts[1].name == "global Cellpose mask"


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_viewer_indexes_proseg_runs_in_global_and_tile_coordinates(
    image_datastore: "istDatastore",
) -> None:
    """Keep Proseg transcripts and polygons tied to their run and display grid.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with a translated first tile.
    """
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping

    assert image_datastore.load_proseg_cell_polygons_3d() is None
    image_datastore.save_global_coord_xforms_um(
        np.eye(4), [0, 1, 1], np.ones(3), tile=0
    )
    root = image_datastore.datastore_path / "proseg/3D"
    first = Polygon([(1, 3), (3, 3), (3, 5), (1, 5)])
    second = Polygon([(4, 3), (6, 3), (6, 5), (4, 5)])
    fragment = Polygon([(0, 0), (1, 0), (0, 1)])
    # Proseg produces the compressed transcript and polygon files.
    for path, gene, x, geometry in (
        (root, "A", 2, first),
        (root / "fdr.75", "B", 5, MultiPolygon([fragment, second])),
    ):
        path.mkdir(parents=True)
        pd.DataFrame({"gene": [gene], "x": [x], "y": [4], "z": [1]}).to_csv(
            path / "transcript_metadata_3D.csv.gz", index=False
        )
        # Empty GeoJSON geometries have no outline to display.
        features = [
            {
                "type": "Feature",
                "properties": {"cell": cell},
                "geometry": mapping(boundary),
            }
            for cell, boundary in enumerate(
                (geometry, MultiPolygon(), GeometryCollection()), start=7
            )
        ]
        with gzip.open(
            path / "cell_polygons_3D.geojson.gz", "wt", encoding="utf-8"
        ) as file:
            json.dump({"type": "FeatureCollection", "features": features}, file)

    loaded = load_datastore_for_viewer(image_datastore.datastore_path)
    assert loaded.options.proseg_runs == ("default", "fdr.75")
    for run, polygon in zip(loaded.options.proseg_runs, (first, second), strict=True):
        cells = loaded.datastore.load_proseg_cell_polygons_3d(run)
        assert cells is not None and set(cells) == {7}
        np.testing.assert_array_equal(cells[7], polygon.exterior.coords)

    repository = ViewerDataRepository()
    repository.set_datastore(loaded.datastore)
    index = partial(
        repository.transcript_index,
        source="proseg",
        shape_zyx=(4, 8, 8),
        origin_zyx_um=np.zeros(3),
        spacing_zyx_um=np.ones(3),
        selected_genes=tuple(loaded.options.transcript_gene_to_bits),
    )
    default_run, named_run = loaded.options.proseg_runs
    default = index(proseg_run_name=default_run, tile_transform=None)
    assert index(proseg_run_name=default_run, tile_transform=None) is default
    assert default.genes_sorted.tolist() == ["A"]
    np.testing.assert_allclose(default.coords_sorted, [[1, 4, 2]])

    local = index(
        proseg_run_name=default_run,
        tile_transform=repository.tile_transform("tile0000"),
    )
    np.testing.assert_allclose(local.coords_sorted, [[1, 3, 1]])
    named = index(proseg_run_name=named_run, tile_transform=None)
    assert named.genes_sorted.tolist() == ["B"]
    np.testing.assert_allclose(named.coords_sorted, [[1, 4, 5]])


@pytest.mark.unit
def test_sparse_point_data_uses_selected_gene_colors() -> None:
    """Sparse point layers return 2D and 3D marker positions for selected genes."""
    point_index = PointOverlayIndex.from_points(
        np.asarray([[1.0, 4.0, 2.0], [2.0, 5.0, 3.0]], dtype=float),
        np.asarray(["GeneA", "GeneB"], dtype=object),
        shape=(4, 8, 8),
    )
    layer = SparsePointLayer(
        point_index,
        selected_genes=("GeneA",),
        marker_size=10,
        spacing_zyx_um=(2.0, 1.0, 1.0),
        label="points",
    )

    positions_2d, colors_2d, marker_size = selected_point_data(
        layer,
        z_index=1,
        use_3d=False,
    )
    positions_3d, colors_3d, _marker_size = selected_point_data(
        layer,
        z_index=1,
        use_3d=True,
    )

    np.testing.assert_allclose(positions_2d, np.asarray([[2.0, 4.0]]))
    np.testing.assert_allclose(positions_3d, np.asarray([[2.0, 4.0, 2.0]]))
    assert colors_2d.shape == (1, 4)
    assert colors_3d.shape == (1, 4)
    assert marker_size == 10.0


@pytest.mark.unit
def test_sparse_point_data_projects_selected_genes_across_z() -> None:
    """Sparse point layers can project selected transcript positions across Z."""
    point_index = PointOverlayIndex.from_points(
        np.asarray([[1.0, 4.0, 2.0], [2.0, 5.0, 3.0]], dtype=float),
        np.asarray(["GeneA", "GeneA"], dtype=object),
        shape=(4, 8, 8),
    )
    layer = SparsePointLayer(
        point_index,
        selected_genes=("GeneA",),
        marker_size=10,
        spacing_zyx_um=(2.0, 1.0, 1.0),
        label="points",
    )

    positions, _colors, _marker_size = selected_point_data(
        layer,
        z_index=1,
        use_3d=False,
        project_z=True,
    )

    np.testing.assert_allclose(positions, np.asarray([[2.0, 4.0], [3.0, 5.0]]))


@pytest.mark.unit
def test_sparse_line_data_handles_2d_and_z_aware_lines() -> None:
    """Sparse line layers return VisPy segment arrays in 2D and 3D."""
    repeated = PolylineGeometry(
        (np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=float),),
        shape=(4, 8, 8),
        line_thickness=5,
    )
    z_aware = ZPolylineGeometry(
        ((1, 2, np.asarray([[2.0, 1.0], [4.0, 3.0]], dtype=float)),),
        shape=(4, 8, 8),
        line_thickness=1,
    )

    repeated_layer = SparseLineLayer(
        repeated.polylines_yx,
        shape=repeated.shape,
        width=repeated.line_thickness,
        color="white",
        spacing_zyx_um=(2.0, 1.0, 1.0),
        label="repeated",
    )
    z_layer = SparseLineLayer(
        z_aware.polylines,
        shape=z_aware.shape,
        width=z_aware.line_thickness,
        color="white",
        spacing_zyx_um=(2.0, 1.0, 1.0),
        label="z",
        z_aware=True,
    )

    repeated_positions, _color, width, repeated_connect = selected_line_data(
        repeated_layer,
        z_index=1,
        use_3d=False,
    )
    z_positions_2d, _color, _width, z_connect_2d = selected_line_data(
        z_layer,
        z_index=1,
        use_3d=False,
    )
    z_positions_3d, _color, _width, z_connect_3d = selected_line_data(
        z_layer,
        z_index=1,
        use_3d=True,
    )

    np.testing.assert_allclose(
        repeated_positions,
        np.asarray([[2.0, 1.0], [4.0, 3.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        z_positions_2d,
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        z_positions_3d,
        np.asarray([[1.0, 2.0, 3.0], [3.0, 4.0, 3.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(repeated_connect, np.asarray([[0, 1]]))
    np.testing.assert_array_equal(z_connect_2d, np.asarray([[0, 1]]))
    np.testing.assert_array_equal(z_connect_3d, np.asarray([[0, 1]]))
    assert width == 5


@pytest.mark.unit
def test_sparse_z_indexed_lines_use_current_z_bin() -> None:
    """Sparse Z-aware line layers use pre-binned 2D contours when available."""
    surface_stack = np.asarray(
        [
            [[1.0, 100.0, 100.0], [1.0, 100.0, 102.0], [1.0, 102.0, 100.0]],
            [[3.0, 100.0, 100.0], [3.0, 100.0, 102.0], [3.0, 102.0, 100.0]],
        ],
        dtype=float,
    )
    visible_ring = np.asarray(
        [[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [0.0, 0.0]],
        dtype=float,
    )
    layer = SparseLineLayer(
        (surface_stack,),
        shape=(5, 8, 8),
        width=1,
        color="white",
        spacing_zyx_um=(1.0, 1.0, 1.0),
        label="z indexed",
        z_aware=True,
        z_polylines_by_index={2: (visible_ring,)},
    )

    positions, _color, _width, connect = selected_line_data(
        layer,
        z_index=2,
        use_3d=False,
    )

    np.testing.assert_allclose(positions, visible_ring[:, [1, 0]])
    np.testing.assert_array_equal(connect, np.asarray([[0, 1], [1, 2], [2, 3]]))


@pytest.mark.unit
def test_sparse_max_lines_use_projected_boundaries() -> None:
    """Sparse Z-aware line layers can project max boundary outlines."""
    z_ring = np.asarray(
        [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]],
        dtype=float,
    )
    max_ring = np.asarray(
        [[2.0, 2.0], [2.0, 4.0], [4.0, 4.0], [2.0, 2.0]],
        dtype=float,
    )
    layer = SparseLineLayer(
        (),
        shape=(5, 8, 8),
        width=1,
        color="white",
        spacing_zyx_um=(1.0, 1.0, 1.0),
        label="max",
        z_aware=True,
        z_polylines_by_index={1: (z_ring,)},
        max_polylines_yx=(max_ring,),
    )

    positions, _color, _width, connect = selected_line_data(
        layer,
        z_index=1,
        use_3d=False,
        project_z=True,
    )

    np.testing.assert_allclose(positions, max_ring[:, [1, 0]])
    np.testing.assert_array_equal(connect, np.asarray([[0, 1], [1, 2], [2, 3]]))


@pytest.mark.unit
def test_transcript_refresh_preserves_sparse_cell_boundaries() -> None:
    """Transcript refreshes keep existing sparse boundary layers."""
    stack = ChannelStack(
        data=np.zeros((1, 1, 4, 4), dtype=np.uint16),
        labels=["global empty canvas"],
    )
    line_layer = SparseLineLayer(
        (np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=float),),
        shape=(1, 4, 4),
        width=1,
        color="white",
        spacing_zyx_um=(1.0, 1.0, 1.0),
        label="Baysor cell boundaries",
    )
    context = DisplayContext(
        mode="global",
        base_stack=stack,
        base_sparse_lines=(line_layer,),
        shape_zyx=(1, 4, 4),
        origin_zyx_um=np.zeros(3, dtype=np.float32),
        spacing_zyx_um=np.ones(3, dtype=np.float32),
    )

    result = ViewerDisplayModel().build_transcript_refresh(
        context,
        TranscriptRefreshRequest(
            source=None,
            selected_genes=(),
            marker_radius=10,
            proseg_run_name=None,
        ),
    )

    assert result.sparse_payload is not None
    assert result.sparse_payload.lines == (line_layer,)
    assert result.sparse_payload.points == ()


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_local_viewer_loads_baysor_without_proseg(
    image_datastore: "istDatastore", window: "DatastoreViewerWindow"
) -> None:
    """Show Baysor molecules and boundaries on a native tile without Proseg.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with two genes in the codebook.
    window : DatastoreViewerWindow
        Viewer controller for the native tile.
    """
    from qtpy import QtCore
    from shapely.geometry import Polygon

    image_datastore.voxel_size_zyx_um = [1, 1, 1]
    image_datastore.save_local_corrected_image(
        np.ones((3, 8, 8), dtype=np.uint16), 0, round=0
    )
    image_datastore.save_global_coord_xforms_um(
        np.eye(4), np.zeros(3), np.ones(3), tile=0
    )

    # Baysor writes the molecule assignments and cell boundaries as Parquet.
    root = image_datastore.datastore_path / "baysor/3D"
    root.mkdir(parents=True)
    polygon = Polygon([(1, 1), (3, 1), (3, 3), (1, 1)])
    pd.DataFrame(
        {
            "cell": ["cell1", "empty", "invalid"],
            "layer": ["[0.0, 1.0]"] * 3,
            "geometry": [polygon.wkb, None, b"invalid WKB"],
        }
    ).to_parquet(root / "cell_boundaries_3d.parquet", index=False)
    pd.DataFrame(
        {"gene": ["A", "B"], "x": [2, 4], "y": [1, 2], "z": [1, 0]}
    ).to_parquet(root / "molecules.parquet", index=False)

    loaded = load_datastore_for_viewer(image_datastore.datastore_path)
    assert loaded.options.baysor_available
    assert not loaded.options.proseg_runs
    window._finish_display_worker(loaded)
    window.view_mode_combo.setCurrentText("Local native")
    window.fiducial_corrected.setChecked(True)
    window.bit_feature.setChecked(False)
    window.baysor_boundaries_checkbox.setChecked(True)
    window.baysor_transcripts_checkbox.setChecked(True)
    (gene,) = window.transcript_gene_list.findItems(
        "A", QtCore.Qt.MatchFlag.MatchExactly
    )
    gene.setCheckState(QtCore.Qt.CheckState.Checked)
    request = window._local_display_request(window._viewer_state())
    payload = window.display_model.build_local(request).sparse_payload
    assert payload is not None
    (points,) = payload.points
    assert points.index.genes_sorted.tolist() == ["A"]
    np.testing.assert_allclose(points.index.coords_sorted, [[1, 1, 2]])
    assert [layer.label for layer in payload.lines] == ["Baysor cell boundaries"]
    assert len(payload.lines[0].max_polylines_yx) == 1
    np.testing.assert_array_equal(
        payload.lines[0].max_polylines_yx[0], [[1, 1], [1, 3], [3, 3], [1, 1]]
    )


@pytest.mark.unit
def test_sparse_overlay_recreates_visuals_when_dimension_changes(view) -> None:
    """Sparse VisPy overlays do not reuse 2D line visuals for 3D data.

    Parameters
    ----------
    view : DatastoreNdvView
        Offscreen datastore view.
    """

    payload = SparseOverlayPayload(
        lines=(
            SparseLineLayer(
                (np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=float),),
                shape=(4, 8, 8),
                width=1,
                color="white",
                spacing_zyx_um=(2.0, 1.0, 1.0),
                label="line",
            ),
        )
    )
    view.show_stack(
        ChannelStack(np.zeros((1, 4, 8, 8), dtype=np.uint16), ["image"]),
        spacing_zyx_um=np.array([2, 1, 1]),
        origin_zyx_um=None,
    )
    overlay = SparseVispyOverlay()
    overlay.attach(view.array_viewer)
    overlay.set_payload(payload)
    overlay.update(z_index=1, use_3d=False)
    first_visual = overlay._line_visuals[0]
    overlay.update(z_index=1, use_3d=True)

    assert overlay._visual_ndim == 3
    assert overlay._line_visuals[0] is not first_visual
    camera = view.array_viewer._canvas._view.camera
    assert camera.fov == 0.0
    assert camera.depth_value == 1e6
    overlay.clear()


@pytest.mark.unit
def test_local_datastore_transcripts_index_from_global_coordinates() -> None:
    """Final datastore transcripts index locally from global coordinates."""
    datastore_transcripts = pd.DataFrame(
        {
            "global_z": [1.0],
            "global_y": [4.0],
            "global_x": [2.0],
            "gene_id": ["GeneA"],
            "tile_idx": [999],
            "tile_z": [3.0],
            "tile_y": [6.0],
            "tile_x": [7.0],
        }
    )
    transcript_index = build_transcript_index(
        datastore_transcripts,
        shape_zyx=(4, 8, 8),
        affine_zyx_um=np.eye(4, dtype=np.float32),
        origin_zyx_um=np.zeros(3, dtype=np.float32),
        spacing_zyx_um=np.ones(3, dtype=np.float32),
        source="datastore",
    )

    np.testing.assert_allclose(transcript_index.coords_sorted, [[1.0, 4.0, 2.0]])
    assert transcript_index.genes_sorted.tolist() == ["GeneA"]

    planar_index = build_transcript_index(
        datastore_transcripts.drop(columns="global_z"),
        (1, 8, 8),
        [10, 0, 0],
        [1, 1, 1],
        source="datastore",
    )
    np.testing.assert_allclose(planar_index.coords_sorted, [[0, 4, 2]])
    assert planar_index.genes_sorted.tolist() == ["GeneA"]


@pytest.mark.integration
def test_controller_enables_view_mode_after_datastore_load(
    image_datastore, window
) -> None:
    """Datastore loading leaves the view-mode selector usable.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    window : DatastoreViewerWindow
        Visible controller.
    """
    window._set_controls_busy(True)
    window._finish_display_worker(
        load_datastore_for_viewer(image_datastore.datastore_path)
    )

    assert not window.view_mode_combo.isHidden()
    assert window.view_mode_combo.isEnabled()
    assert window.view_mode_combo.count() == 4
    assert all(
        window.view_mode_combo.model().item(row).isEnabled()
        for row in range(window.view_mode_combo.count())
    )
    window.view_mode_combo.setCurrentText("Global fused")
    assert window.view_mode_combo.currentText() == "Global fused"
    assert window.sparse_2d_button.isEnabled()
    assert window.sparse_max_button.isEnabled()
    assert window.sparse_3d_button.isEnabled()


@pytest.mark.integration
@pytest.mark.parametrize(
    "with_transcripts", [False, True], ids=["stack", "transcripts"]
)
def test_controller_reenables_controls_after_showing_stack(
    image_datastore, window, with_transcripts
) -> None:
    """Restore active controls after displaying the fused volume.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    window : DatastoreViewerWindow
        Visible controller.
    with_transcripts : bool
        Display a decoded transcript on the fused image.
    """
    image_datastore.save_global_fused_image(
        np.ones((2, 4, 4), dtype=np.uint16),
        np.eye(4),
        [0, 0, 0],
        image_datastore.voxel_size_zyx_um,
    )
    if with_transcripts:
        image_datastore.save_global_filtered_decoded_spots(
            pd.DataFrame(
                {
                    "gene_id": ["gene"],
                    "global_z": [0.0],
                    "global_y": [0.4],
                    "global_x": [0.8],
                }
            )
        )
    window._finish_display_worker(
        load_datastore_for_viewer(image_datastore.datastore_path)
    )
    window.view_mode_combo.setCurrentText("Global fused")
    window.global_fused_image_checkbox.setChecked(True)
    if with_transcripts:
        window.datastore_transcripts_checkbox.setChecked(True)
        window._select_all_transcripts()

    request = window._global_display_request(window._viewer_state())
    window._set_controls_busy(True)
    window.progress_bar.setVisible(True)
    result = window.display_model.build_global(request)
    window._finish_display_worker(result)

    assert window.view.array_viewer is not None
    assert window.open_button.isEnabled()
    assert window.view_mode_combo.isEnabled()
    assert not window.progress_bar.isVisible()
    assert window.status_label.text() == result.status
    if with_transcripts:
        assert result.sparse_payload.points
        assert window.isEnabled()
        assert window.control_panel.isEnabled()
        assert window.transcript_gene_list.isEnabled()
        assert window.marker_radius_spinbox.isEnabled()
        assert window.apply_transcripts_button.isEnabled()


@pytest.mark.integration
def test_controller_local_apply_updates_existing_viewer(
    image_datastore, window
) -> None:
    """Apply the next fiducial round in the open local viewer.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    window : DatastoreViewerWindow
        Visible controller.
    """
    from qtpy import QtCore

    for round_index in range(2):
        image_datastore.save_local_corrected_image(
            np.full((2, 4, 4), round_index + 1, dtype=np.uint16),
            tile=0,
            round=round_index,
        )
    window._finish_display_worker(
        load_datastore_for_viewer(image_datastore.datastore_path)
    )
    window.view_mode_combo.setCurrentText("Local native")
    window.fiducial_corrected.setChecked(True)
    window.bit_feature.setChecked(False)
    request = window._local_display_request(window._viewer_state())
    window._finish_display_worker(window.display_model.build_local(request))
    existing_viewer = window.view.array_viewer
    assert existing_viewer is not None
    assert not window.apply_local_selection_button.isEnabled()

    window.fiducial_round_list.item(1).setCheckState(QtCore.Qt.CheckState.Checked)
    assert window.apply_local_selection_button.isEnabled()
    request = window._local_display_request(window._viewer_state())
    window._finish_display_worker(window.display_model.build_local(request))

    assert window.view.array_viewer is existing_viewer
    assert not window.apply_local_selection_button.isEnabled()
