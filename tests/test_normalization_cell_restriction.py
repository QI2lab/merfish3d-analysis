import json

import numpy as np
import pandas as pd
import pytest
from roifile import ImagejRoi, roiwrite
from typer.testing import CliRunner

from ist3d import istDecode
from ist3d.cli import decode
from ist3d.decoding._iterative import _IterativeDecoder


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("normalization_method", ["global", "iterative"])
def test_named_run_workers_share_one_normalization_cache(
    image_datastore, normalization_method, capfd, gpu_count
):
    """Share fitted normalization vectors across tiles in a named run.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-tile acquisition populated with corrected readouts.
    normalization_method : str
        Global or iterative normalization source.
    capfd : pytest.CaptureFixture
        Captured worker output used to verify tile processing.
    gpu_count : int
        Number of physical GPUs decoding the two tiles.
    """
    datastore = image_datastore
    rng = np.random.default_rng(52)
    shape = (4, 24, 24)
    prediction = np.zeros(shape, dtype=np.float32)
    prediction[1:3, 9:14, 8:13] = 1
    foreground = prediction > 0
    traces = np.empty((2, foreground.sum(), 4), dtype=np.float32)
    for tile in range(2):
        stage = [0, 0, tile * 4]
        datastore.save_local_stage_position_zyx_um(stage, np.eye(4), tile=tile, round=0)
        datastore.save_global_coord_xforms_um(
            np.eye(4), stage, datastore.voxel_size_zyx_um, tile=tile
        )
        datastore.save_local_round_transform_zyx_um(np.eye(4), tile=tile, round=1)
        fiducial = rng.poisson(50, shape).astype(np.uint16)
        fiducial[1:3, 9:14, 8:13] += 400
        datastore.save_local_corrected_image(fiducial, tile=tile, round=0)
        for bit in range(4):
            image = rng.poisson(30, shape).astype(np.uint16)
            image[1:3, 9:14, 8:13] += 200 + 5 * bit
            traces[tile, :, bit] = image[foreground]
            datastore.save_local_corrected_image(image, tile=tile, bit=bit)
            datastore.save_local_feature_predictor_image(prediction, tile=tile, bit=bit)

    run = f"parallel_{normalization_method}"
    if normalization_method == "global":
        datastore.save_decode_normalization_vectors(
            run,
            "iterative",
            np.ones(4),
            np.zeros(4),
            decode_mode="3d",
            metadata={"normalization_features": "cells"},
        )
    decoder = istDecode(
        datastore,
        merfish_bits=4,
        num_gpus=gpu_count,
        verbose=1,
        decode_mode="3d",
        decode_run_key=run,
        normalization_features="all",
    )
    if normalization_method == "iterative":
        decoder.optimize_normalization_by_decoding(
            n_random_tiles=2,
            n_iterations=2,
            minimum_pixels=1,
            maximum_pixels=50,
            magnitude_threshold=(0.1, 20),
        )
    expected_norm, expected_background, expected_metadata = (
        datastore.load_decode_normalization_vectors(run, "iterative")
    )
    assert np.all(np.isfinite(expected_norm) & (expected_norm > 0))
    assert np.all(np.isfinite(expected_background))
    options = {
        "assign_to_cells": False,
        "magnitude_threshold": (0.1, 20),
        "minimum_pixels": 1,
        "normalization_method": normalization_method,
    }
    decoder.decode_all_tiles(**options)
    output = capfd.readouterr().out
    chunk_size = 2 // gpu_count
    for tile in range(2):
        gpu = tile // chunk_size
        label = f"tile {tile % chunk_size + 1} of {chunk_size} (tile index: {tile})."
        assert f"GPU {gpu}: starting {label}" in output
        assert f"GPU {gpu}: decoded and saved {label}" in output
    iterative_norm, iterative_background, stored = (
        datastore.load_decode_normalization_vectors(run, "iterative")
    )
    np.testing.assert_array_equal(iterative_norm, expected_norm)
    np.testing.assert_array_equal(iterative_background, expected_background)
    assert stored == expected_metadata
    normalization, background, _ = datastore.load_decode_normalization_vectors(
        run, "global"
    )
    assert normalization is not None and background is not None
    assert datastore.load_decode_normalization_vectors(None, "global") == (
        None,
        None,
        None,
    )
    cache = (
        datastore.datastore_path
        / "codewords"
        / "normalization"
        / "runs"
        / f"{run}.json"
    )
    before, timestamp = cache.read_bytes(), cache.stat().st_mtime_ns

    decoder.decode_all_tiles(**options)
    assert cache.read_bytes() == before
    assert cache.stat().st_mtime_ns == timestamp
    if normalization_method == "iterative":
        normalization, background = iterative_norm, iterative_background
    for tile in range(2):
        calls = datastore.load_local_decoded_spots(tile, decode_run_key=run)
        assert calls is not None and len(calls) == 1
        assert calls.iloc[0]["gene_id"] == "gene"
        assert calls.iloc[0]["area"] == 50
        scaled = np.clip((traces[tile] - background) / normalization, 0, 1)
        center = np.average(
            np.argwhere(foreground), axis=0, weights=np.linalg.norm(scaled, axis=1)
        )
        np.testing.assert_allclose(calls[["z", "y", "x"]], [center])


@pytest.mark.unit
@pytest.mark.gpu
def test_decode_requires_iterative_normalization_for_new_run(image_datastore):
    """Decode requires iterative normalization for new run.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    run = "not_optimized"
    datastore.save_decode_normalization_vectors(
        run,
        "global",
        np.ones(4),
        np.zeros(4),
        decode_mode="3d",
        metadata={"normalization_features": "all"},
    )
    decoder = istDecode(
        datastore,
        merfish_bits=4,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        decode_run_key=run,
        normalization_features="all",
    )
    with pytest.raises(ValueError, match="Run iterative optimization"):
        decoder.decode_all_tiles(normalization_method="iterative")
    assert datastore.load_local_decoded_spots(0, decode_run_key=run) is None


@pytest.mark.unit
@pytest.mark.parametrize("reflected", [False, True])
def test_cell_mask_rasterizes_global_segmentation_into_tile_pixels(
    image_datastore, reflected
) -> None:
    """Cell mask rasterizes global segmentation into tile pixels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    reflected : bool
        Include a camera reflection in the tile transform.
    """
    datastore = image_datastore
    camera = np.diag([1, -1 if reflected else 1, 1, 1])
    datastore.save_local_stage_position_zyx_um(np.zeros(3), camera, tile=0, round=0)
    datastore.save_global_coord_xforms_um(np.eye(4), np.zeros(3), np.ones(3), tile=0)
    roi_path = datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    sign = -1 if reflected else 1
    roi = ImagejRoi.frompoints([[1, sign], [3, sign], [3, 3 * sign], [1, 3 * sign]])
    roiwrite(roi_path, [roi], mode="w")
    decoder = istDecode(
        datastore, merfish_bits=4, num_gpus=0, verbose=0, normalization_features="cells"
    )

    mask = decoder._normalization_cell_mask_for_tile(
        tile_id="tile0000",
        image_shape_zyx=(2, 6, 6),
    )

    expected = np.zeros((6, 6), dtype=bool)
    expected[1:4, 1:4] = True
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.unit
def test_global_normalization_pixel_selection_excludes_noncell_voxels() -> None:
    """Global normalization pixel selection excludes noncell voxels."""
    image = np.asarray(
        [
            [[1000.0, 1000.0], [1000.0, 2.0]],
            [[1000.0, 1000.0], [1000.0, 4.0]],
        ],
        dtype=np.float32,
    )
    cell_mask = np.asarray([[False, False], [False, True]])

    selected = _IterativeDecoder._normalization_pixels(image, cell_mask)

    np.testing.assert_array_equal(selected, np.asarray((2.0, 4.0)))


@pytest.mark.unit
def test_present_empty_segmentation_does_not_fall_back_to_all_pixels(
    image_datastore,
) -> None:
    """Present empty segmentation does not fall back to all pixels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    roi_path = image_datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(roi_path, [], mode="w")
    outline_path = image_datastore.cellpose_outlines_path
    outline_path.parent.mkdir(parents=True, exist_ok=True)
    outline_path.write_text(
        json.dumps(
            {
                "features": [
                    {
                        "properties": {"cell_id": 1},
                        "geometry": {"coordinates": [[[0, 0], [2, 0], [2, 2], [0, 0]]]},
                    }
                ]
            }
        )
    )
    assert image_datastore.load_global_cellpose_outlines()
    decoder = istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features="cells",
    )

    mask = decoder._normalization_cell_mask_for_tile(
        tile_id="tile0000",
        image_shape_zyx=(2, 4, 4),
    )

    assert mask is not None
    assert not mask.any()
    calls = pd.DataFrame({"global_x": [1.0], "global_y": [1.0]})
    assert decoder._restrict_barcodes_to_segmented_cells(calls).empty


@pytest.mark.unit
@pytest.mark.parametrize(
    "features, expected",
    [
        ("cells", ["inside", "boundary"]),
        ("all", ["inside", "outside", "boundary", "outside_2"]),
    ],
)
def test_iterative_normalization_selects_requested_features(
    image_datastore,
    features: str,
    expected: list[str],
) -> None:
    """Iterative normalization selects requested features.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    features : str
        Training feature selection: all or cells.
    expected : list[str]
        Expected identifiers of retained training features.
    """
    barcodes = pd.DataFrame(
        {
            "gene_id": ["inside", "outside", "boundary", "outside_2"],
            "global_x": [2.0, 20.0, 4.0, -2.0],
            "global_y": [2.0, 20.0, 2.0, -2.0],
        }
    )
    roi_path = image_datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(
        roi_path, [ImagejRoi.frompoints([[0, 0], [4, 0], [4, 4], [0, 4]])], mode="w"
    )
    decoder = istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features=features,
    )
    selected = decoder._restrict_barcodes_to_segmented_cells(barcodes)
    assert selected["gene_id"].tolist() == expected
    if features == "cells":
        with pytest.raises(ValueError, match="global_y"):
            decoder._restrict_barcodes_to_segmented_cells(
                barcodes.drop(columns="global_y")
            )


@pytest.mark.unit
def test_all_features_bypasses_mask_loading_and_selects_all_voxels(image_datastore):
    """All features bypasses mask loading and selects all voxels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    roi_path = image_datastore.cellpose_global_rois_path
    roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(
        roi_path, [ImagejRoi.frompoints([[0, 0], [1, 0], [1, 1], [0, 1]])], mode="w"
    )
    decoder = istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features="all",
    )
    mask = decoder._normalization_cell_mask_for_tile(
        tile_id="tile0000", image_shape_zyx=(2, 3, 3)
    )
    assert mask is None
    image = np.arange(18).reshape(2, 3, 3)
    np.testing.assert_array_equal(
        decoder._normalization_pixels(image, mask), np.arange(18)
    )


@pytest.mark.unit
def test_cells_without_segmentation_uses_all_features(image_datastore):
    """Cells without segmentation uses all features.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    decoder = istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features="cells",
    )
    assert (
        decoder._normalization_cell_mask_for_tile(
            tile_id="tile0000", image_shape_zyx=(2, 3, 3)
        )
        is None
    )
    barcodes = pd.DataFrame({"gene_id": ["GeneA"]})
    assert decoder._restrict_barcodes_to_segmented_cells(barcodes) is barcodes


@pytest.mark.unit
def test_cli_rejects_unknown_normalization_features(tmp_path):
    """CLI rejects unknown normalization features.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    """
    datastore_path = tmp_path / "datastore"
    result = CliRunner().invoke(
        decode.app, [str(datastore_path), "--normalization-features", "invalid"]
    )
    assert result.exit_code == 2
    assert not datastore_path.exists()


@pytest.fixture
def normalization_cache(image_datastore):
    """Create a decoder for normalization persistence tests.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    return istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=0,
        verbose=0,
        normalization_features="cells",
        ufish_threshold=0.05,
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "features, cached_features, matches",
    [
        ("all", "all", True),
        ("cells", "cells", True),
        ("cells", None, True),
        ("all", "cells", False),
        ("cells", "all", False),
        ("all", None, False),
    ],
)
def test_normalization_cache_respects_feature_selection(
    normalization_cache, features, cached_features, matches
):
    """Normalization cache respects feature selection.

    Parameters
    ----------
    normalization_cache : istDecode
        Decoder used to load stored normalization vectors.
    features : str
        Training feature selection: all or cells.
    cached_features : str or None
        Feature selection associated with cached vectors.
    matches : bool
        Whether the cached normalization is valid for the selection.
    """
    decoder = normalization_cache
    decoder._normalization_features = features
    metadata = (
        {"normalization_features": cached_features}
        if cached_features is not None
        else None
    )
    for kind in ("global", "iterative"):
        decoder._datastore.save_decode_normalization_vectors(
            None, kind, np.ones(4), np.zeros(4), metadata=metadata
        )
    if not matches:
        datastore = decoder._datastore
        datastore.save_local_round_transform_zyx_um(np.eye(4), tile=0, round=1)
        for bit in range(4):
            image = (np.arange(144).reshape(4, 6, 6) + 10 + 10 * bit).astype(np.uint16)
            datastore.save_local_corrected_image(image, tile=0, bit=bit)
            datastore.save_local_feature_predictor_image(
                np.ones(image.shape, dtype=np.float32), tile=0, bit=bit
            )
    decoder._load_global_normalization_vectors(tile_indices=[0])
    global_norm, global_background, stored = (
        decoder._datastore.load_decode_normalization_vectors(None, "global")
    )
    if matches:
        np.testing.assert_array_equal(global_norm, np.ones(4))
        np.testing.assert_array_equal(global_background, np.zeros(4))
    else:
        np.testing.assert_allclose(global_norm, [129] * 4)
        np.testing.assert_allclose(global_background, [17, 27, 37, 47])
        assert stored == {"normalization_features": features, "ufish_threshold": 0.05}
    if matches:
        decoder._load_iterative_normalization_vectors()
        np.testing.assert_array_equal(
            decoder._iterative_normalization_vector.get(), np.ones(4)
        )
    else:
        with pytest.raises(ValueError, match="without --skip-optimization"):
            decoder._load_iterative_normalization_vectors()


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["global", "iterative"])
@pytest.mark.parametrize(
    "norm, background",
    [
        ([1, 0, 1, 1], [0, 0, 0, 0]),
        ([1, np.nan, 1, 1], [0, 0, 0, 0]),
        ([1, np.inf, 1, 1], [0, 0, 0, 0]),
        ([1, -1, 1, 1], [0, 0, 0, 0]),
        ([1, 1, 1, 1], [0, np.nan, 0, 0]),
        ([[1, 1, 1, 1]], [0, 0, 0, 0]),
        ([1, 1, 1], [0, 0, 0, 0]),
    ],
)
def test_invalid_cached_normalization_cannot_remain_loaded(
    normalization_cache, kind, norm, background
):
    """Invalid cached normalization cannot remain loaded.

    Parameters
    ----------
    normalization_cache : istDecode
        Decoder used to load stored normalization vectors.
    kind : str
        Global or iterative normalization vectors.
    norm : array-like
        Invalid bit-wise normalization divisor.
    background : array-like
        Bit-wise background vector paired with the invalid divisor.
    """
    decoder = normalization_cache
    decoder._n_merfish_bits = 4
    decoder._datastore.save_decode_normalization_vectors(
        None,
        kind,
        np.asarray(norm),
        np.asarray(background),
        metadata={"normalization_features": "cells"},
    )
    setattr(decoder, f"_{kind}_normalization_loaded", True)

    with pytest.raises(ValueError, match="normalization vectors"):
        getattr(decoder, f"_load_{kind}_normalization_vectors")()

    assert not getattr(decoder, f"_{kind}_normalization_loaded")


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_tiles"], indirect=True)
def test_global_scales_with_empty_cell_masks(image_datastore):
    """Use neutral scales when all sampled tiles have empty cell masks.

    Parameters
    ----------
    image_datastore : istDatastore
        Six candidate fields for the five-tile global percentile estimate.
    """
    ds = image_datastore
    ds.cellpose_global_rois_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(ds.cellpose_global_rois_path, [], mode="w")
    field = np.arange(128, dtype=np.uint16).reshape(2, 8, 8)
    for tile in ds.tile_ids:
        ds.save_local_round_transform_zyx_um(np.eye(4), tile=tile, round=1)
        for bit in ds.bit_ids:
            ds.save_local_corrected_image(field, tile=tile, bit=bit)
            ds.save_local_feature_predictor_image(
                np.ones_like(field, dtype=np.float32), tile=tile, bit=bit
            )
    decoder = istDecode(ds, merfish_bits=ds.num_bits, normalization_features="cells")
    decoder._load_global_normalization_vectors()
    scales, offsets, _ = ds.load_decode_normalization_vectors(None, "global")
    np.testing.assert_array_equal(scales, np.ones(ds.num_bits))
    np.testing.assert_array_equal(offsets, np.zeros(ds.num_bits))


@pytest.mark.unit
def test_cell_mask_uses_nonempty_geojson_rings(image_datastore):
    """Rasterize valid XY geometry when another cell has no vertices.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with a projection and world-space cell outlines.
    """
    path = image_datastore.cellpose_outlines_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "features": [
                    {
                        "properties": {"cell_id": cell},
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                    }
                    for cell, ring in enumerate(
                        [[], [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]], start=1
                    )
                ]
            }
        )
    )
    decoder = istDecode(image_datastore, merfish_bits=4, normalization_features="cells")
    mask = decoder._normalization_cell_mask_for_tile(
        tile_id="tile0000", image_shape_zyx=(2, 8, 8)
    )
    assert mask[1, 1] and not mask[6, 6]
