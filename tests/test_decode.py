from math import sqrt

import numpy as np
import pandas as pd
import pytest

from ist3d import istDecode
from ist3d.utils.cosine import CosineOptimizationConfig


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("minimum", [0.75, 1.0])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("image_datastore", ["three_genes"], indirect=True)
def test_cosine_pixel_decoding_uses_distance_and_minimum_magnitude(
    cuda, image_datastore, minimum, resident
):
    """Check direction and magnitude independently on known traces.

    Parameters
    ----------
    cuda : module
        CuPy module with CUDA available.
    image_datastore : istDatastore
        Acquisition containing a six-bit codebook.
    minimum : float
        Inclusive minimum normalized magnitude.
    resident : bool
        Keep the input and decoding intermediates on the GPU.
    """
    decoder = istDecode(image_datastore, merfish_bits=6, verbose=0, decoder="cosid")
    a, b, c = decoder._codebook_matrix
    traces = np.stack(
        [
            a * 0.5,
            b * 0.8,
            c * 8,
            np.zeros(6),
            a * 0.35,
            a,
            [1, 0, 0, 0, 0, 0],
            a * 0.75,
            b * 0.5,
            a * 0.4,
            b * 0.375,
            c * 0.8,
        ],
        axis=1,
    ).astype(np.float32)
    histogram = np.array([8, 16, 32, 64, 128, 256], dtype=float)
    cosine = np.array([0.5, 2, 0.5, 2, 0.5, 2], dtype=float)
    image_datastore.save_decode_normalization_vectors(None, "cosid", histogram, cosine)
    decoder._load_cosine_normalization_vectors()
    image = (traces * (histogram * cosine)[:, None]).reshape(6, 2, 2, 3)
    decoder._image_data = cuda.asarray(image) if resident else image
    decoder._decode_pixels(magnitude_threshold=minimum)

    expected = np.array([0, 1, 2, -1, -1, 0, -1, 0, 1, 0, 1, 2])
    if minimum > 0.8:
        expected[[9, 10]] = -1
    assert isinstance(decoder._decoded_image, cuda.ndarray) == resident
    np.testing.assert_array_equal(
        cuda.asnumpy(decoder._decoded_image).ravel(), expected
    )
    np.testing.assert_allclose(
        cuda.asnumpy(decoder._magnitude_image).ravel(), np.linalg.norm(traces, axis=0)
    )
    np.testing.assert_allclose(
        cuda.asnumpy(decoder._scaled_pixel_images).reshape(6, -1), traces
    )
    np.testing.assert_allclose(
        cuda.asnumpy(decoder._distance_image).ravel(),
        [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
        atol=5e-4,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("second_gene", "second_tile", "second_xyz", "scores", "expected"),
    [
        ("A", 1, (0.3, 0.4, 0), (0.2, 0.1), [1]),
        ("A", 1, (0.3, 0.4, 0), (0.1, 0.2), [0]),
        ("A", 1, (0.3, 0.4, 0), (0.1, 0.1), [0]),
        ("B", 1, (0.3, 0.4, 0), (0.2, 0.1), [0, 1]),
        ("A", 0, (0.3, 0.4, 0), (0.2, 0.1), [0, 1]),
        ("A", 1, (0.3, 0.4, 0.01), (0.2, 0.1), [0, 1]),
    ],
)
def test_overlap_duplicates_require_same_gene_distinct_tile_and_physical_radius(
    image_datastore,
    second_gene,
    second_tile,
    second_xyz,
    scores,
    expected,
):
    """Overlap duplicates require same gene distinct tile and physical radius.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    second_gene : str
        Gene identity of the second detection.
    second_tile : int
        Tile index of the second detection.
    second_xyz : tuple[float, float, float]
        Second detection's global XYZ position in micrometers.
    scores : tuple[float, float]
        Codeword distances of the two detections.
    expected : list[int]
        Expected indices of retained detections.
    """
    decoder = istDecode(
        image_datastore, merfish_bits=4, num_gpus=0, verbose=0, decoder="cosid"
    )
    # A 3-4-5 triangle reaches the inclusive 0.5-micrometer radius.
    decoder._df_barcodes_loaded = pd.DataFrame(
        {
            "detection": [0, 1],
            "gene_id": ["A", second_gene],
            "tile_idx": [0, second_tile],
            "distance_min": scores,
            "global_x": [0, second_xyz[0]],
            "global_y": [0, second_xyz[1]],
            "global_z": [0, second_xyz[2]],
        }
    )

    decoder._remove_duplicates_in_tile_overlap(radius=0.5)

    assert decoder._df_barcodes_loaded["detection"].tolist() == expected


@pytest.mark.unit
def test_within_tile_duplicates_follow_physical_clusters_and_preserve_identity(
    image_datastore,
):
    """Within tile duplicates follow physical clusters and preserve identity.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    decoder = istDecode(
        image_datastore, merfish_bits=4, num_gpus=0, verbose=0, decoder="cosid"
    )
    table = pd.DataFrame(
        [
            # A transitive cluster: endpoints are farther apart than either
            # radius, but each connects through the middle detection.
            (0, "A", 0, 0.0, 0.0, 0.3),
            (1, "A", 0, 0.375, 0.0625, 0.2),
            (2, "A", 0, 0.75, 0.125, 0.1),
            # Same plane: keep both.
            (3, "A", 0, 0.0, 10.0, 0.2),
            (4, "A", 0, 0.0, 10.0625, 0.1),
            # Same coordinates but different genes or tiles: keep all.
            (5, "A", 0, 0.0, 20.0, 0.2),
            (6, "B", 0, 0.375, 20.0, 0.1),
            (7, "A", 1, 0.375, 20.0, 0.1),
            # Inclusive XY and Z bounds, with a score tie: first row wins.
            (8, "A", 0, 0.0, 30.0, 0.2),
            (9, "A", 0, 0.5, 30.125, 0.2),
            # Beyond the Z or XY bound: keep all three.
            (10, "A", 0, 0.0, 40.0, 0.3),
            (11, "A", 0, 0.501, 40.0, 0.1),
            (12, "A", 0, 0.25, 40.126, 0.1),
        ],
        columns=[
            "detection",
            "gene_id",
            "tile_idx",
            "global_z",
            "global_x",
            "distance_min",
        ],
    )
    table["global_y"] = 7.0
    decoder._df_barcodes_loaded = table

    decoder._remove_duplicates_within_tile(radius_xy=0.125, radius_z=0.5)

    assert decoder._df_barcodes_loaded["detection"].tolist() == [
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        10,
        11,
        12,
    ]


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
@pytest.mark.parametrize(
    ("radius_xy", "radius_z", "collapse"),
    [(None, None, True), (0.081, None, False), (None, 1.0, False)],
)
def test_default_duplicate_radius_allows_lateral_drift_between_planes(
    image_datastore, radius_xy, radius_z, collapse
):
    """Collapse shifted copies while preserving distinct transcript identities.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition populated through the datastore API.
    radius_xy : float or None
        Explicit lateral radius in micrometers, or the sampling-based default.
    radius_z : float or None
        Explicit axial radius in micrometers, or one Z step by default.
    collapse : bool
        Whether the shifted same-gene pair lies inside both search radii.
    """
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [1.5, 0.081, 0.081]
    table = pd.DataFrame(
        [
            (0, "A", 0, 0.0, 0.00, 0.2),
            (1, "A", 0, 1.5, 0.12, 0.1),
            # Outside three lateral pixels, or beyond one axial step.
            (2, "A", 0, 0.0, 1.00, 0.2),
            (3, "A", 0, 1.5, 1.25, 0.1),
            (4, "A", 0, 0.0, 2.00, 0.2),
            (5, "A", 0, 1.51, 2.12, 0.1),
            # Same plane, different gene, or different tile: keep both.
            (6, "A", 0, 0.0, 3.00, 0.2),
            (7, "A", 0, 0.0, 3.12, 0.1),
            (8, "A", 0, 0.0, 4.00, 0.2),
            (9, "B", 0, 1.5, 4.12, 0.1),
            (10, "A", 0, 0.0, 5.00, 0.2),
            (11, "A", 1, 1.5, 5.12, 0.1),
        ],
        columns=[
            "detection",
            "gene_id",
            "tile_idx",
            "global_z",
            "global_x",
            "distance_min",
        ],
    )
    table["global_y"] = 0.0
    table["area"] = 7
    table["magnitude_mean"] = 1.0
    for tile in range(2):
        datastore.save_local_decoded_spots(table[table.tile_idx == tile], tile)
    decoder = istDecode(
        datastore, merfish_bits=6, num_gpus=0, verbose=0, decoder="cosid"
    )
    decoder._load_all_barcodes()
    decoder._remove_duplicates_within_tile(radius_xy=radius_xy, radius_z=radius_z)
    retained = decoder._df_barcodes_loaded
    assert sorted(retained.detection) == list(range(1 if collapse else 0, 12))


def _synthetic_decode_options(decoder_method):
    """Select magnitude bounds for the generated unit-scale readouts.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    """
    if decoder_method == "cosid":
        return {"magnitude_threshold": 1.0}
    return {
        "lowpass_sigma": None,
        "magnitude_threshold": (1, 2),
        "normalization_method": "none",
    }


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
def test_decode_and_refilter_collapse_shifted_adjacent_plane_copies(
    decoder_method, cuda, image_datastore
):
    """Use the same duplicate defaults in worker decoding and re-filtering.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    cuda : module
        CuPy module after verifying CUDA availability.
    image_datastore : istDatastore
        Single-tile acquisition populated with six synthetic readout bits.
    """
    datastore = image_datastore
    spacing = [1.5, 0.081, 0.081]
    datastore.voxel_size_zyx_um = spacing
    datastore.microscope_type = "2D"
    codebook = datastore.codebook.iloc[:, 1:].to_numpy(dtype=np.float32)
    shape = (2, 20, 20)
    readouts = np.zeros((6, *shape), dtype=np.float32)
    readouts[:, 0, 3:5, 3:5] = codebook[0, :, None, None] * 0.75
    readouts[:, 1, 3:5, 5:7] = codebook[0, :, None, None] * 0.75
    # Distinct same-plane A and laterally separated B detections remain.
    readouts[:, 0, 14:16, 14:16] = codebook[0, :, None, None] * 0.75
    readouts[:, 0, 10:12, 3:5] = codebook[1, :, None, None] * 0.75
    readouts[:, 1, 10:12, 7:9] = codebook[1, :, None, None] * 0.75
    datastore.save_local_corrected_image(readouts.max(axis=0), tile=0, round=0)
    for round_id in datastore.round_ids[1:]:
        datastore.save_local_round_transform_zyx_um(np.eye(4), tile=0, round=round_id)
    for bit, image in enumerate(readouts):
        datastore.save_local_corrected_image(image, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(
            np.ones(shape, dtype=np.float32), tile=0, bit=bit
        )
    datastore.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=0)
    datastore.save_global_coord_xforms_um(np.eye(4), np.zeros(3), spacing, tile=0)
    run = "duplicate_radius"
    decoder = istDecode(
        datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_run_key=run,
        decoder=decoder_method,
    )
    if decoder_method == "cosid":
        datastore.save_decode_normalization_vectors(
            run, "cosid", np.ones(6), np.ones(6)
        )
    decoder.decode_all_tiles(
        assign_to_cells=False,
        minimum_pixels=4,
        **_synthetic_decode_options(decoder_method),
    )
    local = datastore.load_local_decoded_spots(0, decode_run_key=run)
    filtered = datastore.load_global_filtered_decoded_spots(decode_run_key=run)
    assert len(local) == 5
    assert len(filtered) == 4
    assert filtered.groupby("gene_id").size().to_dict() == {"A": 2, "B": 2}
    assert sorted(filtered.loc[filtered.gene_id == "A", "global_z"]) == [0.0, 0.0]
    assert sorted(filtered.loc[filtered.gene_id == "B", "global_z"]) == [0.0, 1.5]

    decoder.optimize_filtering(assign_to_cells=False, duplicate_radius_xy=0.081)
    assert len(datastore.load_global_filtered_decoded_spots(decode_run_key=run)) == 5
    decoder.optimize_filtering(assign_to_cells=False)
    pd.testing.assert_frame_equal(
        filtered, datastore.load_global_filtered_decoded_spots(decode_run_key=run)
    )
    pd.testing.assert_frame_equal(
        local, datastore.load_local_decoded_spots(0, decode_run_key=run)
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("is_3d", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
def test_decode_and_extract_generated_transcripts_with_physical_coordinates(
    decoder_method, cuda, image_datastore, is_3d, empty
):
    """Decode and extract generated transcripts with physical coordinates.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    is_3d : bool
        Extract 3D rather than plane-wise components.
    empty : bool
        Exclude all simulated transcripts from the image.
    """
    decoder = istDecode(
        image_datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d" if is_3d else "2d",
        z_range=[2, 5],
        decoder=decoder_method,
    )
    decoder._image_data = np.zeros((6, 3, 8, 10), dtype=np.float32)
    if not empty:
        decoder._image_data[:, :2, 1:3, 2:4] = (
            decoder._codebook_matrix[0, :, None, None, None] * [0.5, 1.0]
        )
        decoder._image_data[:, 2:, 5:7, 6:8] = (
            decoder._codebook_matrix[1, :, None, None, None] * 0.5
        )
    if decoder_method == "iterative":
        decoder._pixel_assignment_threshold = 0.5
        decoder._transcript_distance_threshold = 0.5
    else:
        image_datastore.save_decode_normalization_vectors(
            None, "cosid", np.ones(6), np.ones(6)
        )
        decoder._load_cosine_normalization_vectors()
    decoder._tile_idx = 0
    decoder._spacing = np.array([0.5, 0.2, 0.2])
    decoder._origin = np.array([10, 20, 30])
    decoder._camera_to_stage_affine = np.diag([1, -1, 1, 1])
    decoder._affine = np.eye(4)
    decoder._affine[:3, 3] = [1, 2, -3]

    if decoder_method == "iterative":
        decoder._decode_pixels(magnitude_threshold=(1, 2))
        decoder._extract_barcodes(minimum_pixels=4, maximum_pixels=8)
    else:
        decoder._decode_pixels(magnitude_threshold=1.0)
        decoder._extract_barcodes(minimum_pixels=4)

    observed = decoder.decoded_barcodes.sort_values(["gene_id", "z"])
    if empty:
        assert observed.empty
        return
    assert observed["gene_id"].tolist() == (["A", "B"] if is_3d else ["A", "A", "B"])
    np.testing.assert_array_equal(observed["area"], [8, 4] if is_3d else [4, 4, 4])
    # The right column of A has twice the magnitude of its left column.
    np.testing.assert_allclose(
        observed[["z", "y", "x"]],
        [[2.5, 1.5, 8 / 3], [4, 5.5, 6.5]]
        if is_3d
        else [[2, 1.5, 8 / 3], [3, 1.5, 8 / 3], [4, 5.5, 6.5]],
    )
    # Centroids include the two cropped source planes before applying spacing.
    expected = (
        [[12.25, -18.3, 27.53], [13, -19.1, 28.3]]
        if is_3d
        else [[12, -18.3, 27.53], [12.5, -18.3, 27.53], [13, -19.1, 28.3]]
    )
    np.testing.assert_allclose(
        observed[["global_z", "global_y", "global_x"]], expected, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        observed["signal_mean"], [0.75, 0.5] if is_3d else [0.75, 0.75, 0.5]
    )
    np.testing.assert_array_equal(observed["bkd_mean"], 0)
    np.testing.assert_allclose(observed["distance_min"], 0, atol=1e-7)
    # The component mask has variance 1/4 in each two-pixel dimension.
    inertia = observed[[f"inertia_tensor_eigvals-{i}" for i in range(3)]]
    expected_inertia = (
        [[0.5, 0.5, 0.5], [0.5, 0.25, 0.25]] if is_3d else [[0.5, 0.25, 0.25]] * 3
    )
    np.testing.assert_allclose(inertia, expected_inertia, atol=1e-12)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["moving_readouts"], indirect=True)
@pytest.mark.parametrize("stored_global", [False, True])
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
def test_readout_prediction_precedes_warp_and_crop(
    decoder_method, cuda, image_datastore, stored_global
):
    """Apply weights or masks on the native grid before warping and cropping.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    stored_global : bool
        Save a distinct global transform before loading bits.
    """
    decoder = istDecode(
        image_datastore,
        merfish_bits=4,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        z_range=[1, 4],
        decode_run_key="current",
        decoder=decoder_method,
    )
    decoder._tile_idx = 0
    native = np.arange(6 * 8 * 12, dtype=np.float32).reshape(6, 8, 12)
    rows = np.arange(8, dtype=np.float32)
    weights = (rows + 1) / 8 if decoder_method == "iterative" else rows * 0.05
    prediction = np.broadcast_to(weights[None, :, None], native.shape)
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.5, 0.25, 0.25]
    for bit, image in enumerate((native, native * 2, native, native * 2)):
        datastore.save_local_corrected_image(image, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(prediction, tile=0, bit=bit)
    round_transform = np.eye(4)
    round_transform[:3, 3] = [0.5, 0.25, 0.5]
    datastore.save_local_round_transform_zyx_um(round_transform, tile=0, round=1)
    chromatic = np.diag([1, -1, 1, 1]).astype(float)
    chromatic[:3, 3] = [0, 2, -0.25]
    datastore.save_chromatic_affine_transforms_zyx_um(
        {
            "estimator": "decoded_rna_on_bit_weighted_centroid_yx_affine_graph",
            "decode_run_key": "previous",
            "channels": {"red": {"wavelength_um": 0.67, "affine_zyx_um": chromatic}},
        }
    )
    datastore.save_local_stage_position_zyx_um(
        [10, 20, 30], np.diag([1, -1, 1, 1]), tile=0, round=0
    )
    global_affine = np.eye(4)
    global_affine[:3, 3] = [1, 2, 3]
    if stored_global:
        datastore.save_global_coord_xforms_um(
            global_affine, [10, 20, 30], [0.5, 0.25, 0.25], tile=0
        )
    decoder._load_bit_data()

    # Inverse chromatic after round pull: native Z=z+1, Y=7-y, X=x+3.
    # Crop output Z=1:4 only after warping, hence native Z=2:5.
    expected = np.zeros((3, 8, 12), dtype=np.float32)
    selected = (
        native * prediction
        if decoder_method == "iterative"
        else np.where(prediction > 0.05, native, 0)
    )
    expected[:, :, :9] = selected[2:5, ::-1, 3:]
    np.testing.assert_allclose(
        cuda.asnumpy(decoder._image_data[0]), expected, rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        cuda.asnumpy(decoder._image_data[1]), expected * 2, rtol=0, atol=1e-5
    )
    np.testing.assert_array_equal(decoder._origin, [10, 20, 30])
    np.testing.assert_array_equal(decoder._spacing, [0.5, 0.25, 0.25])
    np.testing.assert_array_equal(native.ravel(), np.arange(native.size))
    landmark = decoder._warp_pixel(
        np.zeros(3),
        decoder._spacing,
        decoder._origin,
        decoder._affine,
        decoder._camera_to_stage_affine,
    )
    np.testing.assert_array_equal(
        landmark, [11, -18, 33] if stored_global else [10, -20, 30]
    )


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
def test_unit_codebook_excludes_single_bit_targets(decoder_method, image_datastore):
    """Exclude single-bit targets and check decoder-specific HW4 geometry.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    image_datastore : istDatastore
        Initialized six-bit datastore for two Hamming-distance-four codewords.
    """
    codebook = image_datastore.codebook.copy()
    codebook.loc[2] = ["single", 1, 0, 0, 0, 0, 0]
    image_datastore.codebook = codebook
    decoder = istDecode(
        image_datastore, merfish_bits=6, num_gpus=0, verbose=0, decoder=decoder_method
    )

    pd.testing.assert_frame_equal(image_datastore.codebook, codebook)
    assert decoder._gene_ids == ["A", "Blank1"]
    assert decoder._blank_count == 1
    if decoder_method == "iterative":
        distance = round(sqrt(2 - sqrt(3)), 4)
        assert distance == 0.5176
        assert decoder._pixel_assignment_threshold == distance
        assert decoder._transcript_distance_threshold == distance
    expected = codebook.iloc[:2, 1:].to_numpy()
    np.testing.assert_array_equal(decoder._codebook_matrix, expected)
    np.testing.assert_array_equal(decoder._decoding_matrix, expected / 2)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "target, expected_ids", [(0.1, [0, 1]), (0.5, [0, 1, 2, 3]), (2.0, list(range(5)))]
)
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_blank_fraction_histogram_includes_upper_edges_and_matches_known_counts(
    cuda, image_datastore, target, expected_ids
):
    """Include upper edges and exclude invalid or out-of-range calls.

    Parameters
    ----------
    cuda : module
        CuPy module with CUDA available.
    image_datastore : istDatastore
        Acquisition with one coding and one blank barcode.
    target : float
        Gross misidentification target.
    expected_ids : list[int]
        Expected retained detection indices.
    """
    decoder = istDecode(
        image_datastore, merfish_bits=6, num_gpus=1, verbose=0, decoder="cosid"
    )
    decoder._df_barcodes_loaded = pd.DataFrame(
        {
            "detection": range(7),
            "gene_id": ["A", "A", "A", "Blank1", "Blank1", "A", "A"],
            "magnitude_mean": [0.5, 0.5, 1.5, 1.5, 2.0, np.nan, 3.0],
            "area": 4,
            "distance_min": 0.1,
        }
    )

    decoder._filter_all_barcodes_blank_fraction(
        target_gross_misid_rate=target,
        intensity_bins=[0, 1, 1.75, 2],
        voxel_number_bins=[0, 4],
        vector_distance_bins=[0, 0.1],
    )

    result = decoder._blank_fraction_filter_results
    np.testing.assert_array_equal(result["all_histogram"].ravel(), [2, 2, 1])
    np.testing.assert_array_equal(result["blank_histogram"].ravel(), [0, 1, 1])
    np.testing.assert_array_equal(
        result["blank_fraction_histogram"].ravel(), [0, 0.5, 1]
    )
    # Gross rate uses blank/codebook counts and all retained transcripts.
    np.testing.assert_allclose(
        result["threshold_sweep"]["gross_misid_rate"], [0, 0.5, 0.8]
    )
    assert decoder._df_filtered_barcodes["detection"].tolist() == expected_ids


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "target, retained, reached",
    [(0.05, 8, False), (0.55, 8, True), (0.65, 10, True)],
)
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_blank_fraction_groups_equal_bin_scores(
    cuda, image_datastore, target, retained, reached
):
    """Select complete equal-score bins and report unreachable targets.

    Parameters
    ----------
    cuda : module
        CuPy module with CUDA available.
    image_datastore : istDatastore
        Acquisition with one coding and one blank barcode.
    target : float
        Gross misidentification target.
    retained : int
        Expected count of retained transcripts.
    reached : bool
        Whether the target is achievable.
    """
    decoder = istDecode(image_datastore, merfish_bits=6, verbose=0, decoder="cosid")
    decoder._df_barcodes_loaded = pd.DataFrame(
        {
            "gene_id": ["A", "A", "A", "Blank1"] * 2 + ["A", "Blank1"],
            "magnitude_mean": [0.5] * 4 + [1.5] * 4 + [2.5] * 2,
            "area": 4,
            "distance_min": 0.1,
        }
    )
    decoder._filter_all_barcodes_blank_fraction(
        target_gross_misid_rate=target,
        intensity_bins=[0, 1, 2, 3],
        voxel_number_bins=[0, 4],
        vector_distance_bins=[0, 0.1],
    )
    result = decoder._blank_fraction_filter_results
    sweep = result["threshold_sweep"]
    np.testing.assert_array_equal(sweep["threshold"], [0.25, 0.5])
    np.testing.assert_array_equal(sweep["kept_transcripts"], [8, 10])
    np.testing.assert_allclose(sweep["gross_misid_rate"], [0.5, 0.6])
    assert result["target_reached"] is reached
    assert result["achieved_gross_misid_rate"] == pytest.approx(
        0.5 if retained == 8 else 0.6
    )
    assert decoder._df_filtered_barcodes.index.tolist() == list(range(retained))


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_blank_fraction_handles_constant_features(cuda, image_datastore):
    """Use one occupied bin when all component features are identical.

    Parameters
    ----------
    cuda : module
        CuPy module with CUDA available.
    image_datastore : istDatastore
        Acquisition with one coding and one blank barcode.
    """
    decoder = istDecode(image_datastore, merfish_bits=6, verbose=0, decoder="cosid")
    decoder._df_barcodes_loaded = pd.DataFrame(
        {
            "gene_id": ["A"] * 9 + ["Blank1"],
            "magnitude_mean": 1.0,
            "area": 4,
            "distance_min": 0.1,
        }
    )
    decoder._filter_all_barcodes_blank_fraction()
    result = decoder._blank_fraction_filter_results
    np.testing.assert_array_equal(result["all_histogram"], [[[10]]])
    np.testing.assert_array_equal(result["blank_histogram"], [[[1]]])
    assert result["target_reached"] is False
    assert result["achieved_gross_misid_rate"] == pytest.approx(0.2)
    assert len(decoder._df_filtered_barcodes) == 10


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("use_flow", [False, True])
@pytest.mark.parametrize("use_chromatic", [False, True])
@pytest.mark.parametrize("image_datastore", ["six_bits_two_rounds"], indirect=True)
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
def test_bits_decode_in_round_one_before_world_mapping(
    decoder_method, cuda, preprocessor, use_flow, use_chromatic
):
    """Bits decode in round one before world mapping.

    Parameters
    ----------
    decoder_method : {"iterative", "cosid"}
        Decoder used for the synthetic acquisition.
    cuda : module
        CuPy with an available CUDA device.
    preprocessor : istPreprocess
        Register and fuse the corrected fiducials.
    use_flow : bool
        Include a SOFIMA residual field in the readout warp.
    use_chromatic : bool
        Include a chromatic correction in the readout warp.
    """
    from ist3d import istDatastore

    datastore = preprocessor.datastore
    datastore.voxel_size_zyx_um = [0.5, 0.25, 0.25]
    codebook = datastore.codebook.iloc[:, 1:].to_numpy(dtype=np.float32)
    shape = (8, 12, 32)
    reference = np.zeros((6, *shape), dtype=np.float32)
    reference[:, 2:4, 3:5, 12:14] = codebook[0, :, None, None, None] * 0.75
    reference[:, 4:6, 7:9, 20:22] = codebook[1, :, None, None, None] * 0.75
    # A row-dependent X displacement is a non-rigid local refinement.
    flow = np.zeros((3, *shape), dtype=np.float32)
    flow[0, :, 6:, :] = 1
    round_transform = np.eye(4)
    round_transform[:3, 3] = [0.5, 0.25, -0.5]
    chromatic = np.eye(4)
    chromatic[2, 1] = 1  # forward wavelength correction: X <- X + Y
    chromatic[2, 3] = 0.25
    for bit in range(6):
        native = np.zeros(shape, dtype=np.float32)
        if datastore.channel_rounds[datastore.bit_ids[bit]] == datastore.round_ids[0]:
            native[:] = reference[bit]
        else:
            # Derive native sample locations directly in pixels. The local
            # translation is (+1,+1,-2). The inverse chromatic shear acts on
            # translated Y, after the row-dependent flow displacement.
            for z, y, x in np.argwhere(reference[bit] > 0):
                native_x = x + int(use_flow and y >= 6) - 2
                if use_chromatic:
                    native_x -= y + 2
                native[z + 1, y + 1, native_x] = reference[bit, z, y, x]
        datastore.save_local_wavelengths_um(
            (0.5, 0.6) if bit < 3 else (0.6, 0.7), tile=0, bit=bit
        )
        datastore.save_local_corrected_image(native, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(
            np.ones(shape, dtype=np.float32), tile=0, bit=bit
        )
    datastore.save_local_round_transform_zyx_um(round_transform, tile=0, round=1)
    if use_chromatic:
        datastore.save_chromatic_affine_transforms_zyx_um(
            {
                "estimator": "decoded_rna_on_bit_weighted_centroid_yx_affine_graph",
                "reference_wavelength_um": 0.6,
                "channels": {
                    "reference": {"wavelength_um": 0.6, "affine_zyx_um": np.eye(4)},
                    "readout": {"wavelength_um": 0.7, "affine_zyx_um": chromatic},
                },
            }
        )
    if use_flow:
        datastore.save_local_sofima_flow_field(
            flow,
            tile=0,
            round=1,
            map_stride_zyx_px=(1, 1, 1),
            map_box_start_xyz_px=(0, 0, 0),
            map_box_size_xyz_px=shape[::-1],
            reference_shape_zyx_px=shape,
            moving_shape_zyx_px=shape,
            sofima_status="ok",
        )
    datastore.save_local_stage_position_zyx_um(
        [10, 20, 30], np.diag([1, -1, 1, 1]), tile=0, round=0
    )
    global_affine = np.array([[1, 0, 0, 1], [0, 0, -1, 2], [0, 1, 0, 3], [0, 0, 0, 1]])
    datastore.save_global_coord_xforms_um(
        global_affine, [10, 20, 30], [0.5, 0.25, 0.25], tile=0
    )
    datastore = istDatastore(datastore.datastore_path)
    decoder = istDecode(
        datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        decoder=decoder_method,
    )
    if decoder_method == "cosid":
        datastore.save_decode_normalization_vectors(
            None, "cosid", np.ones(6), np.ones(6)
        )
    image_data, _, _, _, decoded_image = decoder.decode_one_tile(
        tile_idx=0,
        gpu_id=0,
        return_results=True,
        minimum_pixels=8,
        **_synthetic_decode_options(decoder_method),
    )
    np.testing.assert_array_equal(image_data, reference)
    expected_labels = np.full(shape, -1, dtype=np.int16)
    expected_labels[2:4, 3:5, 12:14] = 0
    expected_labels[4:6, 7:9, 20:22] = 1
    np.testing.assert_array_equal(decoded_image, expected_labels)

    spots = decoder.decoded_barcodes.sort_values("gene_id")
    assert spots["gene_id"].tolist() == ["A", "B"]
    np.testing.assert_array_equal(
        spots[["z", "y", "x"]], [[2.5, 3.5, 12.5], [4.5, 7.5, 20.5]]
    )
    # Native calibration, stage origin, camera reflection, then global rotation
    # and translation. Exported coordinates are rounded to 0.01 micrometer.
    np.testing.assert_allclose(
        spots[["global_z", "global_y", "global_x"]],
        [[12.25, -31.12, -17.88], [13.25, -33.12, -18.88]],
        rtol=0,
        atol=1e-10,
    )

    if not (use_flow and use_chromatic):
        return

    # Use the same transformed acquisition to exercise projection, ROI export,
    # named-run decoding and cell assignment through the actual library APIs.
    from roifile import roiwrite

    from ist3d.cli.segment_fiducial import run_cellpose
    from ist3d.utils.cellpose_rois import extract_pixel_rois

    fiducial = (reference.max(axis=0) * 60000).astype(np.uint16)
    datastore.save_local_corrected_image(fiducial, tile=0, round=0)
    preprocessor.fuse_global_registered(create_max_proj_tiff=False)
    projection, _, projection_origin, projection_spacing = (
        datastore.load_global_fiducial_projection(return_future=False)
    )
    # Known independent world location of gene A from the camera/stage/global
    # transform above. Its neighbor B is outside this labelled region.
    center = np.rint(
        (np.array([-31.12, -17.88]) - projection_origin[1:]) / projection_spacing[1:]
    ).astype(int)
    labels = np.zeros(projection.shape, dtype=np.uint16)
    y, x = center
    labels[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3] = 1
    assert projection[y, x] > 0
    datastore.save_global_cellpose_segmentation_image(labels)
    pixel_roi_path = datastore.cellpose_pixel_rois_path
    pixel_roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(pixel_roi_path, extract_pixel_rois(labels, np.array([1]), workers=1))
    run_cellpose(
        datastore.datastore_path, outlines_only=True, roi_multiprocessing=False
    )

    if decoder_method == "iterative":
        kinds = ("global", "iterative")
        vectors = (np.full(6, 100.0), np.zeros(6))
        metadata = {"normalization_features": "cells"}
    else:
        kinds = ("cosid",)
        vectors = (np.ones(6), np.ones(6))
        metadata = {"source": "synthetic intensities"}
    for kind in kinds:
        datastore.save_decode_normalization_vectors(
            "coordinate_check", kind, *vectors, metadata=metadata
        )

    named_decoder = istDecode(
        datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        decode_run_key="coordinate_check",
        normalization_features="all" if decoder_method == "iterative" else None,
        decoder=decoder_method,
    )
    named_decoder.decode_all_tiles(
        assign_to_cells=True,
        minimum_pixels=8,
        **_synthetic_decode_options(decoder_method),
    )
    reopened = istDatastore(datastore.datastore_path)
    local = reopened.load_local_decoded_spots(0, decode_run_key="coordinate_check")
    filtered = reopened.load_global_filtered_decoded_spots(
        decode_run_key="coordinate_check"
    ).sort_values("gene_id")
    assert local["gene_id"].tolist() == ["A", "B"]
    assert filtered["gene_id"].tolist() == ["A", "B"]
    assert filtered["cell_id"].tolist() == [1, 0]
    assert reopened.load_local_decoded_spots(0) is None
    for kind in kinds:
        first, second, stored = reopened.load_decode_normalization_vectors(
            "coordinate_check", kind
        )
        np.testing.assert_array_equal(first, vectors[0])
        np.testing.assert_array_equal(second, vectors[1])
        assert stored == metadata


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("decoder_method", ["iterative", "cosid"])
@pytest.mark.parametrize("image_datastore", ["with_blank"], indirect=True)
def test_blank_fraction_uses_collapsed_transcript_population(
    decoder_method, image_datastore
):
    """Calculate blank statistics after both duplicate-removal steps.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-tile acquisition populated with local transcript tables.
    decoder_method : str
        Decoder selection: iterative or cosid.
    """
    datastore = image_datastore
    datastore.microscope_type = "2D"
    datastore.voxel_size_zyx_um = [1.0, 0.1, 0.1]
    table = pd.DataFrame(
        [
            ("A", 0, 0.0, 0.0, 0.1, 2.0, 12),
            ("A", 0, 1.0, 0.1, 0.2, 2.0, 12),
            ("A", 1, 0.0, 0.05, 0.05, 2.0, 12),
            ("Blank1", 0, 0.0, 10.0, 0.4, 0.8, 3),
            ("Blank1", 0, 1.0, 10.1, 0.45, 0.8, 3),
            ("Blank1", 1, 0.0, 10.05, 0.35, 0.8, 3),
        ],
        columns=[
            "gene_id",
            "tile_idx",
            "global_z",
            "global_x",
            "distance_min",
            "magnitude_mean",
            "area",
        ],
    )
    table["global_y"] = 0.0
    for tile in range(2):
        datastore.save_local_decoded_spots(table.loc[table.tile_idx == tile], tile)
    decoder = istDecode(datastore, merfish_bits=6, verbose=0, decoder=decoder_method)
    decoder.optimize_filtering(assign_to_cells=False)
    diagnostics = decoder._blank_fraction_filter_results
    assert diagnostics["all_histogram"].sum() == 2
    assert diagnostics["blank_histogram"].sum() == 1
    assert diagnostics["achieved_gross_misid_rate"] <= 0.05
    filtered = datastore.load_global_filtered_decoded_spots()
    assert filtered.gene_id.tolist() == ["A"]
    assert filtered.tile_idx.tolist() == [1]


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize(
    "options,message",
    [
        ({"decoder": "unknown"}, "decoder must"),
        ({"merfish_bits": 0}, "available readout"),
        ({"merfish_bits": 7}, "available readout"),
        ({"ufish_threshold": np.nan}, "ufish_threshold"),
        ({"decode_mode": "volume"}, "decode_mode"),
        ({"normalization_features": "nuclei"}, "normalization_features"),
        ({"cosine_config": CosineOptimizationConfig()}, "cosine_config"),
        ({"decoder": "cosid", "normalization_features": "cells"}, "native training"),
        ({"decoder": "cosid", "merfish_bits": 3}, "weight-four"),
    ],
)
def test_decoder_configuration(image_datastore, options, message):
    """Reject unsupported acquisition and training settings.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition containing two six-bit targets.
    options : dict
        Decoder configuration incompatible with the acquisition or method.
    message : str
        Input constraint to report.
    """
    with pytest.raises(ValueError, match=message):
        istDecode(image_datastore, **{"merfish_bits": 6, **options})


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_cosine_codebook_and_calibration(image_datastore):
    """Require binary codewords and compatible positive calibration vectors.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with six readouts and no initial calibration.
    """
    ds = image_datastore
    decoder = istDecode(ds, merfish_bits=6, decoder="cosid")
    assert decoder.decoder == "cosid"
    assert decoder.decoded_barcodes.empty and decoder.decoded_image.size == 0
    with pytest.raises(ValueError, match="Fit cosine"):
        decoder.decode_all_tiles()
    ds.save_decode_normalization_vectors(None, "cosid", np.zeros(6), np.ones(6))
    with pytest.raises(ValueError, match="positive"):
        decoder.decode_all_tiles()
    ds.save_decode_normalization_vectors(
        None, "cosid", np.ones(6), np.ones(6), metadata={"ufish_threshold": 0.4}
    )
    with pytest.raises(ValueError, match="U-FISH"):
        decoder.decode_all_tiles()
    book = ds.codebook.copy()
    book.iloc[0, 1] = 2
    ds.codebook = book
    with pytest.raises(ValueError, match="binary"):
        istDecode(ds, merfish_bits=6, decoder="cosid")


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_method_specific_thresholds(image_datastore):
    """Reject thresholds that would be ignored or misapplied.

    Parameters
    ----------
    image_datastore : istDatastore
        Six-bit acquisition for both decoders.
    """
    iterative = istDecode(image_datastore, merfish_bits=6)
    with pytest.raises(ValueError, match="fixed"):
        iterative.decode_all_tiles(distance_threshold=0.3)
    with pytest.raises(ValueError, match="lower and upper"):
        iterative.decode_all_tiles(magnitude_threshold=1)
    cosid = istDecode(image_datastore, merfish_bits=6, decoder="cosid")
    with pytest.raises(ValueError, match="scalar"):
        cosid.decode_all_tiles(magnitude_threshold=(1, 2))
    with pytest.raises(ValueError, match="iterative"):
        cosid.decode_all_tiles(normalization_method="global")
    with pytest.raises(ValueError, match="cosine_config"):
        cosid.optimize_normalization_by_decoding(minimum_pixels=2)
    with pytest.raises(RuntimeError, match="GPU"):
        istDecode(image_datastore, merfish_bits=6, num_gpus=0).decode_all_tiles()


@pytest.mark.unit
@pytest.mark.parametrize(
    "options,message",
    [
        ({"histogram_quantile": 1.0}, "histogram_quantile"),
        ({"min_area": 8, "max_area": 7}, "areas"),
        ({"max_pixels_per_plane": 0}, "max_pixels"),
        ({"penalty_entropy": -0.5}, "penalties"),
        ({"random_seed": -1}, "random_seed"),
        ({"distance_threshold": 2.1}, "distance"),
        ({"magnitude_threshold": np.inf}, "magnitude"),
    ],
)
def test_cosine_training_limits(options, message):
    """Enforce finite thresholds and valid sampling limits.

    Parameters
    ----------
    options : dict
        Unsupported parameter values for the cosine optimizer.
    message : str
        Training limit to report.
    """
    with pytest.raises(ValueError, match=message):
        CosineOptimizationConfig(**options)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["one_tile_with_blank"], indirect=True)
def test_blank_fraction_histogram_support(image_datastore):
    """Count widely separated areas and nearly equal distances, including edge bins.

    Parameters
    ----------
    image_datastore : istDatastore
        Field with a coding and a blank codeword.
    """
    decoder = istDecode(image_datastore, merfish_bits=6)
    calls = pd.DataFrame(
        {
            "gene_id": ["A", "A", "Blank1"],
            "area": [5, 35, 105],
            "magnitude_mean": [1.0, 1.25, 1.5],
            "distance_min": [0.1, 0.1, 0.10000001],
        }
    )
    decoder._df_barcodes_loaded = calls
    decoder._filter_all_barcodes_blank_fraction()
    fit = decoder._blank_fraction_filter_results
    assert fit["all_histogram"].sum() == 3
    assert fit["blank_histogram"].sum() == 1
    np.testing.assert_allclose(fit["voxel_number_bins"][[0, -1]], [4.5, 105.5])
    assert decoder._df_filtered_barcodes.area.tolist() == [5, 35]
    with pytest.raises(ValueError, match="two finite"):
        decoder._filter_all_barcodes_blank_fraction(intensity_bins=[1, np.inf])
    decoder._filter_all_barcodes_blank_fraction(intensity_bins=[2, 4])
    assert decoder._df_filtered_barcodes.empty


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["one_tile_with_blank"], indirect=True)
def test_filter_requires_measured_features(image_datastore):
    """Keep valid coding calls when a field contains no measured blanks.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with a coding target and one blank.
    """
    decoder = istDecode(image_datastore, merfish_bits=6)
    calls = pd.DataFrame(
        {"gene_id": ["A", "Blank1"], "area": [7, 7], "distance_min": [0.1, np.nan]}
    )
    decoder._df_barcodes_loaded = calls
    with pytest.raises(ValueError, match="magnitude_mean"):
        decoder._filter_all_barcodes_blank_fraction()
    calls["magnitude_mean"] = np.nan
    decoder._filter_all_barcodes_blank_fraction()
    assert decoder._df_filtered_barcodes.empty
    calls["magnitude_mean"] = 1.2
    decoder._filter_all_barcodes_blank_fraction()
    assert decoder._df_filtered_barcodes.gene_id.tolist() == ["A"]


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_refilter_sparse_acquisition(image_datastore):
    """Distinguish missing or incomplete measurements from an empty tile.

    Parameters
    ----------
    image_datastore : istDatastore
        Two fields with only one measured transcript.
    """
    from roifile import roiwrite

    ds = image_datastore
    decoder = istDecode(ds, merfish_bits=6)
    ds.save_local_decoded_spots(pd.DataFrame(), tile=0)
    with pytest.raises(FileNotFoundError, match="tile0001"):
        decoder.optimize_filtering()
    ds.save_local_decoded_spots(pd.DataFrame({"gene_id": ["A"]}), tile=1)
    with pytest.raises(ValueError, match="features"):
        decoder.optimize_filtering()
    ds.cellpose_global_rois_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(ds.cellpose_global_rois_path, [], mode="w")
    ds.save_local_decoded_spots(pd.DataFrame(), tile=1)
    decoder.optimize_filtering()
    assert ds.load_global_filtered_decoded_spots().empty
    ds.save_local_decoded_spots(
        pd.DataFrame(
            {
                "gene_id": ["A"],
                "area": [7],
                "distance_min": [0.1],
                "magnitude_mean": [1.25],
            }
        ),
        tile=1,
    )
    decoder.optimize_filtering()
    assert ds.load_global_filtered_decoded_spots().cell_id.tolist() == [0]


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_optimization_and_sampling_requirements(image_datastore):
    """Report missing compute resources and unsupported sampling choices.

    Parameters
    ----------
    image_datastore : istDatastore
        Single field with six registered readout slots.
    """
    ds = image_datastore
    iterative = istDecode(ds, merfish_bits=6)
    with pytest.raises(ValueError, match="normalization tile count"):
        iterative.optimize_normalization_by_decoding(n_random_tiles=0)
    with pytest.raises(ValueError, match="normalization_method"):
        iterative.decode_one_tile(normalization_method="invalid")
    with pytest.raises(ValueError, match="three values"):
        iterative.decode_one_tile(normalization_method="global", lowpass_sigma=(1, 1))
    with pytest.raises(RuntimeError, match="GPUs"):
        istDecode(ds, merfish_bits=6, num_gpus=0).optimize_normalization_by_decoding()
    with pytest.raises(ValueError, match="iteration"):
        istDecode(
            ds, merfish_bits=6, decoder="cosid"
        ).optimize_normalization_by_decoding(n_iterations=0)
