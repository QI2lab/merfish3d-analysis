import numpy as np
import pandas as pd
import pytest

from merfish3danalysis.PixelDecoder import PixelDecoder


@pytest.fixture
def cuda():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("requires CUDA")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("requires CUDA")
    return cp


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("minimum", [0.75, 1.0])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_cosine_pixel_decoding_uses_distance_and_minimum_magnitude(
    cuda, image_datastore, minimum, resident
):
    """Check direction and magnitude independently on known traces.

    Parameters
    ----------
    cuda : module
        CuPy module with CUDA available.
    image_datastore : qi2labDataStore
        Acquisition containing a six-bit codebook.
    minimum : float
        Inclusive minimum normalized magnitude.
    resident : bool
        Keep the input and decoding intermediates on the GPU.
    """
    image_datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1, 0, 0], ["B", 1, 1, 0, 0, 1, 1], ["C", 0, 0, 1, 1, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
    decoder = PixelDecoder(image_datastore, merfish_bits=6, verbose=0)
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
    image_datastore.save_decode_normalization_vectors(None, histogram, cosine)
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
    image_datastore, second_gene, second_tile, second_xyz, scores, expected
):
    decoder = PixelDecoder(image_datastore, merfish_bits=4, num_gpus=0, verbose=0)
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
    decoder = PixelDecoder(image_datastore, merfish_bits=4, num_gpus=0, verbose=0)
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
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
@pytest.mark.parametrize(
    ("radius_xy", "radius_z", "collapse"),
    [(None, None, True), (0.081, None, False), (None, 1.0, False)],
)
def test_default_duplicate_radius_allows_lateral_drift_between_planes(
    cuda, image_datastore, radius_xy, radius_z, collapse
):
    """Collapse shifted copies while preserving distinct transcript identities.

    Parameters
    ----------
    cuda : module
        CuPy module after verifying CUDA availability.
    image_datastore : qi2labDataStore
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
    datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1, 0, 0], ["B", 1, 1, 0, 0, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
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
    decoder = PixelDecoder(datastore, merfish_bits=6, num_gpus=0, verbose=0)
    decoder._load_all_barcodes()
    decoder._remove_duplicates_within_tile(radius_xy=radius_xy, radius_z=radius_z)
    retained = decoder._df_barcodes_loaded
    assert sorted(retained.detection) == list(range(1 if collapse else 0, 12))


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_decode_and_refilter_collapse_shifted_adjacent_plane_copies(
    cuda, image_datastore
):
    """Use the same duplicate defaults in worker decoding and re-filtering.

    Parameters
    ----------
    cuda : module
        CuPy module after verifying CUDA availability.
    image_datastore : qi2labDataStore
        Single-tile acquisition populated with six synthetic readout bits.
    """
    datastore = image_datastore
    spacing = [1.5, 0.081, 0.081]
    datastore.voxel_size_zyx_um = spacing
    datastore.microscope_type = "2D"
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], dtype=np.float32)
    datastore.codebook = pd.DataFrame(
        {"gene_id": ["A", "B"], **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)}}
    )
    shape = (2, 20, 20)
    readouts = np.zeros((6, *shape), dtype=np.float32)
    readouts[:, 0, 3:5, 3:5] = codebook[0, :, None, None] * 0.75
    readouts[:, 1, 3:5, 5:7] = codebook[0, :, None, None] * 0.75
    # Distinct same-plane A and laterally separated B detections remain.
    readouts[:, 0, 14:16, 14:16] = codebook[0, :, None, None] * 0.75
    readouts[:, 0, 10:12, 3:5] = codebook[1, :, None, None] * 0.75
    readouts[:, 1, 10:12, 7:9] = codebook[1, :, None, None] * 0.75
    datastore.save_local_corrected_image(readouts.max(axis=0), tile=0, round=0)
    for bit, image in enumerate(readouts):
        datastore.save_local_round_linker(1, tile=0, bit=bit)
        datastore.save_local_corrected_image(image, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(
            np.ones(shape, dtype=np.float32), tile=0, bit=bit
        )
    datastore.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=0)
    datastore.save_global_coord_xforms_um(np.eye(4), np.zeros(3), spacing, tile=0)
    run = "duplicate_radius"
    decoder = PixelDecoder(
        datastore, merfish_bits=6, num_gpus=1, verbose=0, decode_run_key=run
    )
    datastore.save_decode_normalization_vectors(run, np.ones(6), np.ones(6))
    decoder.decode_all_tiles(
        assign_to_cells=False,
        magnitude_threshold=1.0,
        minimum_pixels=4,
        filter_method="lr",
    )
    local = datastore.load_local_decoded_spots(0, decode_run_key=run)
    filtered = datastore.load_global_filtered_decoded_spots(decode_run_key=run)
    assert len(local) == 5
    assert len(filtered) == 4
    assert filtered.groupby("gene_id").size().to_dict() == {"A": 2, "B": 2}
    assert sorted(filtered.loc[filtered.gene_id == "A", "global_z"]) == [0.0, 0.0]
    assert sorted(filtered.loc[filtered.gene_id == "B", "global_z"]) == [0.0, 1.5]

    decoder.optimize_filtering(
        assign_to_cells=False, duplicate_radius_xy=0.081, filter_method="lr"
    )
    assert len(datastore.load_global_filtered_decoded_spots(decode_run_key=run)) == 5
    decoder.optimize_filtering(assign_to_cells=False, filter_method="lr")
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
def test_decode_and_extract_generated_transcripts_with_physical_coordinates(
    cuda, image_datastore, is_3d, empty
):
    image_datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1, 0, 0], ["B", 1, 1, 0, 0, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
    decoder = PixelDecoder(
        image_datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d" if is_3d else "2d",
        z_range=[2, 5],
    )
    decoder._image_data = np.zeros((6, 3, 8, 10), dtype=np.float32)
    if not empty:
        decoder._image_data[:, :2, 1:3, 2:4] = (
            decoder._codebook_matrix[0, :, None, None, None] * 0.75
        )
        decoder._image_data[:, 2:, 5:7, 6:8] = (
            decoder._codebook_matrix[1, :, None, None, None] * 0.5
        )
    image_datastore.save_decode_normalization_vectors(None, np.ones(6), np.ones(6))
    decoder._load_cosine_normalization_vectors()
    decoder._tile_idx = 0
    decoder._spacing = np.array([0.5, 0.2, 0.4])
    decoder._origin = np.array([10, 20, 30])
    decoder._camera_to_stage_affine = np.diag([1, -1, 1, 1])
    decoder._affine = np.eye(4)
    decoder._affine[:3, 3] = [1, 2, -3]

    decoder._decode_pixels(magnitude_threshold=1.0)
    decoder._extract_barcodes(minimum_pixels=4)

    observed = decoder.decoded_barcodes.sort_values(["gene_id", "z"])
    if empty:
        assert observed.empty
        return
    assert observed["gene_id"].tolist() == (["A", "B"] if is_3d else ["A", "A", "B"])
    np.testing.assert_array_equal(observed["area"], [8, 4] if is_3d else [4, 4, 4])
    np.testing.assert_array_equal(
        observed[["z", "y", "x"]],
        [[2.5, 1.5, 2.5], [4, 5.5, 6.5]]
        if is_3d
        else [[2, 1.5, 2.5], [3, 1.5, 2.5], [4, 5.5, 6.5]],
    )
    # Centroids include the two cropped source planes before applying spacing.
    expected = (
        [[12.25, -18.3, 28], [13, -19.1, 29.6]]
        if is_3d
        else [[12, -18.3, 28], [12.5, -18.3, 28], [13, -19.1, 29.6]]
    )
    np.testing.assert_allclose(
        observed[["global_z", "global_y", "global_x"]], expected, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        observed["signal_mean"], [0.75, 0.5] if is_3d else [0.75, 0.75, 0.5]
    )
    np.testing.assert_array_equal(observed["bkd_mean"], 0)
    np.testing.assert_allclose(observed["distance_min"], 0, atol=1e-7)
    # Uniform cuboids have variance 1/4 in each two-pixel dimension.
    inertia = observed[[f"inertia_tensor_eigvals-{i}" for i in range(3)]]
    expected_inertia = (
        [[0.5, 0.5, 0.5], [0.5, 0.25, 0.25]] if is_3d else [[0.5, 0.25, 0.25]] * 3
    )
    np.testing.assert_allclose(inertia, expected_inertia, atol=1e-12)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("stored_global", [False, True])
def test_load_bit_data_masks_then_warps_then_crops_generated_readouts(
    cuda, image_datastore, stored_global
):
    decoder = PixelDecoder(
        image_datastore,
        merfish_bits=4,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        z_range=[1, 4],
        decode_run_key="current",
    )
    decoder._tile_idx = 0
    native = np.arange(6 * 8 * 12, dtype=np.float32).reshape(6, 8, 12)
    prediction = np.broadcast_to(
        np.arange(8, dtype=np.float32)[None, :, None] * 0.05, native.shape
    )
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.5, 0.25, 0.25]
    for bit, image in enumerate((native, native * 2, native, native * 2)):
        datastore.save_local_corrected_image(image, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(prediction, tile=0, bit=bit)
        datastore.save_local_round_linker(2, tile=0, bit=bit)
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
    expected[:, :, :9] = np.where(prediction > 0.05, native, 0)[2:5, ::-1, 3:]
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
@pytest.mark.parametrize("image_datastore", ["six_bits"], indirect=True)
def test_unit_codebook_excludes_single_bit_targets(image_datastore):
    """Normalize HW4 codewords and retain the MERFISH codebook.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Initialized six-bit datastore for two Hamming-distance-four codewords.
    """
    image_datastore.codebook = pd.DataFrame(
        [
            ["A", 1, 1, 1, 1, 0, 0],
            ["Blank1", 1, 1, 0, 0, 1, 1],
            ["single", 1, 0, 0, 0, 0, 0],
        ],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4", "bit5", "bit6"],
    )
    genes, matrix = image_datastore.load_codebook_parsed()
    assert genes == ["A", "Blank1", "single"]
    np.testing.assert_array_equal(
        matrix, [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1], [1, 0, 0, 0, 0, 0]]
    )
    decoder = PixelDecoder(image_datastore, merfish_bits=6, num_gpus=0, verbose=0)

    assert decoder._gene_ids == ["A", "Blank1"]
    assert decoder._blank_count == 1
    np.testing.assert_allclose(
        decoder._normalize_codebook(), decoder._codebook_matrix / 2
    )
    np.testing.assert_array_equal(
        decoder._codebook_matrix, [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]]
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "threshold, expected", [(-1, 2 / 3), (0.5, 0.5), (0.9, np.inf)]
)
def test_lr_fdr_uses_retained_counts_and_codebook_blank_fraction(threshold, expected):
    spots = pd.DataFrame(
        {
            "gene_id": ["A", "B", "A", "Blank1", "bLaNk2"],
            "predicted_probability": [0.9, 0.8, 0.5, 0.7, 0.5],
        }
    )
    # Two coding and two blank codewords. At threshold 0.5 (strict >),
    # retained counts are two coding and one blank: (1/2)/(2/2) = 1/2.
    observed = PixelDecoder._calculate_lr_fdr(
        spots, threshold=threshold, blank_count=2, barcode_count=4
    )
    assert observed == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "target, expected_ids", [(0.1, [0, 1]), (0.5, [0, 1, 2, 3]), (2.0, list(range(5)))]
)
def test_blank_fraction_histogram_includes_upper_edges_and_matches_known_counts(
    cuda, image_datastore, target, expected_ids
):
    image_datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1], ["Blank1", 1, 1, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4"],
    )
    decoder = PixelDecoder(image_datastore, merfish_bits=4, num_gpus=1, verbose=0)
    decoder._df_barcodes_loaded = pd.DataFrame(
        {
            "detection": range(5),
            "gene_id": ["A", "A", "A", "Blank1", "Blank1"],
            "magnitude_mean": [0.5, 0.5, 1.5, 1.5, 2.0],
            "area": [4, 4, 4, 4, 4],
            "distance_min": [0.1] * 5,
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


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("use_flow", [False, True])
@pytest.mark.parametrize("use_chromatic", [False, True])
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_bits_decode_in_round_one_before_world_mapping(
    cuda, image_datastore, use_flow, use_chromatic
):
    from merfish3danalysis.qi2labDataStore import qi2labDataStore

    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.5, 0.25, 0.25]
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], dtype=np.float32)
    datastore.codebook = pd.DataFrame(
        {"gene_id": ["A", "B"], **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)}}
    )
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
        if bit == 0:
            native[:] = reference[bit]
        else:
            # Derive native sample locations directly in pixels. The local
            # translation is (+1,+1,-2). The inverse chromatic shear acts on
            # translated Y, after the row-dependent flow displacement.
            for z, y, x in np.argwhere(reference[bit] > 0):
                native_x = x + int(use_flow and y >= 6) - 2
                if use_chromatic and bit >= 3:
                    native_x -= y + 2
                native[z + 1, y + 1, native_x] = reference[bit, z, y, x]
        datastore.save_local_round_linker(1 if bit == 0 else 2, tile=0, bit=bit)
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
            reference_round=0,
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
    datastore = qi2labDataStore(datastore.datastore_path)
    decoder = PixelDecoder(
        datastore, merfish_bits=6, num_gpus=1, verbose=0, decode_mode="3d"
    )
    datastore.save_decode_normalization_vectors(None, np.ones(6), np.ones(6))
    image_data, _, _, _, decoded_image = decoder.decode_one_tile(
        tile_idx=0,
        gpu_id=0,
        return_results=True,
        magnitude_threshold=1.0,
        minimum_pixels=8,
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

    from merfish3danalysis.cli.qi2lab_microscopes.segment_fiducial import run_cellpose
    from merfish3danalysis.DataRegistration import (
        DataRegistration,
        GlobalRegistrationConfig,
    )
    from merfish3danalysis.utils.cellpose_rois import extract_pixel_rois

    fiducial = (reference.max(axis=0) * 60000).astype(np.uint16)
    datastore.save_local_corrected_image(fiducial, tile=0, round=0)
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )
    registration.fuse_global_registered(create_max_proj_tiff=False)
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
    datastore.save_global_cellpose_segmentation_image(
        labels,
        downsampling=(projection_spacing / datastore.voxel_size_zyx_um).tolist(),
    )
    pixel_roi_path = datastore.cellpose_pixel_rois_path()
    pixel_roi_path.parent.mkdir(parents=True, exist_ok=True)
    roiwrite(pixel_roi_path, extract_pixel_rois(labels, np.array([1]), workers=1))
    run_cellpose(
        datastore.datastore_path, outlines_only=True, roi_multiprocessing=False
    )

    datastore.save_decode_normalization_vectors(
        "coordinate_check",
        np.ones(6),
        np.ones(6),
        metadata={"source": "synthetic intensities"},
    )

    named_decoder = PixelDecoder(
        datastore,
        merfish_bits=6,
        num_gpus=1,
        verbose=0,
        decode_mode="3d",
        decode_run_key="coordinate_check",
    )
    named_decoder.decode_all_tiles(
        assign_to_cells=True,
        magnitude_threshold=1.0,
        minimum_pixels=8,
        filter_method="lr",
    )
    reopened = qi2labDataStore(datastore.datastore_path)
    local = reopened.load_local_decoded_spots(0, decode_run_key="coordinate_check")
    filtered = reopened.load_global_filtered_decoded_spots(
        decode_run_key="coordinate_check"
    ).sort_values("gene_id")
    assert local["gene_id"].tolist() == ["A", "B"]
    assert filtered["gene_id"].tolist() == ["A", "B"]
    assert filtered["cell_id"].tolist() == [1, 0]
    assert reopened.load_local_decoded_spots(0) is None
    histogram, cosine = reopened.load_decode_normalization_vectors("coordinate_check")
    np.testing.assert_array_equal(histogram, np.ones(6))
    np.testing.assert_array_equal(cosine, np.ones(6))


@pytest.mark.integration
@pytest.mark.gpu
def test_blank_fraction_uses_collapsed_transcript_population(image_datastore):
    """Calculate blank statistics after both duplicate-removal steps.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Two-tile acquisition populated with local transcript tables.
    """
    datastore = image_datastore
    datastore.microscope_type = "2D"
    datastore.voxel_size_zyx_um = [1.0, 0.1, 0.1]
    datastore.codebook = pd.DataFrame(
        [["A", 1, 1, 1, 1], ["Blank1", 1, 1, 1, 1]],
        columns=["gene_id", "bit1", "bit2", "bit3", "bit4"],
    )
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
    decoder = PixelDecoder(datastore, merfish_bits=4, verbose=0)
    decoder.optimize_filtering(assign_to_cells=False)
    diagnostics = decoder._blank_fraction_filter_results
    assert diagnostics["all_histogram"].sum() == 2
    assert diagnostics["blank_histogram"].sum() == 1
    assert diagnostics["achieved_gross_misid_rate"] <= 0.05
    filtered = datastore.load_global_filtered_decoded_spots()
    assert filtered.gene_id.tolist() == ["A"]
    assert filtered.tile_idx.tolist() == [1]
