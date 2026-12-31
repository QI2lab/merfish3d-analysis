import numpy as np
import pandas as pd
import pytest

from ist3d.preprocess import (
    GlobalRegistrationConfig,
    istPreprocess,
    readout_spots,
)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
@pytest.mark.parametrize(
    "selection, channel, depth",
    [
        pytest.param({"round": 0}, 0, 5, id="fiducial"),
        pytest.param({"round": 0}, 0, 1, id="independent-planes"),
        pytest.param({"bit": 2}, 2, 5, id="barcode"),
        pytest.param({"round": 2, "channel": 1}, 1, 5, id="stain"),
    ],
)
def test_deconvolution_uses_the_acquired_channel_psf(
    cuda, image_datastore, selection, channel, depth
):
    """Recover a point source using the channel's optical calibration.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Three-channel acquisition with dedicated stains.
    selection : dict of str to int
        Zero-based datastore indices of the native image.
    channel : int
        Optical channel recording the point source.
    depth : int
        Axial PSF size in pixels. One plane uses independent XY deconvolution.
    """
    from scipy.ndimage import convolve

    z, y, x = np.indices((depth, 5, 5))
    radius = ((z - depth // 2) / 0.8) ** 2 + (y - 2) ** 2 + ((x - 2) / 1.2) ** 2
    # Keep the measured point source fixed and scale the other PSFs by wavelength.
    wavelengths = np.array([0.52, 0.67, 0.58])
    kernels = [np.exp(-0.5 * radius / w**2) for w in wavelengths / wavelengths[channel]]
    image_datastore.voxel_size_zyx_um = [1.5 if depth == 1 else 0.315, 0.081, 0.081]
    image_datastore.channel_psfs = [k / k.sum() for k in kernels]
    psf = image_datastore.channel_psfs[channel]
    truth = np.zeros((9, 21, 25), dtype=np.float32)
    center = (4, 10, 12)
    truth[center] = 10000
    if depth == 1:
        truth[5, 6, 8] = 3000
    native = np.rint(convolve(truth, psf, mode="constant")).astype(np.uint16)

    image_datastore.save_local_corrected_image(native, 0, psf_idx=channel, **selection)
    processor = istPreprocess(image_datastore, decon_readout=True, verbose=0)
    processor.tile_id = 0
    recovered = processor._load_image(**selection)

    np.testing.assert_array_equal(
        image_datastore.load_local_deconvolved_image(
            0, return_future=False, **selection
        ),
        recovered,
    )
    np.testing.assert_array_equal(
        image_datastore.load_local_corrected_image(0, return_future=False, **selection),
        native,
    )
    if depth == 1:
        assert not recovered[3].any() and not recovered[6].any()
    assert np.unravel_index(np.argmax(recovered), recovered.shape) == center
    assert recovered[center] > 1.5 * native[center]
    assert recovered.sum() == pytest.approx(truth.sum(), rel=0.05)
    assert np.abs(recovered.astype(float) - truth).sum() < np.abs(native - truth).sum()
    # The recovered photons must still explain the acquired image through the
    # independently specified forward optical model (5% relative L1 residual).
    forward = convolve(recovered.astype(float), psf, mode="constant")
    assert np.abs(forward - native).sum() / native.sum() < 0.05


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
def test_deconvolution_retains_the_crop_that_fits_gpu_memory(cuda, image_datastore):
    """Preserve a point source when the full FFT workspace exceeds the GPU budget.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Acquisition with a calibrated fiducial channel.
    """
    from ist3d.utils.psf import generate_qi2lab_psf

    store = image_datastore
    psf = generate_qi2lab_psf(
        z_depth=9,
        voxel_size_zyx_um=tuple(store.voxel_size_zyx_um),
        emission_wavelength_um=0.52,
    )
    store.channel_psfs = [psf]
    image = np.pad(
        np.rint(50000 * psf).astype(np.uint16), ((0, 0), (230, 230), (230, 230))
    )
    store.save_local_corrected_image(image, 0, round=0)
    processor = istPreprocess(store, verbose=0)
    processor.tile_id = 0
    pool = cuda.cuda.MemoryPool()
    pool.set_limit(size=128 * 1024**2)
    with cuda.cuda.using_allocator(pool.malloc):
        recovered = processor._load_image(round=0)

    assert processor.crop_yx_decon < image.shape[-1]
    assert np.unravel_index(recovered.argmax(), recovered.shape) == (4, 255, 255)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
def test_readout_predictions_follow_the_selected_source(cuda, single_round_acquisition):
    """Refresh U-FISH when the native source changes and reuse matching results.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    single_round_acquisition : istDatastore
        Acquired fiducial and barcode images.
    """
    from ufish.api import UFish

    store = single_round_acquisition
    processor = istPreprocess(
        store, decon_fiducial=False, decon_readout=True, verbose=0
    )
    processor.register_one_tile(store.tile_ids[0])
    assert not store.datastore_state["LocalRegistered"]
    np.testing.assert_array_equal(
        store.load_local_round_transform_zyx_um(0, 0), np.eye(4)
    )
    model = UFish(device="cuda").load_weights()
    corrected = store.load_local_corrected_image(0, bit=0, return_future=False)
    decon = store.load_local_deconvolved_image(0, bit=0, return_future=False)
    assert not np.array_equal(decon, corrected)
    for use_decon, expected in ((False, corrected), (True, decon)):
        processor.decon_readout = use_decon
        processor.apply_registration_to_one_tile(0)
        image, prediction = store.load_local_decode_images(0, 0, return_future=False)
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(
            store.load_local_fusion_image(0, bit=0)[:], expected
        )
        spots, scores = model.predict(
            expected, axes="zyx", blend_3d=False, batch_size=1
        )
        np.testing.assert_allclose(prediction, scores, atol=1e-5)
        measured = store.load_local_feature_predictor_spots(0, 0)
        np.testing.assert_array_equal(measured[["z", "y", "x"]], spots)

    path = store.local_feature_predictor_spots_path(0, 0)
    saved = path.stat().st_mtime_ns
    processor.register_all_tiles()
    assert store.datastore_state["LocalRegistered"]
    assert path.stat().st_mtime_ns == saved
    processor.overwrite_outputs = True
    processor.register_all_tiles()
    assert path.stat().st_mtime_ns > saved


@pytest.fixture
def registration(image_datastore):
    """Create a registration object for the synthetic acquisition.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition to register.
    """
    return istPreprocess(
        datastore=image_datastore,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, 1, "tile0000", "tile0001"])
def test_tile_selection_uses_datastore_identifiers(registration, value):
    """Tile selection uses datastore identifiers.

    Parameters
    ----------
    registration : istPreprocess
        Registration of the synthetic acquisition.
    value : int or str
        Valid tile index or identifier.
    """
    registration.tile_id = value
    assert registration.tile_id == (
        registration.datastore.tile_ids[value] if isinstance(value, int) else value
    )


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("deformable", [False, True], ids=["affine", "sofima"])
def test_fiducial_only_saves_round_pulls_in_micrometers(
    cuda, image_datastore, deformable
):
    """Fit opposite shifts without predicting readout spots or fusing tiles.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Single-tile, three-round acquisition.
    deformable : bool
        Estimate residual flow after the rigid shift.
    """
    from scipy.ndimage import gaussian_filter, shift

    fixed = np.zeros((31, 64, 64), dtype=np.float32)
    fixed[8, 18, 20] = 1
    fixed[16, 42, 35] = 2
    fixed[23, 30, 50] = 3
    fixed = np.rint(gaussian_filter(fixed, sigma=(1, 2, 2)) * 10000).astype(np.uint16)
    translations = [(0, 0, 0), (2, 3, -4), (-2, -3, 4)]
    store = image_datastore
    store.voxel_size_zyx_um = [0.315, 0.081, 0.081]
    for r, translation in enumerate(translations):
        image = shift(fixed, translation, order=0)
        store.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), 0, r)
        for c in range(len(store.channels_in_data)):
            store.save_local_corrected_image(image, 0, round=r, channel=c, psf_idx=c)
    store.datastore_state = {"Corrected": True}
    processor = istPreprocess(
        store,
        decon_fiducial=False,
        perform_deformable_registration=deformable,
        verbose=0,
    )
    processor.register_all_tiles(process_readouts=False)

    for r, translation in enumerate(translations):
        expected = np.eye(4)
        expected[:3, 3] = np.multiply(translation, store.voxel_size_zyx_um)
        np.testing.assert_allclose(
            store.load_local_round_transform_zyx_um(0, r), expected, atol=0.01
        )
    field = store.load_local_sofima_flow_field(tile=0, round=1, return_future=False)
    if deformable:
        flow, metadata = field
        # The known translations leave no residual displacement.
        np.testing.assert_allclose(flow, 0, atol=0.1)
        assert metadata["map_stride_zyx_px"] == [5, 16, 16]
        assert metadata["map_box_start_xyz_px"] == [16, 16, 5]
    else:
        assert field is None
    assert store.load_local_feature_predictor_image(0, 0) is None
    assert not store.datastore_state["LocalRegistered"]
    assert not store.datastore_state["GlobalRegistered"]
    assert not store.datastore_state["Fused"]


@pytest.mark.unit
def test_spot_roi_sums_clip_at_image_boundaries():
    """Check exact native ROI sums at the center and two volume corners."""

    z, y, x = np.indices((9, 9, 9))
    native = (100 * z + 10 * y + x + 1).astype(np.uint16)
    probabilities = np.full(native.shape, 0.25, dtype=np.float32)
    coords = [(4, 3, 5), (0, 0, 0), (8, 8, 8)]
    probabilities[tuple(zip(*coords, strict=True))] = 0.75
    spots = pd.DataFrame(coords, columns=["axis-0", "axis-1", "axis-2"])
    table = readout_spots(spots, native, probabilities, tile=2, bit=3)
    np.testing.assert_array_equal(table[["z", "y", "x"]], coords)
    np.testing.assert_array_equal(
        table[["tile_z_px", "tile_y_px", "tile_x_px"]], coords
    )
    np.testing.assert_array_equal(table["sum_decon_pixels"], [76300, 5832, 26208])
    np.testing.assert_array_equal(table["sum_prob_pixels"], [44.25, 9.5, 9.5])
    np.testing.assert_array_equal(table["tile_idx"], 2)
    np.testing.assert_array_equal(table["bit_idx"], 4)


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_single_tile_global_metadata_preserves_origin_without_baking_in_camera(
    registration,
):
    """Single tile global metadata preserves origin without baking in camera.

    Parameters
    ----------
    registration : istPreprocess
        Registration of the synthetic acquisition.
    """
    camera = np.diag([1, -1, 1, 1])
    registration.datastore.save_local_stage_position_zyx_um(
        [10, 20, 30], camera, tile=0, round=0
    )
    registration.datastore.save_local_corrected_image(
        np.ones((3, 10, 12), dtype=np.uint16), tile=0, round=0
    )
    registration.global_register(create_max_proj_tiff=False)
    affine, origin, _ = registration.datastore.load_global_coord_xforms_um(tile=0)
    np.testing.assert_array_equal(origin, [10, 20, 30])
    np.testing.assert_array_equal(affine, np.eye(4))
    assert registration.datastore.datastore_state["GlobalRegistered"]


@pytest.mark.integration
@pytest.mark.parametrize("axial_spacing", [0.315, 1.0, 1.5])
def test_global_registration_recovers_known_axial_and_lateral_tile_displacements(
    registration, axial_spacing
):
    """Global registration recovers known axial and lateral tile displacements.

    Parameters
    ----------
    registration : istPreprocess
        Registration of the synthetic acquisition.
    axial_spacing : float
        Native axial spacing in micrometers.
    """
    from scipy.ndimage import gaussian_filter

    registration.datastore.voxel_size_zyx_um = [axial_spacing, 0.081, 0.081]
    volume = gaussian_filter(
        np.random.default_rng(41).random((54, 192, 288)), sigma=(2, 3, 3)
    )
    for tile, (z_start, x_start, stage_x) in enumerate(
        [(0, 0, 30.0), (3, 96, 30.0 + 84 * 0.081)]
    ):
        image = (
            volume[z_start : z_start + 48, :, x_start : x_start + 192] * 60000
        ).astype(np.uint16)
        registration.datastore.save_local_corrected_image(image, tile=tile, round=0)
        registration.datastore.save_local_stage_position_zyx_um(
            [10, 20, stage_x], np.eye(4), tile=tile, round=0
        )
    registration.decon_fiducial = False
    registration.global_register(create_max_proj_tiff=False)
    affine, _, _ = registration.datastore.load_global_coord_xforms_um(tile=1)
    np.testing.assert_allclose(affine[:3, :3], np.eye(3), rtol=0, atol=1e-7)
    np.testing.assert_array_equal(affine[3], [0, 0, 0, 1])
    np.testing.assert_allclose(
        affine[:3, 3] / [axial_spacing, 0.081, 0.081],
        [3, 0, 12],
        rtol=0,
        atol=0.25,
    )
