import numpy as np
import pytest

from ist3d import istDatastore
from ist3d.preprocess import (
    GlobalRegistrationConfig,
    istPreprocess,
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


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
def test_readout_processing_switches_from_deconvolved_to_corrected_images(
    image_datastore,
    gpu_count,
):
    """Verify default U-FISH predictions on deconvolved and corrected readouts.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with barcode readouts and dedicated segmentation channels.
    gpu_count : int
        Number of physical GPUs processing the readouts.
    """
    from scipy.signal import fftconvolve
    from typer.testing import CliRunner
    from ufish.api import UFish

    from ist3d.cli.qi2lab_microscopes import preprocess
    from ist3d.preprocess import _sum_pixels_in_roi
    from ist3d.utils.psf import generate_qi2lab_psf

    datastore = image_datastore
    shape = (9, 96, 96)
    rng = np.random.default_rng(12)
    spots = np.zeros(shape, dtype=np.float32)
    for z, y, x in rng.integers([1, 8, 8], [8, 88, 88], size=(24, 3)):
        spots[z, y, x] += 12000
    psf = generate_qi2lab_psf(
        z_depth=shape[0],
        voxel_size_zyx_um=tuple(datastore.voxel_size_zyx_um),
        emission_wavelength_um=0.58,
    )
    image = rng.poisson(5 + np.maximum(fftconvolve(spots, psf, mode="same"), 0)).astype(
        np.uint16
    )
    datastore.channel_psfs = np.stack([psf] * 3)
    for round_index in range(datastore.num_rounds):
        datastore.save_local_corrected_image(
            image, tile=0, round=round_index, psf_idx=0
        )
        datastore.save_local_stage_position_zyx_um(
            [0, 0, 0], np.eye(4), tile=0, round=round_index
        )
    for bit in range(datastore.num_bits):
        datastore.save_local_corrected_image(image + bit, tile=0, bit=bit, psf_idx=0)
    for r, c in datastore.auxiliary_channels:
        datastore.save_local_corrected_image(
            image, tile=0, round=r, channel=c, psf_idx=c
        )
        datastore.save_local_wavelengths_um((0.53, 0.58), tile=0, round=r, channel=c)

    registration = istPreprocess(
        datastore,
        decon_fiducial=False,
        decon_readout=True,
        perform_deformable_registration=False,
        overwrite_outputs=True,
        num_gpus=gpu_count,
        verbose=0,
    )
    registration.register_all_tiles()
    for r, c in datastore.auxiliary_channels:
        assert datastore.local_image_path(0, "decon_data", round=r, channel=c).exists()
    old_deconvolved = datastore.load_local_deconvolved_image(
        0, bit=0, return_future=False
    )
    assert old_deconvolved is not None
    assert not np.array_equal(old_deconvolved, image)

    prediction = datastore.load_local_feature_predictor_image(0, 0, False)
    model = UFish(device="cuda:0").load_weights()
    _, deconvolved_prediction = model.predict(
        old_deconvolved, axes="zyx", blend_3d=False, batch_size=1
    )
    np.testing.assert_allclose(prediction, deconvolved_prediction, atol=1e-5)

    detected = datastore.load_local_feature_predictor_spots(0, 0)
    assert len(detected) > 0
    np.testing.assert_array_equal(detected["tile_idx"], 0)
    np.testing.assert_array_equal(detected["bit_idx"], 1)
    np.testing.assert_array_equal(
        detected[["tile_z_px", "tile_y_px", "tile_x_px"]].to_numpy(),
        detected[["z", "y", "x"]].to_numpy(),
    )
    for source, column in (
        (prediction, "sum_prob_pixels"),
        (old_deconvolved, "sum_decon_pixels"),
    ):
        expected = detected.apply(
            _sum_pixels_in_roi, axis=1, image=source, roi_dims=(7, 5, 5)
        )
        np.testing.assert_array_equal(detected[column], expected)

    corrected_spots, expected_prediction = model.predict(
        image, axes="zyx", blend_3d=False, batch_size=1
    )
    datastore.save_local_feature_predictor_image(
        expected_prediction,
        tile=0,
        bit=0,
        source_image="corrected_data",
    )
    datastore.save_local_feature_predictor_spots(corrected_spots, tile=0, bit=0)
    registration.overwrite_outputs = False
    registration.register_all_tiles()
    assert (
        datastore.load_local_image_metadata(
            0, bit=0, image_name="feature_predictor_data"
        )["source_image"]
        == "decon_data"
    )

    result = CliRunner().invoke(
        preprocess.app,
        [
            str(datastore.datastore_path),
            "--fiducial-decon-only",
            "--num-gpus",
            str(gpu_count),
            "--no-overwrite",
            "--verbose",
            "0",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    datastore = istDatastore(datastore.datastore_path)
    assert datastore.datastore_state["LocalRegistered"]
    for round_id in datastore.round_ids:
        fiducial = datastore.load_local_deconvolved_image(
            0, round=round_id, return_future=False
        )
        assert fiducial is not None
        assert not np.array_equal(fiducial, image)
    np.testing.assert_allclose(
        datastore.load_local_feature_predictor_image(0, 0, False),
        expected_prediction,
        atol=1e-5,
    )
    for bit in range(datastore.num_bits):
        corrected = datastore.load_local_corrected_image(
            0, bit=bit, return_future=False
        )
        np.testing.assert_array_equal(
            datastore.load_local_readout_image(0, bit, False), corrected
        )
        np.testing.assert_array_equal(
            datastore.load_local_fusion_image(0, bit=bit)[:], corrected
        )
        assert (
            datastore.load_local_image_metadata(
                0, bit=bit, image_name="feature_predictor_data"
            )["source_image"]
            == "corrected_data"
        )
    np.testing.assert_array_equal(
        datastore.load_local_deconvolved_image(0, bit=0, return_future=False),
        old_deconvolved,
    )
    for r, c in datastore.auxiliary_channels:
        np.testing.assert_array_equal(
            datastore.load_local_fusion_image(
                0, round=r, channel=c, decon_readout=False
            )[:],
            image,
        )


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


@pytest.mark.integration
@pytest.mark.parametrize("global_registration", [False, True])
@pytest.mark.parametrize("process_readouts", [False, True])
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_reuse_local_registration_with_optional_global_fusion(
    image_datastore, global_registration, process_readouts
):
    """Reuse actual local products and fuse only when requested.

    Parameters
    ----------
    image_datastore : istDatastore
        Single-tile datastore.
    global_registration : bool
        Whether to generate the world fusion.
    process_readouts : bool
        Whether readout preprocessing is required.
    """
    import pandas as pd

    datastore = image_datastore
    datastore.voxel_size_zyx_um = [1.0, 1.0, 1.0]
    image = np.arange(4 * 24 * 32, dtype=np.uint16).reshape(4, 24, 32)
    for r in range(datastore.num_rounds):
        datastore.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), 0, r)
        datastore.save_local_corrected_image(image, 0, round=r)
        datastore.save_local_deconvolved_image(image, 0, round=r)
        datastore.save_local_round_transform_zyx_um(np.eye(4), 0, r)
    if process_readouts:
        for bit in range(datastore.num_bits):
            datastore.save_local_corrected_image(image, 0, bit=bit)
            datastore.save_local_deconvolved_image(image, 0, bit=bit)
            datastore.save_local_feature_predictor_image(
                image, 0, bit, source_image="decon_data"
            )
            datastore.save_local_feature_predictor_spots(
                pd.DataFrame({"z": [0], "y": [0], "x": [0]}), 0, bit
            )
    registration = istPreprocess(
        datastore,
        decon_fiducial=True,
        decon_readout=True,
        num_gpus=0,
        perform_deformable_registration=False,
        global_registration=global_registration,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )
    registration.register_all_tiles(process_readouts=process_readouts)
    np.testing.assert_array_equal(
        datastore.load_local_round_transform_zyx_um(0, 0), np.eye(4)
    )
    if process_readouts:
        np.testing.assert_array_equal(
            datastore.load_local_feature_predictor_image(0, 0, False), image
        )
    assert datastore.datastore_state["GlobalRegistered"] == global_registration
    assert datastore.datastore_state["Fused"] == global_registration
    fused = datastore.load_global_fused_image(return_future=False)
    if global_registration:
        np.testing.assert_array_equal(fused[0], image)
    else:
        assert fused is None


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
    import pandas as pd

    from ist3d.preprocess import _sum_pixels_in_roi

    z, y, x = np.indices((9, 9, 9))
    native = (100 * z + 10 * y + x + 1).astype(np.uint16)
    probabilities = np.full(native.shape, 0.25, dtype=np.float32)
    spots = pd.DataFrame({"z": [4, 0, 8], "y": [4, 0, 8], "x": [4, 0, 8]})
    for image, expected in (
        (native, [77875, 5832, 26208]),
        (probabilities, [43.75, 9, 9]),
    ):
        sums = spots.apply(_sum_pixels_in_roi, axis=1, image=image, roi_dims=(7, 5, 5))
        np.testing.assert_array_equal(sums, expected)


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
