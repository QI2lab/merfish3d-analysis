import subprocess
import sys

import numpy as np
import pytest

from ist3d.DataRegistration import (
    DataRegistration,
    GlobalRegistrationConfig,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "module",
    [
        "ist3d.DataRegistration",
        pytest.param("ist3d.PixelDecoder", marks=pytest.mark.gpu),
        "ist3d.cli.statphysbio_simulation.convert_to_datastore",
    ],
)
def test_processing_import_preserves_application_multiprocessing_context(module):
    """Processing import preserves application multiprocessing context.

    Parameters
    ----------
    module : str
        Module imported in the isolated Python process.
    """
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib, multiprocessing as mp, sys; "
            "mp.set_start_method('fork'); "
            "importlib.import_module(sys.argv[1]); "
            "assert mp.get_start_method() == 'fork'",
            module,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("psf_idx, psf_depth", [(0, 5), (1, 5), (2, 5), (1, 1)])
def test_fiducial_deconvolution_restores_generated_point_source(
    cuda, image_datastore, psf_idx, psf_depth
):
    """Fiducial deconvolution restores generated point source.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : qi2labDataStore
        Synthetic acquisition datastore.
    psf_idx : int
        Zero-based PSF index recorded with the image.
    psf_depth : {1, 5}
        Number of axial PSF samples.
    """
    from scipy.ndimage import convolve

    from ist3d.DataRegistration import _load_deconvolve_fiducial_round
    from ist3d.utils.rlgc import chunked_rlgc

    # A normalized anisotropic PSF conserves photons when imaging a point
    # source. The unused identity PSF must not replace its recorded calibration.
    z, y, x = np.indices((psf_depth, 5, 5))
    z = z - psf_depth // 2
    psf = np.exp(-0.5 * ((z / 0.8) ** 2 + (y - 2) ** 2 + ((x - 2) / 1.2) ** 2))
    psf = (psf / psf.sum()).astype(np.float32)
    identity_psf = np.zeros_like(psf)
    identity_psf[psf_depth // 2, 2, 2] = 1
    truth = np.zeros((9, 21, 25), dtype=np.float32)
    center = (4, 10, 12)
    truth[center] = 10000
    if psf_depth == 1:
        truth[5, 6, 8] = 3000
    native = np.rint(convolve(truth, psf, mode="constant")).astype(np.uint16)

    datastore = image_datastore
    datastore.voxel_size_zyx_um = [1.5 if psf_depth == 1 else 0.315, 0.081, 0.081]
    psfs = np.stack([identity_psf] * 3)
    psfs[psf_idx] = psf
    datastore.channel_psfs = psfs
    datastore.save_local_corrected_image(native, tile=0, round=0, psf_idx=psf_idx)
    registration = DataRegistration(datastore, decon_fiducial=True, verbose=0)
    registration.tile_id = 0

    recovered = _load_deconvolve_fiducial_round(
        registration, "round001", 0, chunked_rlgc
    )

    if psf_depth == 1:
        expected = np.stack([chunked_rlgc(plane, psf) for plane in native])
        np.testing.assert_array_equal(
            recovered, expected.clip(0, 65535).astype(np.uint16)
        )
        assert not recovered[3].any() and not recovered[6].any()
    assert np.unravel_index(np.argmax(recovered), recovered.shape) == center
    assert recovered[center] > 1.5 * native[center]
    assert recovered.sum() == pytest.approx(truth.sum(), rel=0.05)
    assert np.abs(recovered.astype(float) - truth).sum() < np.abs(native - truth).sum()
    # The recovered photons must still explain the acquired image through the
    # independently specified forward optical model (5% relative L1 residual).
    forward = convolve(recovered.astype(float), psf, mode="constant")
    assert np.abs(forward - native).sum() / native.sum() < 0.05
    np.testing.assert_array_equal(
        datastore.load_local_deconvolved_fiducial_image(
            tile=0, round=0, return_future=False
        ),
        recovered,
    )
    np.testing.assert_array_equal(
        datastore.load_local_corrected_image(tile=0, round=0, return_future=False),
        native,
    )
    decon_path = datastore.local_image_path(0, "decon_data", round=0)
    resumed = _load_deconvolve_fiducial_round(registration, "round001", 0, chunked_rlgc)
    np.testing.assert_array_equal(resumed, recovered)
    assert datastore.local_image_path(0, "decon_data", round=0) == decon_path


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
def test_readout_processing_switches_from_deconvolved_to_corrected_images(
    image_datastore,
    gpu_count,
):
    """Reuse deconvolution when the predictor model or input selection changes.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Acquisition with barcode readouts and dedicated segmentation channels.
    gpu_count : int
        Number of physical GPUs processing the readouts.
    """
    import shutil
    from pathlib import Path

    from scipy.signal import fftconvolve
    from typer.testing import CliRunner
    from ufish.api import UFish
    from yaozarrs import open_group

    from ist3d.cli.qi2lab_microscopes import preprocess
    from ist3d.qi2labDataStore import qi2labDataStore
    from ist3d.utils.psf import generate_qi2lab_psf
    from ist3d.utils.ufish import (
        load_ufish_model,
        resolve_ufish_weights_path,
    )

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

    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        decon_readout=True,
        perform_deformable_registration=False,
        overwrite_outputs=True,
        num_gpus=gpu_count,
        ufish_model="simfish",
        verbose=0,
    )
    registration.register_all_tiles()
    for r, c in datastore.auxiliary_channels:
        assert datastore.local_deconvolution_is_current(0, round=r, channel=c)
    old_deconvolved = datastore.load_local_deconvolved_readout_image(0, 0, False)
    assert old_deconvolved is not None
    assert not np.array_equal(old_deconvolved, image)

    products = open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    decon_revision = products["tile0000/bit001/decon_data"]["revision"]
    decon_revisions = {
        key: product["revision"]
        for key, product in products.items()
        if key.endswith("/decon_data")
    }
    transforms = [
        datastore.load_local_round_transform_zyx_um(0, round_id)
        for round_id in datastore.round_ids
    ]
    simfish_prediction = datastore.load_local_feature_predictor_image(0, 0, False)
    from ist3d.DataRegistration import _sum_pixels_in_roi

    detected = datastore.load_local_feature_predictor_spots(0, 0)
    assert len(detected) > 0
    np.testing.assert_array_equal(detected["tile_idx"], 0)
    np.testing.assert_array_equal(detected["bit_idx"], 1)
    np.testing.assert_array_equal(
        detected[["tile_z_px", "tile_y_px", "tile_x_px"]].to_numpy(),
        detected[["z", "y", "x"]].to_numpy(),
    )
    for source, column in (
        (simfish_prediction, "sum_prob_pixels"),
        (old_deconvolved, "sum_decon_pixels"),
    ):
        expected = detected.apply(
            _sum_pixels_in_roi, axis=1, image=source, roi_dims=(7, 5, 5)
        )
        np.testing.assert_array_equal(detected[column], expected)

    model = UFish(device="cuda:0")
    weights_file = resolve_ufish_weights_path(None)
    custom_cache = datastore.datastore_path.parent / "ufish-cache"
    custom_weights = custom_cache / weights_file
    custom_weights.parent.mkdir(parents=True)
    shutil.copyfile(model.local_store_path / weights_file, custom_weights)
    model = UFish(device="cuda:0", local_store_path=str(custom_cache))
    load_ufish_model(model)
    assert Path(model.weight_path) == custom_weights
    _, generic_prediction = model.predict(
        old_deconvolved, axes="zyx", blend_3d=False, batch_size=1
    )
    assert not np.allclose(generic_prediction, simfish_prediction)
    for bit in datastore.bit_ids:
        datastore.local_feature_predictor_spots_path(
            datastore.tile_ids[0], bit
        ).unlink()
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        decon_readout=True,
        perform_deformable_registration=False,
        num_gpus=gpu_count,
        verbose=0,
    )
    registration.register_all_tiles()
    np.testing.assert_allclose(
        datastore.load_local_feature_predictor_image(0, 0, False),
        generic_prediction,
        atol=1e-5,
    )
    products = open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    assert {
        key: product["revision"]
        for key, product in products.items()
        if key.endswith("/decon_data")
    } == decon_revisions
    for round_id, transform in zip(datastore.round_ids, transforms, strict=True):
        np.testing.assert_array_equal(
            datastore.load_local_round_transform_zyx_um(0, round_id), transform
        )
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
    products = open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    assert products["tile0000/bit001/decon_data"]["revision"] == decon_revision
    assert (
        datastore.load_local_image_metadata(
            0, bit=0, image_names=("feature_predictor_data",)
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
    datastore = qi2labDataStore(datastore.datastore_path)
    assert datastore.datastore_state["LocalRegistered"]
    for round_id in datastore.round_ids:
        fiducial = datastore.load_local_deconvolved_fiducial_image(0, round_id, False)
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
                0, bit=bit, image_names=("feature_predictor_data",)
            )["source_image"]
            == "corrected_data"
        )
    np.testing.assert_array_equal(
        datastore.load_local_deconvolved_readout_image(0, 0, False), old_deconvolved
    )
    for r, c in datastore.auxiliary_channels:
        np.testing.assert_array_equal(
            datastore.load_local_fusion_image(
                0, round=r, channel=c, decon_readout=False
            )[:],
            image,
        )
    products_before = dict(
        open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    )
    registration = DataRegistration(
        datastore,
        decon_fiducial=True,
        decon_readout=False,
        perform_deformable_registration=True,
        overwrite_outputs=False,
        num_gpus=gpu_count,
        verbose=0,
    )
    registration.register_all_tiles()
    assert (
        open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
        == products_before
    )


@pytest.fixture
def registration(image_datastore):
    """Create a registration object for the synthetic acquisition.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Synthetic acquisition to register.
    """
    return DataRegistration(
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
    registration : DataRegistration
        Registration of the synthetic acquisition.
    value : int or str
        Valid tile index or identifier.
    """
    registration.tile_id = value
    assert registration.tile_id == (
        registration.datastore.tile_ids[value] if isinstance(value, int) else value
    )


@pytest.mark.unit
@pytest.mark.parametrize("value", [-1, 2, 3, "missing"])
def test_invalid_tile_selection_preserves_previous_tile(registration, value):
    """Invalid tile selection preserves previous tile.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    value : int or str
        Invalid tile index or identifier.
    """
    registration.tile_id = "tile0001"
    registration.tile_id = value
    assert registration.tile_id == "tile0001"


@pytest.mark.integration
@pytest.mark.parametrize("global_registration", [False, True])
@pytest.mark.parametrize("process_readouts", [False, True])
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_resume_complete_local_tiles_with_optional_global_fusion(
    image_datastore, global_registration, process_readouts
):
    """Reuse actual local products and fuse only when requested.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Single-tile datastore.
    global_registration : bool
        Whether to generate the world fusion.
    process_readouts : bool
        Whether readout preprocessing is required.
    """
    import pandas as pd
    from yaozarrs import open_group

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
    before = open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    registration = DataRegistration(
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
    assert open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"] == before
    assert datastore.datastore_state["GlobalRegistered"] == global_registration
    assert datastore.datastore_state["Fused"] == global_registration
    fused = datastore.load_global_fused_image(return_future=False)
    if global_registration:
        np.testing.assert_array_equal(fused[0], image)
    else:
        assert fused is None


@pytest.mark.unit
def test_failed_local_registration_does_not_publish_results(image_datastore):
    """A missing GPU must fail before publishing readout or global products.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Unprocessed synthetic acquisition.
    """
    from yaozarrs import open_group

    datastore = image_datastore
    registration = DataRegistration(
        datastore,
        num_gpus=0,
        overwrite_outputs=True,
        global_registration=True,
        verbose=0,
    )
    with pytest.raises(RuntimeError, match="No GPUs detected"):
        registration.register_all_tiles()
    assert not datastore.datastore_state["LocalRegistered"]
    assert not datastore.datastore_state["GlobalRegistered"]
    assert not datastore.datastore_state["Fused"]
    assert not open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_fiducial_worker_saves_physical_transform_that_restores_generated_image(
    image_datastore,
    gpu_count,
):
    """Recover two known round-to-reference translations.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Single-tile, three-round acquisition.
    gpu_count : int
        Number of physical GPUs registering the moving rounds.
    """
    from scipy.ndimage import gaussian_filter, shift

    from ist3d.utils.multiview_registration import (
        warp_array_to_reference_gpu,
    )

    fixed = np.zeros((31, 64, 64), dtype=np.float32)
    fixed[8, 18, 20] = 1
    fixed[16, 42, 35] = 2
    fixed[23, 30, 50] = 3
    fixed = np.rint(gaussian_filter(fixed, sigma=(1, 2, 2)) * 10000).astype(np.uint16)
    translations = [(0, 0, 0), (2, 3, -4), (-2, -3, 4)]
    images = [
        shift(fixed, translation, order=0, mode="constant", prefilter=False)
        for translation in translations
    ]
    for r, image in enumerate(images):
        image_datastore.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), 0, r)
        image_datastore.save_local_corrected_image(image, 0, round=r)
    registration = DataRegistration(
        image_datastore,
        decon_fiducial=False,
        perform_deformable_registration=False,
        num_gpus=gpu_count,
        verbose=0,
    )
    registration.register_all_tiles(process_readouts=False)

    spacing = np.asarray(image_datastore.voxel_size_zyx_um)
    for r in range(1, len(images)):
        transform = registration.datastore.load_local_round_transform_zyx_um(
            tile=0, round=r
        )
        np.testing.assert_allclose(transform[:3, :3], np.eye(3), rtol=0, atol=1e-7)
        np.testing.assert_allclose(
            transform[:3, 3], translations[r] * spacing, rtol=0, atol=0.05
        )
        np.testing.assert_array_equal(transform[3], [0, 0, 0, 1])
        restored = warp_array_to_reference_gpu(
            images[r],
            transform_zyx_um=transform,
            spacing_zyx_um=spacing,
            reference_shape=fixed.shape,
        )
        np.testing.assert_allclose(
            restored[4:-4, 6:-6, 8:-8], fixed[4:-4, 6:-6, 8:-8], atol=1
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "method", ["register_one_tile", "apply_registration_to_one_tile"]
)
@pytest.mark.parametrize("tile_id", [-1, 2, "missing"])
def test_invalid_tile_request_never_processes_previously_selected_tile(
    registration, method, tile_id
):
    """Invalid tile request never processes previously selected tile.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    method : str
        Registration method to call.
    tile_id : int or str
        Invalid tile index or identifier.
    """
    from yaozarrs import open_group

    datastore = registration.datastore
    registration = DataRegistration(datastore, num_gpus=0, verbose=0)
    registration.tile_id = "tile0000"
    before = open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"]
    getattr(registration, method)(tile_id)
    assert registration.tile_id == "tile0000"
    assert open_group(datastore.tile_scene_path).attrs["qi2lab"]["products"] == before


@pytest.mark.unit
def test_spot_roi_sums_clip_at_image_boundaries():
    """Check exact native ROI sums at the center and two volume corners."""
    import pandas as pd

    from ist3d.DataRegistration import _sum_pixels_in_roi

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
@pytest.mark.parametrize("deformable", [False, True])
@pytest.mark.parametrize("field_present", [False, True])
def test_tile_completion_requires_requested_sofima_field_without_reading_pixels(
    registration, deformable, field_present
):
    """Tile completion requires requested SOFIMA field without reading pixels.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    deformable : bool
        Request SOFIMA registration.
    field_present : bool
        Store a SOFIMA field before checking completion.
    """
    registration._decon_fiducial = False
    registration._perform_deformable_registration = deformable
    for round_index in range(2):
        registration.datastore.save_local_round_transform_zyx_um(
            np.eye(4), tile=0, round=round_index
        )
    if field_present:
        shape = (2, 3, 4)
        registration.datastore.save_local_sofima_flow_field(
            np.zeros((3, *shape), dtype=np.float32),
            tile=0,
            round=1,
            reference_round=0,
            map_stride_zyx_px=(1, 1, 1),
            map_box_start_xyz_px=(0, 0, 0),
            map_box_size_xyz_px=shape[::-1],
            reference_shape_zyx_px=shape,
            moving_shape_zyx_px=shape,
        )
    assert registration._is_tile_complete("tile0000", process_readouts=False) == (
        not deformable or field_present
    )


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_single_tile_global_metadata_preserves_origin_without_baking_in_camera(
    registration,
):
    """Single tile global metadata preserves origin without baking in camera.

    Parameters
    ----------
    registration : DataRegistration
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


@pytest.mark.unit
@pytest.mark.parametrize(
    "requested, present, expected",
    [
        (False, False, True),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_tile_completion_requires_requested_readout_deconvolution(
    registration, requested, present, expected
):
    """Tile completion requires requested readout deconvolution.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    requested : bool
        Request readout deconvolution.
    present : bool
        Store deconvolved readouts before checking completion.
    expected : bool
        Expected completion status.
    """
    registration._decon_fiducial = False
    registration._perform_deformable_registration = False
    registration._decon_readout = requested
    import pandas as pd

    image = np.ones((2, 3, 4), dtype=np.uint16)
    for round_index in range(2):
        registration.datastore.save_local_round_transform_zyx_um(
            np.eye(4), tile=0, round=round_index
        )
    for bit in range(4):
        registration.datastore.save_local_corrected_image(image, tile=0, bit=bit)
        if present:
            registration.datastore.save_local_deconvolved_readout_image(
                image, tile=0, bit=bit
            )
        registration.datastore.save_local_feature_predictor_image(
            image,
            tile=0,
            bit=bit,
            source_image="decon_data" if present else "corrected_data",
        )
        registration.datastore.save_local_feature_predictor_spots(
            pd.DataFrame({"z": [0], "y": [0], "x": [0]}), tile=0, bit=bit
        )
    assert registration._is_tile_complete("tile0000") == expected


@pytest.mark.unit
@pytest.mark.parametrize("source", ["corrected_data", "decon_data"])
def test_predictor_completion_requires_current_input_revision(registration, source):
    """Predictor completion requires current input revision.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    source : str or None
        Recorded predictor input image name.
    """
    import pandas as pd

    datastore = registration.datastore
    image = np.ones((2, 3, 4), dtype=np.uint16)
    datastore.save_local_corrected_image(image, tile=0, bit=0)
    if source == "decon_data":
        datastore.save_local_deconvolved_readout_image(image * 2, tile=0, bit=0)
    datastore.save_local_feature_predictor_image(
        image,
        tile=0,
        bit=0,
        source_image=source,
    )
    datastore.save_local_feature_predictor_spots(
        pd.DataFrame({"z": [0], "y": [0], "x": [0]}), tile=0, bit=0
    )
    registration._decon_readout = source == "decon_data"
    assert registration._has_valid_feature_predictor_outputs("tile0000", "bit001")
    if source == "decon_data":
        datastore.save_local_deconvolved_readout_image(image * 3, tile=0, bit=0)
    else:
        datastore.save_local_corrected_image(image * 3, tile=0, bit=0)
    assert not registration._has_valid_feature_predictor_outputs("tile0000", "bit001")


@pytest.mark.unit
def test_predictor_completion_reprocesses_unspecified_input(registration):
    """Predictor completion reprocesses unspecified input.

    Parameters
    ----------
    registration : DataRegistration
        Registration of the synthetic acquisition.
    """
    import pandas as pd

    datastore = registration.datastore
    image = np.ones((2, 3, 4), dtype=np.uint16)
    datastore.save_local_corrected_image(image, tile=0, bit=0)
    datastore.save_local_feature_predictor_image(image, tile=0, bit=0)
    datastore.save_local_feature_predictor_spots(
        pd.DataFrame({"z": [0], "y": [0], "x": [0]}), tile=0, bit=0
    )
    assert not registration._has_valid_feature_predictor_outputs("tile0000", "bit001")


@pytest.mark.integration
@pytest.mark.parametrize("axial_spacing", [0.315, 1.0, 1.5])
def test_global_registration_recovers_known_axial_and_lateral_tile_displacements(
    registration, axial_spacing
):
    """Global registration recovers known axial and lateral tile displacements.

    Parameters
    ----------
    registration : DataRegistration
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
    registration._decon_fiducial = False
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
