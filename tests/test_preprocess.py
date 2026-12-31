"""Test individual preprocessing steps on native datastore images."""

import numpy as np
import pandas as pd
import pytest

from ist3d import istPreprocess
from ist3d.preprocess import readout_spots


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

    from ist3d.utils.chromatic import generate_channel_psfs

    image_datastore.voxel_size_zyx_um = [1.5 if depth == 1 else 0.315, 0.081, 0.081]
    image_datastore.channel_psfs = generate_channel_psfs(
        num_z=depth,
        voxel_size_zyx_um=image_datastore.voxel_size_zyx_um,
        wavelengths_um=(0.52, 0.67, 0.58),
        psf_nx=5,
    )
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
    # Reproject the recovered photons through the acquired channel.
    forward = convolve(recovered.astype(float), psf, mode="constant")
    assert np.abs(forward - native).sum() / native.sum() < 0.05


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
def test_deconvolution_retains_the_crop_that_fits_gpu_memory(cuda, calibrated_readout):
    """Preserve a point source when the full FFT workspace exceeds the GPU budget.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    calibrated_readout : istDatastore
        Acquisition with a calibrated fiducial channel.
    """
    store = calibrated_readout
    psf = store.channel_psfs[0]
    image = np.pad(
        np.rint(50000 * psf).astype(np.uint16), ((0, 0), (230, 230), (230, 230))
    )
    store.save_local_corrected_image(image, 0, round=0)
    processor = istPreprocess(store, verbose=0)
    processor.tile_id = 0
    pool = cuda.get_default_memory_pool()
    previous_limit = pool.get_limit()
    budget = 128 * 1024**2
    try:
        pool.set_limit(size=budget)
        recovered = processor._load_image(round=0)
        assert pool.get_limit() == budget
    finally:
        pool.set_limit(size=previous_limit)

    assert processor.crop_yx_decon < image.shape[-1]
    assert np.unravel_index(recovered.argmax(), recovered.shape) == (4, 255, 255)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
def test_readout_worker_predicts_only_barcodes(cuda, single_round_acquisition):
    """Deconvolve both uses of a channel and call U-FISH only on its barcode.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    single_round_acquisition : istDatastore
        First-round images with a dedicated nuclear stain in the final round.
    """
    from ufish.api import UFish

    store = single_round_acquisition
    r, c = store.segmentation_sources["nucleus"]
    native = store.load_local_corrected_image(0, bit=0, return_future=False)
    store.save_local_corrected_image(native, 0, round=r, channel=c, psf_idx=c)
    processor = istPreprocess(store, decon_readout=True, registration_diagnostics=True)
    processor.tile_id = 0
    model = UFish(device="cuda").load_weights()
    processor._prepare_readouts([0, (r, c)], model)

    restored, prediction = store.load_local_decode_images(0, 0, return_future=False)
    stain = store.load_local_deconvolved_image(
        0, round=r, channel=c, return_future=False
    )
    np.testing.assert_array_equal(stain, restored)
    assert (
        store.local_image_path(0, "feature_predictor_data", round=r, channel=c) is None
    )
    spots = store.load_local_feature_predictor_spots(0, 0)
    assert not spots.empty
    np.testing.assert_array_equal(spots[["z", "y", "x"]], model.call_spots(prediction))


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
    store = single_round_acquisition
    processor = istPreprocess(store, decon_readout=True, verbose=0)
    processor.register_one_tile(store.tile_ids[0])
    assert not store.datastore_state["LocalRegistered"]
    assert store.local_image_path(0, "decon_data", round=0) is not None
    np.testing.assert_array_equal(
        store.load_local_round_transform_zyx_um(0, 0), np.eye(4)
    )
    corrected = store.load_local_corrected_image(0, bit=0, return_future=False)
    decon, original = store.load_local_decode_images(0, 0, return_future=False)
    detections = store.load_local_feature_predictor_spots(0, 0)
    assert not detections.empty
    np.testing.assert_array_equal(
        decon, store.load_local_deconvolved_image(0, bit=0, return_future=False)
    )
    assert not np.array_equal(decon, corrected)
    for use_decon, expected in ((False, corrected), (True, decon)):
        processor.decon_readout = use_decon
        processor.apply_registration_to_one_tile(0)
        image, prediction = store.load_local_decode_images(0, 0, return_future=False)
        np.testing.assert_array_equal(image, expected)
        np.testing.assert_array_equal(
            store.load_local_fusion_image(0, bit=0)[:], expected
        )
        measured = store.load_local_feature_predictor_spots(0, 0)
        if use_decon:
            np.testing.assert_allclose(prediction, original, atol=1e-5)
            pd.testing.assert_frame_equal(measured, detections)
        else:
            assert not np.allclose(prediction, original)
            assert not measured.equals(detections)

    path = store.local_feature_predictor_spots_path(0, 0)
    saved = path.stat().st_mtime_ns
    processor.register_all_tiles()
    assert store.datastore_state["LocalRegistered"]
    assert path.stat().st_mtime_ns == saved
    processor.overwrite_outputs = True
    processor.register_all_tiles()
    assert path.stat().st_mtime_ns > saved


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
@pytest.mark.parametrize("deformable", [False, True], ids=["affine", "sofima"])
def test_fiducial_only_saves_round_pulls_in_micrometers(
    cuda, image_datastore, fiducials, deformable
):
    """Fit opposite shifts without predicting readout spots or fusing tiles.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Single-tile, three-round acquisition.
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    deformable : bool
        Estimate residual flow after the rigid shift.
    """
    from scipy.ndimage import shift

    from ist3d.utils.local_registration import (
        _overlap_slices,
        warp_array_to_reference_gpu,
    )

    fixed = np.rint(fiducials * 1000).astype(np.uint16)
    translations = [(0, 0, 0), (2, 3, -4), (-2, -3, 4)]
    store = image_datastore
    store.voxel_size_zyx_um = [0.315, 0.081, 0.081]
    for r, translation in enumerate(translations):
        image = shift(fixed, translation, order=0)
        store.save_local_stage_position_zyx_um([0, 0, 0], np.eye(4), 0, r)
        store.save_local_corrected_image(image, 0, round=r)
    processor = istPreprocess(
        store,
        decon_fiducial=False,
        perform_deformable_registration=deformable,
        registration_diagnostics=True,
        verbose=0,
    )
    processor.register_all_tiles(process_readouts=False)

    for r, translation in enumerate(translations):
        expected = np.eye(4)
        expected[:3, 3] = np.multiply(translation, store.voxel_size_zyx_um)
        transform = store.load_local_round_transform_zyx_um(0, r)
        np.testing.assert_allclose(transform, expected, atol=0.01)
        if r:
            warped = warp_array_to_reference_gpu(
                store.load_local_corrected_image(0, round=r, return_future=False),
                transform_zyx_um=transform,
                spacing_zyx_um=store.voxel_size_zyx_um,
                reference_shape=fixed.shape,
            )
            overlap = _overlap_slices(fixed.shape, translation)
            np.testing.assert_array_equal(warped[overlap], fixed[overlap])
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
    from ufish.utils.spot_calling import call_spots_local_maxima

    z, y, x = np.indices((9, 9, 9))
    native = (100 * z + 10 * y + x + 1).astype(np.uint16)
    probabilities = np.full(native.shape, 0.25, dtype=np.float32)
    coords = np.array([(0, 0, 0), (4, 3, 5), (8, 8, 8)])
    probabilities[tuple(coords.T)] = 0.75
    spots = call_spots_local_maxima(probabilities)
    table = readout_spots(spots, native, probabilities, tile=2, bit=3)
    np.testing.assert_array_equal(table[["z", "y", "x"]], coords)
    np.testing.assert_array_equal(
        table[["tile_z_px", "tile_y_px", "tile_x_px"]], coords
    )
    np.testing.assert_array_equal(table["sum_decon_pixels"], [5832, 76300, 26208])
    np.testing.assert_array_equal(table["sum_prob_pixels"], [9.5, 44.25, 9.5])
    np.testing.assert_array_equal(table["tile_idx"], 2)
    np.testing.assert_array_equal(table["bit_idx"], 4)
