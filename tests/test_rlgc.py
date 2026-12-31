import logging

import numpy as np
import pytest
from scipy.ndimage import convolve

from ist3d.utils.chromatic import generate_channel_psfs


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("cap", [10, 100], ids=["capped", "rollback"])
def test_lateral_chunks_resume_to_shared_kl_budget(cuda, caplog, cap):
    """Match an uninterrupted solve at the shared split-KL iteration.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    caplog : pytest.LogCaptureFixture
        Captured messages from RLGC.
    cap : int
        Update limit reached by some chunks or by none.
    """
    from ist3d.utils.rlgc import chunked_rlgc

    truth = np.full((9, 47, 63), 3.5, dtype=np.float32)
    truth[3, 7, 8] = 5000
    truth[5, 38, 52] = 8000
    truth[3, 15, 37] = 3000
    (psf,) = generate_channel_psfs(
        num_z=5,
        voxel_size_zyx_um=(0.32, 0.081, 0.081),
        wavelengths_um=(0.67,),
        psf_nx=7,
    )
    measured = np.random.default_rng(112).poisson(convolve(truth, psf, mode="reflect"))

    logger = logging.getLogger(__name__)
    with caplog.at_level(logging.INFO, logger=logger.name):
        tiled = chunked_rlgc(
            measured,
            psf,
            crop_yx=24,
            limit=1,
            max_delta=1,
            max_iterations=cap,
            logger=logger,
        )

    local_stops = [
        record.args[-1]
        for record in caplog.records
        if record.msg.endswith("first_kl_stop=%s")
    ]
    ((reason, shared_stop),) = [
        record.args[-2:]
        for record in caplog.records
        if record.msg == "%sstop=%s iterations=%d"
    ]
    assert len(local_stops) == 6
    if cap == 10:
        assert None in local_stops
        assert reason == "max_iterations" and shared_stop == cap
    else:
        assert reason == "shared_split_kl"
        assert shared_stop == max(local_stops)
    assert shared_stop - min(stop for stop in local_stops if stop is not None) > 2

    uninterrupted = chunked_rlgc(
        measured,
        psf,
        crop_yx=24,
        use_kl=False,
        limit=0,
        max_delta=0,
        max_iterations=shared_stop,
    )
    np.testing.assert_array_equal(tiled, uninterrupted)


@pytest.mark.unit
@pytest.mark.gpu
def test_rlgc_recovers_uniform_illumination_with_detector_response(cuda):
    """Undo a calibrated sensitivity gradient on a uniform fluorescent slide.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    from ist3d.utils.psf import generate_qi2lab_psf
    from ist3d.utils.rlgc import rlgc

    psf = generate_qi2lab_psf(
        z_depth=1, voxel_size_zyx_um=(1.0, 0.081, 0.081), emission_wavelength_um=0.52
    )
    response = np.broadcast_to(np.linspace(0.75, 1.25, 80, dtype=np.float32), (64, 80))
    recovered = rlgc(
        100 * response,
        psf,
        pad_yx=False,
        detector_response=response,
        read_noise=1.5,
        use_kl=False,
        max_iterations=10,
    )
    assert recovered.shape == (1, 64, 80)
    np.testing.assert_allclose(recovered, 100, atol=1e-4)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("crop_yx", [64, 32])
def test_planar_rlgc_deconvolves_three_channels_and_independent_planes(cuda, crop_yx):
    """Recover points with the in-focus PSF for each optical channel.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    crop_yx : int
        Retained lateral extent in pixels.
    """
    from ist3d.utils.rlgc import chunked_rlgc, chunked_rlgc_2d

    psfs = generate_channel_psfs(
        num_z=3,
        voxel_size_zyx_um=(0.32, 0.081, 0.081),
        wavelengths_um=(0.52, 0.58, 0.67),
        psf_nx=9,
    )
    truth = np.zeros((3, 4, 47, 51), dtype=np.float32)
    points = [(0, 1, 13, 12), (1, 2, 31, 31), (2, 0, 36, 40)]
    for c, z, y, x in points:
        truth[c, z] = 4
        truth[c, z, y, x] = 6000
    measured = np.stack(
        [
            convolve(channel, psf[1:2] / psf[1].sum(), mode="reflect")
            for channel, psf in zip(truth, psfs, strict=True)
        ]
    )
    measured = np.random.default_rng(42).poisson(measured).astype(np.uint16)
    recovered = chunked_rlgc_2d(measured, psfs, crop_yx=crop_yx, max_iterations=65)
    assert recovered.shape == measured.shape
    assert recovered.dtype == np.float32
    for c, z, y, x in points:
        standalone = chunked_rlgc(
            measured[c, z], psfs[c], crop_yx=crop_yx, max_iterations=65
        )
        np.testing.assert_array_equal(recovered[c, z], standalone)
        assert np.unravel_index(recovered[c, z].argmax(), recovered[c, z].shape) == (
            y,
            x,
        )
        assert recovered[c, z, y, x] > measured[c, z, y, x]
        assert (
            np.abs(recovered[c, z] - truth[c, z]).sum()
            < np.abs(measured[c, z].astype(float) - truth[c, z]).sum()
        )
    assert not recovered[~measured.any(axis=(-2, -1))].any()
