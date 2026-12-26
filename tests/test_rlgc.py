import logging

import numpy as np
import pytest
from scipy.ndimage import convolve


@pytest.mark.unit
@pytest.mark.gpu
def test_lateral_chunks_resume_to_shared_kl_budget(cuda, caplog):
    """Lateral chunks resume to shared KL budget.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    caplog : pytest.LogCaptureFixture
        Captured messages from RLGC.
    """
    from ist3d.utils.rlgc import chunked_rlgc

    truth = np.full((9, 47, 63), 3.5, dtype=np.float32)
    truth[3, 7, 8] = 5000
    truth[5, 38, 52] = 8000
    truth[3, 15, 37] = 3000
    z, y, x = np.indices((5, 7, 7), dtype=np.float32)
    psf = np.exp(
        -0.5 * (((z - 2) / 0.8) ** 2 + ((y - 3) / 1.3) ** 2 + ((x - 3) / 1.2) ** 2)
    )
    psf /= psf.sum()
    measured = np.random.default_rng(112).poisson(convolve(truth, psf, mode="reflect"))

    logger = logging.getLogger(__name__)
    with caplog.at_level(logging.INFO, logger=logger.name):
        tiled = chunked_rlgc(
            measured,
            psf,
            crop_yx=24,
            limit=1,
            max_delta=1,
            max_iterations=100,
            logger=logger,
        )

    local_stops = [
        int(record.args[-1])
        for record in caplog.records
        if record.msg.endswith("first_kl_stop=%s")
    ]
    (shared_stop,) = [
        int(record.args[-1])
        for record in caplog.records
        if record.msg == "%sstop=%s iterations=%d"
        and record.args[-2] == "shared_split_kl"
    ]
    assert len(local_stops) == 6
    assert shared_stop == max(local_stops)
    assert shared_stop - min(local_stops) > 2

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

    y, x = np.indices((9, 9), dtype=np.float32) - 4
    kernels = np.stack(
        [np.exp(-(x**2 + y**2) / (2 * sigma**2)) for sigma in (0.85, 1.2, 1.65)]
    )
    kernels /= kernels.sum(axis=(-2, -1), keepdims=True)
    truth = np.zeros((3, 4, 47, 51), dtype=np.float32)
    points = [(0, 1, 13, 12), (1, 2, 31, 31), (2, 0, 36, 40)]
    for c, z, y, x in points:
        truth[c, z] = 4
        truth[c, z, y, x] = 6000
    measured = np.stack(
        [
            convolve(channel, kernel[None], mode="reflect")
            for channel, kernel in zip(truth, kernels, strict=True)
        ]
    )
    measured = np.random.default_rng(42).poisson(measured).astype(np.uint16)
    # Off-focus slices are distinct from the central plane used in reconstruction.
    psfs = [np.stack((kernels[0], kernel, kernels[0])) for kernel in kernels]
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
