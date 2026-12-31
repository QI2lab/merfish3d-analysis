import logging

import numpy as np
import pytest
from scipy.ndimage import convolve

from ist3d.utils.chromatic import generate_channel_psfs


@pytest.fixture
def measured_volume():
    """Image three point sources through a calibrated PSF with shot noise."""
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
    return measured.astype(np.float32), psf


@pytest.mark.unit
@pytest.mark.gpu
def test_fft_convolution_matches_reflected_image_edges(cuda, measured_volume):
    """Compare GPU convolution at all six boundaries with spatial convolution.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    measured_volume : tuple of numpy.ndarray
        Detector counts and the centered optical PSF.
    """
    from ist3d.utils.rlgc import (
        enforce_symmetric_boundary,
        fft_conv,
        pad_for_linear_fft,
        pad_psf,
        remove_padding_zyx,
    )

    image, psf = measured_volume
    padded, widths = pad_for_linear_fft(image, psf.shape)
    buffer = cuda.zeros(padded.shape, dtype=image.dtype)
    remove_padding_zyx(buffer, widths)[...] = cuda.asarray(image)
    enforce_symmetric_boundary(buffer, widths)
    np.testing.assert_array_equal(cuda.asnumpy(buffer), padded)

    otf = cuda.fft.rfftn(pad_psf(cuda.asarray(psf), buffer.shape))
    blurred = fft_conv(buffer, otf, buffer.shape)
    np.testing.assert_allclose(
        cuda.asnumpy(remove_padding_zyx(blurred, widths)),
        convolve(image, psf, mode="reflect"),
        atol=1e-4,
    )


@pytest.mark.unit
@pytest.mark.gpu
def test_split_exposures_preserve_fractional_detector_counts(cuda, measured_volume):
    """Keep each photon and fraction of read-noise variance in one exposure.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    measured_volume : tuple of numpy.ndarray
        Detector counts and the centered optical PSF.
    """
    from ist3d.utils.rlgc import _split_counts

    observed = cuda.asarray(measured_volume[0])
    variance = np.float32(1.5**2)
    first, second = _split_counts(observed, cuda.random.default_rng(42), variance)
    np.testing.assert_array_equal(
        cuda.asnumpy(first + second), observed.get() + variance
    )
    # The quarter count should go to either exposure with equal probability.
    assert float((first % 1 == 0.25).mean()) == pytest.approx(0.5, abs=0.02)


@pytest.mark.unit
@pytest.mark.gpu
def test_masked_kl_normalizes_only_observed_pixels(cuda, measured_volume):
    """Exclude padding from both the total intensity and KL score.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    measured_volume : tuple of numpy.ndarray
        Detector counts and the centered optical PSF.
    """
    from scipy.stats import entropy

    from ist3d.utils.rlgc import kl_div, pad_for_linear_fft, remove_padding_zyx

    image, psf = measured_volume
    counts, widths = pad_for_linear_fft(image, psf.shape)
    prediction = convolve(counts, psf, mode="reflect")
    observed = np.zeros_like(counts, dtype=bool)
    remove_padding_zyx(observed, widths)[...] = True
    score = kl_div(
        cuda.asarray(prediction), cuda.asarray(counts), cuda.asarray(observed)
    )
    expected = entropy(prediction[observed] + 1e-4, image.ravel() + 1e-4)
    assert score == pytest.approx(expected, abs=1e-6)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("use_kl", [True, False], ids=["split-kl", "max-delta"])
def test_rlgc_returns_last_accepted_estimate(cuda, measured_volume, use_kl):
    """Roll back the rejected KL update and retain the converged delta update.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    measured_volume : tuple of numpy.ndarray
        Detector counts and the centered optical PSF.
    use_kl : bool
        Stop on rising split KL scores or on a small relative change.
    """
    from ist3d.utils.rlgc import pad_for_linear_fft, remove_padding_zyx, rlgc

    image, psf = measured_volume
    _, widths = pad_for_linear_fft(image, psf.shape)
    frames = []

    def observe(iteration, estimate):
        """Record provisional estimates on the observed grid.

        Parameters
        ----------
        iteration : int
            One-based update number.
        estimate : cupy.ndarray
            Padded ZYX reconstruction after the update.
        """
        assert iteration == len(frames) + 1
        frames.append(cuda.asnumpy(remove_padding_zyx(estimate, widths)))

    recovered = rlgc(
        image,
        psf,
        use_kl=use_kl,
        limit=0,
        max_delta=0.1,
        max_iterations=60,
        callback=observe,
    )
    assert 1 < len(frames) < 60
    assert not np.array_equal(frames[-2], frames[-1])
    np.testing.assert_array_equal(recovered, frames[-2] if use_kl else frames[-1])


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "cap, crop, chunks",
    [
        pytest.param(9, 21, 9, id="capped-reused-fft"),
        pytest.param(100, 24, 6, id="rollback-partial-edges"),
    ],
)
def test_lateral_chunks_resume_to_shared_kl_budget(
    cuda, measured_volume, caplog, cap, crop, chunks
):
    """Match an uninterrupted solve at the shared split-KL iteration.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    measured_volume : tuple of numpy.ndarray
        Detector counts and the centered optical PSF.
    caplog : pytest.LogCaptureFixture
        Captured messages from RLGC.
    cap : int
        Update limit reached by some chunks or by none.
    crop : int
        Retained lateral size in pixels. A width of 21 gives matching edge FFTs.
    chunks : int
        Expected number of retained windows over the detector.
    """
    from ist3d.utils.rlgc import chunked_rlgc

    measured, psf = measured_volume
    logger = logging.getLogger(__name__)
    with caplog.at_level(logging.INFO, logger=logger.name):
        tiled = chunked_rlgc(
            measured,
            psf,
            crop_yx=crop,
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
    assert len(local_stops) == chunks
    if cap == 9:
        assert None in local_stops
        assert reason == "max_iterations" and shared_stop == cap
    else:
        assert reason == "shared_split_kl"
        assert shared_stop == max(local_stops)
    assert shared_stop - min(stop for stop in local_stops if stop is not None) > 2

    uninterrupted = chunked_rlgc(
        measured,
        psf,
        crop_yx=crop,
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
