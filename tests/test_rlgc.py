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
