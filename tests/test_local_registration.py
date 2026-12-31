import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from ist3d.utils.local_registration import (
    _overlap_slices,
    _select_phase_correlation_pull_shift_px,
    register_pair_to_fixed,
)


def _pull_shift_px(fixed: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Measure the registered translation in native ZYX pixels.

    Parameters
    ----------
    fixed, moving : numpy.ndarray
        Reference and later-round volumes on the same anisotropic grid.
    """
    spacing = (0.32, 0.098, 0.098)
    transform = register_pair_to_fixed(fixed, moving, spacing_zyx_um=spacing)
    return transform[:3, 3] / spacing


@pytest.mark.unit
def test_overlap_slices_exclude_fractional_shift_padding(fiducials: np.ndarray) -> None:
    """The overlap contains exactly the acquired pixels.

    Parameters
    ----------
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    """
    pull = np.array([3.0, 7.5, -4.9])
    aligned = shift(fiducials, -pull, order=1, cval=np.nan)
    overlap = np.zeros(fiducials.shape, dtype=bool)
    overlap[_overlap_slices(fiducials.shape, pull)] = True
    np.testing.assert_array_equal(overlap, np.isfinite(aligned))


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("projection", [True, False], ids=["YX", "ZYX"])
def test_gpu_shift_matches_multiview_stitcher(
    cuda, fiducials: np.ndarray, projection: bool
) -> None:
    """Match MVS shift selection on a fractional displacement in YX and ZYX.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    projection : bool
        Use the maximum-Z projection for the lateral estimation stage.
    """
    from multiview_stitcher.registration import phase_correlation_registration
    from xarray import DataArray

    fixed = fiducials
    moving = shift(fixed, (1.2, 3.3, -4.7), order=1)
    if projection:
        fixed, moving = fixed.max(axis=0), moving.max(axis=0)
    result = phase_correlation_registration(
        DataArray(fixed), DataArray(moving), upsample_factor=10
    )
    pull = _select_phase_correlation_pull_shift_px(
        cuda.asarray(fixed), cuda.asarray(moving)
    )
    np.testing.assert_allclose(pull, result["affine_matrix"][:-1, -1], atol=1e-5)


@pytest.mark.unit
@pytest.mark.gpu
def test_register_pair_to_fixed_recovers_low_signal_fiducials(cuda) -> None:
    """Recover the three-axis shift despite decorrelated camera noise.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    shape = (24, 128, 128)
    true_pull_shift_px = np.asarray((3.0, 8.0, -6.0), dtype=np.float32)
    rng = np.random.default_rng(0)
    impulses = np.zeros(shape, dtype=np.float32)
    for _ in range(30):
        z, y, x = [rng.integers(3, size - 3) for size in shape]
        impulses[z, y, x] = rng.uniform(20, 100)
    signal = gaussian_filter(impulses, (1.5, 3.0, 3.0))

    fixed = signal + rng.normal(0, 0.05, shape).astype(np.float32)
    moving = shift(signal, true_pull_shift_px, order=1) * 0.15
    moving += rng.normal(0, 0.05, shape).astype(np.float32)
    np.testing.assert_allclose(
        _pull_shift_px(fixed, moving), true_pull_shift_px, atol=1
    )


@pytest.mark.unit
@pytest.mark.gpu
def test_register_pair_to_fixed_rejects_known_one_plane_alias(cuda) -> None:
    """Reject the periodic alias that aligns only a single Z plane.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    rng = np.random.default_rng(20260901)
    fixed = rng.normal(size=(16, 32, 32)).astype(np.float32)
    moving = np.roll(fixed, 1, axis=0)
    moving[1:] += rng.normal(scale=0.05, size=moving[1:].shape).astype(np.float32)
    np.testing.assert_allclose(_pull_shift_px(fixed, moving), (1, 0, 0), atol=1e-5)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    "shift_zyx, tolerance",
    [
        pytest.param((0, 3, -4), 0.25, id="single-plane"),
        pytest.param((2, 0, 0), 0.25, id="axial"),
        pytest.param((1, 8, -7), 0.35, id="lateral-overlap"),
    ],
)
def test_register_pair_to_fixed_recovers_motion(cuda, fiducials, shift_zyx, tolerance):
    """Recover motion in single-plane and volumetric acquisitions.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    shift_zyx : tuple of int
        Applied displacement in ZYX pixels.
    tolerance : float
        Maximum shift error per axis in pixels.
    """
    if shift_zyx[0] == 0:
        fiducials = fiducials.max(axis=0, keepdims=True)
    moving = shift(fiducials, shift_zyx, order=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        recovered = _pull_shift_px(fiducials, moving)
    np.testing.assert_allclose(recovered, shift_zyx, atol=tolerance)
