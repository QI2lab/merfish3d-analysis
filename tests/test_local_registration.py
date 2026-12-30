import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from ist3d.utils.local_registration import (
    _overlap_slices,
    _select_phase_correlation_pull_shift_px,
    register_pair_to_fixed,
    warp_array_to_reference_gpu,
)

SPACING_ZYX_UM = (0.32, 0.098, 0.098)


def _low_snr_shifted_fiducials() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create correlated broad signal with decorrelated high-frequency noise."""
    shape = (24, 128, 128)
    true_pull_shift_px = np.asarray((3.0, 8.0, -6.0), dtype=np.float32)
    rng = np.random.default_rng(0)
    impulses = np.zeros(shape, dtype=np.float32)
    for _ in range(30):
        z, y, x = [rng.integers(3, size - 3) for size in shape]
        impulses[z, y, x] = rng.uniform(20, 100)
    signal = gaussian_filter(impulses, (1.5, 3.0, 3.0))

    # Consume the lower-noise realization to preserve the seeded high-noise fixture.
    for noise_scale in (0.02, 0.05):
        fixed = signal + rng.normal(0, noise_scale, shape).astype(np.float32)
        moving = shift(
            signal,
            true_pull_shift_px,
            order=1,
            mode="constant",
        ) * np.float32(0.15)
        moving += rng.normal(0, noise_scale, shape).astype(np.float32)
    return fixed, moving, true_pull_shift_px


def _cucim_tiny_overlap_alias_images() -> tuple[np.ndarray, np.ndarray]:
    """Create images for which CuCIM prefers a one-plane periodic alias."""
    rng = np.random.default_rng(20260901)
    fixed = rng.normal(size=(16, 32, 32)).astype(np.float32)
    moving = np.empty_like(fixed)
    moving[0] = fixed[-1]
    moving[1:] = fixed[:-1] + rng.normal(
        scale=0.05,
        size=fixed[:-1].shape,
    ).astype(np.float32)
    return fixed, moving


@pytest.fixture
def fiducials() -> np.ndarray:
    """Generate three fluorescent beads in a ZYX volume."""
    shape = (24, 48, 48)
    z, y, x = np.indices(shape)
    fixed = np.zeros(shape, dtype=np.float32)
    for z0, y0, x0 in [(7, 12, 14), (12, 30, 27), (18, 22, 38)]:
        fixed += np.exp(
            -(((z - z0) / 1.8) ** 2 + ((y - y0) / 3.2) ** 2 + ((x - x0) / 3.2) ** 2)
        )
    return fixed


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
    fixed, moving, true_pull = _low_snr_shifted_fiducials()
    transform = register_pair_to_fixed(fixed, moving, spacing_zyx_um=SPACING_ZYX_UM)
    np.testing.assert_allclose(transform[:3, 3] / SPACING_ZYX_UM, true_pull, atol=1.0)


@pytest.mark.unit
@pytest.mark.gpu
def test_register_pair_to_fixed_rejects_known_one_plane_alias(cuda) -> None:
    """Register pair to fixed rejects known one plane alias.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    pytest.importorskip("cucim")
    fixed, moving = _cucim_tiny_overlap_alias_images()

    transform = register_pair_to_fixed(
        fixed,
        moving,
        spacing_zyx_um=SPACING_ZYX_UM,
    )

    recovered_shift_zyx_px = np.asarray(transform[:3, 3]) / SPACING_ZYX_UM
    np.testing.assert_allclose(recovered_shift_zyx_px, (1.0, 0.0, 0.0), atol=1e-5)


@pytest.mark.unit
@pytest.mark.gpu
def test_stored_round_transform_restores_axially_shifted_fiducials(
    cuda,
    image_datastore,
    fiducials: np.ndarray,
) -> None:
    """Warp fiducials back to the reference using the saved physical transform.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    """
    pytest.importorskip("cucim")

    fixed = fiducials
    true_shift_zyx_px = (2.0, 0.0, 0.0)
    moving = shift(fixed, true_shift_zyx_px, order=1)
    transform = register_pair_to_fixed(
        fixed,
        moving,
        spacing_zyx_um=SPACING_ZYX_UM,
    )
    recovered_shift_zyx_px = np.asarray(transform[:3, 3]) / SPACING_ZYX_UM
    np.testing.assert_allclose(
        recovered_shift_zyx_px,
        true_shift_zyx_px,
        atol=0.25,
    )

    image_datastore.save_local_round_transform_zyx_um(transform, tile=0, round=1)
    warped = warp_array_to_reference_gpu(
        moving,
        transform_zyx_um=image_datastore.load_local_round_transform_zyx_um(0, 1),
        spacing_zyx_um=SPACING_ZYX_UM,
        reference_shape=fixed.shape,
        gpu_id=0,
    )
    assert np.sqrt(np.mean((warped - fixed) ** 2)) < 1e-3


@pytest.mark.unit
@pytest.mark.gpu
def test_register_pair_to_fixed_residual_uses_valid_lateral_overlap(
    cuda, fiducials: np.ndarray
) -> None:
    """Estimate axial motion from the overlapping region after lateral alignment.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    fiducials : numpy.ndarray
        Reference volume with three fluorescent beads.
    """
    pytest.importorskip("cucim")

    fixed = fiducials
    true_shift_zyx_px = (1.0, 8.0, -7.0)
    moving = shift(fixed, true_shift_zyx_px, order=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        transform = register_pair_to_fixed(
            fixed,
            moving,
            spacing_zyx_um=SPACING_ZYX_UM,
        )

    recovered_shift_zyx_px = np.asarray(transform[:3, 3]) / SPACING_ZYX_UM
    np.testing.assert_allclose(
        recovered_shift_zyx_px,
        true_shift_zyx_px,
        atol=0.35,
    )
