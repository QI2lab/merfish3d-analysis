from itertools import product
from pathlib import Path

import numpy as np
import pytest


def _save_sofima_recovery_png(
    output_path: Path,
    *,
    fixed: np.ndarray,
    moving: np.ndarray,
    corrected: np.ndarray,
    expected_flow_xyz: np.ndarray,
    estimated_flow_xyz: np.ndarray,
) -> None:
    """Save the SOFIMA recovery diagnostic for five Z planes.

    Parameters
    ----------
    output_path : pathlib.Path
        PNG path to write.
    fixed : numpy.ndarray
        Reference image in Z, Y, X order.
    moving : numpy.ndarray
        Moving image before SOFIMA correction.
    corrected : numpy.ndarray
        Moving image after SOFIMA correction.
    expected_flow_xyz : numpy.ndarray
        Ground-truth flow on the estimator grid in ``(3, z, y, x)`` order.
    estimated_flow_xyz : numpy.ndarray
        Recovered flow on the estimator grid in ``(3, z, y, x)`` order.
    """
    from matplotlib.figure import Figure

    fields = np.stack((expected_flow_xyz, estimated_flow_xyz))
    rgb = 0.5 + 0.5 * fields / np.abs(fields).max()
    expected, estimated = np.moveaxis(rgb, 1, -1)
    images = (fixed, moving, corrected)
    gray = {
        "cmap": "gray",
        "vmin": min(a.min() for a in images),
        "vmax": max(a.max() for a in images),
    }
    error = (fixed - corrected) ** 2
    error_limit = np.percentile(error, 99.5)
    planes = np.linspace(0, fixed.shape[0] - 1, num=5, dtype=int)

    columns = (
        "reference",
        "expected flow RGB=X/Y/Z",
        "moving",
        "recovered flow RGB=X/Y/Z",
        "corrected",
        "squared error",
    )
    fig = Figure(figsize=(18, 13), constrained_layout=True)
    axes = fig.subplots(len(planes), len(columns))
    for ax, title in zip(axes[0], columns, strict=True):
        ax.set_title(title, fontsize=10)
    for row, z in zip(axes, planes, strict=True):
        flow_z = round(z * (len(estimated) - 1) / (len(fixed) - 1))
        row[0].set_ylabel(f"z={z}", fontsize=10)
        row[0].imshow(fixed[z], **gray)
        row[1].imshow(expected[flow_z])
        row[2].imshow(moving[z], **gray)
        row[3].imshow(estimated[flow_z])
        row[4].imshow(corrected[z], **gray)
        row[5].imshow(error[z], cmap="magma", vmin=0, vmax=error_limit)
        for ax in row:
            ax.set(xticks=[], yticks=[])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)


@pytest.mark.unit
@pytest.mark.gpu
def test_warp_samples_reference_flow_before_the_physical_pull(cuda):
    """Interpolate from patch centers and use only the affine outside the map.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    from ist3d.utils.local_registration import (
        warp_array_to_reference_with_affine_and_sofima_flow_gpu,
    )

    image = np.arange(20 * 64 * 80, dtype=np.float32).reshape(20, 64, 80)
    flow = np.empty((3, 3, 3, 4), dtype=np.float32)
    flow[0], flow[1], flow[2] = [1, 3, 5, 7], -1, 0.5
    pull = np.eye(4)
    pull[:3, 3] = [-0.5, 0.25, -0.125]
    warped = warp_array_to_reference_with_affine_and_sofima_flow_gpu(
        image,
        transform_zyx_um=pull,
        spacing_zyx_um=(0.5, 0.125, 0.125),
        reference_shape=image.shape,
        sofima_flow_field_xyz_px=flow,
        flow_field_stride_zyx_px=(5, 16, 16),
        flow_field_box_start_xyz_px=(16, 16, 5),
        return_gpu=True,
    )
    # At X=24 the interpolated XYZ residual is (2, -1, 0.5) pixels.
    assert float(warped[10, 32, 24]) == (image[9, 33, 25] + image[10, 33, 25]) / 2
    assert float(warped[4, 32, 24]) == image[3, 34, 23]


@pytest.mark.unit
@pytest.mark.gpu
def test_residual_composition_preserves_edge_displacements(cuda):
    """Sample the base flow half a stride beyond the last patch center.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    """
    pytest.importorskip("jax")
    from ist3d.utils.sofima_registration import _compose_flow_fields_same_grid

    base = np.zeros((3, 3, 3, 4), dtype=np.float32)
    base[1] = [1, 3, 5, 7]
    residual = np.zeros_like(base)
    residual[0] = 8
    composed = _compose_flow_fields_same_grid(
        base, residual, stride_zyx=(5, 16, 16), box_start_xyz=(16, 16, 5)
    )
    np.testing.assert_array_equal(composed[0], 8)
    np.testing.assert_array_equal(composed[1, 1, 1], [2, 4, 6, 7])


@pytest.mark.unit
def test_axial_stabilization_limits_excursions_about_the_median():
    """Clip axial outliers without changing the lateral flow."""
    from ist3d.utils.sofima_registration import (
        SofimaRegistrationConfig,
        _stabilize_axial_flow_component,
    )

    flow = np.ones((3, 3, 3, 4), dtype=np.float32)
    flow[2, 1, 1] = [-8, 0, 2, 9]
    stable, metadata = _stabilize_axial_flow_component(flow, SofimaRegistrationConfig())
    np.testing.assert_array_equal(stable[:2], 1)
    np.testing.assert_array_equal(stable[2, 1, 1], [-4, 0, 2, 6])
    assert metadata["axial_flow_clipped_vectors"] == 2


@pytest.mark.unit
@pytest.mark.gpu
def test_sofima_keeps_affine_when_no_fiducials_are_visible(cuda, fiducials):
    """Leave a blank later round unchanged when no patch can be matched.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    fiducials : numpy.ndarray
        Three fluorescent beads in the reference round.
    """
    pytest.importorskip("jax")
    from ist3d.utils.sofima_registration import (
        SofimaRegistrationConfig,
        estimate_sofima_flow_field_xyz_px,
    )

    flow, metadata = estimate_sofima_flow_field_xyz_px(
        fiducials,
        np.zeros_like(fiducials),
        config=SofimaRegistrationConfig(residual_iterations=1),
    )
    assert metadata["status"] == "identity_fallback_no_valid_vectors"
    assert metadata["valid_flow_vectors"] == 0
    assert not metadata["mesh_relaxation"]
    np.testing.assert_array_equal(flow, 0)


@pytest.mark.unit
@pytest.mark.gpu
def test_sofima_estimator_recovers_object_model_warp_field(
    cuda,
    request: pytest.FixtureRequest,
) -> None:
    """SOFIMA estimator recovers object model warp field.

    Parameters
    ----------
    cuda : module
        CuPy with an available CUDA device.
    request : pytest.FixtureRequest
        Parameters of the current fixture or test.
    """
    pytest.importorskip("jax")
    from scipy.ndimage import gaussian_filter
    from skimage.transform import downscale_local_mean

    from ist3d.utils.local_registration import (
        sample_sofima_displacement_zyx_px,
        warp_array_to_reference_with_affine_and_sofima_flow_gpu,
    )
    from ist3d.utils.sofima_registration import (
        estimate_sofima_flow_field_xyz_px,
    )

    # Sample the same point sources and extended objects before and after drift.
    upsample = 3
    shape = np.asarray((32, 128, 128)) * upsample
    margin = np.array([8, 18, 18])
    rng = np.random.default_rng(0)
    points = rng.uniform(margin, shape - margin, (3500, 3)).astype(np.float32)
    weights = rng.uniform(10, 100, len(points)).astype(np.float32)
    # Each blob has a ZYX center, integrated brightness and three widths.
    blobs = rng.uniform(
        [*margin, 30, 3, 4, 4], [*(shape - margin), 100, 7, 10, 10], (80, 7)
    ).astype(np.float32)
    centers = np.vstack((points, blobs[:, :3]))
    offsets = (
        np.random.default_rng(1)
        .normal(0, blobs[:, None, 4:], size=(len(blobs), 96, 3))
        .astype(np.float32)
    )

    def render(positions):
        """Blur fine-grid emitters and integrate the lateral camera pixels.

        Parameters
        ----------
        positions : numpy.ndarray
            ZYX point and blob centers on the threefold oversampled grid.
        """
        volume = np.zeros(shape, dtype=np.float32)
        samples = positions[len(points) :, None] + offsets
        locations = np.vstack((positions[: len(points)], samples.reshape(-1, 3)))
        photons = np.concatenate((weights, np.repeat(blobs[:, 3] / 96, 96)))
        # Distribute each emitter's photons to the eight enclosing voxels.
        base = np.floor(locations).astype(np.int32)
        fraction = locations - base
        for corner in product((0, 1), repeat=3):
            voxels = base + corner
            inside = ((voxels >= 0) & (voxels < shape)).all(axis=1)
            shares = np.where(corner, fraction, 1 - fraction).prod(axis=1)
            np.add.at(volume, tuple(voxels[inside].T), (photons * shares)[inside])
        blurred = gaussian_filter(volume + 1, sigma=(3.6, 3.3, 3.3))
        return downscale_local_mean(
            blurred[upsample // 2 :: upsample], (1, upsample, upsample)
        )

    fixed = render(centers)

    # The default 10 x 32 x 32 patches sample this volume on a 5 x 7 x 7 grid.
    stride_zyx = [5, 16, 16]
    box_start_xyz = [16, 16, 5]
    z, y, x = np.meshgrid(
        np.linspace(-1, 1, 5, dtype=np.float32),
        np.linspace(-1, 1, 7, dtype=np.float32),
        np.linspace(-1, 1, 7, dtype=np.float32),
        indexing="ij",
    )
    known_flow_xyz = 10 * np.stack(
        [0.8 * x + 0.2 * y, -0.7 * y + 0.15 * x, 0.4 * z + 0.05 * x]
    )

    # Displace point sources and Gaussian centers in camera pixels before imaging.
    displacement = sample_sofima_displacement_zyx_px(
        cuda.asarray(centers.T / upsample),
        cuda.asarray(known_flow_xyz),
        cuda.asarray(stride_zyx),
        cuda.asarray(box_start_xyz),
        mode="nearest",
    )
    moved = centers + cuda.asnumpy(displacement.T) * upsample
    moving = render(moved)

    estimated_flow_xyz, metadata = estimate_sofima_flow_field_xyz_px(fixed, moving)
    assert metadata["map_stride_zyx_px"] == stride_zyx
    assert metadata["map_box_start_xyz_px"] == box_start_xyz
    assert estimated_flow_xyz.shape == known_flow_xyz.shape
    flow_error_xyz = estimated_flow_xyz - known_flow_xyz
    flow_rmse_xyz = np.sqrt(np.mean(flow_error_xyz**2, axis=(1, 2, 3)))
    interior_flow_error_xyz = flow_error_xyz[:, 1:-1, 1:-1, 1:-1]
    output_png = request.config.getoption("--sofima-output-png")
    if output_png is not None:
        corrected = warp_array_to_reference_with_affine_and_sofima_flow_gpu(
            moving,
            transform_zyx_um=np.eye(4, dtype=np.float32),
            spacing_zyx_um=(1.0, 1.0, 1.0),
            reference_shape=fixed.shape,
            sofima_flow_field_xyz_px=estimated_flow_xyz,
            flow_field_stride_zyx_px=metadata["map_stride_zyx_px"],
            flow_field_box_start_xyz_px=metadata["map_box_start_xyz_px"],
            mode="nearest",
            gpu_id=0,
        ).astype(np.float32)
        _save_sofima_recovery_png(
            Path(output_png),
            fixed=fixed,
            moving=moving,
            corrected=corrected,
            expected_flow_xyz=known_flow_xyz,
            estimated_flow_xyz=estimated_flow_xyz,
        )

    assert metadata["status"] == "ok"
    assert metadata["valid_flow_vectors"] > 400
    assert metadata["residual_iterations"] == 2
    assert np.sqrt(np.mean(flow_error_xyz**2)) < 0.75
    assert np.sqrt(np.mean(interior_flow_error_xyz**2)) < 0.75
    assert np.all(flow_rmse_xyz < np.asarray([0.7, 0.7, 0.75]))
    assert np.min(estimated_flow_xyz[0]) <= -9.5
    assert np.max(estimated_flow_xyz[0]) >= 9.5
    assert np.min(estimated_flow_xyz[1]) <= -7.5
    assert np.max(estimated_flow_xyz[1]) >= 7.5
    assert np.min(estimated_flow_xyz[2]) <= -4.5
    assert np.max(estimated_flow_xyz[2]) >= 3.5
