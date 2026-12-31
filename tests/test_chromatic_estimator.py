"""U-FISH centroid localization and robust physical chromatic correction."""

import cupy as cp
import numpy as np
import pytest

from ist3d.utils.chromatic import (
    ChromaticAffineEstimationConfig,
    fit_rna_chromatic_affine,
    ufish_weighted_centroids,
)


@pytest.mark.unit
@pytest.mark.gpu
def test_weighted_centroid_recovers_subpixel_center():
    """Recover an anisotropic Gaussian location from an integer peak."""
    center = np.array([4.25, 4.15, 3.7])
    grid = np.indices((9, 9, 9))
    sigma = np.array([1.1, 0.9, 0.9])
    image = np.exp(
        -0.5
        * np.sum(
            ((grid - center[:, None, None, None]) / sigma[:, None, None, None]) ** 2,
            axis=0,
        )
    )
    peaks = cp.asarray(np.rint(center)[None], dtype=cp.int64)
    fitted, totals = ufish_weighted_centroids(image, peaks, (3, 3, 3))
    np.testing.assert_allclose(cp.asnumpy(fitted[0]), center, atol=0.03)
    assert float(totals[0]) > 0
    empty, totals = ufish_weighted_centroids(cp.zeros(image.shape), peaks, (3, 3, 3))
    assert cp.isnan(empty).all() and not totals.any()


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("scale", [0.99, 1.06])
def test_ransac_recovers_radial_scale_and_axial_translation(scale):
    """Fit a known physical correction despite mismatched correspondences.

    Parameters
    ----------
    scale : float
        Known positive lateral magnification.
    """
    rng = np.random.default_rng(8)
    source = rng.uniform([0, 0, 0], [15, 40, 40], (80, 3))
    forward = np.eye(4)
    forward[1, 1] = forward[2, 2] = scale
    forward[:3, 3] = [-0.3, 0.2, 0.15]
    target = source @ forward[:3, :3].T + forward[:3, 3]
    target[:15] += rng.uniform(2, 4, (15, 3))
    config = ChromaticAffineEstimationConfig()
    fitted, diagnostics = fit_rna_chromatic_affine(source, target, config=config)
    np.testing.assert_allclose(cp.asnumpy(fitted), forward, atol=1e-7)
    assert diagnostics["used_pairs"] == 65


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("case", "inlier_count", "status"),
    [
        ("axial_mismatch", 0, "too_few_inliers"),
        ("reflection", 1, "invalid_affine"),
        ("negative_scale", 25, "invalid_affine"),
    ],
)
def test_ransac_rejects_invalid_fits(case, inlier_count, status):
    """Reject unsupported or nonpositive radial-scale fits.

    Parameters
    ----------
    case : str
        Incompatible correspondence geometry.
    inlier_count : int
        Number of points satisfying the final residual threshold.
    status : str
        Expected fit rejection reason.
    """
    y, x = np.meshgrid(np.arange(-2, 3) * 10.0, np.arange(-2, 3) * 10.0)
    source = np.column_stack((np.zeros(y.size), y.ravel(), x.ravel()))
    target = source.copy()
    if case == "axial_mismatch":
        target[:, 0] = np.where(np.arange(len(source)) % 2 == 0, 5.0, -5.0)
    elif case == "reflection":
        target[:, 2] *= -1
    else:
        target[:, 1:3] *= -1

    fitted, diagnostics = fit_rna_chromatic_affine(
        source, target, config=ChromaticAffineEstimationConfig()
    )
    assert fitted is None
    assert diagnostics["used_pairs"] == inlier_count
    assert diagnostics["status"] == status


@pytest.mark.unit
@pytest.mark.gpu
def test_ransac_requires_lateral_support_in_final_inliers():
    """Reject a fit whose inliers no longer span the lateral field."""
    source = np.column_stack(
        (np.zeros(26), np.r_[np.zeros(25), 1.0], np.r_[np.arange(25) * 0.5, 0.0])
    )
    target = source.copy()
    target[-1, 0] += 5.0
    fitted, diagnostics = fit_rna_chromatic_affine(
        source, target, config=ChromaticAffineEstimationConfig()
    )
    assert fitted is None
    assert diagnostics["used_pairs"] == 25
    assert diagnostics["status"] == "insufficient_lateral_spatial_rank"


@pytest.mark.unit
@pytest.mark.gpu
def test_missing_axial_support_preserves_identity_z():
    """Fit lateral translation without changing the Z axis in planar data."""
    source = np.array([[0, 3, 4], [0, 8, 10], [0, 6, 25]], dtype=float)
    target = source + np.array([5, -0.25, 0.5])
    config = ChromaticAffineEstimationConfig(min_pairs=3)
    fitted, diagnostics = fit_rna_chromatic_affine(
        source, target, config=config, estimate_z=False
    )
    assert diagnostics["used_pairs"] == 3
    np.testing.assert_allclose(cp.asnumpy(fitted[:3, 3]), [0, -0.25, 0.5])
    np.testing.assert_array_equal(cp.asnumpy(fitted[0]), [1, 0, 0, 0])


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["alternating_bits"], indirect=True)
@pytest.mark.parametrize(
    ("decoder_method", "num_gpus"),
    [("iterative", 1), ("cosid", 1), ("cosid", 2)],
)
def test_ufish_ransac_chromatic_fit_from_decoded_volume(
    image_datastore, decoder_method, num_gpus
):
    """Estimate the channel correction through the decoding workflow.

    Parameters
    ----------
    image_datastore : istDatastore
        Six-bit acquisition populated with shifted Gaussian spots.
    decoder_method : str
        Decoder used to identify RNA correspondences.
    num_gpus : int
        Maximum worker count. The single field uses one physical GPU.
    """
    import pandas as pd

    from ist3d import istDecode

    datastore = image_datastore
    spacing = np.array([0.315, 0.108, 0.108])
    datastore.voxel_size_zyx_um = spacing
    datastore.microscope_type = "3D"
    codebook = datastore.codebook.iloc[:, 1:].to_numpy()
    shape = (9, 72, 72)
    grid = np.indices(shape, dtype=np.float32)
    chromatic_shift = np.array([0.35, 0.4, -0.3])
    round_shift = np.array([0, 1, -1])
    round_transform = np.eye(4)
    round_transform[:3, 3] = round_shift * spacing
    datastore.save_local_round_transform_zyx_um(round_transform, tile=0, round=1)
    centers = [
        ([3.65, 20.2, 20.4], 0),
        ([4.2, 20.5, 47.3], 1),
        ([4.35, 47.2, 20.1], 1),
        ([4.6, 47.4, 47.2], 0),
    ]
    sigma = np.array([1.1, 1.0, 1.0])
    fiducial = np.zeros(shape, np.uint16)
    fiducial[:, 20:26, 20:26] = 1000
    datastore.save_local_corrected_image(fiducial, tile=0, round=0)
    datastore.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=0)
    for bit in range(6):
        volume = np.zeros(shape, dtype=np.float32)
        moving = (
            datastore.channel_rounds[datastore.bit_ids[bit]] == datastore.round_ids[1]
        )
        peaks = []
        for center, gene in centers:
            if not codebook[gene, bit]:
                continue
            native = np.asarray(center) + (round_shift if moving else 0)
            if bit < 2:
                native = native + chromatic_shift
            peaks.append(np.rint(native).astype(int))
            volume += np.exp(
                -0.5
                * np.sum(
                    ((grid - native[:, None, None, None]) / sigma[:, None, None, None])
                    ** 2,
                    axis=0,
                )
            )
        datastore.save_local_corrected_image(2000 * volume, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(volume, tile=0, bit=bit)
        spots = pd.DataFrame(peaks, columns=["z", "y", "x"])
        spots["sum_decon_pixels"] = float(2000 * volume.sum())
        datastore.save_local_feature_predictor_spots(spots, tile=0, bit=bit)

    decoder = istDecode(
        datastore,
        merfish_bits=6,
        verbose=0,
        num_gpus=num_gpus,
        estimate_chromatic_affines=True,
        chromatic_affine_config=ChromaticAffineEstimationConfig(min_pairs=3),
        decoder=decoder_method,
    )
    options = (
        {"lowpass_sigma": None, "magnitude_threshold": (0.7, 10)}
        if decoder_method == "iterative"
        else {}
    )
    if decoder_method == "iterative":
        # This isolated-spot fixture has essentially zero background and too
        # little foreground to estimate a global percentile reliably. Use
        # known intensity divisors to test localization and the shared fit.
        for kind, metadata in (
            ("global", {"normalization_features": "cells"}),
            ("iterative", decoder._iterative_normalization_metadata()),
        ):
            datastore.save_decode_normalization_vectors(
                None,
                kind,
                np.full(6, 1000.0),
                np.zeros(6),
                decode_mode="3d",
                metadata=metadata,
            )
        decoder._update_chromatic_affines({})
        decoder.decode_one_tile(minimum_pixels=7, **options)
        pairs = decoder._chromatic_pairs_from_barcodes(0, decoder.decoded_barcodes)
        assert decoder._update_chromatic_affines(
            {key: [value] for key, value in pairs.items()}
        )
    else:
        decoder.optimize_normalization_by_decoding(n_random_tiles=1, n_iterations=4)
        assert not hasattr(decoder, "_image_data")
        decoder.decode_one_tile(minimum_pixels=7)
        assert decoder.decoded_barcodes.groupby("gene_id").size().to_dict() == {
            "A": 2,
            "B": 2,
        }
    correction = datastore.load_chromatic_affine_transform_zyx_um(wavelength_um=0.67)
    # Compare corrections at the actual spot locations, not only at the origin.
    native_points = np.asarray([center for center, _ in centers]) + chromatic_shift
    points = native_points * spacing
    corrected = points @ correction[:3, :3].T + correction[:3, 3]
    expected = np.asarray([center for center, _ in centers]) * spacing
    np.testing.assert_allclose((corrected - expected) / spacing, 0, atol=0.2)
    decoder.decode_one_tile(minimum_pixels=7, **options)
    assert decoder.decoded_barcodes.groupby("gene_id").size().to_dict() == {
        "A": 2,
        "B": 2,
    }

    # Reject an invalid residual or a composition that cannot be published.
    for scale, status in (
        (-1.0, "invalid_affine"),
        (1e-8, "invalid_cumulative_affine"),
    ):
        incompatible = points.copy()
        incompatible[:, 1:3] *= scale
        pairs = cp.asarray(
            np.column_stack((points, incompatible, np.ones(len(points))))
        )
        assert not decoder._update_chromatic_affines({0.67: [pairs]})
        np.testing.assert_array_equal(
            datastore.load_chromatic_affine_transform_zyx_um(wavelength_um=0.67),
            correction,
        )
        channel = datastore.load_chromatic_affine_transforms_zyx_um()["channels"][
            "wavelength_0.670000"
        ]
        assert channel["status"] == "retained"
        assert channel["diagnostics"]["status"] == status


@pytest.mark.unit
@pytest.mark.gpu
def test_rna_correspondence_support():
    """Report unusable or underdetermined physical correspondences."""
    points = np.zeros((20, 3))
    config = ChromaticAffineEstimationConfig()
    for target, weights, status in [
        (points[:, :2], None, "invalid_point_shape"),
        (points, np.ones(3), "invalid_weight_shape"),
        (points, np.full(20, np.nan), "invalid_weights"),
        (points, None, "insufficient_lateral_spatial_rank"),
    ]:
        affine, diagnostics = fit_rna_chromatic_affine(
            points, target, weights=weights, config=config
        )
        assert affine is None
        assert diagnostics["status"] == status


@pytest.mark.unit
@pytest.mark.gpu
def test_axial_fit_needs_finite_depths():
    """Reject a 3D fit without depth while preserving usable lateral support."""
    points = np.random.default_rng(11).uniform(0, 10, (20, 3))
    target = points.copy()
    target[:, 0] = np.nan
    target[:, 1:] += (0.3, -0.2)
    config = ChromaticAffineEstimationConfig()
    affine, diagnostics = fit_rna_chromatic_affine(points, target, config=config)
    assert affine is None and diagnostics["status"] == "too_few_inliers"
    lateral, _ = fit_rna_chromatic_affine(
        points, target, config=config, estimate_z=False
    )
    np.testing.assert_allclose(cp.asnumpy(lateral[:3, 3]), [0, 0.3, -0.2], atol=1e-6)
