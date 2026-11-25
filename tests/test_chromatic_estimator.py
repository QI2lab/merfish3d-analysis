"""Radial-symmetry localization and physical chromatic corrections."""

import cupy as cp
import numpy as np
import pytest

from merfish3danalysis.utils.radial_symmetry import (
    ChromaticAffineEstimationConfig,
    fit_chromatic_residual,
    localize_readout_centers,
    radial_centers,
)


@pytest.mark.unit
@pytest.mark.gpu
@pytest.mark.parametrize("spacing", [(0.315, 0.108, 0.108), (1.0, 0.174, 0.174)])
def test_radial_center_localizes_anisotropic_spot(spacing):
    """Recover a subpixel center from an anisotropic Gaussian.

    Parameters
    ----------
    spacing : tuple of float
        Physical ZYX sampling in microns.
    """
    center = np.array([3.2, 2.8, 3.4])
    sigma = np.array([0.45, 0.17, 0.17]) / spacing
    grid = np.indices((7, 7, 7))
    image = np.exp(
        -0.5
        * np.sum(
            ((grid - center[:, None, None, None]) / sigma[:, None, None, None]) ** 2,
            axis=0,
        )
    )
    fitted = radial_centers(image[None], spacing)[0]
    np.testing.assert_allclose(cp.asnumpy(fitted), center, atol=0.1)
    assert cp.isnan(radial_centers(np.zeros((1, 7, 7, 7)), spacing)).all()


@pytest.mark.unit
@pytest.mark.gpu
def test_lateral_radial_centers_do_not_invent_axial_positions():
    grid = np.indices((21, 21))
    center = np.array([9.7, 10.4])
    image = np.exp(-0.5 * np.sum(((grid - center[:, None, None]) / 1.2) ** 2, axis=0))[
        None
    ]
    config = ChromaticAffineEstimationConfig(border_pixels=3)
    position = localize_readout_centers(
        image, np.array([center]), 0, (1.0, 0.2, 0.2), config
    )[0]
    assert cp.isnan(position[0])
    np.testing.assert_allclose(cp.asnumpy(position[1:]), center * 0.2, atol=0.02)


@pytest.mark.unit
@pytest.mark.gpu
def test_chromatic_similarity_and_axial_translation_in_physical_coordinates():
    positions = np.column_stack(
        [
            np.linspace(1, 5, 40),
            np.tile(np.linspace(4, 20, 8), 5),
            np.repeat(np.linspace(2, 30, 5), 8),
        ]
    )
    angle = 0.02
    scale = 1.015
    forward = np.eye(4)
    forward[1:3, 1:3] = scale * np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    forward[:3, 3] = [-0.4, 0.21, -0.15]
    observed = (
        np.column_stack([positions, np.ones(len(positions))]) @ np.linalg.inv(forward).T
    )
    offsets = observed[:, :3] - positions
    offsets[0, 1:] += 50
    offsets[1, 0] = np.nan
    correction, lateral_pairs, axial_pairs = fit_chromatic_residual(
        positions, offsets, ChromaticAffineEstimationConfig()
    )
    assert lateral_pairs > 30
    assert axial_pairs > 25
    np.testing.assert_allclose(cp.asnumpy(correction), forward, atol=1e-10)


@pytest.mark.unit
@pytest.mark.gpu
def test_missing_axial_support_preserves_identity_z():
    positions = np.array([[0.0, 3.0, 4.0], [0.0, 8.0, 10.0], [0.0, 6.0, 25.0]])
    offsets = np.tile([np.nan, 0.25, -0.5], (3, 1))
    correction, lateral_pairs, axial_pairs = fit_chromatic_residual(
        positions, offsets, ChromaticAffineEstimationConfig()
    )
    assert lateral_pairs == 3
    assert axial_pairs == 0
    np.testing.assert_allclose(cp.asnumpy(correction[:3, 3]), [0, -0.25, 0.5])


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["six_bits_one_tile"], indirect=True)
def test_radial_chromatic_fit_from_decoded_volume(image_datastore):
    """Estimate the channel correction through the decoding workflow.

    Parameters
    ----------
    image_datastore : qi2labDataStore
        Six-bit acquisition populated with shifted Gaussian spots.
    """
    import pandas as pd

    from merfish3danalysis.PixelDecoder import PixelDecoder

    datastore = image_datastore
    spacing = np.array([0.315, 0.108, 0.108])
    datastore.voxel_size_zyx_um = spacing
    datastore.microscope_type = "3D"
    codebook = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]])
    datastore.codebook = pd.DataFrame(
        {"gene_id": ["A", "B"], **{f"bit{i + 1:02}": codebook[:, i] for i in range(6)}}
    )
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
        for center, gene in centers:
            if not codebook[gene, bit]:
                continue
            native = np.asarray(center) + (round_shift if bit % 2 else 0)
            if bit < 2:
                native = native + chromatic_shift
            volume += np.exp(
                -0.5
                * np.sum(
                    ((grid - native[:, None, None, None]) / sigma[:, None, None, None])
                    ** 2,
                    axis=0,
                )
            )
        datastore.save_local_round_linker(2 if bit % 2 else 1, tile=0, bit=bit)
        datastore.save_local_corrected_image(2000 * volume, tile=0, bit=bit)
        datastore.save_local_feature_predictor_image(volume, tile=0, bit=bit)

    decoder = PixelDecoder(
        datastore, merfish_bits=6, verbose=0, estimate_chromatic_affines=True
    )
    decoder.optimize_normalization_by_decoding(n_random_tiles=1, n_iterations=4)
    correction = datastore.load_chromatic_affine_transform_zyx_um(wavelength_um=0.67)
    # Compare corrections at the actual spot locations, not only at the origin.
    native_points = np.asarray([center for center, _ in centers]) + chromatic_shift
    points = native_points * spacing
    corrected = points @ correction[:3, :3].T + correction[:3, 3]
    expected = np.asarray([center for center, _ in centers]) * spacing
    np.testing.assert_allclose((corrected - expected) / spacing, 0, atol=0.2)
    decoder.decode_one_tile(minimum_pixels=7)
    assert decoder.decoded_barcodes.groupby("gene_id").size().to_dict() == {
        "A": 2,
        "B": 2,
    }
