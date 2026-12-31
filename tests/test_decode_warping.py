import numpy as np
import pytest

from ist3d.utils.decode_warping import (
    warp_bit_image_to_reference,
    warp_image_to_reference_frame,
)


@pytest.mark.unit
@pytest.mark.parametrize("on_gpu", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_identity_warp_returns_native_pixels_as_float32(on_gpu):
    """Return an aligned reference stack in host memory.

    Parameters
    ----------
    on_gpu : bool
        Pass the native ZYX stack on the device or in system RAM.
    """
    image = np.arange(60, dtype=np.uint16).reshape(3, 4, 5)
    native = image
    if on_gpu:
        import cupy as cp

        native = cp.asarray(image)
    result = warp_image_to_reference_frame(
        native, transform_zyx_um=np.eye(4), spacing_zyx_um=(1.5, 0.2, 0.2)
    )
    np.testing.assert_array_equal(result, image.astype(np.float32), strict=True)


@pytest.mark.integration
@pytest.mark.gpu
def test_decode_samples_persisted_round_chromatic_and_deformable_transforms(
    image_datastore,
):
    """A readout is sampled once using the stored reference-to-native chain.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from ist3d import istDatastore

    datastore = image_datastore
    datastore_path = datastore.datastore_path
    datastore.voxel_size_zyx_um = [2.0, 1.0, 1.0]

    z, y, x = np.indices((8, 10, 12), dtype=np.float32)
    image = 100 * z + 10 * y + x
    datastore.save_local_corrected_image(image, tile=0, bit=1)
    datastore.save_local_corrected_image(image, tile=0, round=1)
    round_transform = np.array(
        [[1, 0, 0, 2], [0, 0, -1, 8], [0, 1, 0, 3], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    chromatic_transform = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    datastore.save_local_round_transform_zyx_um(round_transform, tile=0, round=1)
    datastore.save_chromatic_affine_transforms_zyx_um(
        {
            "estimator": "decoded_rna_on_bit_weighted_centroid_z_translation_yx_affine_graph",
            "channels": {
                "readout": {
                    "wavelength_um": 0.67,
                    "affine_zyx_um": chromatic_transform,
                    "status": "ok",
                }
            },
        }
    )

    # The first field sample is at ZYX=(1, 1, 2), with stride (2, 2, 4).
    # At reference pixel (1, 2, 4) the displacement is ZYX=(0.5, -1, 2).
    flow = np.empty((3, 2, 3, 3), dtype=np.float32)
    flow[0] = [1, 3, 5]
    flow[1] = -1
    flow[2] = 0.5
    datastore.save_local_sofima_flow_field(
        flow,
        tile=0,
        round=1,
        map_stride_zyx_px=(2, 2, 4),
        map_box_start_xyz_px=(2, 1, 1),
        map_box_size_xyz_px=(12, 10, 8),
        reference_shape_zyx_px=image.shape,
        moving_shape_zyx_px=image.shape,
        sofima_status="ok",
    )

    datastore = istDatastore(datastore_path)
    native = datastore.load_local_corrected_image(tile=0, bit=1, return_future=False)
    observed = warp_bit_image_to_reference(
        native,
        datastore=datastore,
        tile=0,
        bit_id="bit002",
        emission_wavelength_um=0.67,
    )

    import cupy as cp

    resident = warp_bit_image_to_reference(
        cp.asarray(native),
        datastore=datastore,
        tile=0,
        bit_id="bit002",
        emission_wavelength_um=0.67,
        return_gpu=True,
    )
    assert isinstance(resident, cp.ndarray)
    np.testing.assert_array_equal(cp.asnumpy(resident), observed)

    # D, spacing, round affine, inverse chromatic affine, inverse spacing map
    # reference pixel (1, 2, 4) to native (2.5, 1.5, 4). The image is a
    # linear coordinate ramp, giving an independent trilinear result of 269.
    assert observed[1, 2, 4] == pytest.approx(269.0, abs=1e-4)
    datastore.save_chromatic_affine_transforms_zyx_um(
        {
            "estimator": "bead_calibration",
            "channels": {
                "readout": {"wavelength_um": 0.67, "affine_zyx_um": chromatic_transform}
            },
        }
    )
    bead_warp = warp_bit_image_to_reference(
        native,
        datastore=datastore,
        tile=0,
        bit_id="bit002",
        emission_wavelength_um=0.67,
    )
    # With no applicable optimizer estimate, chromatic correction is identity.
    assert bead_warp[1, 2, 4] == pytest.approx(274.0, abs=1e-4)

    from ist3d.viewer.models import WarpChainOptions
    from ist3d.viewer.warping import load_local_warped_image_channels

    preview = load_local_warped_image_channels(
        datastore,
        tile="tile0000",
        fiducial_round_ids=["round002"],
        fiducial_sources=["corrected"],
        bit_ids=["bit002"],
        bit_sources=["corrected"],
        options=WarpChainOptions(),
    )
    # Both previews apply the persisted round and SOFIMA transforms; chromatic
    # corrections belong to decoding and are excluded from this local preview.
    assert preview.warnings == []
    np.testing.assert_allclose(preview.stack.data[:, 1, 2, 4], [274, 274], atol=1e-4)


@pytest.mark.unit
@pytest.mark.gpu
def test_reference_point_mapping_uses_physical_round_and_flow_lattice():
    """Reference point mapping uses physical round and flow lattice."""
    import cupy as cp

    from ist3d.utils.decode_warping import (
        map_reference_points_to_round,
        map_round_points_to_reference,
    )

    spacing = np.array([0.4, 0.2, 0.2])
    point = np.array([[1, 2, 4]]) * spacing
    flow = np.empty((3, 2, 3, 3), dtype=np.float32)
    flow[0] = [1, 3, 5]
    flow[1] = -1
    flow[2] = 0.5
    attrs = {
        "map_stride_zyx_px": (2, 2, 4),
        "map_box_start_xyz_px": (2, 1, 1),
        "sofima_status": "ok",
    }
    transform = np.eye(4)
    transform[:3, 3] = [0.4, 0.2, -0.4]
    transform[2, 1] = 0.5
    expected = np.array([[0.6 + 0.4, 0.2 + 0.2, 1.2 + 0.1 - 0.4]])
    mapped = map_reference_points_to_round(
        point,
        round_transform_zyx_um=transform,
        spacing_zyx_um=spacing,
        loaded_flow_field=(flow, attrs),
    )
    np.testing.assert_allclose(cp.asnumpy(mapped), expected)
    recovered = map_round_points_to_reference(
        mapped,
        round_transform_zyx_um=transform,
        spacing_zyx_um=spacing,
        loaded_flow_field=(flow, attrs),
        initial_reference_points=point,
    )
    np.testing.assert_allclose(cp.asnumpy(recovered), point, atol=1e-6)

    interior = np.array([[2, 3, 5]]) * spacing
    mapped = map_reference_points_to_round(
        interior,
        round_transform_zyx_um=transform,
        spacing_zyx_um=spacing,
        loaded_flow_field=(flow, attrs),
    )
    recovered = map_round_points_to_reference(
        mapped,
        round_transform_zyx_um=transform,
        spacing_zyx_um=spacing,
        loaded_flow_field=(flow, attrs),
        initial_reference_points=interior + np.array([[0.1, -0.05, 0.1]]) * spacing,
    )
    np.testing.assert_allclose(cp.asnumpy(recovered), interior, atol=4e-5, rtol=0)


@pytest.mark.unit
def test_select_calibration_by_channel_and_wavelength():
    """Resolve channels by priority and reject unusable optimizer transforms."""
    from ist3d.utils.decode_warping import (
        optimizer_chromatic_affine,
        select_chromatic_affine,
    )

    blue = np.eye(4)
    red = np.eye(4)
    red[2, 3] = 0.25
    channels = {
        "blue": {"channel_index": 0, "wavelength_um": 0.52, "affine_zyx_um": blue},
        "red": {"channel_index": 1, "wavelength_um": 0.67, "affine_zyx_um": red},
    }
    calibration = {
        "channels": channels,
        "estimator": "decoded_rna_ufish_centroid_z_translation_yx_radial_scale_ransac",
    }
    np.testing.assert_array_equal(
        select_chromatic_affine(calibration, channel_name="red", channel_index=0), red
    )
    np.testing.assert_array_equal(
        select_chromatic_affine(calibration, channel_index=0, wavelength_um=0.67), blue
    )
    np.testing.assert_array_equal(optimizer_chromatic_affine(calibration, 0.67), red)
    for bad in [np.zeros((4, 4)), np.eye(3), np.full((4, 4), np.nan), "invalid"]:
        channels["red"]["affine_zyx_um"] = bad
        assert optimizer_chromatic_affine(calibration, 0.67) is None
    channels["red"] = None
    assert optimizer_chromatic_affine(calibration, 0.67) is None
    assert select_chromatic_affine({"channels": []}, channel_name="blue") is None


@pytest.mark.unit
def test_unregistered_round(image_datastore):
    """Distinguish an aligned first round from missing registration data.

    Parameters
    ----------
    image_datastore : istDatastore
        Two-round acquisition without saved transforms.
    """
    from ist3d.utils.decode_warping import load_bit_round_transform_zyx_um

    ds = image_datastore
    ref, transform = load_bit_round_transform_zyx_um(ds, tile=0, bit_id=ds.bit_ids[0])
    assert ref is None
    np.testing.assert_array_equal(transform, np.eye(4))
    with pytest.raises(RuntimeError, match="Missing local round transform"):
        load_bit_round_transform_zyx_um(ds, tile=0, bit_id=ds.bit_ids[1])
