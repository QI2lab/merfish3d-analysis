"""Nonbarcoded microscopy channels and registered segmentation volumes."""

import numpy as np
import pytest
from tensorstore import TensorStore
from yaozarrs import open_group, v06

from ist3d import istDatastore, istPreprocess
from ist3d.storage._scene_update import read_scene


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
def test_auxiliary_images_share_round_coordinates_without_barcode_bits(
    image_datastore: istDatastore,
) -> None:
    """Store real auxiliary volumes without extending the codebook.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with two dedicated segmentation stains in round 3.
    """
    datastore = image_datastore
    image = np.arange(5 * 12 * 16, dtype=np.uint16).reshape(5, 12, 16)
    datastore.save_local_corrected_image(image, 0, round=2)
    datastore.save_local_corrected_image(
        image, 0, round=2, channel=1, psf_idx=1, shading_correction=True
    )
    datastore.save_local_wavelengths_um((0.561, 0.59), 0, round=2, channel=1)
    datastore.save_local_corrected_image(image + 1, 0, round=2, channel=2, psf_idx=2)
    datastore.save_local_wavelengths_um((0.647, 0.67), 0, round=2, channel=2)
    reopened = istDatastore(datastore.datastore_path)
    assert reopened.segmentation_sources == {"nucleus": (2, 1), "cell": (2, 2)}
    assert reopened.num_rounds == 3
    assert reopened.num_bits == 4
    order = reopened.experiment_order
    assert order is not None and order.iloc[2].tolist() == [3, 0, 0]
    np.testing.assert_array_equal(
        reopened.load_local_corrected_image(0, round=2, channel=1, return_future=False),
        image,
    )
    assert reopened.load_local_wavelengths_um(0, round=2, channel=1) == (0.561, 0.590)
    metadata = reopened.load_local_image_metadata(0, round=2, channel=1)
    assert metadata["psf_idx"] == 1
    assert metadata["shading_correction"]
    open_group(reopened.tile_scene_path).validate(strict=True)
    transforms = read_scene(reopened.tile_scene_path).transforms
    link = transforms["tile0000/channel003_001/corrected_data"]
    assert link.output == v06.CoordinateSystemRef(
        name="tile0000/round003/channel003_001/native"
    )
    chromatic = transforms["tile0000/round003/channel003_001/chromatic"]
    assert isinstance(chromatic, v06.IdentityTransformation)
    assert chromatic.output == v06.CoordinateSystemRef(name="tile0000/round003/moving")

    assert reopened.local_image_path(
        0, "corrected_data", round=0, channel=1
    ) == reopened.local_image_path(0, "corrected_data", bit=0)
    reopened.save_local_deconvolved_image(image + 10, 0, round=2, channel=1)
    np.testing.assert_array_equal(
        reopened.load_local_deconvolved_image(
            0, round=2, channel=1, return_future=False
        ),
        image + 10,
    )
    reopened.save_local_corrected_image(image + 1, 0, round=2, channel=1, psf_idx=1)
    reopened.save_local_wavelengths_um((0.561, 0.59), 0, round=2, channel=1)
    np.testing.assert_array_equal(
        reopened.load_local_fusion_image(0, round=2, channel=1)[:], image + 1
    )
    np.testing.assert_array_equal(
        reopened.load_local_fusion_image(0, round=2, channel=1, decon_readout=True)[:],
        image + 10,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "image_datastore, expected_stains",
    [
        ("segmentation", ("cell", "nucleus")),
        ("segmentation_fiducial", ("cell", "fiducial")),
        ("segmentation_shared", ("fiducial",)),
        ("segmentation_same_stain", ("cell",)),
        ("segmentation_readout", ("cell", "nucleus")),
        ("segmentation_nucleus_only", ("nucleus",)),
        ("segmentation_cell_first_round", ("cell",)),
    ],
    indirect=["image_datastore"],
)
def test_segmentation_volumes_and_cellpose_use_registered_world_grid(
    preprocessor: istPreprocess,
    expected_stains: tuple[str, ...],
) -> None:
    """Fuse anatomical channels with known rigid drift and camera orientation.

    Parameters
    ----------
    preprocessor : istPreprocess
        Register and fuse the corrected fiducials.
    expected_stains : tuple of str
        Fused products in Cellpose channel order.
    """
    from ist3d.cli.qi2lab_microscopes.segment_fiducial import _segmentation_image
    from ist3d.viewer.fused import load_fused_channels

    datastore = preprocessor.datastore
    z, y, x = np.indices((7, 32, 40))
    image = np.rint(
        10000
        * np.exp(
            -0.5
            * (((z - 3) / 1.1) ** 2 + ((y - 14) / 2.2) ** 2 + ((x - 19) / 2.8) ** 2)
        )
    ).astype(np.uint16)
    stage = [2, 4, 8]
    camera = np.diag([1, -1, 1, 1])
    drift = np.eye(4)
    drift[:3, 3] = [0, 0.8, 0.4]
    shifted = np.roll(image, (2, 1), axis=(1, 2))
    for r in range(datastore.num_rounds):
        datastore.save_local_stage_position_zyx_um(stage, camera, 0, r)
        datastore.save_local_wavelengths_um((0.473, 0.520), 0, round=r)
        datastore.save_local_corrected_image(shifted if r == 2 else image, 0, round=r)
        datastore.save_local_round_transform_zyx_um(
            drift if r == 2 else np.eye(4), 0, r
        )
    # Give each stain a distinct intensity so channel swaps are visible.
    for bit in range(datastore.num_bits):
        datastore.save_local_corrected_image(2 * image, 0, bit=bit)
    for r, c in datastore.auxiliary_channels:
        datastore.save_local_corrected_image(
            (c + 1) * (shifted if r == 2 else image), 0, round=r, channel=c, psf_idx=c
        )
        datastore.save_local_wavelengths_um(
            (0.561, 0.59) if c == 1 else (0.647, 0.67), 0, round=r, channel=c
        )
    datastore.datastore_state = {"Corrected": True}
    preprocessor.global_register(create_max_proj_tiff=False)
    reopened = istDatastore(datastore.datastore_path)
    product = reopened.load_global_fused_image("fiducial", False)
    assert product is not None
    fiducial, metadata = product
    assert isinstance(fiducial, np.ndarray)
    expected_peak = np.unravel_index(fiducial.argmax(), fiducial.shape)
    volumes = {"fiducial": fiducial}
    for role, (_, channel) in reopened.segmentation_sources.items():
        product = reopened.load_global_fused_image(role, False)
        assert product is not None
        volume, attributes = product
        assert isinstance(volume, np.ndarray)
        volumes[role] = volume
        assert volume.ndim == 3
        assert volume.shape == fiducial.shape
        assert attributes == metadata
        assert np.unravel_index(volume.argmax(), volume.shape) == expected_peak
        assert volume.max() == pytest.approx((channel + 1) * fiducial.max(), rel=0.02)

    products = ("fiducial", *(name for name in expected_stains if name != "fiducial"))
    scene_path = reopened.fused_scene_path()
    open_group(scene_path).validate(strict=True)
    assert set(read_scene(scene_path).transforms) == {
        f"fused/{name}" for name in products
    }

    (stack,) = load_fused_channels(reopened.datastore_path)
    assert list(stack.coords["c"]) == [f"fused_{name}_zyx: 0" for name in products]
    np.testing.assert_array_equal(
        stack[:], np.stack([volumes[name] for name in products])
    )

    projection = reopened.load_global_fiducial_projection(return_future=None)
    assert projection is not None and isinstance(projection[0], TensorStore)
    cellpose_image = _segmentation_image(reopened, projection[0])
    expected = [volumes[name].max(axis=0) for name in expected_stains]
    np.testing.assert_array_equal(
        cellpose_image, expected[0] if len(expected) == 1 else np.stack(expected)
    )

    if len(products) == 3:
        # Fusing only fiducials again must not expose stale segmentation volumes.
        preprocessor.fuse_global_registered(
            create_max_proj_tiff=False, fuse_segmentation=False
        )
        assert reopened.load_global_fused_image("cell", False) is None
        assert reopened.load_global_fused_image("nucleus", False) is None
        assert reopened.load_global_fused_image("fiducial", False) is not None
