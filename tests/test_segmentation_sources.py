"""Nonbarcoded microscopy channels and registered segmentation volumes."""

import numpy as np
import pytest
from tensorstore import TensorStore
from yaozarrs import open_group, v06

from ist3d import istDatastore
from ist3d.DataRegistration import DataRegistration, GlobalRegistrationConfig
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
        ("segmentation_readout", ("cell", "nucleus")),
        ("segmentation_nucleus_only", ("nucleus",)),
        ("segmentation_cell_first_round", ("cell",)),
    ],
    indirect=["image_datastore"],
)
def test_segmentation_volumes_and_cellpose_use_registered_world_grid(
    image_datastore: istDatastore,
    expected_stains: tuple[str, ...],
) -> None:
    """Fuse anatomical channels with known rigid drift and camera orientation.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with dedicated or reused segmentation sources.
    expected_stains : tuple of str
        Fused products in Cellpose channel order.
    """
    from ist3d.cli.qi2lab_microscopes.segment_fiducial import _segmentation_image
    from ist3d.viewer.fused import load_fused_channels

    datastore = image_datastore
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
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        decon_readout=False,
        perform_deformable_registration=False,
        num_gpus=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
        verbose=0,
    )
    registration.global_register(create_max_proj_tiff=False)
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
        registration.fuse_global_registered(
            create_max_proj_tiff=False, fuse_segmentation=False
        )
        assert reopened.load_global_fused_image("cell", False) is None
        assert reopened.load_global_fused_image("nucleus", False) is None
        assert reopened.load_global_fused_image("fiducial", False) is not None


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["segmentation"], indirect=True)
def test_auxiliary_rlgc_follows_readout_setting_without_ufish(
    cuda,
    image_datastore: istDatastore,
) -> None:
    """Deconvolve a synthetic optical point source using the recorded PSF.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with dedicated nuclear and cell-stain channels.
    cuda : module
        CuPy with an available CUDA device.
    """

    import os

    from scipy.ndimage import convolve

    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.315, 0.081, 0.081]
    z, y, x = np.indices((5, 5, 5)) - 2
    psf = np.exp(-0.5 * ((z / 0.8) ** 2 + y**2 + (x / 1.2) ** 2))
    psf = (psf / psf.sum()).astype(np.float32)
    identity = np.zeros_like(psf)
    identity[2, 2, 2] = 1
    datastore.channel_psfs = [identity, psf, psf]
    truth = np.zeros((9, 21, 25), dtype=np.float32)
    center = (4, 10, 12)
    truth[center] = 10000
    native = np.rint(convolve(truth, psf, mode="constant")).astype(np.uint16)
    for bit in datastore.bit_ids:
        datastore.save_local_corrected_image(native, 0, bit=bit, psf_idx=1)
    for r, c in datastore.auxiliary_channels:
        datastore.save_local_corrected_image(native, 0, round=r, channel=c, psf_idx=c)
        datastore.save_local_wavelengths_um((0.561, 0.59), 0, round=r, channel=c)
    for decon in (False, True):
        registration = DataRegistration(
            datastore,
            decon_fiducial=False,
            decon_readout=decon,
            perform_deformable_registration=False,
            verbose=0,
        )
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        registration.apply_registration_to_one_tile(0)
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible
        for r, c in datastore.auxiliary_channels:
            result = datastore.load_local_deconvolved_image(
                0, round=r, channel=c, return_future=False
            )
            if not decon:
                assert result is None
            else:
                assert isinstance(result, np.ndarray)
                assert result.shape == native.shape
                assert np.unravel_index(result.argmax(), result.shape) == center
                assert result[center] > 1.5 * native[center]
                assert (
                    np.abs(result.astype(float) - truth).sum()
                    < np.abs(native - truth).sum()
                )
    for r, c in datastore.auxiliary_channels:
        assert (
            datastore.local_image_path(0, "feature_predictor_data", round=r, channel=c)
            is None
        )
    for bit in datastore.bit_ids:
        assert (
            datastore.local_image_path(0, "feature_predictor_data", bit=bit) is not None
        )


@pytest.mark.integration
def test_native_conversion_keeps_nonbarcoded_segmentation_channels(tmp_path) -> None:
    """Convert actual NDTiff rounds with measured optical-channel flatfields.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary acquisition and datastore directory.
    """
    import pandas as pd
    from ndstorage import NDTiffDataset
    from tifffile import imwrite

    from ist3d.cli.qi2lab_microscopes.create_datastore import convert_data

    channels = ("F-Blue", "F-Yellow", "F-Red")
    metadata = {
        "Camera-CameraName": "C13440-20CU",
        "Camera-CONVERSION FACTOR COEFF": 0.5,
        "Camera-CONVERSION FACTOR OFFSET": 100.0,
        "PixelSizeUm": 0.2,
        "PixelSizeAffine": "0.2;0;0;0;0.2;0",
        "XPosition_um_Intended": 4.0,
        "YPosition_um_Intended": 8.0,
        "XYStage-TransposeMirrorX": "0",
        "XYStage-TransposeMirrorY": "0",
    }
    z, y, x = np.indices((3, 32, 48))
    signal = 2 * (z + y + x) + 100
    acquired = np.stack(
        [
            np.stack([(signal + c * 200 + r * 600).astype(np.uint16) for c in range(3)])
            for r in range(2)
        ]
    )
    for r in range(2):
        base = f"acquisition_r{r + 1:04d}_tile0000"
        raw_path = tmp_path / f"{base}_1"
        acquisition = NDTiffDataset(str(raw_path), summary_metadata={}, writable=True)
        for plane in range(3):
            for c, channel in enumerate(channels):
                acquisition.put_image(
                    {"z": plane, "channel": channel},
                    acquired[r, c, plane],
                    {**metadata, "ZPosition_um_Intended": float(plane)},
                )
        acquisition.finish()
        (raw_path / f"{base}_NDTiffStack.tif").symlink_to("NDTiffStack.tif")
    (tmp_path / "scan_metadata.csv").write_text(
        "root_name,num_r,num_xyz,num_ch,blue_active,yellow_active,red_active,"
        "channels_reversed,z_step_um,yx_pixel_um,binning\n"
        "acquisition,2,1,3,True,True,True,False,1.0,0.2,1\n"
    )
    pd.DataFrame(
        [[1, 1, 0], [2, 0, 0]], columns=["round", "readout1", "readout2"]
    ).to_csv(tmp_path / "bit_order.csv", index=False)
    pd.DataFrame({"gene_id": ["gene"], "bit01": [1]}).to_csv(
        tmp_path / "codebook.csv", index=False
    )
    illuminations = np.broadcast_to(
        np.array([1.0, 0.5, 0.25], dtype=np.float32)[:, None, None],
        (3, 32, 48),
    ).copy()
    imwrite(tmp_path / "illuminations.ome.tif", illuminations, metadata={"axes": "CYX"})
    convert_data(
        tmp_path,
        use_illuminations=True,
        noise_map_shape_yx=(32, 48),
        nucleus_source=(1, 1),
        cell_source=(1, 2),
    )
    datastore = istDatastore(tmp_path / "istdatastore")
    np.testing.assert_array_equal(datastore.channel_shading_maps, illuminations)
    assert datastore.num_bits == 1
    assert datastore.num_rounds == 2
    assert datastore.segmentation_sources == {"nucleus": (1, 1), "cell": (1, 2)}
    assert datastore.load_local_corrected_image(0, round=0, channel=2) is None
    for r, c in datastore.auxiliary_channels:
        expected = (
            (acquired[r, c].astype(np.float32) - 100) * 0.5 / illuminations[c]
        ).astype(np.uint16)
        actual = datastore.load_local_corrected_image(
            0, round=r, channel=c, return_future=False
        )
        np.testing.assert_array_equal(actual, expected)
        metadata = datastore.load_local_image_metadata(0, round=r, channel=c)
        assert metadata["shading_correction"]

    open_group(datastore.tile_scene_path).validate(strict=True)
    assert datastore.channel_rounds["bit001"] == "round001"
    order = datastore.experiment_order
    assert order is not None and order.iloc[1].tolist() == [2, 0, 0]
    links = read_scene(datastore.tile_scene_path).transforms.values()
    assert sum(link.input.path is not None for link in links if link.input) == 5
