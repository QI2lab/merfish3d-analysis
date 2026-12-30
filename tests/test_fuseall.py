import numpy as np
import pytest
import tifffile
from multiview_stitcher import msi_utils, spatial_image_utils
from typer.testing import CliRunner

from ist3d.cli.qi2lab_microscopes import fuseall


@pytest.mark.integration
@pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
def test_fuseall_writes_tiffs_in_fused_directory_after_fiducial_fusion(
    image_datastore, sharded
):
    """Fuseall writes tiffs in fused directory after fiducial fusion.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    sharded : bool
        Store native images in sharded Zarr arrays.
    """
    from yaozarrs import open_group, v06

    from ist3d.DataRegistration import (
        DataRegistration,
        GlobalRegistrationConfig,
    )
    from ist3d.viewer.fused import load_fused_channels

    datastore = image_datastore
    channel_ids = ["fiducial", *datastore.bit_ids]
    storage = {"chunks": (3, 5, 7), "shards": (6, 15, 21)} if sharded else {}
    for tile in range(2):
        stage = [2, 4, tile * 3.2]
        camera = np.diag([1, -1, 1, 1])
        global_affine = np.eye(4)
        global_affine[2, 3] = 0.4
        datastore.save_local_stage_position_zyx_um(stage, camera, tile=tile, round=0)
        datastore.save_global_coord_xforms_um(
            global_affine, stage, datastore.voxel_size_zyx_um, tile=tile
        )
        for round_index in range(2):
            local = np.eye(4)
            if round_index == 1:
                local[2, 3] = 0.4
            datastore.save_local_round_transform_zyx_um(
                local, tile=tile, round=round_index
            )
        image = np.zeros((4, 12, 16), dtype=np.uint16)
        image[2, 5, 5] = 30000 if tile == 0 else 15000
        datastore.save_local_corrected_image(image, tile=tile, round=0, **storage)
        datastore.save_local_deconvolved_image(
            image // 2, tile=tile, round=0, **storage
        )
        for bit in range(4):
            readout = np.roll(image, 1, axis=2) if bit in (1, 3) else image
            bit_storage = storage if bit % 2 == 0 else {}
            datastore.save_local_corrected_image(
                readout, tile=tile, bit=bit, **bit_storage
            )
            if bit == 0:
                datastore.save_local_deconvolved_image(readout * 2, tile=tile, bit=bit)
    if sharded:
        msim = fuseall._load_tile_multichannel_msim(
            datastore=datastore,
            tile_id=datastore.tile_ids[0],
            channel_ids=channel_ids,
            spacing_zyx_um=dict(zip("zyx", datastore.voxel_size_zyx_um, strict=True)),
        )
        sim = msi_utils.get_sim_from_msim(msim)
        assert spatial_image_utils.is_xarray_zarr_backed(sim)
        roi = (slice(1, 4), slice(3, 11), slice(5, 16))
        expected = [datastore.load_local_fiducial_image(0, 0, return_future=None)]
        expected.extend(
            datastore.load_local_readout_image(0, bit, return_future=None)
            for bit in datastore.bit_ids
        )
        for channel, source in enumerate(expected):
            np.testing.assert_array_equal(
                sim.isel(t=0, c=channel, z=roi[0], y=roi[1], x=roi[2]).values,
                source[roi].read().result(),
            )
    registration = DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=GlobalRegistrationConfig(fusion_workers=1),
    )
    registration.fuse_global_registered(create_max_proj_tiff=False)
    assert datastore.fused_image_path().parent == datastore.fused_scene_path()

    if sharded:
        result = CliRunner().invoke(
            fuseall.app,
            [
                str(datastore.datastore_path),
                "--write-ome-tiffs",
                "--output-chunk-zyx",
                "4",
                "12",
                "16",
                "--fusion-workers",
                "2",
                "--compression",
                "blosc-lz4",
                "--compression-level",
                "2",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
    else:
        fuseall.fuse_all_channels(
            datastore.datastore_path,
            write_ome_tiffs=True,
            output_chunk_zyx=(4, 12, 16),
            fusion_workers=1,
            compression="blosc-lz4",
            compression_level=2,
        )
    output = datastore.fused_tiff_path
    group = open_group(datastore.fused_image_path("all_channels"))
    image = group.ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    open_group(datastore.fused_scene_path("all_channels")).validate(strict=True)
    for dataset in image.multiscales[0].datasets:
        layout = group[dataset.path].metadata.model_dump()
        assert layout["chunk_grid"]["configuration"]["chunk_shape"][-3:] == [4, 12, 16]
        compressor = layout["codecs"][-1]
        assert compressor["name"] == "blosc"
        assert compressor["configuration"]["cname"] == "lz4"
        assert compressor["configuration"]["clevel"] == 2

    fused, metadata = datastore.load_global_fused_image(
        "all_channels", return_future=False
    )
    assert metadata["channel_names"] == channel_ids
    assert metadata["registration_provenance"]["sofima_applied"] is False
    channels = fused[0]
    peaks = [np.unravel_index(channel.argmax(), channel.shape) for channel in channels]
    assert all(peak == peaks[0] for peak in peaks)
    # The fiducial and first readout use their deconvolved products, while the
    # other readouts fall back to corrected products.
    maxima = [int(channel.max()) for channel in channels]
    assert maxima[1] == pytest.approx(4 * maxima[0], abs=4)
    assert maxima[2] == pytest.approx(2 * maxima[0], abs=4)
    stacks = load_fused_channels(datastore.datastore_path)
    full = next(
        stack for stack in stacks if stack.coords["c"][0] == "full_dataset: fiducial"
    )
    assert full.coords["c"] == [f"full_dataset: {name}" for name in channel_ids]
    np.testing.assert_array_equal(full[:], channels)
    for name, channel in zip(channel_ids, channels, strict=True):
        with tifffile.TiffFile(output / f"{name}.ome.tiff") as tiff:
            np.testing.assert_array_equal(tiff.asarray(), channel)
            assert tiff.ome_metadata is not None
            pixels = tifffile.xml2dict(tiff.ome_metadata)["OME"]["Image"]["Pixels"]
            assert pixels["Channel"]["Name"] == name
            assert pixels["PhysicalSizeZ"] == metadata["spacing_zyx_um"][0]
            np.testing.assert_allclose(
                [plane["PositionZ"] for plane in pixels["Plane"]],
                metadata["origin_zyx_um"][0]
                + np.arange(channel.shape[0]) * pixels["PhysicalSizeZ"],
            )


@pytest.mark.unit
def test_channel_global_transforms_follow_repository_conventions(
    image_datastore,
) -> None:
    """Bits from the same round share the rigid world transform in MVS.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    tile_position = np.asarray((2.0, 10.0, 20.0), dtype=np.float32)
    stage_camera = np.diag([1, -1, 1, 1]).astype(np.float32)
    refinement = np.eye(4, dtype=np.float32)
    refinement[2, 3] = 4.0
    moving = np.eye(4, dtype=np.float32)
    moving[1, 3] = 1.5
    datastore.save_local_stage_position_zyx_um(tile_position, stage_camera, 0, 0)
    datastore.save_global_coord_xforms_um(
        refinement, tile_position, datastore.voxel_size_zyx_um, 0
    )
    pixels = np.ones((4, 12, 16), dtype=np.uint16)
    datastore.save_local_corrected_image(pixels, tile=0, round=0)
    for bit in datastore.bit_ids:
        datastore.save_local_corrected_image(pixels, tile=0, bit=bit)
    datastore.save_local_round_transform_zyx_um(np.eye(4), tile=0, round=0)
    datastore.save_local_round_transform_zyx_um(moving, tile=0, round=1)
    chromatic = np.eye(4, dtype=np.float32)
    chromatic[2, 3] = 0.25
    datastore.save_chromatic_affine_transforms_zyx_um(
        {
            "estimator": "decoded_rna_on_bit_weighted_centroid_yx_affine_graph",
            "decode_run_key": "previous",
            "channels": {"red": {"wavelength_um": 0.67, "affine_zyx_um": chromatic}},
        }
    )
    msim = fuseall._load_tile_multichannel_msim(
        datastore=datastore,
        tile_id=datastore.tile_ids[0],
        channel_ids=["fiducial", *datastore.bit_ids],
        spacing_zyx_um=dict(zip("zyx", datastore.voxel_size_zyx_um, strict=True)),
    )
    transforms = msi_utils.get_transform_from_msim(msim, "global_registered")
    # Y reflection reverses the inverse 1.5 µm round shift in world coordinates.
    reference = np.diag([1.0, -1.0, 1.0, 1.0])
    reference[2, 3] = 4.0
    shifted = reference.copy()
    shifted[1, 3] = 1.5
    expected = np.stack([reference, reference, shifted, reference, shifted])
    np.testing.assert_allclose(transforms, expected, atol=1e-6)


@pytest.mark.unit
def test_fuseall_rejects_gpu_option_before_loading_data(image_datastore):
    """Fuseall rejects GPU option before loading data.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    result = CliRunner().invoke(
        fuseall.app, [str(image_datastore.datastore_path), "--gpu-id", "0"]
    )
    assert result.exit_code == 2
    assert "No such option" in result.output


@pytest.mark.unit
@pytest.mark.parametrize(
    "options",
    [
        ["--compression", "none"],
        ["--compression", "unknown"],
        ["--compression-level", "0"],
        ["--compression-level", "10"],
    ],
)
def test_fuseall_rejects_invalid_compression_before_loading_data(
    image_datastore, options: list[str]
) -> None:
    """Fuseall rejects invalid compression before loading data.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    options : list[str]
        Invalid command-line compression options.
    """
    result = CliRunner().invoke(
        fuseall.app, [str(image_datastore.datastore_path), *options]
    )

    assert result.exit_code == 2
    assert "Invalid value" in result.output
