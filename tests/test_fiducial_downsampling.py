"""Keep the fused segmentation grid, TIFF calibration, and ROI mapping aligned."""

import numpy as np
import pytest
from roifile import roiwrite
from tifffile import TiffFile, xml2dict
from yaozarrs import open_group, v06
from yaozarrs._zarr import ZarrArray

import ist3d.DataRegistration as registration_module
from ist3d import istDatastore
from ist3d.cli.qi2lab_microscopes import segment_fiducial
from ist3d.storage._scene_update import read_scene
from ist3d.storage.ome import read_array


@pytest.mark.integration
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_fiducial_fusion_tiff_and_rois_share_downsampled_grid(
    tmp_path, image_datastore: istDatastore
) -> None:
    """Map the projection, masks and outlines to the fused pixel grid.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory for test data.
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    datastore = image_datastore
    datastore.voxel_size_zyx_um = [0.315, 0.081, 0.081]
    data = np.random.default_rng(8).integers(0, 65536, (7, 140, 168), dtype=np.uint16)
    datastore.save_local_stage_position_zyx_um(
        [12, 100, 200], np.eye(4), tile=0, round=0
    )
    datastore.save_local_corrected_image(data, tile=0, round=0)
    registration = registration_module.DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=registration_module.GlobalRegistrationConfig(
            fusion_workers=1
        ),
    )
    registration.fuse_global_registered(create_max_proj_tiff=True)

    product = datastore.load_global_fused_image(return_future=False)
    assert product is not None
    fused, attributes = product
    assert isinstance(fused, np.ndarray)
    assert attributes["spacing_zyx_um"] == [0.315, 0.316, 0.316]
    np.testing.assert_allclose(attributes["origin_zyx_um"], [12, 100, 200])
    np.testing.assert_array_equal(attributes["affine_zyx_um"], np.eye(4))
    assert fused.shape[-3] == data.shape[0]
    np.testing.assert_allclose(
        fused.shape[-2:], np.asarray(data.shape[-2:]) * 0.081 / 0.316, atol=2
    )
    with TiffFile(datastore.fiducial_projection_tiff_path) as tif:
        projection = tif.asarray()
        np.testing.assert_array_equal(projection, fused.max(axis=0))
        assert tif.ome_metadata is not None
        pixels = xml2dict(tif.ome_metadata)["OME"]["Image"]["Pixels"]
        assert pixels["PhysicalSizeY"] == pixels["PhysicalSizeX"] == 0.316

    masks = np.zeros(projection.shape, dtype=np.uint16)
    masks[1:5, 2:6] = 1
    datastore.save_global_cellpose_segmentation_image(masks)
    pixel_roi_path = datastore.cellpose_pixel_rois_path
    rois = segment_fiducial.extract_pixel_rois(masks, np.array([1]))
    roiwrite(pixel_roi_path, rois)
    segment_fiducial.run_cellpose(
        tmp_path, outlines_only=True, roi_multiprocessing=False
    )
    np.testing.assert_array_equal(
        datastore.load_global_cellpose_segmentation_image(False), masks
    )
    projection_path = datastore.fiducial_projection_image_path()
    outlines = datastore.load_global_cellpose_roi_zip()
    assert outlines is not None
    xy = np.asarray(rois[0].coordinates())
    np.testing.assert_array_equal(xy.min(axis=0), [2, 1])
    np.testing.assert_array_equal(xy.max(axis=0), [5, 4])
    # This scene has an identity affine and starts at X=200, Y=100 microns.
    expected_xy = np.round([200, 100] + xy * 0.316, 2)
    np.testing.assert_allclose(outlines[1], expected_xy, atol=2e-5)

    # Re-exporting outlines must use exactly the same physical pixel scale.
    segment_fiducial.run_cellpose(
        tmp_path, outlines_only=True, roi_multiprocessing=False
    )
    exported = datastore.load_global_cellpose_roi_zip()
    assert exported is not None
    np.testing.assert_array_equal(exported[1], outlines[1])

    # A newly fused projection must not expose segmentation from the old image.
    outline_path = datastore.cellpose_outlines_path
    outline_path.parent.mkdir(parents=True, exist_ok=True)
    outline_path.write_text('{"type":"FeatureCollection","features":[]}')
    active_paths = [
        datastore.cellpose_pixel_rois_path,
        datastore.cellpose_global_rois_path,
        outline_path,
    ]
    registration.fuse_global_registered(create_max_proj_tiff=False)

    reopened = istDatastore(datastore.datastore_path)
    assert not reopened.datastore_state["SegmentedCells"]
    assert reopened.load_global_cellpose_segmentation_image(False) is None
    assert reopened.load_global_cellpose_roi_zip() is None
    assert reopened.load_global_cellpose_outlines() is None
    assert all(not path.exists() for path in active_paths)
    assert reopened.fiducial_projection_image_path() == projection_path
    with pytest.raises(FileNotFoundError, match="Saved pixel-space ROIs"):
        segment_fiducial.run_cellpose(tmp_path, outlines_only=True)


@pytest.mark.integration
@pytest.mark.parametrize("pre_registered", [False, True])
@pytest.mark.parametrize("image_datastore", ["one_tile"], indirect=True)
def test_single_tile_fusion_reopens_with_reflected_pixels_and_stage_origin(
    image_datastore, pre_registered
):
    """Single tile fusion reopens with reflected pixels and stage origin.

    Parameters
    ----------
    image_datastore : istDatastore
        Calibrated single-tile acquisition.
    pre_registered : bool
        Save an existing global transform before fusion.
    """

    datastore = image_datastore
    datastore.voxel_size_zyx_um = [1, 1, 1]
    camera = np.diag([1, -1, 1, 1])
    stage = np.array([10.004, 20.004, 30.004], dtype=np.float32)
    datastore.save_local_stage_position_zyx_um(stage, camera, tile=0, round=0)
    native = np.zeros((3, 10, 12), dtype=np.uint16)
    native[:, 2:-2, 2:-2] = np.arange(144).reshape(3, 6, 8) + 1
    datastore.save_local_corrected_image(native, tile=0, round=0)
    registration = registration_module.DataRegistration(
        datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=registration_module.GlobalRegistrationConfig(
            fusion_workers=1
        ),
    )
    if pre_registered:
        registration.global_register(create_max_proj_tiff=False)

    registration.fuse_global_registered(create_max_proj_tiff=True)
    datastore = istDatastore(datastore.datastore_path)

    fiducial_scene = datastore.fused_scene_path()
    assert fiducial_scene == datastore.datastore_path / "fiducial_fusion.ome.zarr"
    assert isinstance(
        open_group(fiducial_scene).validate(strict=True).ome_metadata(), v06.Scene
    )
    path = datastore.fused_image_path()
    assert path is not None and path.is_relative_to(fiducial_scene)
    assert (
        datastore.fiducial_projection_path
        == datastore.datastore_path / "fiducial_projection.ome.zarr"
    )
    assert not datastore.fused_scene_path("all_channels").exists()

    stored_affine, stored_origin, stored_spacing = (
        datastore.load_global_coord_xforms_um(tile=0)
    )
    position = datastore.load_local_stage_position_zyx_um(0, 0)
    assert position is not None
    stored_stage, stored_camera = position
    np.testing.assert_array_equal(stored_stage, stage)
    np.testing.assert_array_equal(stored_camera, camera)
    np.testing.assert_array_equal(stored_affine, np.eye(4))
    np.testing.assert_array_equal(stored_origin, [10, 20, 30])
    np.testing.assert_array_equal(stored_spacing, [1, 1, 1])
    product = datastore.load_global_fused_image(return_future=False)
    assert product is not None
    fused, attrs = product
    np.testing.assert_array_equal(fused, native[:, ::-1, :])
    np.testing.assert_array_equal(attrs["origin_zyx_um"], [10, -29, 30])
    # With Y reflected, native voxel (1, 2, 3) lands at fused voxel (1, 7, 3).
    fused_world = np.asarray(attrs["origin_zyx_um"]) + np.array([1, 7, 3])
    np.testing.assert_array_equal(fused_world, [11, -22, 33])
    projection = datastore.load_global_fiducial_projection(False)
    assert projection is not None
    _, _, projection_origin, projection_spacing = projection
    np.testing.assert_array_equal(
        (projection_origin + np.array([1, 7, 3]) * projection_spacing)[1:],
        fused_world[1:],
    )
    with TiffFile(datastore.fiducial_projection_tiff_path) as tif:
        np.testing.assert_array_equal(tif.asarray(), native[:, ::-1, :].max(axis=0))
    assert datastore.datastore_state["Fused"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("camera_angle_deg", "register_rounds", "sharded"),
    [
        pytest.param(0, False, False, id="axis-aligned"),
        pytest.param(5, False, False, id="rotated-camera"),
        pytest.param(
            5, True, False, marks=pytest.mark.gpu, id="rotated-camera-multiround"
        ),
        pytest.param(
            5,
            True,
            True,
            marks=pytest.mark.gpu,
            id="sharded-rotated-camera-multiround",
        ),
        pytest.param(
            0,
            False,
            True,
            id="sharded-axis-aligned",
        ),
    ],
)
def test_two_tile_registration_fuses_directly_to_zarr(
    image_datastore, camera_angle_deg, register_rounds, sharded
):
    """Check fused pixels and the direct ZYX world transform.

    Parameters
    ----------
    image_datastore : istDatastore
        Datastore fixture with two tiles and two rounds.
    camera_angle_deg : float
        Camera rotation in degrees about Z.
    register_rounds : bool
        Exercise the local affine and deformable registration paths.
    sharded : bool
        Store native tile pixels in sharded arrays.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates, shift
    from skimage.transform import downscale_local_mean

    volume = gaussian_filter(
        np.random.default_rng(41).random((54, 192, 288)), sigma=(2, 3, 3)
    )
    # Distinct fluorescent beads in the reference tile make the camera's
    # rotation observable in the fused pixels, independently of its metadata.
    beads = [(12, 80, 40), (24, 120, 50)]
    if register_rounds:
        beads.append((18, 100, 235))
    for z, y, x in beads:
        volume[z - 2 : z + 3, y - 2 : y + 3, x - 2 : x + 3] = 1
    angle = np.deg2rad(camera_angle_deg)
    camera = np.eye(4)
    camera[1:3, 1:3] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    tiles = [(0, 0, 30.0), (3, 96, 30.0 + 84 * 0.4)]
    for tile, (z_start, x_start, stage_x) in enumerate(tiles):
        image = (
            volume[z_start : z_start + 48, :, x_start : x_start + 192] * 60000
        ).astype(np.uint16)
        image[:, :4, :] = image[:, -4:, :] = 0
        image[:, :, :4] = image[:, :, -4:] = 0
        storage = {"chunks": (8, 64, 64), "shards": (48, 192, 192)} if sharded else {}
        image_datastore.save_local_corrected_image(image, tile=tile, round=0, **storage)
        if not register_rounds:
            image_datastore.save_local_deconvolved_image(
                image, tile=tile, round=0, **storage
            )
        image_datastore.save_local_stage_position_zyx_um(
            [10, 20, stage_x], camera, tile=tile, round=0
        )
        if register_rounds:
            image_datastore.save_local_stage_position_zyx_um(
                [10, 20, stage_x], camera, tile=tile, round=1
            )
            # A later round has a measured bulk shift and a small smooth local
            # distortion; its sparse readout spots undergo the same motion.
            spots = np.zeros(image.shape, dtype=np.float32)
            for bead_z, bead_y, bead_x in beads:
                local_z, local_x = bead_z - z_start, bead_x - x_start
                if (
                    4 <= local_z < image.shape[0] - 4
                    and 4 <= local_x < image.shape[2] - 4
                ):
                    spots[local_z, bead_y, local_x] = 60000
            spots = gaussian_filter(spots, sigma=(1, 1, 1))
            z, y, x = np.indices(image.shape, dtype=np.float32)
            x += 1.5 * np.sin(2 * np.pi * y / image.shape[1])
            for reference, selection in ((image, {"round": 1}), (spots, {"bit": 1})):
                translated = shift(
                    reference.astype(np.float32),
                    shift=(1, 2, -2),
                    order=1,
                    mode="constant",
                    cval=0,
                )
                moving = (
                    map_coordinates(
                        translated, (z, y, x), order=1, mode="constant", cval=0
                    )
                    .clip(0, 65535)
                    .astype(np.uint16)
                )
                image_datastore.save_local_corrected_image(
                    moving, tile=tile, **selection, **storage
                )
    open_group(image_datastore.tile_scene_path).validate(strict=True)
    scene = read_scene(image_datastore.tile_scene_path)
    image_name = "corrected_data" if register_rounds else "decon_data"
    for tile in image_datastore.tile_ids:
        path = image_datastore.local_image_path(tile, image_name, round=0)
        assert isinstance(open_group(path).ome_metadata(strict=True), v06.Image)
        link = scene.transforms[f"{tile}/round001/{image_name}"]
        assert link.output == v06.CoordinateSystemRef(name=f"{tile}/reference")

    registration = registration_module.DataRegistration(
        image_datastore,
        decon_fiducial=False,
        verbose=0,
        global_registration_config=registration_module.GlobalRegistrationConfig(
            fusion_workers=1
        ),
    )

    if register_rounds:
        registration.register_all_tiles(process_readouts=False)
    registration.global_register(create_max_proj_tiff=True)

    reopened = istDatastore(image_datastore.datastore_path)
    affine, _, _ = reopened.load_global_coord_xforms_um(tile=1)
    assert affine is not None
    np.testing.assert_allclose(affine[:3, 3], camera[:3, :3] @ [1.2, 0, 4.8], atol=0.2)
    if register_rounds:
        from ist3d.utils.decode_warping import warp_bit_image_to_reference
        from ist3d.viewer.models import WarpChainOptions
        from ist3d.viewer.warping import load_local_warped_image_channels

        open_group(reopened.tile_scene_path).validate(strict=True)
        transforms = read_scene(reopened.tile_scene_path).transforms
        for tile, (z_start, x_start, _) in enumerate(tiles):
            tile_id = reopened.tile_ids[tile]
            stage = transforms[f"{tile_id}/round001/stage"]
            camera_transform = transforms[f"{tile_id}/round001/camera"]
            moving_stage = transforms[f"{tile_id}/round002/stage"]
            moving_camera = transforms[f"{tile_id}/round002/camera"]
            global_transform = transforms[f"{tile_id}/global"]
            decoder_spacing = transforms[f"{tile_id}/decoder_spacing"]
            decoder_origin = transforms[f"{tile_id}/decoder_origin"]
            reference_local = transforms[f"{tile_id}/round001/local"]
            local = transforms[f"{tile_id}/round002/local"]
            chromatic = transforms[f"{tile_id}/round002/bit002/chromatic"]
            deformation = transforms[f"{tile_id}/round002/deformable"]
            to_pixels = transforms[f"{tile_id}/round002/deformable/to_pixels"]
            to_physical = transforms[f"{tile_id}/round002/deformable/to_physical"]
            assert isinstance(deformation, v06.DisplacementsTransformation)
            assert isinstance(chromatic, v06.IdentityTransformation)
            assert chromatic.output == local.input
            assert stage.output == camera_transform.input
            assert camera_transform.output == global_transform.input
            assert moving_stage.input == local.input
            assert moving_stage.output == moving_camera.input
            assert decoder_spacing.output == decoder_origin.input
            assert decoder_origin.output == camera_transform.input
            assert stage.input == to_pixels.input
            assert to_pixels.output == deformation.input
            assert deformation.output == to_physical.input
            assert to_physical.output == local.output
            assert isinstance(reference_local, v06.AffineTransformation)
            assert isinstance(moving_camera, v06.AffineTransformation)
            np.testing.assert_allclose(
                np.asarray(reference_local.affine), np.eye(4)[:3]
            )
            np.testing.assert_allclose(np.asarray(moving_camera.affine), camera[:3])
            local_transform = reopened.load_local_round_transform_zyx_um(tile, 1)
            assert local_transform is not None
            for actual, expected, tolerance in zip(
                local_transform[:3, 3], [0.4, 0.8, -0.8], [0.3, 0.2, 0.2], strict=True
            ):
                assert actual == pytest.approx(expected, abs=tolerance)
            field = reopened.load_local_sofima_flow_field(
                tile=tile, round=1, return_future=None
            )
            assert field is not None and field[1]["valid_flow_vectors"] > 0

            # Compare the viewer's rigid and deformable overlays on the same tile.
            rigid = load_local_warped_image_channels(
                reopened,
                tile_id,
                [reopened.round_ids[1]],
                ["corrected"],
                [],
                [],
                WarpChainOptions(sofima=False),
            )
            registered = load_local_warped_image_channels(
                reopened,
                tile_id,
                reopened.round_ids,
                ["corrected"],
                [],
                [],
                WarpChainOptions(),
            )
            assert rigid.warnings == registered.warnings == []
            (affine_only,) = rigid.stack.data
            fixed, with_flow = registered.stack.data
            # Ignore acquisition edges lost during the simulated displacement.
            interior = np.s_[6:-6, 10:-10, 10:-10]
            affine_error = np.mean((affine_only[interior] - fixed[interior]) ** 2)
            flow_error = np.mean((with_flow[interior] - fixed[interior]) ** 2)
            assert flow_error < 0.75 * affine_error, (tile_id, affine_error, flow_error)
            bit = reopened.bit_ids[1]
            readout = reopened.load_local_readout_image(tile, bit, return_future=False)
            wavelengths = reopened.load_local_wavelengths_um(tile, bit=bit)
            assert wavelengths is not None
            aligned = warp_bit_image_to_reference(
                readout,
                datastore=reopened,
                tile=tile,
                bit_id=bit,
                emission_wavelength_um=wavelengths[1],
            )
            for bead_z, bead_y, bead_x in beads:
                local_z, local_x = bead_z - z_start, bead_x - x_start
                if (
                    4 <= local_z < aligned.shape[0] - 4
                    and 4 <= local_x < aligned.shape[2] - 4
                ):
                    neighborhood = aligned[
                        local_z - 3 : local_z + 4,
                        bead_y - 3 : bead_y + 4,
                        local_x - 3 : local_x + 4,
                    ]
                    peak = np.array(
                        np.unravel_index(np.argmax(neighborhood), neighborhood.shape)
                    )
                    assert np.linalg.norm(peak - 3) <= 2
                    assert neighborhood.max() > 1000
    group = open_group(reopened.fused_image_path()).validate(strict=True)
    model = group.ome_metadata(strict=True)
    assert isinstance(model, v06.Image)
    scene_path = reopened.fused_scene_path()
    open_group(scene_path).validate(strict=True)
    scene = read_scene(scene_path)
    link = scene.transforms["fused/fiducial"]
    assert isinstance(link, v06.AffineTransformation)
    assert link.output == v06.CoordinateSystemRef(name="world")
    intrinsic_axes = model.multiscales[0].intrinsic_coordinate_system.axes
    assert intrinsic_axes == scene.systems["world"].axes
    assert [axis.name for axis in intrinsic_axes] == ["z", "y", "x"]
    datasets = model.multiscales[0].datasets
    full, reduced = (group[dataset.path] for dataset in datasets)
    assert isinstance(full, ZarrArray) and isinstance(reduced, ZarrArray)
    for array in (full, reduced):
        assert array.dimension_names == ["z", "y", "x"]
        blosc = array.metadata.model_dump()["codecs"][-1]
        assert blosc["name"] == "blosc"
        assert blosc["configuration"]["cname"] == "zstd"
        assert blosc["configuration"]["clevel"] == 1
        assert blosc["configuration"]["shuffle"] == "bitshuffle"
    loaded = reopened.load_global_fused_image(return_future=False)
    assert loaded is not None
    fused, attrs = loaded
    assert isinstance(fused, np.ndarray)
    fused_origin = attrs["origin_zyx_um"]
    fused_spacing = attrs["spacing_zyx_um"]
    np.testing.assert_array_equal(attrs["affine_zyx_um"], np.eye(4))
    np.testing.assert_allclose(fused_spacing, [0.4, 0.4, 0.4])
    np.testing.assert_allclose(np.asarray(link.affine)[:, :3], np.eye(3))
    np.testing.assert_allclose(np.asarray(link.affine)[:, 3], fused_origin)
    assert datasets[0].scale_transform == v06.ScaleTransformation(scale=fused_spacing)
    assert datasets[0].translation_transform == v06.TranslationTransformation(
        translation=[0, 0, 0]
    )
    scale = datasets[1].scale_transform
    translation = datasets[1].translation_transform
    assert scale is not None and translation is not None
    np.testing.assert_allclose(
        translation.translation, (np.asarray(scale.scale) - fused_spacing) / 2
    )
    assert fused.ndim == 3
    assert fused.shape[2] > 192
    assert fused.max() > 0
    if camera_angle_deg == 0:
        np.testing.assert_allclose(fused_origin, [10, 20, 30])
        expected = (volume[5:35, 10:80, 10:80] * 60000).astype(np.uint16)
        np.testing.assert_allclose(fused[5:35, 10:80, 10:80], expected, atol=2, rtol=0)
    else:
        reference_affine, _, _ = reopened.load_global_coord_xforms_um(tile=0)
        assert reference_affine is not None
        np.testing.assert_allclose(reference_affine, np.eye(4), atol=1e-6)
        for bead in beads:
            source_um = np.array([10, 20, 30]) + np.array(bead) * 0.4
            expected_um = (camera @ np.r_[source_um, 1])[:3]
            index = np.rint((expected_um - fused_origin) / fused_spacing).astype(int)
            neighborhood = fused[
                index[0] - 2 : index[0] + 3,
                index[1] - 2 : index[1] + 3,
                index[2] - 2 : index[2] + 3,
            ]
            assert neighborhood.shape == (5, 5, 5)
            assert neighborhood.max() > 50000
    pyramid = read_array(reduced, return_future=False)
    assert isinstance(pyramid, np.ndarray)
    # Rotation can make the fused field tall enough for MVS to reduce Y too.
    _, ny, nx = pyramid.shape
    sy = fused.shape[1] // ny
    trimmed = fused[:, : ny * sy, : nx * 2]
    expected_pyramid = downscale_local_mean(trimmed, (1, sy, 2))
    np.testing.assert_array_equal(pyramid, expected_pyramid.astype(fused.dtype))
    with TiffFile(reopened.fiducial_projection_tiff_path) as tif:
        np.testing.assert_array_equal(tif.asarray(), fused.max(axis=0))
    assert reopened.datastore_state["Fused"]


@pytest.mark.unit
def test_single_tile_fiducial_publication_preserves_world_grid(image_datastore):
    """Single tile fiducial publication preserves world grid.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """

    datastore = image_datastore
    pixels = np.random.default_rng(7).poisson(100, (4, 12, 16)).astype(np.uint16)
    datastore.save_local_corrected_image(pixels, tile=0, round=0)
    fiducial = datastore.load_local_fiducial_image(tile=0, round=0, return_future=False)
    origin = [10, 20, 30]
    spacing = datastore.voxel_size_zyx_um
    datastore.save_global_fused_image(fiducial, np.eye(4), origin, spacing)

    path = datastore.fused_image_path()
    image = open_group(path).validate(strict=True).ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    scene_path = datastore.fused_scene_path()
    open_group(scene_path).validate(strict=True)
    edge = read_scene(scene_path).transforms["fused/fiducial"]
    assert edge.output == v06.CoordinateSystemRef(name="world")
    assert isinstance(edge, v06.AffineTransformation)
    np.testing.assert_array_equal(edge.affine, np.eye(4)[:3])
    loaded, attrs = datastore.load_global_fused_image(return_future=False)
    np.testing.assert_array_equal(loaded, pixels)
    np.testing.assert_array_equal(attrs["affine_zyx_um"], np.eye(4))
    np.testing.assert_array_equal(attrs["origin_zyx_um"], origin)
    np.testing.assert_array_equal(attrs["spacing_zyx_um"], spacing)
