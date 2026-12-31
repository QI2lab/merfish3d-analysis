"""Register a complete acquisition from corrected pixels to the fused world grid."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from tensorstore import TensorStore
from tifffile import imread
from yaozarrs import open_group

from ist3d import istDatastore, istPreprocess
from ist3d.preprocess import GlobalRegistrationConfig
from ist3d.utils.chromatic import generate_channel_psfs


@pytest.fixture
def acquisition(image_datastore):
    """Acquire overlapping tiles with known stage error and round drift.

    Parameters
    ----------
    image_datastore : istDatastore
        Two tiles with four barcode bits and two stains in the final round.
    """
    store = image_datastore
    shifts = ((0, 0, 0), (1, 2, -2), (-1, -2, 2))
    beads = np.array([(10, 32, 32), (10, 96, 160)])
    store.voxel_size_zyx_um = [0.3, 0.1, 0.1]
    store.tile_overlap = 0.5
    wavelengths = [(0.488, 0.520), (0.635, 0.670), (0.561, 0.580)]
    psfs = generate_channel_psfs(
        num_z=21,
        voxel_size_zyx_um=tuple(store.voxel_size_zyx_um),
        wavelengths_um=[em for _, em in wavelengths],
    )
    store.channel_psfs = psfs
    rng = np.random.default_rng(41)
    fiducial = np.zeros((21, 128, 192), dtype=np.float32)
    points = rng.integers([4, 8, 8], [17, 120, 184], size=(1000, 3))
    fiducial[tuple(points.T)] = rng.uniform(10000, 60000, len(points))
    fiducial = gaussian_filter(fiducial, (0.7, 1.5, 1.5))
    emitters = np.zeros_like(fiducial)
    emitters[tuple(beads.T)] = 60000
    stains = [gaussian_filter(emitters * 100, (1, s, s)) for s in (4, 8)]
    angle = np.deg2rad(5)
    camera = np.eye(4)
    camera[1:3, 1:3] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    for tile, x0 in enumerate((0, 64)):
        storage = {"chunks": (7, 64, 64), "shards": (21, 128, 128)} if tile else {}
        # The second stage reading falls eight pixels short of the actual step.
        stage = [10, 20, 30 + tile * 5.6]
        for r, drift in enumerate(shifts):
            store.save_local_stage_position_zyx_um(stage, camera, tile, r)
            coords = np.indices((21, 128, 128), dtype=np.float32)
            coords -= np.asarray(drift)[:, None, None, None]
            if r == 1:
                coords[2] += 1.5 * np.sin(2 * np.pi * coords[1] / 128)
            channels = stains if r == 2 else (emitters, emitters)
            for c, volume in enumerate((fiducial, *channels)):
                source = map_coordinates(volume[:, :, x0 : x0 + 128], coords, order=1)
                image = fftconvolve(source, psfs[c], mode="same")
                native = rng.poisson(5 + image.clip(min=0)).astype(np.uint16)
                store.save_local_corrected_image(
                    native, tile, round=r, channel=c, psf_idx=c, **storage
                )
                store.save_local_wavelengths_um(
                    wavelengths[c], tile, round=r, channel=c
                )
    store.datastore_state = {"Corrected": True}
    return istDatastore(store.datastore_path), shifts, beads


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("image_datastore", ["registration"], indirect=True)
def test_register_all_tiles(gpu_count, acquisition):
    """Recover local and world coordinates and consume the saved results.

    Parameters
    ----------
    gpu_count : int
        Physical GPUs assigned to the spawned workers.
    acquisition : tuple
        Corrected datastore, round shifts and bead positions in ZYX pixels.
    """
    from ist3d.PixelDecoder import PixelDecoder
    from ist3d.viewer.models import WarpChainOptions
    from ist3d.viewer.warping import load_local_warped_image_channels

    store, shifts, beads = acquisition
    native_spacing = store.voxel_size_zyx_um
    processor = istPreprocess(
        store,
        decon_readout=True,
        overwrite_outputs=True,
        num_gpus=gpu_count,
        global_registration=True,
        global_registration_config=GlobalRegistrationConfig(
            registration_binning_zyx=(1, 2, 2), fusion_workers=1
        ),
    )
    processor.register_all_tiles()

    store = istDatastore(store.datastore_path)
    decoder = PixelDecoder(store, merfish_bits=store.num_bits, verbose=0)
    open_group(store.tile_scene_path).validate(strict=True)
    for flag in ("LocalRegistered", "GlobalRegistered", "Fused"):
        assert store.datastore_state[flag]
    for tile, tile_id in enumerate(store.tile_ids):
        for r in range(store.num_rounds):
            assert store.local_image_path(tile, "decon_data", round=r) is not None
        np.testing.assert_array_equal(
            store.load_local_round_transform_zyx_um(tile, 0), np.eye(4)
        )
        for r, shift in enumerate(shifts[1:], 1):
            local = store.load_local_round_transform_zyx_um(tile, r)
            assert local is not None
            np.testing.assert_allclose(local[:3, 3] / native_spacing, shift, atol=0.5)
            field = store.load_local_sofima_flow_field(
                tile=tile, round=r, return_future=False
            )
            assert field is not None
            flow, metadata = field
            assert isinstance(flow, np.ndarray)
            assert np.isfinite(flow).all()
            assert metadata["valid_flow_vectors"] > 0
            lazy = store.load_local_sofima_flow_field(
                tile=tile, round=r, return_future=None
            )
            assert lazy is not None and isinstance(lazy[0], TensorStore)
            region = np.s_[:, 1:, :, 1:]
            np.testing.assert_array_equal(lazy[0][region].read().result(), flow[region])

        rigid = load_local_warped_image_channels(
            store,
            tile_id,
            [store.round_ids[1]],
            ["corrected"],
            [],
            [],
            WarpChainOptions(sofima=False),
        )
        registered = load_local_warped_image_channels(
            store,
            tile_id,
            store.round_ids[:2],
            ["corrected"],
            [],
            [],
            WarpChainOptions(),
        )
        assert rigid.warnings == registered.warnings == []
        (affine_only,) = rigid.stack.data
        fixed, with_flow = registered.stack.data
        # Compare only the region between SOFIMA patch centers (10 x 32 x 32).
        interior = np.s_[5:-5, 16:-16, 16:-16]
        affine_error = np.mean((affine_only[interior] - fixed[interior]) ** 2)
        flow_error = np.mean((with_flow[interior] - fixed[interior]) ** 2)
        assert flow_error < 0.75 * affine_error

        for bit, bit_id in enumerate(store.bit_ids):
            image, prediction = store.load_local_decode_images(
                tile, bit, return_future=False
            )
            assert isinstance(image, np.ndarray) and isinstance(prediction, np.ndarray)
            assert prediction.shape == image.shape
            np.testing.assert_array_equal(
                image,
                store.load_local_deconvolved_image(tile, bit=bit, return_future=False),
            )
            spots = store.load_local_feature_predictor_spots(tile, bit)
            assert spots is not None and not spots.empty
            np.testing.assert_array_equal(spots["tile_idx"], tile)
            np.testing.assert_array_equal(spots["bit_idx"], bit + 1)
            assert prediction.max() > 0.5
            aligned, _ = decoder._load_registered_bit(tile, bit_id, gpu_id=0)
            peak = np.unravel_index(aligned.argmax(), aligned.shape)
            np.testing.assert_allclose(peak, beads[tile] - [0, 0, 64 * tile], atol=1)
        for r, c in store.auxiliary_channels:
            assert (
                store.local_image_path(tile, "decon_data", round=r, channel=c)
                is not None
            )
            assert (
                store.local_image_path(
                    tile, "feature_predictor_data", round=r, channel=c
                )
                is None
            )

    position = store.load_local_stage_position_zyx_um(0, 0)
    affine, _, _ = store.load_global_coord_xforms_um(1)
    assert position is not None and affine is not None
    stage, camera = position
    np.testing.assert_allclose(affine[:3, 3], camera[:3, :3] @ [0, 0, 0.8], atol=0.1)
    product = store.load_global_fused_image(return_future=False)
    projected = store.load_global_fiducial_projection(False)
    assert product is not None and projected is not None
    fused, grid = product
    assert isinstance(fused, np.ndarray)
    projection, _, origin, spacing = projected
    np.testing.assert_allclose(origin, grid["origin_zyx_um"])
    np.testing.assert_allclose(spacing, [0.3, 0.3, 0.3])
    np.testing.assert_array_equal(projection, fused.max(axis=0))
    np.testing.assert_array_equal(
        imread(store.fiducial_projection_tiff_path), projection
    )
    for role in store.segmentation_sources:
        product = store.load_global_fused_image(role, return_future=False)
        assert product is not None
        stain, attrs = product
        assert isinstance(stain, np.ndarray)
        assert stain.shape == fused.shape
        np.testing.assert_allclose(attrs["origin_zyx_um"], origin)
        for bead in beads:
            world = camera[:3, :3] @ (stage + bead * native_spacing)
            z, y, x = np.rint((world - origin) / spacing).astype(int)
            assert stain[z, y, x] > 0.8 * stain.max()
