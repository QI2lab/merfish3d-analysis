"""Public image readers and writers must preserve their documented I/O modes."""

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from tensorstore import Future, TensorStore
from tifffile import TiffFile, xml2dict
from yaozarrs import open_group, v06

from ist3d import istDatastore
from ist3d.storage._scene_update import read_scene


@pytest.mark.unit
@pytest.mark.parametrize("run", [".", "..", "../outside"])
def test_decoded_run_name_cannot_escape_its_product_folder(image_datastore, run):
    """Decoded run name cannot escape its product folder.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    run : str
        Invalid decoding-run name.
    """

    with pytest.raises(ValueError, match="single run name"):
        image_datastore.save_local_decoded_spots(
            pd.DataFrame({"gene_id": ["gene"]}), tile=0, decode_run_key=run
        )


@pytest.mark.unit
@pytest.mark.parametrize("string_dtype", [None, "string"])
def test_decoded_spots_reopen_by_tile_and_run(
    image_datastore: istDatastore, string_dtype: str | None
) -> None:
    """Read complete and filtered spot tables from default and named runs.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    string_dtype : str or None
        Pandas dtype for gene identifiers.
    """
    assert image_datastore.load_global_filtered_decoded_spots() is None
    features = pd.DataFrame(
        {
            "gene_id": pd.Series(["gene1", "gene2"], dtype=string_dtype),
            "global_x": [1.0, 2.0],
            "cell_id": pd.Series([1, pd.NA], dtype="Int64"),
        }
    )
    tables = {None: features, "run1": features.assign(global_x=[3.0, 4.0])}
    for run, features in tables.items():
        for tile in range(image_datastore.num_tiles):
            image_datastore.save_local_decoded_spots(features.iloc[[tile]], tile, run)
        image_datastore.save_global_filtered_decoded_spots(features, run)

    reopened = istDatastore(image_datastore.datastore_path)
    for run, features in tables.items():
        for tile in range(reopened.num_tiles):
            expected = features.iloc[[tile]].reset_index(drop=True)
            assert expected.equals(reopened.load_local_decoded_spots(tile, run))
        assert features.equals(reopened.load_global_filtered_decoded_spots(run))
        selected = reopened.load_global_filtered_decoded_spots(
            run, gene_ids=["gene2"], columns=["global_x"]
        )
        assert features.loc[[1], ["global_x"]].reset_index(drop=True).equals(selected)

    export = (
        reopened.datastore_path
        / "codewords/global_filtered/runs/run1/decoded_features.csv.gz"
    )
    assert pd.read_csv(export).global_x.tolist() == [3.0, 4.0]


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["single_readout"], indirect=True)
def test_calibration_images_reopen_in_channel_order(
    image_datastore: istDatastore,
) -> None:
    """Camera maps and PSFs retain their values, axes and channel assignments.

    Parameters
    ----------
    image_datastore : istDatastore
        Acquisition with a fiducial channel and one readout.
    """
    datastore = image_datastore
    assert datastore.noise_map is None
    assert datastore.channel_shading_maps is None
    assert datastore.channel_psfs is None
    noise = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    shading = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 10 + 1
    psfs = [
        np.arange(27, dtype=np.float32).reshape(3, 3, 3),
        np.arange(45, dtype=np.float32).reshape(5, 3, 3) + 100,
    ]
    datastore.voxel_size_zyx_um = np.array([0.31561, 0.108, 0.108], dtype=np.float32)
    datastore.noise_map = noise
    datastore.channel_shading_maps = shading
    datastore.channel_psfs = psfs
    wavelengths = (0.561, 0.59)
    datastore.save_local_wavelengths_um(wavelengths, tile=0, bit=0)
    datastore.save_local_corrected_image(
        np.ones((3, 3, 4), dtype=np.uint16),
        tile=0,
        bit=0,
        psf_idx=1,
        shading_correction=True,
    )

    for path in ("camera/camera_noise.ome.zarr", "shading/shading_maps.ome.zarr"):
        group = open_group(datastore.datastore_path / path).validate(strict=True)
        image = group.ome_metadata()
        assert isinstance(image, v06.Image)
        assert [axis.name for axis in image.multiscales[0].axes] == list("cyx")
        assert group.attrs["channel_indices"] == [0, 1]
    for index in range(len(psfs)):
        path = datastore.datastore_path / f"psfs/images/psf_{index:03d}.ome.zarr"
        group = open_group(path).validate(strict=True)
        image = group.ome_metadata()
        assert isinstance(image, v06.Image)
        assert [axis.name for axis in image.multiscales[0].axes] == list("zyx")
        assert group.attrs["psf_idx"] == index
        scale = image.multiscales[0].datasets[0].scale_transform
        assert scale is not None and scale.scale == datastore.voxel_size_zyx_um

    reopened = istDatastore(datastore.datastore_path)
    assert reopened.datastore_state["Calibrations"]
    assert reopened.voxel_size_zyx_um == [0.316, 0.108, 0.108]
    assert reopened.camera_model == "synthetic"
    assert reopened.binning == 1
    assert reopened.e_per_ADU == 1.0
    assert reopened.tile_overlap == 0.1
    assert reopened.microscope_type == "synthetic"
    assert reopened.na == 1.4
    assert reopened.ri == 1.5
    np.testing.assert_array_equal(reopened.noise_map, noise, strict=True)
    maps = reopened.channel_shading_maps
    assert maps is not None
    np.testing.assert_array_equal(maps, shading, strict=True)

    # Flatfield export uses the camera pixel size, independent of the Z step.
    output = reopened.datastore_path.parent / "illuminations.ome.tif"
    reopened.save_calibrated_tiff(maps, output)
    with TiffFile(output) as tiff:
        assert tiff.series[0].axes == "CYX"
        np.testing.assert_array_equal(tiff.asarray(), shading, strict=True)
        assert tiff.ome_metadata is not None
        pixels = xml2dict(tiff.ome_metadata)["OME"]["Image"]["Pixels"]
        assert pixels["PhysicalSizeX"] == pixels["PhysicalSizeY"] == 0.108

    metadata = reopened.load_local_image_metadata(0, bit=0)
    assert metadata["psf_idx"] == 1
    assert metadata["shading_correction"] is True
    assert (metadata["excitation_um"], metadata["emission_um"]) == wavelengths
    loaded = reopened.channel_psfs
    assert loaded is not None
    for actual, expected in zip(loaded, psfs, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    reopened.channel_psfs = psfs[:1]
    for store in (reopened, istDatastore(datastore.datastore_path)):
        loaded = store.channel_psfs
        assert loaded is not None and len(loaded) == 1
        np.testing.assert_array_equal(loaded[0], psfs[0], strict=True)


@pytest.mark.unit
def test_single_camera_maps_preserve_axes_and_precision(tmp_path: Path) -> None:
    """Keep the YX camera offset and CYX flatfield consistent across reads.

    Parameters
    ----------
    tmp_path : Path
        Directory for the camera calibration.
    """
    datastore = istDatastore(tmp_path / "istdatastore")
    offset = np.full((3, 4), 99.7)
    flatfield = np.linspace(0.5, 1, 12, dtype=np.float32).reshape(3, 4)
    datastore.noise_map = offset
    datastore.channel_shading_maps = flatfield
    for store in (datastore, istDatastore(datastore.datastore_path)):
        np.testing.assert_array_equal(
            store.noise_map, offset.astype(np.float32), strict=True
        )
        np.testing.assert_array_equal(
            store.channel_shading_maps, flatfield[None], strict=True
        )


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(2, 3, 4), (3, 4)])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize(
    "image_name, selection, expected_frame",
    [
        ("corrected_data", {"round": 0}, "tile0000/reference"),
        ("corrected_data", {"round": 1}, "tile0000/round002/moving"),
        ("corrected_data", {"bit": 1}, "tile0000/round002/bit002/native"),
        ("decon_data", {"round": 1}, "tile0000/round002/moving"),
        ("decon_data", {"bit": 1}, "tile0000/round002/bit002/native"),
        ("feature_predictor_data", {"bit": 1}, "tile0000/round002/bit002/native"),
    ],
)
def test_native_images_are_published_in_the_acquisition_scene(
    image_datastore: istDatastore,
    image_name: str,
    selection: dict[str, int],
    expected_frame: str,
    shape: tuple[int, ...],
    sharded: bool,
) -> None:
    """Read native products on their acquisition grids after reopening.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    image_name : str
        Logical product name within the selected acquisition.
    selection : dict
        Round or bit selection for tile zero.
    expected_frame : str
        Target coordinate-system name for the image link.
    shape : tuple of int
        Input pixel shape in YX or ZYX order.
    sharded : bool
        Whether to use sharded array storage.
    """
    datastore = image_datastore
    spacing = [0.4, 0.108, 0.108]
    datastore.voxel_size_zyx_um = spacing
    pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    options = (
        {"chunks": (1, 2, 2)[-len(shape) :], "shards": (2, 4, 4)[-len(shape) :]}
        if sharded
        else {}
    )
    writer = (
        datastore.save_local_deconvolved_image
        if image_name == "decon_data"
        else datastore.save_local_corrected_image
    )
    writer(
        pixels,
        tile=0,
        round=selection.get("round"),
        bit=selection.get("bit"),
        **options,
    )
    if image_name == "feature_predictor_data":
        pixels = pixels.astype(np.float32) / pixels.size
        datastore.save_local_feature_predictor_image(
            pixels,
            tile=0,
            bit=selection["bit"],
            **options,
            source_image="corrected_data",
        )

    reopened = istDatastore(datastore.datastore_path)
    path = reopened.local_image_path(0, image_name, **selection)
    open_group(reopened.tile_scene_path).validate(strict=True)
    image_group = open_group(path)
    assert image_group.zarr_format == 3
    image = image_group.ome_metadata(strict=True)
    assert isinstance(image, v06.Image)
    multiscale = image.multiscales[0]
    assert [axis.name for axis in multiscale.axes] == list("zyx"[-len(shape) :])
    assert all(axis.unit == "micrometer" for axis in multiscale.axes)
    acquisition = (
        reopened.round_ids[selection["round"]]
        if "round" in selection
        else reopened.bit_ids[selection["bit"]]
    )
    link = read_scene(reopened.tile_scene_path).transforms[
        f"tile0000/{acquisition}/{image_name}"
    ]
    assert link.input is not None and link.input.path is not None
    assert reopened.tile_scene_path / link.input.path == path
    assert link.output == v06.CoordinateSystemRef(name=expected_frame)
    if len(shape) == 2:
        assert isinstance(link, v06.ProjectAxisTransformation)
        assert link.createdOutputs == [0]
    else:
        assert isinstance(link, v06.IdentityTransformation)
    grid = multiscale.datasets[0].transform
    assert isinstance(grid, v06.ScaleTransformation)
    np.testing.assert_allclose(grid.scale, spacing[-len(shape) :])
    reader = {
        "corrected_data": reopened.load_local_corrected_image,
        "decon_data": reopened.load_local_deconvolved_image,
        "feature_predictor_data": reopened.load_local_feature_predictor_image,
    }[image_name]
    future = reader(tile=0, return_future=True, **selection)
    assert isinstance(future, Future)
    np.testing.assert_array_equal(future.result(), pixels)
    eager = reader(tile=0, return_future=False, **selection)
    assert isinstance(eager, np.ndarray)
    np.testing.assert_array_equal(eager, pixels)
    lazy = reader(tile=0, return_future=None, **selection)
    assert isinstance(lazy, TensorStore)
    np.testing.assert_array_equal(lazy[..., 1:].read().result(), pixels[..., 1:])
    if sharded:
        assert lazy.chunk_layout.read_chunk.shape == options["chunks"]
        assert lazy.chunk_layout.write_chunk.shape == options["shards"]


@pytest.mark.unit
@pytest.mark.parametrize("round_index, bit", [(0, None), (None, 0)])
def test_native_image_selection_for_fusion(
    image_datastore: istDatastore, round_index: int | None, bit: int | None
) -> None:
    """Prefer deconvolution when present and allow fusion of corrected pixels.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    round_index : int or None
        Fiducial round index, or None for a readout.
    bit : int or None
        Readout bit index, or None for a fiducial.
    """
    corrected = np.ones((2, 3, 4), dtype=np.uint16)
    store = image_datastore
    store.save_local_corrected_image(corrected, tile=0, round=round_index, bit=bit)
    reader = (
        store.load_local_fiducial_image
        if bit is None
        else store.load_local_readout_image
    )
    np.testing.assert_array_equal(reader(0, 0, return_future=False), corrected)

    store.save_local_deconvolved_image(
        2 * corrected, tile=0, round=round_index, bit=bit
    )
    store.save_local_corrected_image(3 * corrected, tile=0, round=round_index, bit=bit)
    np.testing.assert_array_equal(reader(0, 0, return_future=False), 2 * corrected)

    reopened = istDatastore(store.datastore_path)
    preferred = reopened.load_local_fusion_image(0, round=round_index, bit=bit)
    original = reopened.load_local_fusion_image(
        0, round=round_index, bit=bit, decon_fiducial=False, decon_readout=False
    )
    np.testing.assert_array_equal(preferred[:], 2 * corrected)
    np.testing.assert_array_equal(original[:], 3 * corrected)


@pytest.mark.unit
@pytest.mark.parametrize("image_datastore", ["repeated_bit"], indirect=True)
def test_chromatic_calibration_tracks_each_tile_and_late_wavelengths(
    image_datastore: istDatastore,
) -> None:
    """Apply the optimizer fit to repeated bits as tile wavelengths arrive.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    """
    from ist3d.utils.decode_warping import load_optimizer_chromatic_affine

    datastore = image_datastore
    red = (0.63, 0.67)
    green = (0.53, 0.58)
    assert datastore.load_local_wavelengths_um(tile=1, bit=0) is None
    datastore.save_local_wavelengths_um(red, tile=0, bit=0)
    affine = np.eye(4)
    affine[1, 2] = 0.1
    affine[1, 3] = 1 / 3
    calibration = {
        "estimator": "decoded_rna_on_bit_weighted_centroid_yx_affine_graph",
        "reference_wavelength_um": 0.58,
        "channels": {
            "green": {"wavelength_um": 0.58, "affine_zyx_um": np.eye(4)},
            "red": {"wavelength_um": 0.67, "affine_zyx_um": affine},
        },
    }
    datastore.save_chromatic_affine_transforms_zyx_um(calibration)
    transforms = read_scene(datastore.tile_scene_path).transforms
    for r in ("round001", "round003"):
        fitted = transforms[f"tile0000/{r}/bit001/chromatic"]
        pending = transforms[f"tile0001/{r}/bit001/chromatic"]
        assert isinstance(fitted, v06.AffineTransformation)
        np.testing.assert_allclose(np.asarray(fitted.affine), affine[:3])
        assert isinstance(pending, v06.IdentityTransformation)

    # Correct tile 0's first emission and supply tile 1's for the first time.
    wavelengths = [(green, red, green, green), (red, red, green, green)]
    for tile, channels in enumerate(wavelengths):
        for bit, pair in enumerate(channels):
            datastore.save_local_wavelengths_um(pair, tile=tile, bit=bit)

    reopened = istDatastore(datastore.datastore_path)
    open_group(reopened.tile_scene_path).validate(strict=True)
    transforms = read_scene(reopened.tile_scene_path).transforms
    np.testing.assert_allclose(
        reopened.load_chromatic_affine_transform_zyx_um(wavelength_um=0.67), affine
    )
    # Decoding takes the first occurrence. Both rounds need the same correction.
    assert reopened.channel_rounds["bit001"] == "round001"
    acquisitions = [(reopened.channel_rounds[bit], bit) for bit in reopened.bit_ids]
    acquisitions.append(("round003", "bit001"))
    for tile, channels in zip(reopened.tile_ids, wavelengths, strict=True):
        by_bit = dict(zip(reopened.bit_ids, channels, strict=True))
        for round_id, bit in acquisitions:
            pair = by_bit[bit]
            assert reopened.load_local_wavelengths_um(tile=tile, bit=bit) == pair
            decoded = load_optimizer_chromatic_affine(reopened, wavelength_um=pair[1])
            np.testing.assert_allclose(decoded, affine if pair == red else np.eye(4))
            prefix = f"{tile}/{round_id}"
            name = f"{prefix}/{bit}/chromatic"
            assert transforms[name] == v06.AffineTransformation(
                name=name,
                input=v06.CoordinateSystemRef(name=f"{prefix}/{bit}/native"),
                output=v06.CoordinateSystemRef(name=f"{prefix}/moving"),
                affine=decoded[:3].tolist(),
            )

    # Only the optimizer fit affects decoding and the Scene transforms.
    calibration["estimator"] = "bead_calibration"
    reopened.save_chromatic_affine_transforms_zyx_um(calibration)
    decoded = load_optimizer_chromatic_affine(reopened, wavelength_um=0.67)
    np.testing.assert_array_equal(decoded, np.eye(4))
    link = read_scene(reopened.tile_scene_path).transforms[
        "tile0001/round001/bit001/chromatic"
    ]
    assert isinstance(link, v06.IdentityTransformation)


@pytest.mark.integration
@pytest.mark.parametrize("source", ["corrected_data", "decon_data", None])
def test_predictor_source_selects_readout_for_decoding_and_fusion(
    image_datastore: istDatastore,
    source: Literal["corrected_data", "decon_data"] | None,
) -> None:
    """Predictor source selects readout for decoding and fusion.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic acquisition datastore.
    source : str or None
        Recorded predictor input image name.
    """
    datastore = image_datastore
    corrected = np.full((3, 8, 10), 11, dtype=np.uint16)
    deconvolved = np.full_like(corrected, 23)
    datastore.save_local_corrected_image(corrected, tile=0, bit=0)
    datastore.save_local_deconvolved_image(deconvolved, tile=0, bit=0)
    scores = np.linspace(0, 1, corrected.size).reshape(corrected.shape)
    datastore.save_local_feature_predictor_image(
        scores, tile=0, bit=0, source_image=source
    )

    # Replacing the input leaves the prediction associated with the same product.
    if source == "corrected_data":
        expected = corrected + 1
        datastore.save_local_corrected_image(expected, tile=0, bit=0)
    else:
        expected = deconvolved + 1
        datastore.save_local_deconvolved_image(expected, tile=0, bit=0)

    datastore = istDatastore(datastore.datastore_path)
    readout, prediction = datastore.load_local_decode_images(0, 0, return_future=None)
    assert isinstance(readout, TensorStore)
    assert isinstance(prediction, TensorStore)
    np.testing.assert_array_equal(readout[1].read().result(), expected[1])
    np.testing.assert_array_equal(
        prediction[1].read().result(), scores[1].astype(np.float32), strict=True
    )
    np.testing.assert_array_equal(
        datastore.load_local_readout_image(0, 0, return_future=False), expected
    )
    np.testing.assert_array_equal(
        datastore.load_local_fusion_image(0, bit=0)[:], expected
    )

    # Wavelengths belong to the channel. Only the prediction records its input.
    products = {
        "decon_data": {},
        "feature_predictor_data": {"source_image": source} if source else {},
    }
    for name, metadata in products.items():
        path = datastore.local_image_path(0, name, bit=0)
        assert path is not None
        assert datastore.load_image_metadata(path) == metadata
        assert datastore.load_local_image_metadata(0, bit=0, image_name=name) == {
            **metadata,
            "excitation_um": 0.63,
            "emission_um": 0.67,
        }


@pytest.mark.unit
def test_normalizations_reopen_by_run_and_method(image_datastore: istDatastore) -> None:
    """Keep decoder parameters separate across methods and named runs.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic four-bit acquisition.
    """
    profiles: dict[
        Literal["global", "iterative", "cosid"], tuple[np.ndarray, np.ndarray]
    ] = {
        "global": (np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.float32)),
        "iterative": (
            np.full(4, 2, dtype=np.float32),
            np.full(4, 0.25, dtype=np.float32),
        ),
        "cosid": (np.arange(1, 5, dtype=np.float64), np.full(4, 0.8)),
    }
    runs = {None: 1, "comparison": 2}
    for run, scale in runs.items():
        for kind, (first, second) in profiles.items():
            assert image_datastore.load_decode_normalization_vectors(run, kind) == (
                None,
                None,
                None,
            )
            image_datastore.save_decode_normalization_vectors(
                run,
                kind,
                first * scale,
                second * scale,
                metadata={"method": kind, "scale": scale},
            )

    reopened = istDatastore(image_datastore.datastore_path)
    for run, scale in runs.items():
        for kind, (first, second) in profiles.items():
            foreground, background, metadata = (
                reopened.load_decode_normalization_vectors(run, kind)
            )
            np.testing.assert_array_equal(foreground, first * scale, strict=True)
            np.testing.assert_array_equal(background, second * scale, strict=True)
            assert metadata == {"method": kind, "scale": scale}


@pytest.mark.integration
def test_concurrent_normalization_writers_preserve_both_updates(
    image_datastore: istDatastore,
) -> None:
    """Two workers update different fits in the same normalization file.

    Parameters
    ----------
    image_datastore : istDatastore
        Synthetic four-bit acquisition.
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    fits: dict[Literal["global", "iterative"], tuple[np.ndarray, np.ndarray]] = {
        "global": (np.full(4, 10), np.ones(4)),
        "iterative": (np.ones(4), np.full(4, 10)),
    }
    for kind in fits:
        image_datastore.save_decode_normalization_vectors(
            None,
            kind,
            np.ones(4),
            np.zeros(4),
            decode_mode="2d",
            metadata={"source": kind},
        )
    # Open both stores before the workers start their short JSON updates.
    stores = (image_datastore, istDatastore(image_datastore.datastore_path))
    with ThreadPoolExecutor(max_workers=2, initializer=Barrier(2).wait) as executor:
        writes = [
            executor.submit(
                store.save_decode_normalization_vectors, None, kind, *fits[kind]
            )
            for store, kind in zip(stores, fits, strict=True)
        ]
        for write in writes:
            write.result()

    for kind, (first, second) in fits.items():
        foreground, background, metadata = (
            image_datastore.load_decode_normalization_vectors(None, kind)
        )
        np.testing.assert_array_equal(foreground, first)
        np.testing.assert_array_equal(background, second)
        assert metadata == {"source": kind}
    path = image_datastore.datastore_path / "codewords/normalization/default.json"
    assert json.loads(path.read_text())["decode_mode"] == "2d"
