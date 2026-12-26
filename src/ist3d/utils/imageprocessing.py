"""
Image processing functions for qi2lab 3D MERFISH.

This module provides hot-pixel correction, signal screening, and shading estimation.

"""

import gc
import io
import json
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Iterable

    from tensorstore import Future

    from ist3d.qi2labDataStore import qi2labDataStore


def replace_hot_pixels(
    noise_map: ArrayLike, data: ArrayLike, threshold: float = 375.0
) -> ArrayLike:
    """Replace hot pixels with median values surrounding them.

    Parameters
    ----------
    noise_map : ArrayLike
        YX camera darkfield or maximum projection identifying hot pixels.
    data : ArrayLike
        Image stack in ZYX order with the same YX shape as ``noise_map``.
    threshold : float, default = 375.0
        Hot-pixel cutoff in noise-map intensity units. Pixels above this value
        are replaced by their plane's 3-by-3 median.

    Returns
    -------
    data : ArrayLike
        hotpixel corrected data
    """
    # GPU
    import cupy as cp  # type: ignore
    from cupyx.scipy import ndimage  # type: ignore

    data = cp.asarray(data, dtype=cp.float32)
    noise_map = cp.asarray(noise_map, dtype=cp.float32)

    # threshold darkfield_image to generate bad pixel matrix
    hot_pixels = cp.squeeze(cp.asarray(noise_map))
    hot_pixels[hot_pixels <= threshold] = 0
    hot_pixels[hot_pixels > threshold] = 1
    hot_pixels = hot_pixels.astype(cp.float32)
    inverted_hot_pixels = cp.ones_like(hot_pixels) - hot_pixels.copy()

    data = cp.asarray(data, dtype=cp.float32)
    for z_idx in range(data.shape[0]):
        median = ndimage.median_filter(data[z_idx, :, :], size=3)
        data[z_idx, :] = inverted_hot_pixels * data[z_idx, :] + hot_pixels * median

    data[data < 0] = 0

    data = cp.asnumpy(data).astype(np.uint16)
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    return data


def image_has_signal(
    image: ArrayLike,
    *,
    mask: ArrayLike | None = None,
    background_sigma: float = 5.0,
    minimum_pixels: int = 9,
) -> bool:
    """Screen YX or ZYX data for connected signal above a robust background.

    Median-filter the Z maximum projection over 3x3 pixels to suppress isolated
    hot pixels. Require a connected region of at least ``minimum_pixels`` above
    median + ``background_sigma`` times the MAD-based noise estimate (1.4826 MAD).
    An optional YX mask restricts both background estimation and accepted signal.
    This is an intensity-contrast screen, not a calibrated significance test.
    Empty images/masks return False; invalid dimensions or nonfinite data raise.

    Parameters
    ----------
    image : ArrayLike or cupy.ndarray
        Image in YX or ZYX order. CuPy inputs are screened on the GPU.
    mask : ArrayLike or None, optional
        YX mask limiting the background and signal regions.
    background_sigma : float, optional
        Multiplier for the MAD-based background noise estimate.
    minimum_pixels : int, optional
        Minimum size of a connected foreground region.

    Returns
    -------
    bool
        Whether a connected region passes the signal threshold.

    Raises
    ------
    ValueError
        The image is not YX or ZYX, or its projection has nonfinite values.
    """
    if any(hasattr(array, "__cuda_array_interface__") for array in (image, mask)):
        import cupy as xp
        from cupyx.scipy.ndimage import label, median_filter
    else:
        from scipy.ndimage import label, median_filter

        xp = np

    image = xp.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError("Signal screening requires a YX or ZYX image.")
    if image.size == 0:
        return False
    projection = image.max(axis=0) if image.ndim == 3 else image
    if not xp.all(xp.isfinite(projection)):
        raise ValueError("Signal screening requires finite image values.")
    projection = median_filter(projection.astype(xp.float32), size=3)
    pixels = projection if mask is None else projection[xp.asarray(mask, dtype=bool)]
    if pixels.size == 0:
        return False
    background = xp.median(pixels)
    noise = 1.4826 * xp.median(xp.abs(pixels - background))
    foreground = projection > background + background_sigma * noise
    if mask is not None:
        foreground &= xp.asarray(mask, dtype=bool)
    labels, _ = label(foreground)
    return bool(xp.any(xp.bincount(labels.ravel())[1:] >= minimum_pixels))


def estimate_shading(images: "Iterable[Future]") -> ArrayLike:
    """Estimate shading using stack of images and BaSiCPy.

    Parameters
    ----------
    images : Iterable[Future]
        Read futures yielding ZYX images. Pass a generator to load one stack at
        a time. Only YX maximum projections are retained for fitting.

    Returns
    -------
    shading_image : ArrayLike
        estimated shading image
    """
    # GPU

    import cupy as cp  # type: ignore
    from basicpy import BaSiC  # type: ignore

    maxz_images = []
    for image in images:
        maxz_images.append(cp.squeeze(cp.max(image.result(), axis=0)))
        del image

    maxz_images = cp.asnumpy(maxz_images).astype(np.uint16)
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    working_size = [max(1, size // 2) for size in maxz_images.shape[-2:]]
    basic = BaSiC(
        get_darkfield=False,
        sort_intensity=True,
        working_size=working_size,
    )
    with redirect_stdout(io.StringIO()):
        basic.autotune(maxz_images[:])
        basic.fit(maxz_images[:])
    shading_correction = basic.flatfield.astype(np.float32) / np.max(
        basic.flatfield.astype(np.float32), axis=(0, 1)
    )

    del basic
    gc.collect()

    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    return shading_correction


def _readout_bit_ids(
    experiment_order: np.ndarray,
    channel_idx: int,
    bit_ids: list[str],
) -> list[str]:
    """Return bit IDs acquired through one readout channel.

    Parameters
    ----------
    experiment_order : numpy.ndarray
        Round-by-channel acquisition table containing one-based bit numbers.
    channel_idx : int
        Acquisition-table column for the selected readout channel.
    bit_ids : list[str]
        Ordered datastore bit identifiers indexed by one-based acquisition bits.
    """
    bit_numbers = np.asarray(experiment_order[:, channel_idx], dtype=np.int64)
    unique_bit_numbers = dict.fromkeys(int(bit_number) for bit_number in bit_numbers)

    channel_bit_ids = []
    for bit_number in unique_bit_numbers:
        if bit_number == 0:
            continue
        if bit_number < 1 or bit_number > len(bit_ids):
            raise ValueError(
                f"Invalid bit number {bit_number} in readout channel {channel_idx}."
            )
        channel_bit_ids.append(bit_ids[bit_number - 1])
    return channel_bit_ids


def _sample_readout_tile_bit_pairs(
    bit_ids: list[str],
    num_tiles: int,
    max_images: int,
    rng: np.random.Generator,
) -> list[tuple[int, str]]:
    """Assign unique sampled tile IDs across the bits for one dye.

    Parameters
    ----------
    bit_ids : list[str]
        Readout bit identifiers acquired with one dye.
    num_tiles : int
        Number of available acquisition tiles.
    max_images : int
        Maximum number of distinct tiles sampled for shading estimation.
    rng : numpy.random.Generator
        Random generator used to sample tiles and distribute bit identifiers.
    """
    if max_images < 1:
        raise ValueError("max_images must be at least 1.")
    if num_tiles < 1 or not bit_ids:
        raise ValueError("At least one tile and bit are required.")

    sample_count = min(num_tiles, max_images)
    tile_indices = rng.choice(num_tiles, size=sample_count, replace=False)
    bit_cycle = np.asarray(bit_ids, dtype=object)
    rng.shuffle(bit_cycle)
    sample_bit_ids = np.resize(bit_cycle, sample_count)
    rng.shuffle(sample_bit_ids)
    return [
        (int(tile_idx), str(bit_id))
        for tile_idx, bit_id in zip(tile_indices, sample_bit_ids, strict=True)
    ]


def _apply_illumination(
    image: np.ndarray, illumination: np.ndarray | None
) -> np.ndarray:
    """Apply a YX flatfield to camera-corrected pixels and return uint16.

    Parameters
    ----------
    image : numpy.ndarray
        YX or ZYX camera-corrected image.
    illumination : numpy.ndarray or None
        Relative YX illumination map; None skips division.
    """
    corrected = image.astype(np.float32)
    if illumination is not None:
        corrected = corrected / illumination
    return corrected.clip(0, 2**16 - 1).astype(np.uint16)


def estimate_and_apply_illumination(
    datastore: "qi2labDataStore",
    max_flatfield_images: int = 100,
    *,
    output_path: Path | None = None,
) -> np.ndarray:
    """Estimate optical-channel flatfields and correct all native images.

    Parameters
    ----------
    datastore : qi2labDataStore
        Camera-corrected acquisition.
    max_flatfield_images : int, default 100
        Maximum distinct signal-containing tiles sampled per optical channel.
        Fiducials use round one; readouts sample across the channel's bits.
    output_path : pathlib.Path or None, default None
        Optional CYX flatfield OME-TIFF in physical XY coordinates.

    Returns
    -------
    numpy.ndarray
        Float32 CYX illumination maps, normalized to maximum one.
    """
    if max_flatfield_images < 1:
        raise ValueError("max_flatfield_images must be at least 1.")

    fiducial_tiles = []
    for tile in tqdm(
        range(datastore.num_tiles), desc="fiducial flatfield data", leave=False
    ):
        image = datastore.load_local_corrected_image(tile, round=0, return_future=False)
        if image_has_signal(image):
            fiducial_tiles.append(tile)
        del image
    path = datastore.shading_flatfield_tile_ids_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([datastore.tile_ids[tile] for tile in fiducial_tiles]))
    if not fiducial_tiles:
        raise ValueError("No fiducial tiles contain signal above background.")
    if len(fiducial_tiles) < min(datastore.num_tiles, max_flatfield_images):
        warnings.warn(
            f"Only {len(fiducial_tiles)} fiducial tiles contain signal; using all available signal tiles.",
            stacklevel=2,
        )

    rng = np.random.default_rng(0)
    order = datastore.experiment_order.to_numpy()
    sampled_tiles = rng.choice(
        fiducial_tiles,
        size=min(len(fiducial_tiles), max_flatfield_images),
        replace=False,
    ).tolist()
    maps = []
    for channel in tqdm(range(order.shape[1]), desc="channel flatfields"):
        if channel == 0:
            selections = [{"round": r} for r in range(datastore.num_rounds)]
            samples = [(tile, {"round": 0}) for tile in sampled_tiles]
        else:
            bits = _readout_bit_ids(order, channel, list(datastore.bit_ids))
            auxiliary = [r for r, c in datastore.auxiliary_channels if c == channel]
            selections = [
                *({"bit": bit} for bit in bits),
                *({"round": r, "channel": channel} for r in auxiliary),
            ]
            training = {bit: {"bit": bit} for bit in bits} or {
                str(r): {"round": r, "channel": channel} for r in auxiliary
            }
            if not training:
                maps.append(np.ones_like(maps[0]))
                continue
            samples = [
                (fiducial_tiles[tile], training[key])
                for tile, key in _sample_readout_tile_bit_pairs(
                    list(training), len(fiducial_tiles), max_flatfield_images, rng
                )
            ]
        illumination = estimate_shading(
            datastore.load_local_corrected_image(tile, **selection)
            for tile, selection in samples
        )
        maps.append(illumination)
        for selection in tqdm(selections, desc="channel images", leave=False):
            for tile in range(datastore.num_tiles):
                image = datastore.load_local_corrected_image(
                    tile, return_future=False, **selection
                )
                corrected = _apply_illumination(image, illumination)
                datastore.save_local_corrected_image(
                    corrected,
                    tile,
                    psf_idx=channel,
                    gain_correction=True,
                    hotpixel_correction=False,
                    shading_correction=True,
                    **selection,
                )
                del image, corrected
        gc.collect()

    illuminations = np.asarray(maps, dtype=np.float32)
    if output_path is not None:
        from tifffile import imwrite

        _, dy, dx = map(float, datastore.voxel_size_zyx_um)
        imwrite(
            output_path,
            illuminations,
            bigtiff=True,
            compression="zlib",
            compressionargs={"level": 8},
            predictor=True,
            photometric="minisblack",
            resolutionunit="CENTIMETER",
            resolution=(1e4 / dx, 1e4 / dy),
            metadata={
                "axes": "CYX",
                "SignificantBits": 32,
                "PhysicalSizeX": dx,
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": dy,
                "PhysicalSizeYUnit": "µm",
            },
        )
    return illuminations
