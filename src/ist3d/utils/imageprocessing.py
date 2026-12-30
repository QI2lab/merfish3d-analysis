"""
Image processing functions for qi2lab 3D MERFISH.

This module provides hot-pixel correction, signal screening, and shading estimation.

"""

import gc
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import ArrayLike
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Iterable

    from tensorstore import Future

    from ist3d import istDatastore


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
    import cupy as cp
    from cupyx.scipy import ndimage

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


def estimate_shading(images: "Iterable[Future]") -> np.ndarray:
    """Autotune BaSiCPy and fit a flatfield for one optical channel.

    Parameters
    ----------
    images : Iterable[Future]
        Read futures yielding ZYX images. Pass a generator to load one stack at
        a time. Only YX maximum projections are retained for fitting.

    Returns
    -------
    shading_image : numpy.ndarray
        Float32 YX flatfield normalized to a maximum of one.
    """
    import cupy as cp
    from basicpy import BaSiC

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
        fitting_mode="approximate",
        get_darkfield=False,
        sort_intensity=True,
        working_size=working_size,
    )
    # Always autotune before fitting. Each channel needs its own smoothness.
    basic.autotune(maxz_images)
    basic.fit(maxz_images)
    flatfield = basic.flatfield.astype(np.float32)
    shading_correction = flatfield / flatfield.max()

    del basic
    gc.collect()

    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()

    return shading_correction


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
    datastore: "istDatastore",
    max_flatfield_images: int = 100,
    *,
    output_path: Path | None = None,
) -> np.ndarray:
    """Estimate and store optical-channel flatfields and correct native images.

    Parameters
    ----------
    datastore : istDatastore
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
        if image_has_signal(cast("np.ndarray", image)):
            fiducial_tiles.append(tile)
        del image
    datastore.flatfield_tile_ids = fiducial_tiles
    if not fiducial_tiles:
        raise ValueError("No fiducial tiles contain signal above background.")
    if len(fiducial_tiles) < min(datastore.num_tiles, max_flatfield_images):
        warnings.warn(
            f"Only {len(fiducial_tiles)} fiducial tiles contain signal; using all available signal tiles.",
            stacklevel=2,
        )

    rng = np.random.default_rng(0)
    count = min(len(fiducial_tiles), max_flatfield_images)
    maps = []
    for channel, (training, targets) in enumerate(
        tqdm(datastore.flatfield_rounds, desc="channel flatfields")
    ):
        if not training:
            maps.append(np.ones_like(maps[0]))
            continue

        # Sample each tile once and spread readout samples evenly across rounds.
        tiles = rng.choice(fiducial_tiles, size=count, replace=False)
        rounds = np.resize(rng.permutation(training), count)
        if channel:
            rng.shuffle(rounds)
        illumination = estimate_shading(
            cast(
                "Future",
                datastore.load_local_corrected_image(tile, round=r, channel=channel),
            )
            for tile, r in zip(tiles.tolist(), rounds.tolist(), strict=True)
        )
        maps.append(illumination)
        for r in tqdm(targets, desc="channel images", leave=False):
            for tile in range(datastore.num_tiles):
                image = datastore.load_local_corrected_image(
                    tile, round=r, channel=channel, return_future=False
                )
                corrected = _apply_illumination(cast("np.ndarray", image), illumination)
                datastore.save_local_shaded_image(corrected, tile, r, channel)
                del image, corrected
        gc.collect()

    illuminations = np.asarray(maps, dtype=np.float32)
    datastore.channel_shading_maps = illuminations
    if output_path is not None:
        datastore.save_calibrated_tiff(illuminations, output_path)
    return illuminations
