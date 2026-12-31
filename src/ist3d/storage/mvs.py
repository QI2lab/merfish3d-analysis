"""Adapt native datastore images and write multiview-stitcher fusions."""

from __future__ import annotations

import os
from dataclasses import replace
from math import ceil
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import tensorstore as ts
import zarr
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype
from zarr.core.chunk_grids import ChunkGrid, ChunkSpec
from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding
from zarr.storage import MemoryStore
from zarr.storage._utils import _normalize_byte_range_index

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike
    from xarray import DataTree
    from yaozarrs._zarr import ZarrArray
    from zarr.abc.store import ByteRequest
    from zarr.types import ArrayV3

    from ist3d import istDatastore


class _TensorStoreChunkView(MemoryStore):
    """Expose inner chunks because MVS cannot expand sharded Zarr arrays yet.

    Parameters
    ----------
    source : tensorstore.TensorStore
        Lazily opened source image array.
    chunks : tuple of int
        Read chunk shape in source axis order.
    """

    supports_writes = False
    supports_deletes = False
    supports_listing = False

    # Only metadata lives in memory. Pixel reads must go through async get().
    _supports_sync_io = False
    __hash__ = object.__hash__

    def __init__(self, source: ts.TensorStore, chunks: tuple[int, ...]) -> None:
        """Expose source pixels as uncompressed Zarr chunks.

        Parameters
        ----------
        source : tensorstore.TensorStore
            Native image or lazy channel stack.
        chunks : tuple of int
            Read chunk shape in source axis order.
        """
        self.source = source
        self.dtype = np.dtype(source.dtype.numpy_dtype).newbyteorder("<")
        # Let Zarr describe a plain, uncompressed array with the inner read grid.
        view = zarr.create_array(
            store=None,
            shape=source.shape,
            dtype=self.dtype,
            chunks=chunks,
            dimension_names=source.domain.labels,
            compressors=None,
        )
        self.grid = ChunkGrid.from_metadata(view.metadata)
        super().__init__(
            view.metadata.to_buffer_dict(default_buffer_prototype()), read_only=True
        )

    def __eq__(self, other: object) -> bool:
        """Distinguish image stores with identical grid metadata.

        Parameters
        ----------
        other : object
            Store being compared by Zarr.
        """
        return self is other

    def _chunk(self, key: str) -> ChunkSpec | None:
        """Resolve a virtual chunk without reading pixels.

        Parameters
        ----------
        key : str
            Zarr metadata or chunk key.
        """
        if not key.startswith("c/"):
            return None
        return self.grid[DefaultChunkKeyEncoding().decode_chunk_key(key)]

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read a metadata value or lazily encode one TensorStore chunk.

        Parameters
        ----------
        key : str
            Zarr metadata or chunk key to read from the view.
        prototype : zarr.core.buffer.BufferPrototype or None, default None
            Buffer implementation used for the returned bytes.
        byte_range : zarr.abc.store.ByteRequest or None, default None
            Requested byte range within the value, or None for the entire value.
        """
        chunk = self._chunk(key)
        if chunk is None:
            return await super().get(key, prototype, byte_range)
        pixels = await self.source[chunk.slices].read()
        if chunk.is_boundary:
            # Zarr decodes complete chunks even at the image boundary.
            padded = np.zeros(chunk.codec_shape, dtype=self.dtype)
            padded[tuple(slice(size) for size in pixels.shape)] = pixels
            pixels = padded

        prototype = prototype or default_buffer_prototype()
        data = prototype.buffer.from_bytes(
            pixels.astype(self.dtype, copy=False).tobytes()
        )
        start, stop = _normalize_byte_range_index(data, byte_range)
        return data[start:stop]

    async def exists(self, key: str) -> bool:
        """Check whether a metadata value or chunk is available.

        Parameters
        ----------
        key : str
            Zarr metadata or chunk key whose presence is checked.
        """
        return self._chunk(key) is not None or await super().exists(key)


def mvs_array(arrays: Sequence[ZarrArray]) -> zarr.Array:
    """Expose a native image or a lazy channel stack to multiview-stitcher.

    Parameters
    ----------
    arrays : sequence of yaozarrs ZarrArray
        One native image, or the fiducial followed by readouts in bit order.
    """
    if len(arrays) == 1:
        array = arrays[0]
        codecs = getattr(array.metadata, "codecs", ())
        if not any(codec["name"] == "sharding_indexed" for codec in codecs):
            return array.to_zarr_python()
        source = array.to_tensorstore()
        chunks = cast("tuple[int, ...]", source.chunk_layout.read_chunk.shape)
    else:
        # MVS reads one channel at a time, even when native shard grids differ.
        sources = [array.to_tensorstore() for array in arrays]
        grids = [s.chunk_layout.read_chunk.shape for s in sources]
        chunks = (1, *map(min, zip(*grids, strict=True)))
        source = ts.stack(sources)[ts.d[0].label["c"]]
    return zarr.open_array(store=_TensorStoreChunkView(source, chunks), mode="r")


def tile_view(
    array: ArrayV3,
    spacing_zyx_um: Sequence[float],
    position_zyx_um: np.ndarray,
    affine: np.ndarray,
    *,
    transform_key: str = "stage_metadata",
    channel_names: list[str] | None = None,
) -> DataTree:
    """Place a lazy native image on the stage grid for multiview-stitcher.

    Parameters
    ----------
    array : zarr.Array
        Native image or channel stack from load_local_fusion_image.
    spacing_zyx_um : sequence of float
        Native voxel spacing in ZYX micrometers.
    position_zyx_um : numpy.ndarray
        First-round stage origin in ZYX micrometers.
    affine : numpy.ndarray
        Camera or composed world transform applied after stage translation.
    transform_key : str, default "stage_metadata"
        Name of the affine in the multiscale image.
    channel_names : list of str or None, default None
        Channel labels for the full-resolution fusion.
    """
    from multiview_stitcher import msi_utils, spatial_image_utils

    # MVS expands singleton axes without expanding Zarr v3 dimension names.
    # Keep the labels on the spatial image and leave the stored array intact.
    metadata = array.async_array.metadata
    view = zarr.Array(
        zarr.AsyncArray(replace(metadata, dimension_names=None), array.store_path)
    )
    sim = spatial_image_utils.get_sim_from_array(
        cast("ArrayLike", view),
        dims=metadata.dimension_names,
        scale=dict(zip("zyx", spacing_zyx_um, strict=True)),
        translation=dict(zip("zyx", np.round(position_zyx_um, 2), strict=True)),
        affine=affine,  # ty: ignore[invalid-argument-type]
        transform_key=transform_key,
        c_coords=channel_names,
    )
    return msi_utils.get_msim_from_sim(sim, scale_factors=[])


def _cleanup_fusion_worker_semaphore(name: str) -> None:
    """Unregister a worker semaphore even if another cleanup already removed it.

    Python 3.12 skips unregistering after an unlink race, leaving a stale
    entry in the standard resource tracker. Propagate other unlink errors.

    Parameters
    ----------
    name : str
        POSIX semaphore name registered by the worker resource tracker.
    """
    from multiprocessing.resource_tracker import unregister
    from multiprocessing.synchronize import sem_unlink  # ty: ignore[unresolved-import]

    try:
        sem_unlink(name)
    except FileNotFoundError:
        pass
    unregister(name, "semaphore")


def _configure_loky_fusion_worker() -> None:
    """Disable Loky's RSS recycler and tolerate already-unlinked semaphores."""
    from joblib.externals.loky import process_executor

    process_executor._USE_PSUTIL = False
    if os.name == "posix":
        from multiprocessing.synchronize import SemLock

        # Only change stdlib locks created inside the fusion worker.
        SemLock._cleanup = staticmethod(_cleanup_fusion_worker_semaphore)  # ty: ignore[unresolved-attribute]


def fusion_batch_options(fusion_workers: int | None = None) -> dict[str, Any]:
    """Use the same joblib workers for fusion and pyramid levels.

    Parameters
    ----------
    fusion_workers : int or None, default None
        Number of processes. None uses the available CPUs.
    """
    from joblib._parallel_backends import LokyBackend
    from multiview_stitcher.misc_utils import process_batch_using_joblib

    workers = fusion_workers or os.cpu_count() or 1
    backend = LokyBackend(
        idle_worker_timeout=24 * 60 * 60,
        inner_max_num_threads=1,
        initializer=_configure_loky_fusion_worker,
    )
    return {
        "batch_func": process_batch_using_joblib,
        "n_batch": 4 * workers,
        "batch_func_kwargs": {"n_jobs": workers, "backend": backend},
    }


def fuse_views_to_scene(
    datastore: istDatastore,
    msims: list[DataTree],
    *,
    fusion_type: str,
    batch_options: dict[str, Any],
    output_spacing: dict[str, float] | None = None,
    output_chunksize: dict[str, int] | None = None,
    compression: str = "blosc-zstd",
    compression_level: int = 1,
    extra_attributes: dict[str, Any] | None = None,
    verbose: bool = False,
    output_stack_properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse directly into a Scene and return the MVS world grid.

    Parameters
    ----------
    datastore : istDatastore
        Datastore receiving the fused image and its NGFF v0.6 metadata.
    msims : list
        Multiscale tile images with stored ``global_registered`` transforms.
    fusion_type : {'fiducial', 'nucleus', 'cell', 'all_channels'}
        Downsampled scalar volume or full-resolution multichannel product.
    batch_options : dict
        MVS batch function, batch size, and worker scheduling options.
    output_spacing : dict[str, float] or None
        ZYX spacing in micrometers. None uses the supplied grid or native spacing.
    output_chunksize : dict[str, int] or None
        Chunk lengths in pixels by spatial axis. None uses MVS defaults.
    compression : {'blosc-zstd', 'blosc-lz4', 'zstd'}
        Lossless codec used for fused pixels and pyramid levels.
    compression_level : int
        Compression effort from 1 through 9.
    extra_attributes : dict or None, default None
        Additional NGFF image attributes saved with the fused image.
    verbose : bool, default False
        Show progress while fusing blocks and writing pyramid levels.
    output_stack_properties : dict or None, default None
        Existing world grid (shape, origin and spacing keyed by spatial axes).
        None calculates the union of the input views.
    """
    from multiview_stitcher import fusion, misc_utils, msi_utils, ngff_utils
    from tqdm import tqdm
    from yaozarrs import v06
    from zarr.codecs import BloscCodec, BytesCodec, ZstdCodec

    multichannel = fusion_type == "all_channels"
    sims = [msi_utils.get_sim_from_msim(msim) for msim in msims]
    if not multichannel:
        # MVS adds a time and a channel axis to each single-round fiducial view.
        # Publish the volume in ZYX so it shares the Scene's world axes.
        sims = [sim.squeeze(("t", "c"), drop=True) for sim in sims]
    grid = fusion.process_output_stack_properties(
        sims,
        output_spacing=output_spacing,
        transform_key="global_registered",
        output_stack_properties=output_stack_properties,
    )
    spatial_dims = ("z", "y", "x")
    nonspatial_dims = ["t", "c"] if multichannel else []
    dims = [*nonspatial_dims, *spatial_dims]
    output_chunks = fusion.process_output_chunksize(sims, output_chunksize)
    level_shapes, relative_factors, absolute_factors = msi_utils.calc_resolution_levels(
        grid["shape"]
    )
    spacing = [float(grid["spacing"][dim]) for dim in spatial_dims]
    origin = np.array([grid["origin"][dim] for dim in spatial_dims], dtype=np.float32)
    metadata_grid = grid
    scene_affine = None
    if not multichannel:
        # Keep the pyramid offsets local and map the image origin to world in
        # the Scene. Napari uses the Scene affine for positioning.
        metadata_grid = {**grid, "origin": dict.fromkeys(spatial_dims, 0.0)}
        scene_affine = np.eye(4, dtype=np.float32)
        scene_affine[:3, 3] = origin
    # MVS can stop downsampling each axis at a different level. Keep its exact
    # per-level scales and bin centers in the NGFF 0.6 dataset sequences.
    transforms, axes = ngff_utils.calc_ngff_coordinate_transformations_and_axes(
        metadata_grid, absolute_factors, nsdims=nonspatial_dims
    )
    intrinsic = v06.CoordinateSystem(name="intrinsic", axes=axes)
    datasets = [
        v06.Dataset(
            path=str(level),
            coordinateTransformations=[
                v06.SequenceTransformation(
                    input=v06.CoordinateSystemRef(path=str(level)),
                    output=v06.CoordinateSystemRef(name=intrinsic.name),
                    transformations=steps,
                )
            ],
        )
        for level, steps in enumerate(transforms)
    ]
    image = v06.Image(
        multiscales=[v06.Multiscale(coordinateSystems=[intrinsic], datasets=datasets)]
    )
    if compression == "zstd":
        codec = ZstdCodec(level=compression_level)
    else:
        codec = BloscCodec(
            cname="lz4" if compression == "blosc-lz4" else "zstd",
            clevel=compression_level,
            shuffle="bitshuffle",
            typesize=sims[0].dtype.itemsize,
        )
    creation_kwargs = {
        "zarr_format": 3,
        "codecs": [BytesCodec(), codec],
        "dimension_names": dims,
    }
    output_zarr_path = datastore.add_fused_image(
        fusion_type,
        image,
        scene_affine=scene_affine,
        extra_attributes={
            **(extra_attributes or {}),
            "affine_zyx_um": np.eye(4).tolist(),
            "origin_zyx_um": origin.tolist(),
            "spacing_zyx_um": spacing,
        },
    )
    # The high-level MVS writer assumes TCZYX. Its block writer also handles ZYX.
    block_fusion = fusion.prepare_block_fusion(
        str(output_zarr_path / datasets[0].path),
        fuse_kwargs={
            "images": sims,
            "transform_key": "global_registered",
            "output_stack_properties": grid,
            "output_chunksize": output_chunks,
            "backend": "numpy",
        },
        zarr_array_creation_kwargs=creation_kwargs,
        verbose=verbose,
    )
    n_batch = batch_options["n_batch"]
    blocks = block_fusion["nblocks"]
    for batch in tqdm(
        misc_utils.ndindex_batches(blocks, n_batch),
        total=ceil(np.prod(blocks) / n_batch),
        desc="Fusing",
        disable=not verbose,
    ):
        batch_options["batch_func"](
            block_fusion["func"], batch, **batch_options["batch_func_kwargs"]
        )

    if len(datasets) == 1:
        return grid

    # MVS opens level zero lazily and downsamples each level from the previous one.
    previous_level = None
    for level, dataset in enumerate(datasets):
        shape = level_shapes[level]
        chunks = [1] * len(nonspatial_dims) + [
            min(output_chunks[dim], shape[dim]) for dim in spatial_dims
        ]
        previous_level = ngff_utils.write_and_return_downsampled_sim(
            previous_level,
            dims=dims,
            output_zarr_array_url=str(output_zarr_path / dataset.path),
            chunksizes=chunks,
            downscale_factors_per_spatial_dim=relative_factors[level],
            zarr_array_creation_kwargs=creation_kwargs,
            res_level=level,
            show_progressbar=verbose,
            **batch_options,
        )
    return grid
