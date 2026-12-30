"""Lazy TensorStore-backed array view for multiview-stitcher."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import tensorstore as ts
import zarr
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype
from zarr.core.chunk_grids import ChunkGrid, ChunkSpec
from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding
from zarr.storage import MemoryStore
from zarr.storage._utils import _normalize_byte_range_index

if TYPE_CHECKING:
    from yaozarrs._zarr import ZarrArray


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


def mvs_array(arrays: Sequence["ZarrArray"]) -> zarr.Array:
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
