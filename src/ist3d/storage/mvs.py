"""Lazy TensorStore-backed array view for multiview-stitcher."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import zarr
from tensorstore import TensorStore
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype, default_buffer_prototype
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
    metadata : dict[str, Any]
        Zarr v3 source array metadata, including shape and fill value.
    chunks : Sequence[int] or None, default None
        Requested view chunk shape in array-axis order, or None to use the
        source's inner read chunks.
    """

    supports_writes = False
    supports_deletes = False
    supports_listing = False

    # Only metadata lives in memory. Pixel reads must go through async get().
    _supports_sync_io = False
    __hash__ = object.__hash__

    def __init__(
        self,
        source: TensorStore,
        metadata: dict[str, Any],
        chunks: Sequence[int] | None = None,
    ) -> None:
        """Initialize a read-only TensorStore chunk view.

        Parameters
        ----------
        source : tensorstore.TensorStore
            Lazily opened source image array.
        metadata : dict[str, Any]
            Zarr v3 source array metadata, including shape and fill value.
        chunks : Sequence[int] or None, default None
            Requested view chunk shape in array-axis order, or None to use the
            source's inner read chunks.
        """
        self.source = source
        self.chunks = (
            tuple(chunks)
            if chunks is not None
            else cast("tuple[int, ...]", source.chunk_layout.read_chunk.shape)
        )
        self.fill_value = metadata["fill_value"]
        self.dtype = np.dtype(source.dtype.numpy_dtype).newbyteorder("<")
        # Let Zarr describe a plain, uncompressed array with the inner read grid.
        view = zarr.create_array(
            store=None,
            shape=source.shape,
            dtype=self.dtype,
            chunks=self.chunks,
            fill_value=self.fill_value,
            dimension_names=metadata.get("dimension_names"),
            compressors=None,
        )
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
        if not key.startswith("c/"):
            return await super().get(key, prototype, byte_range)

        coords = DefaultChunkKeyEncoding().decode_chunk_key(key)
        slices = tuple(
            slice(i * chunk, min((i + 1) * chunk, size))
            for i, chunk, size in zip(
                coords, self.chunks, self.source.shape, strict=True
            )
        )
        pixels = await self.source[slices].read()
        if pixels.shape != self.chunks:
            # Zarr decodes complete chunks even at the image boundary.
            padded = np.full(self.chunks, self.fill_value, dtype=self.dtype)
            padded[tuple(slice(0, size) for size in pixels.shape)] = pixels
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
        return key.startswith("c/") or await super().exists(key)


def mvs_array(array: "ZarrArray", chunks: Sequence[int] | None = None) -> zarr.Array:
    """Adapt sharded yaozarrs arrays for MVS singleton-axis and channel views.

    Parameters
    ----------
    array : yaozarrs._zarr.ZarrArray
        Native image dataset in acquisition axis order.
    chunks : Sequence[int] or None
        Requested view chunk shape, or None to use the native layout.

    Returns
    -------
    zarr.Array
        Lazy MVS-compatible view of the array.
    """
    metadata = array.metadata.model_dump(mode="json")
    if chunks is None and not any(
        codec["name"] == "sharding_indexed" for codec in metadata["codecs"]
    ):
        return array.to_zarr_python()
    return zarr.open_array(
        store=_TensorStoreChunkView(array.to_tensorstore(), metadata, chunks), mode="r"
    )


def shared_mvs_chunks(arrays: Sequence[zarr.Array]) -> tuple[int, ...] | None:
    """Match mixed channel views so MVS can concatenate them without loading them.

    Parameters
    ----------
    arrays : Sequence[zarr.Array]
        Native or TensorStore-backed image arrays to combine.

    Returns
    -------
    tuple[int, ...] or None
        Minimum chunk size along each axis, or None for native Zarr inputs.
    """
    if not any(isinstance(array.store, _TensorStoreChunkView) for array in arrays):
        return None
    return tuple(
        min(chunks) for chunks in zip(*(array.chunks for array in arrays), strict=True)
    )
