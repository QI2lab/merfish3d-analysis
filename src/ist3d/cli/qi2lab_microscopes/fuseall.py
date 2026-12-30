"""Fuse the first-round fiducial and all readout bits into one OME-Zarr."""

import gc
import json
import multiprocessing as mp
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import numpy as np
import typer
import xarray as xr
from multiview_stitcher import msi_utils
from tqdm import tqdm

from ist3d import istDatastore
from ist3d.DataRegistration import (
    _fuse_views_to_scene,
    _fusion_batch_options,
    _read_fiducial_sim,
)
from ist3d.utils.dataio import resolve_datastore_path
from ist3d.utils.local_registration import round_to_world_affine_zyx_um

if TYPE_CHECKING:
    from tensorstore import TensorStore

app = typer.Typer()
app.pretty_exceptions_enable = False


def export_ome_tiffs(datastore: istDatastore) -> None:
    """Export one calibrated ZYX OME-TIFF per fused channel.

    Parameters
    ----------
    datastore : istDatastore
        Datastore containing the full TCZYX fusion.
    """
    array, metadata = cast(
        "tuple[TensorStore, dict[str, Any]]",
        datastore.load_global_fused_image("all_channels", return_future=None),
    )
    z0, y0, x0 = metadata["origin_zyx_um"]
    z_step, pixel_size, _ = metadata["spacing_zyx_um"]
    registration = metadata["registration_provenance"]
    depth = array.shape[-3]
    planes = {
        "PositionX": [x0] * depth,
        "PositionXUnit": ["µm"] * depth,
        "PositionY": [y0] * depth,
        "PositionYUnit": ["µm"] * depth,
        "PositionZ": [z0 + z * z_step for z in range(depth)],
        "PositionZUnit": ["µm"] * depth,
    }
    for channel, name in enumerate(tqdm(metadata["channel_names"], desc="ome-tiff")):
        chain = [registration["stage_transform_key"]]
        if channel:
            chain.append(registration["local_transform"])
        chain.append(registration["global_transform_key"])
        datastore.save_calibrated_tiff(
            array[0, channel],
            datastore.fused_tiff_path / f"{name}.ome.tiff",
            pixel_size_um=pixel_size,
            metadata={
                "PhysicalSizeZ": z_step,
                "PhysicalSizeZUnit": "µm",
                "Channel": {"Name": [name]},
                "Plane": planes,
                "Description": json.dumps(
                    {
                        "affine_zyx_um": metadata["affine_zyx_um"],
                        "registration_chain": chain,
                    },
                    separators=(",", ":"),
                ),
            },
        )


def _load_tile_multichannel_msim(
    *,
    datastore: istDatastore,
    tile_id: str,
    channel_ids: list[str],
    spacing_zyx_um: dict[str, float],
) -> Any:
    """Build a lazy multichannel tile with a world affine for each round.

    Parameters
    ----------
    datastore : istDatastore
        Datastore providing image paths and registration metadata.
    tile_id : str
        Tile identifier.
    channel_ids : list[str]
        Fiducial followed by readout bits in output channel order.
    spacing_zyx_um : dict[str, float]
        Rounded physical voxel spacing keyed by Z, Y, and X.

    Returns
    -------
    MultiscaleSpatialImage
        First-round fiducial followed by the ordered bit images.
    """
    tile_position, stage_camera = cast(
        "tuple[np.ndarray, np.ndarray]",
        datastore.load_local_stage_position_zyx_um(tile_id, 0),
    )
    sim = _read_fiducial_sim(
        array=datastore.load_local_fusion_image(tile_id),
        scale=spacing_zyx_um,
        translation=dict(zip("zyx", np.round(tile_position, 2), strict=True)),
        affine_zyx_px=stage_camera,
        transform_key="stage_metadata",
    ).assign_coords(c=channel_ids)
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])
    global_refinement, _, _ = datastore.load_global_coord_xforms_um(tile_id)
    if global_refinement is None:
        raise RuntimeError(f"Missing global transform for tile={tile_id}.")

    # Bits in a round share a rigid transform. SOFIMA and chromatic corrections
    # are applied during decoding, outside this native-channel fusion.
    reference = datastore.round_ids[0]
    by_round = {reference: global_refinement @ stage_camera}
    transforms = [by_round[reference]]
    for bit in channel_ids[1:]:
        round_id = datastore.channel_rounds[bit]
        if round_id not in by_round:
            local = datastore.load_local_round_transform_zyx_um(tile_id, round_id)
            if local is None:
                raise RuntimeError(
                    f"Missing local transform for {tile_id}, {round_id}."
                )
            by_round[round_id] = round_to_world_affine_zyx_um(
                tile_position, stage_camera, global_refinement, local
            )
        transforms.append(by_round[round_id])
    transform_data = xr.DataArray(
        np.stack(transforms),
        dims=("c", "x_in", "x_out"),
        coords={"c": channel_ids},
    )
    msi_utils.set_affine_transform(
        msim,
        transform_data,
        transform_key="global_registered",
    )
    return msim


@app.command()
def fuse_all_channels(
    root_path: Annotated[
        Path, typer.Argument(help="Experiment root containing istdatastore.")
    ],
    write_ome_tiffs: Annotated[
        bool,
        typer.Option(
            "--write-ome-tiffs/--no-write-ome-tiffs",
            help="Also write one full-resolution OME-TIFF per fused channel.",
        ),
    ] = False,
    output_chunk_zyx: Annotated[
        tuple[int, int, int] | None,
        typer.Option(
            "--output-chunk-zyx",
            min=1,
            help=(
                "Fusion/output chunk shape as Z Y X. Larger chunks reduce task "
                "overhead but increase memory and downstream read amplification."
            ),
        ),
    ] = None,
    fusion_workers: Annotated[
        int | None,
        typer.Option(
            "--fusion-workers",
            min=1,
            help="Number of CPU fusion worker processes (default: available CPUs).",
        ),
    ] = None,
    compression: Annotated[
        Literal["blosc-zstd", "blosc-lz4", "zstd"],
        typer.Option(
            "--compression",
            help=(
                "Lossless output compression: blosc-zstd, blosc-lz4, or zstd. "
                "Blosc codecs use bitshuffle; compression is always enabled."
            ),
        ),
    ] = "blosc-zstd",
    compression_level: Annotated[
        int,
        typer.Option(
            "--compression-level",
            min=1,
            max=9,
            help="Compression effort for every resolution level (1 is fastest).",
        ),
    ] = 1,
) -> None:
    """Fuse the first-round fiducial and all readout bits into one OME-Zarr.

    Channel affines compose local round registration, stage-camera placement,
    and global refinement. SOFIMA is not applied during fusion. Channels are
    ordered as fiducial first, followed by numerically ordered codebook bits.

    Parameters
    ----------
    root_path : pathlib.Path
        Experiment root containing the ``istdatastore`` directory.
    write_ome_tiffs : bool, default=False
        Write one full-resolution tiled OME-TIFF for each fused channel when
        ``True``.
    output_chunk_zyx : tuple[int, int, int] or None, default=None
        Optional Z, Y, X fusion and output chunk shape. When
        omitted, multiview-stitcher preserves the source Zarr chunk shape.
    fusion_workers : int or None, default=None
        Number of CPU worker processes. Defaults to the available CPU count.
    compression : str, default="blosc-zstd"
        Lossless output codec: ``blosc-zstd``, ``blosc-lz4``, or ``zstd``.
        Blosc codecs use bitshuffle. All resolution levels remain compressed.
    compression_level : int, default=1
        Compression effort from 1 through 9. Higher levels can trade encoding
        speed for a smaller output without changing pixel values.

    """
    output_chunksize = (
        dict(zip("zyx", output_chunk_zyx, strict=True))
        if output_chunk_zyx is not None
        else None
    )
    datastore = istDatastore(resolve_datastore_path(root_path))
    output_spacing = dict(zip("zyx", datastore.voxel_size_zyx_um, strict=True))
    channels = ["fiducial", *datastore.bit_ids]
    tile_msims = [
        _load_tile_multichannel_msim(
            datastore=datastore,
            tile_id=tile_id,
            channel_ids=channels,
            spacing_zyx_um=output_spacing,
        )
        for tile_id in tqdm(datastore.tile_ids, desc="tile")
    ]
    _fuse_views_to_scene(
        datastore,
        tile_msims,
        fusion_type="all_channels",
        output_spacing=output_spacing,
        output_chunksize=output_chunksize,
        batch_options=_fusion_batch_options(fusion_workers),
        compression=compression,
        compression_level=compression_level,
        extra_attributes={
            "channel_names": channels,
            "registration_provenance": {
                "stage_transform_key": "stage_metadata",
                "local_transform": "local_round_transform_zyx_um",
                "global_transform_key": "global_registered",
                "sofima_applied": False,
            },
        },
    )

    if write_ome_tiffs:
        export_ome_tiffs(datastore)

    del tile_msims
    gc.collect()


def main() -> None:
    """Run the fuse-all CLI."""
    mp.set_start_method("spawn", force=True)
    app()


if __name__ == "__main__":
    main()
