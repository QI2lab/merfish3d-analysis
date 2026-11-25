"""
Perform registration on simulated statphysbio data.

Contributions: Shepherd.
"""

from pathlib import Path

import numpy as np
import typer
from tifffile import TiffWriter

from merfish3danalysis.DataRegistration import DataRegistration
from merfish3danalysis.qi2labDataStore import qi2labDataStore
from merfish3danalysis.utils.dataio import resolve_datastore_path

app = typer.Typer()
app.pretty_exceptions_enable = False
MAX_DECONVOLUTION_Z_STEP_UM = 1.0


@app.command()
def manage_data_registration_states(
    root_path: Path, ufish_model: str | None = None
) -> None:
    """
    Manage data registration states.

    Parameters
    ----------
    root_path : Path
        Existing datastore or experiment directory containing qi2labdatastore.
    ufish_model : str or None, default None
        U-FISH model alias or weights path. None uses the generic model.
    """
    local_register_data(root_path, ufish_model=ufish_model)
    global_register_data(root_path, create_max_proj_tiff=False)


def local_register_data(root_path: Path, ufish_model: str | None = None) -> None:
    """Register each tile across rounds, deconvolving at Z steps up to 1 µm.

    Parameters
    ----------
    root_path : Path
        Existing datastore or experiment directory containing qi2labdatastore.
    ufish_model : str or None, default None
        U-FISH model alias or weights path. None uses the generic model.
    """
    # initialize datastore
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path)
    deconvolve = datastore.voxel_size_zyx_um[0] <= MAX_DECONVOLUTION_Z_STEP_UM

    # initialize registration class
    registration_factory = DataRegistration(
        datastore=datastore,
        perform_deformable_registration=False,
        overwrite_outputs=True,
        decon_fiducial=deconvolve,
        decon_readout=deconvolve,
        ufish_model=ufish_model,
    )

    # run local registration across rounds
    registration_factory.register_all_tiles()

    # update datastore state
    datastore_state = datastore.datastore_state.copy()
    datastore_state.update({"LocalRegistered": True})
    datastore.datastore_state = datastore_state


def global_register_data(
    root_path: Path, create_max_proj_tiff: bool | None = True
) -> None:
    """Register all tiles in first round in global coordinates.

    Parameters
    ----------
    root_path : Path
        path to experiment

    create_max_proj_tiff : bool or None
        Also write a maximum-projection TIFF in the fiducial_projection_tiff
        directory. The projection Scene is always created. Default = True.
    """
    # initialize datastore
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path)

    affine_zyx_px = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
    )

    origin = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)

    spacing = np.asarray(datastore.voxel_size_zyx_um.copy(), dtype=np.float32)

    datastore.save_global_coord_xforms_um(
        affine_zyx_um=affine_zyx_px,
        origin_zyx_um=origin,
        spacing_zyx_um=spacing,
        tile=0,
    )

    if spacing[0] <= MAX_DECONVOLUTION_Z_STEP_UM:
        fiducial_fused = datastore.load_local_fiducial_image(
            tile=0, round=0, return_future=False
        )
    else:
        fiducial_fused = datastore.load_local_corrected_image(
            tile=0, round=0, return_future=False
        )
    datastore.save_global_fiducial_image(
        fused_image=fiducial_fused,
        affine_zyx_um=affine_zyx_px,
        origin_zyx_um=origin,
        spacing_zyx_um=spacing,
    )

    fiducial_max_projection = (
        np.max(fiducial_fused, axis=0) if fiducial_fused.ndim == 3 else fiducial_fused
    )
    datastore.save_global_fiducial_projection(
        fiducial_max_projection,
        affine_zyx_um=affine_zyx_px,
        origin_zyx_um=origin,
        spacing_zyx_um=spacing,
    )
    del fiducial_fused

    # Write a TIFF for the Cellpose GUI when requested.
    if create_max_proj_tiff:
        spacing_zyx_um = spacing

        filename = "fiducial_max_projection.ome.tiff"
        cellpose_path = datastore.fiducial_projection_tiff_path()
        cellpose_path.mkdir(parents=True, exist_ok=True)
        filename_path = cellpose_path / filename
        with TiffWriter(filename_path, bigtiff=True) as tif:
            metadata = {
                "axes": "YX",
                "SignificantBits": 16,
                "PhysicalSizeX": spacing_zyx_um[2],
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": spacing_zyx_um[1],
                "PhysicalSizeYUnit": "µm",
            }
            options = {
                "compression": "zlib",
                "compressionargs": {"level": 8},
                "predictor": True,
                "photometric": "minisblack",
                "resolutionunit": "CENTIMETER",
            }
            tif.write(
                fiducial_max_projection,
                resolution=(1e4 / spacing_zyx_um[1], 1e4 / spacing_zyx_um[2]),
                **options,
                metadata=metadata,
            )

    # update datastore state
    datastore_state = datastore.datastore_state.copy()
    datastore_state.update({"GlobalRegistered": True})
    datastore_state.update({"Fused": True})
    datastore.datastore_state = datastore_state


def main() -> None:
    """Run the registration and deconvolution CLI."""
    app()


if __name__ == "__main__":
    main()
