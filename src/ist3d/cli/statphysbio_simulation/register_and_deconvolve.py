"""Preprocess a single simulated StatPhysBio field."""

from pathlib import Path

import numpy as np
import typer

from ist3d import istDatastore, istPreprocess
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def preprocess_simulation(root_path: Path) -> None:
    """Register simulated rounds and save the native-grid fiducial projection.

    Parameters
    ----------
    root_path : Path
        Existing datastore or experiment directory containing istdatastore.
    """
    local_register_data(root_path)
    global_register_data(root_path, create_max_proj_tiff=False)


def local_register_data(root_path: Path) -> None:
    """Apply RLGC to fiducials and readouts and register rounds to the first.

    Parameters
    ----------
    root_path : Path
        Existing datastore or experiment directory containing istdatastore.
    """
    datastore = istDatastore(resolve_datastore_path(root_path))

    processor = istPreprocess(
        datastore=datastore,
        perform_deformable_registration=False,
        overwrite_outputs=True,
        decon_readout=True,
    )

    processor.register_all_tiles()


def global_register_data(root_path: Path, create_max_proj_tiff: bool = True) -> None:
    """Place the simulated field at the origin with its native voxel spacing.

    Parameters
    ----------
    root_path : Path
        Experiment root or datastore directory.
    create_max_proj_tiff : bool, default True
        Also export the maximum-Z projection as OME-TIFF.
    """
    datastore = istDatastore(resolve_datastore_path(root_path))
    affine = np.eye(4, dtype=np.float32)
    origin = np.zeros(3, dtype=np.float32)
    spacing = datastore.voxel_size_zyx_um
    datastore.save_global_coord_xforms_um(affine, origin, spacing, tile=0)

    fiducial = np.asarray(
        datastore.load_local_fiducial_image(0, 0, return_future=False)
    )
    datastore.save_global_fused_image(fiducial, affine, origin, spacing)
    projection = fiducial.max(axis=0) if fiducial.ndim == 3 else fiducial
    datastore.save_global_fiducial_projection(projection, affine, origin, spacing)
    if create_max_proj_tiff:
        datastore.save_calibrated_tiff(
            projection, datastore.fiducial_projection_tiff_path, spacing[1]
        )
    datastore.datastore_state = {"GlobalRegistered": True, "Fused": True}


def main() -> None:
    """Run the registration and deconvolution CLI."""
    app()


if __name__ == "__main__":
    main()
