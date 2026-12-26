"""Register Zhuang MOP data and generate U-FISH predictions.

The BIL data are already locally registered and warped. Optionally deconvolve
readouts plane by plane before U-FISH. SOFIMA stays off. Global registration uses
the shared DataRegistration workflow and writes downsampled fiducial fusion
for segmentation.

Contributor: Shepherd.
"""

from pathlib import Path

import typer

from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


def local_register_data(root_path: Path, decon_readouts: bool = False) -> None:
    """Register each tile across rounds in local coordinates.

    Parameters
    ----------
    root_path : Path
        path to experiment or qi2labdatastore directory
    decon_readouts : bool, default False
        Run independent XY RLGC on each readout plane before U-FISH.
    """
    from ist3d.DataRegistration import DataRegistration

    # initialize datastore
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path)

    # initialize registration class
    registration_factory = DataRegistration(
        datastore=datastore,
        decon_fiducial=False,
        decon_readout=decon_readouts,
        perform_deformable_registration=False,
        overwrite_outputs=False,
        ufish_model="generic",
        crop_yx_decon=2048,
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
    """Register first-round tiles and write downsampled fusion.

    Parameters
    ----------
    root_path : Path
        path to experiment or qi2labdatastore directory

    create_max_proj_tiff : Optional[bool]
        Also write a maximum-projection TIFF in the fiducial_projection_tiff
        directory when fusion runs. Fusion also creates the projection Scene.
        Default = True.
    """
    from ist3d.DataRegistration import (
        DataRegistration,
        GlobalRegistrationConfig,
    )

    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path, validate=False)
    registration_factory = DataRegistration(
        datastore=datastore,
        perform_deformable_registration=False,
        global_registration=True,
        global_registration_config=GlobalRegistrationConfig(
            registration_binning_zyx=(1, 3, 3),
        ),
    )
    registration_factory.global_register(
        create_max_proj_tiff=bool(create_max_proj_tiff)
    )


@app.command()
def main(
    root_path: Path,
    local_only: bool = False,
    global_only: bool = False,
    decon_readouts: bool = False,
) -> None:
    """Run local and global Zhuang registration, or only the selected stage.

    Parameters
    ----------
    root_path : Path
        Zhuang experiment or datastore directory.
    local_only : bool, default=False
        Run only registration between rounds within each tile.
    global_only : bool, default=False
        Run only registration between first-round tiles.
    decon_readouts : bool, default False
        Apply XY RLGC to the readouts before U-FISH.
    """
    if local_only and global_only:
        raise typer.BadParameter(
            "--local-only and --global-only are mutually exclusive."
        )
    root_path = root_path.expanduser().resolve()
    if not global_only:
        local_register_data(root_path, decon_readouts)
    if not local_only:
        global_register_data(root_path, create_max_proj_tiff=True)


if __name__ == "__main__":
    app()
