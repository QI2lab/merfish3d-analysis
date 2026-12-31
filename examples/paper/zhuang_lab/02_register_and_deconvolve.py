"""Register Zhuang MOP data and generate U-FISH predictions.

The BIL data are already locally registered and warped. Optionally deconvolve
readouts plane by plane before U-FISH. SOFIMA stays off. Global registration uses
the shared istPreprocess workflow and writes downsampled fiducial fusion
for segmentation.

Contributor: Shepherd.
"""

from pathlib import Path

import typer

from ist3d import istDatastore, istPreprocess
from ist3d.preprocess import GlobalRegistrationConfig
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


def local_register_data(root_path: Path, decon_readouts: bool = False) -> None:
    """Register each tile across rounds in local coordinates.

    Parameters
    ----------
    root_path : Path
        Experiment root or datastore directory.
    decon_readouts : bool, default False
        Run independent XY RLGC on each readout plane before U-FISH.
    """
    datastore = istDatastore(resolve_datastore_path(root_path))
    processor = istPreprocess(
        datastore,
        decon_fiducial=False,
        decon_readout=decon_readouts,
        perform_deformable_registration=False,
    )
    processor.register_all_tiles()


def global_register_data(root_path: Path, create_max_proj_tiff: bool = True) -> None:
    """Register first-round tiles and write downsampled fusion.

    Parameters
    ----------
    root_path : Path
        Experiment root or datastore directory.
    create_max_proj_tiff : bool, default True
        Also export the maximum-Z projection as OME-TIFF.
    """
    datastore = istDatastore(resolve_datastore_path(root_path))
    processor = istPreprocess(
        datastore,
        global_registration_config=GlobalRegistrationConfig(
            registration_binning_zyx=(1, 3, 3)
        ),
    )
    processor.global_register(create_max_proj_tiff=create_max_proj_tiff)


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
        global_register_data(root_path)


if __name__ == "__main__":
    app()
