"""Register tiles and rounds and predict readout features in an ist3d datastore."""

from pathlib import Path
from typing import Annotated

import typer

from ist3d import istDatastore, istPreprocess
from ist3d.utils.dataio import resolve_datastore_path

app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def local_register_data(
    root_path: Path,
    num_gpus: int = 1,
    decon: bool = True,
    overwrite: bool = True,
    global_registration_only: bool = False,
    global_fusion_only: bool = False,
    fiducial_registration_only: bool = False,
    verbose: int = 1,
    fiducial_decon_only: Annotated[
        bool,
        typer.Option(
            "--fiducial-decon-only",
            help="Deconvolve fiducials and use corrected readouts.",
        ),
    ] = False,
) -> None:
    """Register rounds, predict readout features and fuse first-round fiducials.

    Parameters
    ----------
    root_path : Path
        Existing datastore or experiment directory containing istdatastore.
    num_gpus : int, default=1
        Number of GPUs available.
    decon : bool, default=True
        Deconvolve fiducial and readout images. Use ``--no-decon`` to process
        corrected images without deconvolution.
    overwrite : bool, default=True
        Recompute local registrations, deconvolutions and feature predictions.
    global_registration_only : bool, default=False
        Skip local preprocessing and rerun only global tile registration and
        fused fiducial OME-Zarr creation on an existing datastore.
    global_fusion_only : bool, default=False
        Skip local preprocessing and fuse using stored global tile transforms.
        If transforms are absent, globally register round-1 fiducials first.
    fiducial_registration_only : bool, default=False
        Recompute local affine transforms, SOFIMA fields, global transforms,
        and global fiducial fusion without rerunning readout deconvolution or
        U-FISH.
    verbose : int, default=1
        Progress verbosity. Set to 0 to suppress routine progress prints.
    fiducial_decon_only : bool, default=False
        Deconvolve fiducials and use corrected readouts for feature prediction.
    """
    selected_modes = sum(
        (
            global_registration_only,
            global_fusion_only,
            fiducial_registration_only,
        )
    )
    if selected_modes > 1:
        raise typer.BadParameter(
            "--global-registration-only, --global-fusion-only, and "
            "--fiducial-registration-only are mutually exclusive."
        )
    if fiducial_decon_only and not decon:
        raise typer.BadParameter("--fiducial-decon-only conflicts with --no-decon.")
    datastore = istDatastore(resolve_datastore_path(root_path))
    processor = istPreprocess(
        datastore,
        decon_fiducial=decon,
        decon_readout=decon and not fiducial_decon_only,
        overwrite_outputs=overwrite,
        num_gpus=num_gpus,
        global_registration=True,
        verbose=verbose,
    )
    if global_registration_only:
        processor.global_register()
    elif global_fusion_only:
        processor.fuse_global_registered()
    else:
        processor.register_all_tiles(process_readouts=not fiducial_registration_only)


def main() -> None:
    """Run the ist3d preprocessing CLI."""
    app()


if __name__ == "__main__":
    main()
