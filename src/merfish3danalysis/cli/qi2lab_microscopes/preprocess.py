"""
Preprocess qi2lab images and register tiles in local and global coordinates.

Contributions: Shepherd.
"""

from pathlib import Path
from typing import Annotated

import typer

from merfish3danalysis.qi2labDataStore import qi2labDataStore
from merfish3danalysis.utils.dataio import resolve_datastore_path

app = typer.Typer()
app.pretty_exceptions_enable = False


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
    ufish_model: str | None = None,
) -> None:
    """Preprocess and register each tile across rounds in local coordinates.

    Parameters
    ----------
    root_path : Path
        Experiment root directory.
    num_gpus : int, default=1
        Number of GPUs available.
    decon : bool, default=True
        Deconvolve fiducial and readout images. Use ``--no-decon`` to process
        corrected images without deconvolution.
    overwrite : bool, default=True
        Overwrite existing registered data.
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
    ufish_model : str or None, default None
        U-FISH model alias or weights path. None uses the generic model.

    """
    from merfish3danalysis.DataRegistration import DataRegistration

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
    # initialize datastore
    datastore_path = resolve_datastore_path(root_path)
    datastore = qi2labDataStore(datastore_path)
    print(f"Using datastore at {datastore_path}")

    # initialize registration class
    registration_factory = DataRegistration(
        datastore=datastore,
        decon_fiducial=decon,
        decon_readout=decon and not fiducial_decon_only,
        perform_deformable_registration=True,
        overwrite_outputs=overwrite,
        num_gpus=num_gpus,
        global_registration=True,
        verbose=verbose,
        ufish_model=ufish_model,
    )

    if global_registration_only:
        registration_factory.global_register(create_max_proj_tiff=True)
        return
    if global_fusion_only:
        registration_factory.fuse_global_registered(create_max_proj_tiff=True)
        return

    # run local registration across rounds
    registration_factory.register_all_tiles(
        process_readouts=not fiducial_registration_only
    )

    # LocalRegistered also requires complete readout prediction outputs during
    # datastore validation. Fiducial-only runs preserve the previous state.
    if not fiducial_registration_only:
        datastore.datastore_state = {"LocalRegistered": True}


def main() -> None:
    """Run the qi2lab preprocessing CLI."""
    app()


if __name__ == "__main__":
    main()
