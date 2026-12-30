"""Register, deconvolve and fuse converted 4T1 fields without SOFIMA."""

import argparse
from pathlib import Path

import numpy as np

from ist3d import istDatastore
from ist3d.DataRegistration import DataRegistration, GlobalRegistrationConfig
from ist3d.storage.ome import edit_scene
from ist3d.utils.dataio import resolve_datastore_path


def preprocess(output: Path) -> None:
    """Run the shared 4T1 preprocessing and global placement.

    Parameters
    ----------
    output : Path
        Working directory containing the converted datastore.
    """
    ds = istDatastore(resolve_datastore_path(output))
    registration = DataRegistration(
        ds,
        decon_fiducial=True,
        decon_readout=True,
        perform_deformable_registration=False,
        global_registration_config=GlobalRegistrationConfig(
            registration_binning_zyx=(1, 3, 3)
        ),
    )
    registration.register_all_tiles()
    ds.datastore_state = {"LocalRegistered": True}
    if ds.num_rounds == 9:
        # Tissue fields are edge to edge. There is no overlap for pairwise fitting.
        with edit_scene(ds.tile_scene_path):
            for tile in ds.tile_ids:
                origin, _ = ds.load_local_stage_position_zyx_um(tile, 0)
                ds.save_global_coord_xforms_um(
                    affine_zyx_um=np.eye(4, dtype=np.float32),
                    origin_zyx_um=np.round(origin, 2),
                    spacing_zyx_um=ds.voxel_size_zyx_um,
                    tile=tile,
                )
        registration.fuse_global_registered()
    else:
        registration.global_register()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    preprocess(parser.parse_args().output)
