"""Prepare a single FISHsim field for both ist3d decoders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import yaml

from ist3d.DataRegistration import DataRegistration
from ist3d.qi2labDataStore import qi2labDataStore


def convert(folder: Path) -> qi2labDataStore:
    """Save camera-corrected readouts on the simulator's aligned pixel grid.

    Parameters
    ----------
    folder : Path
        Paper scenario containing spot_img.tif.
    """
    config = folder.parent / "config"
    settings = config / "runs" / "paper" / f"{folder.name}.yaml"
    camera = yaml.safe_load(settings.read_text())["camera"]
    bits = pd.read_csv(config / "data_org.tsv", sep="\t").sort_values("bit_number")
    book = pd.read_csv(config / "codebook.tsv", sep="\t", index_col="target")
    order = bits.pivot(index="imaging_round", columns="channel", values="bit_number")
    raw = tifffile.imread(folder / "spot_img.tif")
    if raw.ndim != 3 or raw.shape[0] != len(bits):
        raise ValueError("Expected one YX plane per bit in FISHsim order.")

    ds = qi2labDataStore(folder / "qi2labdatastore")
    ds.channels_in_data = ["readout_max", *order.columns.astype(str)]
    ds.num_tiles = 1
    ds.codebook = book[bits.bit_id].rename_axis("gene_id").reset_index()
    ds.experiment_order = np.column_stack((order.index + 1, order.to_numpy()))
    ds.microscope_type = "2D"
    ds.camera_model = "FISHsim"
    ds.e_per_ADU = camera["gain"]
    # Nominal Prime 95B sampling at 60x. The single XY plane has no Z step.
    xy_um = 11.0 / 60
    ds.voxel_size_zyx_um = [1.0, xy_um, xy_um]
    ds.binning = None
    ds.tile_overlap = None
    ds.na = None
    ds.ri = None
    ds.channel_psfs = [np.load(folder.parent / "psf_yx.npy")[None]]
    ds.datastore_state = {"Calibrations": True}
    ds.initialize_tile(0)
    with ds.batch_updates():
        for r, pair in enumerate(order.to_numpy()):
            images = (raw[pair - 1].astype(np.float32) - camera["bias"]) * ds.e_per_ADU
            images = images.clip(0, 65535).astype(np.uint16)
            ds.save_local_stage_position_zyx_um(np.zeros(3), np.eye(4), tile=0, round=r)
            ds.save_local_round_transform_zyx_um(np.eye(4), tile=0, round=r)
            for channel, bit, image in zip(order.columns, pair, images, strict=True):
                ds.save_local_corrected_image(
                    image[None], tile=0, bit=int(bit - 1), hotpixel_correction=False
                )
                ds.save_local_wavelengths_um(
                    (0.0, channel / 1000), tile=0, bit=int(bit - 1)
                )
        ds.save_global_coord_xforms_um(
            np.eye(4), np.zeros(3), ds.voxel_size_zyx_um, tile=0
        )
    return ds


def save_references(ds: qi2labDataStore) -> None:
    """Use the maximum U-FISH response per round for the fiducial signal check.

    Parameters
    ----------
    ds : qi2labDataStore
        Single field with aligned readouts and no acquired fiducials.
    """
    with ds.batch_updates():
        for r, pair in enumerate(ds.experiment_order.to_numpy()[:, 1:]):
            predictions = [
                ds.load_local_feature_predictor_image(
                    0, bit=int(b - 1), return_future=False
                )
                for b in pair
            ]
            ds.save_local_corrected_image(
                np.maximum(*predictions),
                tile=0,
                round=r,
                gain_correction=False,
                hotpixel_correction=False,
            )
            ds.save_local_wavelengths_um((0.0, 0.0), tile=0, round=r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    path = folder / "qi2labdatastore"
    ds = qi2labDataStore(path) if path.exists() else convert(folder)
    if ds.voxel_size_zyx_um[1:] == [1.0, 1.0]:
        raise ValueError("Recreate the FISHsim datastore to replace unit XY spacing.")
    registration = DataRegistration(
        ds,
        decon_fiducial=False,
        decon_readout=True,
        perform_deformable_registration=False,
    )
    registration.apply_registration_to_one_tile(0)
    save_references(ds)
    ds.datastore_state = {
        "Corrected": True,
        "LocalRegistered": True,
        "GlobalRegistered": True,
    }
