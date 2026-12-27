"""Prepare a single FISHsim field for both ist3d decoders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from spot_data import readouts

from ist3d.DataRegistration import DataRegistration, _sum_pixels_in_roi
from ist3d.qi2labDataStore import qi2labDataStore
from ist3d.utils.rlgc import chunked_rlgc


def convert(folder: Path) -> qi2labDataStore:
    """Save camera-corrected readouts on the simulator's aligned pixel grid.

    Parameters
    ----------
    folder : Path
        Paper scenario containing spot_img.tif.
    """
    config = folder.parent / "config"
    bits, counts, gain = readouts(folder)
    book = pd.read_csv(config / "codebook.tsv", sep="\t", index_col="target")
    order = bits.pivot(index="imaging_round", columns="channel", values="bit_number")

    ds = qi2labDataStore(folder / "qi2labdatastore")
    ds.channels_in_data = ["readout_max", *order.columns.astype(str)]
    ds.num_tiles = 1
    ds.codebook = book[bits.bit_id].rename_axis("gene_id").reset_index()
    ds.experiment_order = np.column_stack((order.index + 1, order.to_numpy()))
    ds.microscope_type = "2D"
    ds.camera_model = "FISHsim"
    ds.e_per_ADU = gain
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
            images = counts[pair - 1]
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


def predict_fine_tuned(ds: qi2labDataStore) -> None:
    """Apply the example checkpoint to the deconvolved readouts.

    Parameters
    ----------
    ds : qi2labDataStore
        Single FISHsim field with one in-focus PSF for all readouts.
    """
    from ufish.api import UFish

    weights = Path(__file__).with_name("ufish-fishsim.pth")
    model = UFish(device="cuda:0").load_weights(weights_path=str(weights))
    psf = ds.channel_psfs[0]
    with ds.batch_updates():
        for index, bit in enumerate(ds.bit_ids, start=1):
            if ds.local_deconvolution_is_current(0, bit=bit):
                image = ds.load_local_deconvolved_image(0, bit=bit, return_future=False)
            else:
                raw = ds.load_local_corrected_image(0, bit=bit, return_future=False)
                image = chunked_rlgc(raw, psf).clip(0, 65535).astype(np.uint16)
                ds.save_local_deconvolved_image(image, tile=0, bit=bit)
            spots, response = model.predict(
                image, axes="zyx", blend_3d=False, batch_size=1
            )
            spots = spots.rename(columns={"axis-0": "z", "axis-1": "y", "axis-2": "x"})
            for column, values in (
                ("sum_prob_pixels", response),
                ("sum_decon_pixels", image),
            ):
                spots[column] = spots.apply(
                    _sum_pixels_in_roi, axis=1, image=values, roi_dims=(7, 5, 5)
                )
            spots["tile_idx"] = 0
            spots["bit_idx"] = index
            spots[["tile_z_px", "tile_y_px", "tile_x_px"]] = spots[["z", "y", "x"]]
            ds.save_local_feature_predictor_image(
                response, tile=0, bit=bit, source_image="decon_data"
            )
            ds.save_local_feature_predictor_spots(spots, tile=0, bit=bit)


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
    parser.add_argument(
        "--fine-tuned", action="store_true", help="Use the FISHsim U-FISH checkpoint."
    )
    args = parser.parse_args()
    folder = args.folder
    path = folder / "qi2labdatastore"
    ds = qi2labDataStore(path) if path.exists() else convert(folder)
    if ds.voxel_size_zyx_um[1:] == [1.0, 1.0]:
        raise ValueError("Recreate the FISHsim datastore to replace unit XY spacing.")
    if args.fine_tuned:
        predict_fine_tuned(ds)
    else:
        registration = DataRegistration(
            ds,
            decon_fiducial=False,
            decon_readout=True,
            perform_deformable_registration=False,
            overwrite_outputs=True,
        )
        registration.apply_registration_to_one_tile(0)
    save_references(ds)
    ds.datastore_state = {
        "Corrected": True,
        "LocalRegistered": True,
        "GlobalRegistered": True,
    }
