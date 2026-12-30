"""Prepare a single FISHsim field for both ist3d decoders."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from spot_data import readouts

from ist3d import istDatastore
from ist3d.DataRegistration import DataRegistration, _sum_pixels_in_roi
from ist3d.storage import DEFAULT_DATASTORE_DIR
from ist3d.utils.rlgc import chunked_rlgc


def convert(folder: Path, output: Path) -> istDatastore:
    """Save camera-corrected readouts on the simulator's aligned pixel grid.

    Parameters
    ----------
    folder : Path
        Simulated field containing spot_img.tif.
    output : Path
        New field directory for this U-FISH model.
    """
    config = folder.parent / "config"
    bits, counts, gain = readouts(folder)
    book = pd.read_csv(config / "codebook.tsv", sep="\t", index_col="target")
    order = bits.pivot(index="imaging_round", columns="channel", values="bit_number")

    output.mkdir(parents=True)
    ds = istDatastore(output / DEFAULT_DATASTORE_DIR)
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
    ds.initialize_acquisition()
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


def predict_fine_tuned(ds: istDatastore, weights: Path) -> None:
    """Apply the selected U-FISH checkpoint to the deconvolved readouts.

    Parameters
    ----------
    ds : istDatastore
        Single FISHsim field with a shared XY PSF for all readouts.
    weights : Path
        U-FISH checkpoint for this PSF window.
    """
    from ufish.api import UFish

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


def save_references(ds: istDatastore) -> None:
    """Use the maximum U-FISH response per round for the fiducial signal check.

    Parameters
    ----------
    ds : istDatastore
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
    parser.add_argument("model", choices=("ufish", "ufish-fine-tuned"))
    parser.add_argument(
        "--weights",
        type=Path,
        help="Use this fine-tuned checkpoint in place of the window's trained model.",
    )
    args = parser.parse_args()
    root = args.folder.parent
    if args.weights is not None and args.model != "ufish-fine-tuned":
        parser.error("--weights requires ufish-fine-tuned.")
    if args.model == "ufish-fine-tuned":
        weights = args.weights or root / "ufish/models/best_model.pth"
        if not weights.is_file():
            raise FileNotFoundError(weights)
    ds = convert(args.folder, root / args.model / args.folder.name)
    if args.model == "ufish-fine-tuned":
        predict_fine_tuned(ds, weights)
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
