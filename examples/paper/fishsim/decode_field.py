"""Fit and decode both ist3d methods independently on one FISHsim field."""

import argparse
from pathlib import Path

import pandas as pd

from ist3d.PixelDecoder import (
    CosineOptimizationConfig,
    PixelDecoder,
)
from ist3d.qi2labDataStore import qi2labDataStore

FISHSIM_COSID_MAGNITUDE = 0.20


def decode_cosid(ds: qi2labDataStore, settings: Path) -> None:
    """Fit the selected CoSiD parameters and decode at the validation cutoff.

    Parameters
    ----------
    ds : qi2labDataStore
        Single-plane FISHsim validation field.
    settings : pathlib.Path
        Model-specific U-FISH threshold ranking for the current PSF window.
    """
    best = pd.read_csv(settings, nrows=1).iloc[0]
    config = CosineOptimizationConfig(
        penalty_l2=float(best.l2),
        penalty_entropy=float(best.entropy),
        magnitude_threshold=float(best.fit_magnitude),
    )
    decoder = PixelDecoder(
        ds,
        decoder="cosid",
        decode_mode="2d",
        decode_run_key="cosid",
        cosine_config=config,
        ufish_threshold=float(best.ufish_threshold),
    )
    decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    decoder.decode_one_tile(
        tile_idx=0, minimum_pixels=3, magnitude_threshold=FISHSIM_COSID_MAGNITUDE
    )
    decoder.save_decoded_barcodes()
    decoder.optimize_filtering(assign_to_cells=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    ds = qi2labDataStore(folder / "qi2labdatastore")
    decoder = PixelDecoder(
        ds, decoder="iterative", decode_mode="2d", decode_run_key="iterative"
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=1, n_iterations=3, minimum_pixels=3
    )
    decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=3)
    decode_cosid(ds, folder.parent / "cosid-tuning/ufish_summary.csv")
