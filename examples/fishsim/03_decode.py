"""Fit and decode both ist3d methods independently on one FISHsim field."""

import argparse
import sys
from pathlib import Path

from ist3d.PixelDecoder import (
    DEFAULT_DECODE_MAGNITUDE_THRESHOLD,
    CosineOptimizationConfig,
    PixelDecoder,
)
from ist3d.qi2labDataStore import qi2labDataStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "comparison"))


def decode_paper(ds: qi2labDataStore) -> None:
    """Fit the synthetic profiles and retain single-pixel components for scoring.

    Parameters
    ----------
    ds : qi2labDataStore
        Preprocessed single-plane FISHsim field.
    """
    from decode import IterativeDistances

    decoder = IterativeDistances(
        ds, decoder="iterative", decode_mode="2d", decode_run_key="iterative-paper"
    )
    decoder.optimize_normalization_by_decoding(
        n_random_tiles=1, n_iterations=3, minimum_pixels=1
    )
    decoder.measure(0, 1, DEFAULT_DECODE_MAGNITUDE_THRESHOLD)
    ds.save_local_decoded_spots(
        decoder.decoded_barcodes, 0, decode_run_key="iterative-paper"
    )
    decoder._cleanup()
    decoder.optimize_filtering(assign_to_cells=False)

    decoder = PixelDecoder(
        ds,
        decoder="cosid",
        decode_mode="2d",
        decode_run_key="cosid-paper",
        cosine_config=CosineOptimizationConfig(
            min_area=2, max_area=12, penalty_l2=0.001, penalty_entropy=0.01
        ),
    )
    decoder.optimize_normalization_by_decoding(n_random_tiles=1)
    decoder.decode_all_tiles(
        assign_to_cells=False, minimum_pixels=1, magnitude_threshold=1.0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--paper", action="store_true", help="Use the synthetic benchmark settings."
    )
    args = parser.parse_args()
    folder = args.folder
    ds = qi2labDataStore(folder / "qi2labdatastore")
    if not ds.datastore_state["LocalRegistered"]:
        raise RuntimeError("Run 02_preprocess.py first.")
    if args.paper:
        decode_paper(ds)
        sys.exit(0)
    for method in ("iterative", "cosid"):
        print(f"{folder.name} ist3d-{method}", flush=True)
        decoder = PixelDecoder(
            ds, decoder=method, decode_mode="2d", decode_run_key=method
        )
        if method == "iterative":
            decoder.optimize_normalization_by_decoding(
                n_random_tiles=1, n_iterations=3, minimum_pixels=3
            )
        else:
            decoder.optimize_normalization_by_decoding(n_random_tiles=1)
        decoder.decode_all_tiles(assign_to_cells=False, minimum_pixels=3)
