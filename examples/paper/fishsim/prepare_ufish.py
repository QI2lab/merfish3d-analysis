"""Export paired RLGC planes and emitted spot coordinates for U-FISH."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scoring import SCENARIOS
from spot_data import readouts

from ist3d.utils.rlgc import chunked_rlgc_2d


def prepare(root: Path, seed: int) -> None:
    """Write one seed to the training or validation split.

    Parameters
    ----------
    root : Path
        Directory containing the corrected FISHsim fields.
    seed : int
        Simulation seed. Zero is reserved for validation.
    """
    source = root if seed == 0 else root / f"seed-{seed}"
    output = root / "ufish" / ("validation" if seed == 0 else "train")
    images, labels = output / "images", output / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    psf = np.load(source / "psf_yx.npy")
    for name in SCENARIOS:
        folder = source / name
        bits, counts, _ = readouts(folder)
        truth = pd.read_csv(
            folder / "emitters.tsv.gz", sep="\t", usecols=["x", "y", *bits.bit_id]
        )
        # FISHsim exports the TIFF row as x and the column as y.
        yx = truth[["x", "y"]].set_axis(["y", "x"], axis=1)
        planes = chunked_rlgc_2d(counts[:, None], [psf] * len(bits))[:, 0]
        for bit, image in zip(bits.itertuples(), planes, strict=True):
            stem = f"seed-{seed:02d}_{name}_bit-{bit.bit_number:02d}"
            coords = yx.loc[truth[bit.bit_id] == 1]
            # The installed U-FISH reader uses axis names for the guide's y, x.
            coords = coords.assign(**{"axis-0": coords.y, "axis-1": coords.x})
            tifffile.imwrite(
                images / f"{stem}.tiff", image.clip(0, 65535).astype(np.uint16)
            )
            coords.to_csv(labels / f"{stem}.csv", index=False)
        print(f"Prepared {name}, seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(11))
    args = parser.parse_args()
    for seed in args.seeds:
        prepare(args.root, seed)
