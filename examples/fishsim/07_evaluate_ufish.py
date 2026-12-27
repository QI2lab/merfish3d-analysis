"""Compare generic and fine-tuned U-FISH on independent FISHsim readouts."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from spot_data import Readouts
from ufish.api import UFish
from ufish.data import FISHSpotsDataset
from ufish.model.loss import DiceLoss, RMSELoss
from ufish.utils.metrics import compute_metrics


def evaluate(root: Path, seed: int) -> pd.DataFrame:
    """Score enhancement maps and U-FISH peaks for each held-out plane.

    Parameters
    ----------
    root : Path
        Benchmark directory containing the fine-tuned weights.
    seed : int
        Nonzero seed of the independent simulation replicate.
    """
    reader = Readouts(root / f"seed-{seed}", seed)
    dataset = FISHSpotsDataset(reader, FISHSpotsDataset.gaussian_filter)
    model = UFish().load_weights(weights_path=str(root / "ufish-fishsim.pth"))
    dice, rmse = DiceLoss(), RMSELoss()
    rows = []
    for index, (ds, bit, coords) in enumerate(reader.planes):
        sample = dataset[index]
        target = torch.from_numpy(sample["target"])
        generic = ds.load_local_feature_predictor_image(0, bit, return_future=False)
        # FISHSpotsDataset has already scaled the complete YX plane for inference.
        tuned = model.infer(sample["image"][None])[0]
        for name, image in (("generic", generic), ("fine-tuned", tuned)):
            prediction = torch.from_numpy(image)
            # Both maps retain the singleton Z axis used by 02_preprocess.py.
            peaks = model.call_spots(image)[["axis-1", "axis-2"]].to_numpy()
            scores = compute_metrics(peaks, coords, cutoff=1.0)
            rows.append(
                {
                    "scenario": ds.datastore_path.parent.name,
                    "bit": bit + 1,
                    "model": name,
                    "dice": 1 - dice(prediction, target).item(),
                    "rmse": rmse(prediction, target).item(),
                    **scores,
                }
            )
    return pd.DataFrame(rows)


def summarize(planes: pd.DataFrame) -> pd.DataFrame:
    """Pool spot counts and average map scores over each field's 16 bits.

    Parameters
    ----------
    planes : pandas.DataFrame
        One row per scenario, bit and U-FISH model.
    """
    groups = planes.groupby(["scenario", "model"], sort=False)
    scores = groups[["dice", "rmse"]].mean()
    counts = groups[["true_positive", "false_positive", "false_negative"]].sum()
    tp, fp, fn = counts.to_numpy().T
    scores["precision"] = tp / (tp + fp)
    scores["recall"] = tp / (tp + fn)
    scores["f1"] = 2 * tp / (2 * tp + fp + fn)
    return scores.join(counts).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    output = args.root / f"seed-{args.seed}"
    planes = evaluate(args.root, args.seed)
    scores = summarize(planes)
    planes.to_csv(output / "ufish_by_readout.csv", index=False)
    scores.to_csv(output / "ufish_scores.csv", index=False)
    print(scores.to_string(index=False, float_format="{:.4f}".format))
