"""Compare generic and fine-tuned U-FISH on the seed-zero validation fields."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from ufish.api import UFish
from ufish.data import DirReader, FISHSpotsDataset
from ufish.model.loss import DiceLoss, RMSELoss
from ufish.utils.metrics import compute_metrics


def evaluate(root: Path) -> pd.DataFrame:
    """Score enhancement maps and U-FISH peaks for each held-out plane.

    Parameters
    ----------
    root : Path
        Directory containing the prepared U-FISH data and model.
    """
    data = root / "ufish"
    valid = data / "validation"
    reader = DirReader(str(valid / "images"), str(valid / "labels"), img_glob="*.tiff")
    dataset = FISHSpotsDataset(reader, FISHSpotsDataset.gaussian_filter)
    models = {
        "generic": UFish(device="cuda:0").load_weights(),
        "fine-tuned": UFish(device="cuda:0").load_weights(
            weights_path=str(data / "models" / "best_model.pth")
        ),
    }
    dice, rmse = DiceLoss(), RMSELoss()
    rows = []
    for index, path in enumerate(reader.img_paths):
        _, scenario, bit = path.stem.split("_")
        coords = reader.read_coords(str(reader.coord_paths[index]), ndim=2)
        sample = dataset[index]
        target = torch.from_numpy(sample["target"])
        for name, model in models.items():
            # The dataset has already applied the native U-FISH image scaling.
            image = model.infer(sample["image"][None])[0]
            prediction = torch.from_numpy(image)
            # Both maps retain the singleton Z axis used by 02_preprocess.py.
            peaks = model.call_spots(image)[["axis-1", "axis-2"]].to_numpy()
            scores = compute_metrics(peaks, coords, cutoff=1.0)
            rows.append(
                {
                    "scenario": scenario,
                    "bit": int(bit.removeprefix("bit-")),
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
    args = parser.parse_args()
    output = args.root / "ufish"
    planes = evaluate(args.root)
    scores = summarize(planes)
    planes.to_csv(output / "ufish_by_readout.csv", index=False)
    scores.to_csv(output / "ufish_scores.csv", index=False)
    print(scores.to_string(index=False, float_format="{:.4f}".format))
