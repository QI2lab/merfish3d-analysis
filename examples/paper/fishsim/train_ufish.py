"""Fine-tune generic U-FISH on new fields and validate on the paper fields."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from ufish.api import UFish

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    data = args.root / "ufish"

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    ufish = UFish()
    ufish.load_weights(
        weights_file=Path(ufish.default_weights_file).with_suffix(".pth").name
    )
    ufish.train(
        train_path=str(data / "train"),
        valid_path=str(data / "validation"),
        img_glob="images/*.tiff",
        coord_glob="labels/*.csv",
        data_argu=True,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        summary_dir=str(data / "runs"),
        model_save_dir=str(data / "models"),
    )
