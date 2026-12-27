"""Fine-tune generic U-FISH on all readouts from the ten paper scenarios."""

import argparse
from pathlib import Path

import torch
from spot_data import Readouts
from torch.utils.data import DataLoader
from ufish.api import UFish
from ufish.data import FISHSpotsDataset
from ufish.model.loss import DiceRMSELoss

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Epochs and learning rate must be positive.")

    torch.manual_seed(0)
    dataset = FISHSpotsDataset(
        Readouts(args.root, seed=0), FISHSpotsDataset.gaussian_filter
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    ufish = UFish()
    ufish.load_weights(
        weights_file=Path(ufish.default_weights_file).with_suffix(".pth").name
    )
    model = ufish.model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = DiceRMSELoss()
    # UFish.train requires validation data. All ten fields contribute to training.
    for epoch in range(args.epochs):
        total = 0.0
        for batch in loader:
            image = batch["image"].to(ufish.device, dtype=torch.float32)
            target = batch["target"].to(ufish.device, dtype=torch.float32)
            optimizer.zero_grad()
            loss = criterion(model(image), target)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(
            f"Epoch {epoch + 1}/{args.epochs}, training loss {total / len(loader):.5f}",
            flush=True,
        )
    output = args.root / "ufish-fishsim.pth"
    torch.save(model.state_dict(), output)
    print(output)
