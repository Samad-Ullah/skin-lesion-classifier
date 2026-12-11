"""Train ResNet-18 on HAM10000 and keep the epoch with the lowest val loss.

Run with:  uv run python -m skinlesion.train --epochs 10
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from skinlesion.data.loaders import make_loaders
from skinlesion.engine import evaluate, train_one_epoch
from skinlesion.labels import code_to_index
from skinlesion.models.loss import class_weights
from skinlesion.models.resnet import build_resnet18


def main(
    epochs: int = 10,
    lr: float = 1e-4,
    batch_size: int = 32,
    seed: int = 42,
    splits_path: str = "data/splits.csv",
    img_dir: str = "data/raw/images",
    out_path: str = "models/resnet18_best.pt",
) -> None:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = pd.read_csv(splits_path)
    loaders = make_loaders(splits, img_dir, batch_size=batch_size)
    train_labels = splits.loc[splits["split"] == "train", "dx"].map(code_to_index).tolist()

    model = build_resnet18().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, loaders["train"], loss_fn, optimizer, device)
        val = evaluate(model, loaders["val"], loss_fn, device)

        saved = ""
        if val["loss"] < best_loss:
            best_loss = val["loss"]
            torch.save(model.state_dict(), out)
            saved = "  <- saved"

        print(
            f"epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val['loss']:.3f} | "
            f"bal acc {val['balanced_accuracy']:.3f} | mel recall {val['mel_recall']:.3f} | "
            f"{time.time() - start:.0f}s{saved}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    main(epochs=args.epochs, lr=args.lr)
