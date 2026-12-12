"""Train ResNet-18 on HAM10000 and keep the epoch with the lowest val loss.

Run with:  uv run python -m skinlesion.train --epochs 10
"""

import argparse
import time
from pathlib import Path

import mlflow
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
    run_name: str = "resnet18",
    colour_cast: float = 0.0,
) -> None:
    params = {
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "colour_cast": colour_cast,
    }
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = pd.read_csv(splits_path)
    loaders = make_loaders(splits, img_dir, batch_size=batch_size, colour_cast=colour_cast)
    train_labels = splits.loc[splits["split"] == "train", "dx"].map(code_to_index).tolist()

    model = build_resnet18().to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("skin-lesion")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)

        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = train_one_epoch(model, loaders["train"], loss_fn, optimizer, device)
            val = evaluate(model, loaders["val"], loss_fn, device)
            seconds = time.time() - start

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "epoch_seconds": seconds,
                    **{f"val_{name}": value for name, value in val.items()},
                },
                step=epoch,
            )

            saved = ""
            if val["loss"] < best_loss:
                best_loss = val["loss"]
                best = {"best_epoch": epoch, **{f"best_{name}": v for name, v in val.items()}}
                torch.save(model.state_dict(), out)
                saved = "  <- saved"

            print(
                f"epoch {epoch:2d} | train loss {train_loss:.3f} | val loss {val['loss']:.3f} | "
                f"bal acc {val['balanced_accuracy']:.3f} | mel recall {val['mel_recall']:.3f} | "
                f"{seconds:.0f}s{saved}"
            )

        mlflow.log_metrics(best)
        mlflow.log_artifact(str(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--run-name", default="resnet18")
    parser.add_argument("--colour-cast", type=float, default=0.0)
    parser.add_argument("--out", default="models/resnet18_best.pt")
    args = parser.parse_args()
    main(
        epochs=args.epochs,
        lr=args.lr,
        out_path=args.out,
        run_name=args.run_name,
        colour_cast=args.colour_cast,
    )
