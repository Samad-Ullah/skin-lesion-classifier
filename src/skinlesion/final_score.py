"""Score the four trained models on one split. Use the test split only once, at the very end.

Run with:  uv run python -m skinlesion.final_score --split val
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.data.transforms import eval_transform
from skinlesion.explain import load_model, predict
from skinlesion.labels import code_to_index
from skinlesion.metrics import compute_metrics, confusion_table

MODELS = {
    "original, run 1": "models/resnet18_run1_epoch7.pt",
    "original, run 2": "models/resnet18_run2_epoch8.pt",
    "colour cast, run 1": "models/cast_run1.pt",
    "colour cast, run 2": "models/cast_run2.pt",
}


def main(split: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = pd.read_csv("data/splits.csv")
    part = splits[splits["split"] == split].reset_index(drop=True)
    ds = SkinLesionDataset(part, "data/raw/images", eval_transform())
    y_true = part["dx"].map(code_to_index).tolist()

    scores = {}
    for name, path in MODELS.items():
        part[name] = predict(load_model(path, device), ds, device)
        y_pred = part[name].map(code_to_index).tolist()
        table = confusion_table(y_true, y_pred)
        scores[name] = {
            **compute_metrics(y_true, y_pred),
            "mel_precision": table.loc["mel", "mel"] / max(table["mel"].sum(), 1),
        }
        print(f"\n{name}\n{table}")

    result = pd.DataFrame(scores).T.round(3)
    print(f"\n{split}: {len(part)} images, {part['lesion_id'].nunique()} lesions")
    print(result.to_string())

    out = Path("reports")
    out.mkdir(exist_ok=True)
    result.to_csv(out / f"{split}_scores.csv")
    part.to_csv(out / f"{split}_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    main(parser.parse_args().split)
