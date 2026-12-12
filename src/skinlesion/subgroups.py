"""Validation scores per image source and per age group, for both training runs.

Run with:  uv run python -m skinlesion.subgroups
"""

import pandas as pd
import torch

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.data.transforms import eval_transform
from skinlesion.explain import RUN_1, RUN_2, load_model, predict


def subgroup_table(val: pd.DataFrame, column: str) -> pd.DataFrame:
    """Melanoma recall and mole recall per group, for the columns run_1 and run_2."""
    rows = []
    for group, part in val.groupby(column, observed=True):
        mel, nv = part[part["dx"] == "mel"], part[part["dx"] == "nv"]
        row = {
            column: group,
            "mel_images": len(mel),
            "mel_lesions": mel["lesion_id"].nunique(),
            "nv_images": len(nv),
        }
        for run in ["run_1", "run_2"]:
            row[f"mel_recall_{run}"] = (mel[run] == "mel").mean()
            row[f"nv_recall_{run}"] = (nv[run] == "nv").mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index(column).round(2)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = pd.read_csv("data/splits.csv")
    meta = pd.read_csv("data/raw/HAM10000_metadata.csv")[["image_id", "age", "dataset"]]
    val = splits[splits["split"] == "val"].merge(meta, on="image_id")
    # Ages of 0 are probably missing values, so the first group starts at 1.
    val["age_group"] = pd.cut(
        val["age"], bins=[1, 50, 70, 200], right=False, labels=["under 50", "50-69", "70+"]
    )

    ds = SkinLesionDataset(val, "data/raw/images", eval_transform())
    for run, path in [("run_1", RUN_1), ("run_2", RUN_2)]:
        val[run] = predict(load_model(path, device), ds, device)

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        for column in ["dataset", "age_group"]:
            print(subgroup_table(val, column), "\n")


if __name__ == "__main__":
    main()
