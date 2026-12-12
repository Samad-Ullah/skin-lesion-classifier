"""DataLoaders that feed batches of images to the model."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.data.transforms import eval_transform, train_transform


def make_loaders(
    splits: pd.DataFrame,
    img_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 4,
    colour_cast: float = 0.0,
) -> dict[str, DataLoader]:
    """Return {"train": ..., "val": ...}. The test split is left out on purpose."""
    loaders = {}
    for split, transform in [("train", train_transform(colour_cast)), ("val", eval_transform())]:
        ds = SkinLesionDataset(splits[splits["split"] == split], img_dir, transform)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
