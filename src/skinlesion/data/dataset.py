"""PyTorch Dataset for HAM10000: one (image, label) pair at a time."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from skinlesion.labels import code_to_index


class SkinLesionDataset(Dataset):
    """Images and integer labels for the rows of df (needs image_id and dx columns)."""

    def __init__(
        self, df: pd.DataFrame, img_dir: str | Path, transform: Callable | None = None
    ) -> None:
        self.image_ids = df["image_id"].tolist()
        self.labels = df["dx"].map(code_to_index).tolist()
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        path = self.img_dir / f"{self.image_ids[idx]}.jpg"
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[idx]
