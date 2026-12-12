"""Does colour alone change the prediction? Recolour validation images and predict again.

Run with:  uv run python -m skinlesion.color_shortcut
"""

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.data.transforms import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from skinlesion.explain import RUN_1, RUN_2, load_model
from skinlesion.labels import code_to_index


def load_images(df: pd.DataFrame) -> torch.Tensor:
    """All images of df as one tensor (N x 3 x 224 x 224), values 0..1, not normalised."""
    transform = T.Compose([T.Resize(256), T.CenterCrop(IMAGE_SIZE), T.ToTensor()])
    ds = SkinLesionDataset(df, "data/raw/images", transform)
    return torch.cat([images for images, _ in DataLoader(ds, batch_size=64, num_workers=4)])


def recolour(images: torch.Tensor, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """Scale red, green and blue so that the average colour moves from old to new."""
    return (images * (new / old).view(-1, 3, 1, 1)).clamp(0, 1)


@torch.no_grad()
def predict(model: torch.nn.Module, images: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Predicted class index for every image."""
    normalise = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    batches = [model(normalise(b).to(device)).argmax(dim=1).cpu() for b in images.split(64)]
    return torch.cat(batches)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv("data/raw/HAM10000_metadata.csv")[["image_id", "dataset"]]
    table = pd.read_csv("data/splits.csv").merge(meta, on="image_id")

    # Average colour of each source, from up to 300 training images.
    colour = {}
    for source, part in table[table["split"] == "train"].groupby("dataset"):
        sample = part.sample(min(300, len(part)), random_state=0)
        colour[source] = load_images(sample).mean(dim=(0, 2, 3))

    val = table[(table["split"] == "val") & table["dx"].isin(["mel", "nv"])]
    images = load_images(val)
    old = torch.stack([colour[source] for source in val["dataset"]])
    versions = {
        "original": images,
        "vidir_modern colours": recolour(images, old, colour["vidir_modern"]),
        "MoleMax colours": recolour(images, old, colour["vidir_molemax"]),
    }

    molemax = val["dataset"] == "vidir_molemax"
    groups = {
        "melanomas, other sources": (val["dx"] == "mel") & ~molemax,
        "moles, other sources": (val["dx"] == "nv") & ~molemax,
        "moles, MoleMax": (val["dx"] == "nv") & molemax,
    }
    nv = code_to_index("nv")
    for name, path in [("run 1", RUN_1), ("run 2", RUN_2)]:
        model = load_model(path, device)
        result = {}
        for version, recoloured in versions.items():
            says_nv = predict(model, recoloured, device) == nv
            result[version] = {
                group: says_nv[torch.tensor(mask.to_numpy())].float().mean().item()
                for group, mask in groups.items()
            }
        print(f"\n{name}: share of images called nv")
        print(pd.DataFrame(result).round(2))


if __name__ == "__main__":
    main()
