"""Save Grad-CAM picture grids for groups of validation images.

Run with:  uv run python -m skinlesion.explain
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.data.transforms import IMAGENET_MEAN, IMAGENET_STD, eval_transform
from skinlesion.gradcam import grad_cam
from skinlesion.labels import CLASS_CODES, code_to_index
from skinlesion.models.resnet import build_resnet18

RUN_1 = "models/resnet18_run1_epoch7.pt"
RUN_2 = "models/resnet18_run2_epoch8.pt"


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    model = build_resnet18(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict(model: torch.nn.Module, ds: SkinLesionDataset, device: torch.device) -> list[str]:
    """Predicted class code for every image, in dataset order."""
    codes = []
    for images, _ in torch.utils.data.DataLoader(ds, batch_size=32, num_workers=4):
        codes += [CLASS_CODES[i] for i in model(images.to(device)).argmax(dim=1).tolist()]
    return codes


def save_grid(
    model: torch.nn.Module,
    ds: SkinLesionDataset,
    table: pd.DataFrame,
    path: Path,
    device: torch.device,
    n: int = 8,
) -> None:
    """Top row: photos. Bottom row: heatmap for the class the model predicted."""
    rows = table.drop_duplicates("lesion_id")
    rows = rows.sample(min(n, len(rows)), random_state=0)
    mean, std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
    fig, axes = plt.subplots(2, n, figsize=(2 * n, 4.6))
    for ax in axes.flat:
        ax.axis("off")
    for col, (i, row) in enumerate(rows.iterrows()):
        image, _ = ds[i]
        photo = (image.permute(1, 2, 0) * std + mean).clamp(0, 1)
        heatmap = grad_cam(model, image.to(device), code_to_index(row["pred"])).cpu()
        axes[0, col].imshow(photo)
        axes[0, col].set_title(f"{row['image_id']}\ntrue {row['dx']}", fontsize=8)
        axes[1, col].imshow(photo)
        axes[1, col].imshow(heatmap, cmap="jet", alpha=0.4)
        axes[1, col].set_title(f"pred {row['pred']}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(out_dir: str = "outputs/gradcam") -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = pd.read_csv("data/splits.csv")
    meta = pd.read_csv("data/raw/HAM10000_metadata.csv")[["image_id", "dataset"]]
    val = splits[splits["split"] == "val"].merge(meta, on="image_id")
    ds = SkinLesionDataset(val, "data/raw/images", eval_transform())

    model = load_model(RUN_1, device)
    val["pred"] = predict(model, ds, device)
    val["pred_2"] = predict(load_model(RUN_2, device), ds, device)

    mel, nv = val["dx"] == "mel", val["dx"] == "nv"
    molemax = val["dataset"] == "vidir_molemax"
    says_mel, says_mel_2 = val["pred"] == "mel", val["pred_2"] == "mel"
    groups = {
        "1_melanoma_found": val[mel & says_mel],
        "2_melanoma_missed_by_both": val[mel & ~says_mel & ~says_mel_2],
        "3_mole_called_melanoma": val[nv & says_mel],
        "4_molemax_mole_correct": val[nv & molemax & (val["pred"] == "nv")],
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in groups.items():
        save_grid(model, ds, table, out / f"{name}.png", device)
        print(f"{name}: {len(table)} images, {table['lesion_id'].nunique()} lesions")


if __name__ == "__main__":
    main()
