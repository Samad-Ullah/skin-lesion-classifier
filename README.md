# Skin Lesion Classifier

[![CI](https://github.com/Samad-Ullah/skin-lesion-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Samad-Ullah/skin-lesion-classifier/actions/workflows/ci.yml)

Classifies dermoscopic images of skin lesions into 7 diagnoses (HAM10000 dataset) with a
fine-tuned ResNet-18, built with tested code, versioned data and automatic checks on every push.

> Educational project. Not a medical device and not for clinical use.

## Results

Scores on the **validation** set (1,431 images). The test set has not been used yet.

| Model | Balanced accuracy | Macro-F1 | Melanoma recall | Accuracy |
|---|---|---|---|---|
| Always predict nevus | 0.143 | 0.115 | 0.000 | 0.669 |
| Logistic regression on colour histograms | 0.479 | 0.320 | 0.447 | 0.463 |
| **ResNet-18, pretrained on ImageNet** | **0.776** | **0.714** | **0.692** | **0.776** |

- **Why not plain accuracy?** 67% of the images are nevi, so always predicting "nevus" scores 0.669
  without finding a single melanoma. Balanced accuracy counts every class equally.
- The ResNet-18 scores come from one training run, at the epoch with the lowest validation loss
  (7 of 10). That epoch was chosen on the same validation set, so they are slightly optimistic.

## Limits

- **Missed melanomas:** 49 of 159 melanoma images are missed, and 27 of those are called nevus.
- **False alarms:** about 39% of the melanoma predictions are correct.
- **Unstable scores:** melanoma recall moved between 0.48 and 0.69 from epoch to epoch.
- **Rare classes:** dermatofibroma has only 10 lesions in validation, so its score is noisy.
- **Possible shortcuts:** image source and patient age are linked to the diagnosis. For example, 94%
  of the images from one source are nevi. The model may use this, and it has not been measured yet.

## Method

- **Data:** 10,015 images of 7,470 lesions, 600x450 pixels.
- **Split:** about 70/15/15, grouped by lesion, so photos of one lesion never appear in two splits.
- **Training images:** random crop and zoom, flips, small colour changes.
- **Validation images:** resize to 256, then centre crop to 224.
- **Training:** all ResNet-18 layers, class-weighted cross-entropy, AdamW, learning rate 1e-4,
  batch size 32, 10 epochs. It runs on a 4 GB laptop GPU (Quadro P1000).

The data exploration is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

## How to run

Requires [uv](https://docs.astral.sh/uv/) and about 6 GB of free disk space for the dataset download.

```bash
uv sync                                          # install the environment
uv run pytest                                    # run the tests (no dataset needed)

uv run python -m skinlesion.data.download        # download HAM10000
uv run python -m skinlesion.models.dummy         # dummy baselines
uv run python -m skinlesion.models.logreg        # logistic regression
uv run python -m skinlesion.train --epochs 10    # train ResNet-18

uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # compare runs at localhost:5000
```

`data/splits.csv` is included, so the split is the same for everyone. GPU training still varies
slightly between runs.

## Project layout

```
src/skinlesion/   package code
  data/           download, split, dataset, transforms, loaders
  models/         baselines, ResNet-18, class weights
  engine.py       training and evaluation for one epoch
  metrics.py      metrics shared by every model
  train.py        training script
tests/            pytest tests
notebooks/        data exploration
data/             splits.csv; the images are tracked with DVC, not Git
```

## Roadmap

- [x] Leakage-free split, data exploration, baselines, tests and CI
- [x] ResNet-18 with transfer learning
- [x] Experiment tracking with MLflow
- [ ] Grad-CAM, and scores per image source and age group
- [ ] Final score on the test set

Possible extensions: hyperparameter tuning, ONNX export, an API with Docker, deployment and monitoring.

## Data

Tschandl, P., Rosendahl, C. and Kittler, H. "The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common pigmented skin lesions". *Scientific Data* 5, 180161 (2018).
[Dataset on Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). See that page for the dataset's terms of use.
