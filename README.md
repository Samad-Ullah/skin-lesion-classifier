# Skin Lesion Classifier

[![CI](https://github.com/Samad-Ullah/skin-lesion-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/Samad-Ullah/skin-lesion-classifier/actions/workflows/ci.yml)

Classifies dermoscopic images of skin lesions into 7 diagnoses (HAM10000 dataset) with a
fine-tuned ResNet-18. The project covers the full path from raw data to a final test score: verified download,
leakage-free split, baselines, transfer learning, experiment tracking, tests and continuous integration. Along the
way it found, measured and reduced a shortcut: the model had learned to use the colour of the camera.

> Educational project. Not a medical device and not for clinical use.

**Contents:** [Results](#results) · [The problem](#the-problem) · [Data](#data) ·
[Design decisions](#design-decisions) · [Pipeline](#pipeline) · [Training run](#training-run) · [Colour shortcut](#the-colour-shortcut) ·
[Limits](#limits) · [Tools](#tools) · [How to run](#how-to-run) · [Roadmap](#roadmap) · [Licence](#licence)

## Results

### Final scores on the test set

The test set (1,431 images of 1,067 lesions) played no part in any choice. It was opened once, after all models
were trained, with four rules fixed beforehand: score all four models, report both versions, keep the colour-cast
version as the main model, and change nothing afterwards.

| Model | Balanced accuracy | Macro-F1 | Melanoma recall | Melanoma precision | Accuracy |
|---|---|---|---|---|---|
| **ResNet-18 with colour cast (main), run 1** | **0.704** | 0.594 | 0.560 | 0.484 | 0.742 |
| **ResNet-18 with colour cast (main), run 2** | **0.667** | 0.591 | 0.579 | 0.357 | 0.725 |
| ResNet-18 without colour cast, run 1 | 0.705 | 0.651 | 0.660 | 0.365 | 0.758 |
| ResNet-18 without colour cast, run 2 | 0.702 | 0.622 | 0.597 | 0.448 | 0.765 |

A model that ignores the image scores 0.143 balanced accuracy. The colour cast is a random tint added to the
training images, see [The colour shortcut](#the-colour-shortcut).

- **About 0.70 balanced accuracy** on images never used for any decision.
- **Removing the shortcut cost little.** Run 1 of each version scores the same (0.704 and 0.705). The average
  drops from 0.70 to 0.69, mostly because of colour-cast run 2.
- **Melanomas are still missed often.** The main models find 56 to 58% of them, against 60 to 66% without
  the colour cast.
- **The test scores are about 0.08 below validation.** Part of the gap is expected, because the best epoch was
  chosen on validation. The rest comes mainly from the smallest classes: dermatofibroma recall is 0.41 to 0.59 on
  its 17 test images, against 0.75 to 0.81 on validation. The large classes score about the same on both.

Scores and predictions for every image are in [reports/](reports/).

### Validation: baselines and model development

All choices were made on the **validation** set (1,431 images of 1,067 lesions). The baselines were only scored
there.

| Model | Balanced accuracy | Macro-F1 | Melanoma recall | Accuracy |
|---|---|---|---|---|
| Always predict nevus | 0.143 | 0.115 | 0.000 | 0.669 |
| Random guess with the class frequencies | 0.143 | 0.143 | 0.151 | 0.486 |
| Logistic regression on colour, no class weights | 0.201 | 0.217 | 0.069 | 0.668 |
| Logistic regression on colour, class weights | 0.479 | 0.320 | 0.447 | 0.463 |
| **ResNet-18, pretrained, class weights** (mean of 2 runs) | **0.78** | **0.69** | **0.64** | **0.77** |

What the comparison shows:

1. **Accuracy is misleading here.** Always answering "nevus" scores 0.669 and finds no melanoma.
2. **Class weights matter.** With the same colour features, they raise melanoma recall from 0.069 to 0.447.
3. **Learning from pixels helps.** ResNet-18 can use shape, borders and texture, which a colour histogram
   cannot describe.

ResNet-18 was trained twice with identical settings and the same seed. GPU training is not fully repeatable,
so the two runs show how much the scores move by chance:

| Run | Best epoch | Val loss | Balanced accuracy | Macro-F1 | Melanoma recall | Melanoma precision |
|---|---|---|---|---|---|---|
| 1 | 7 | 0.603 | 0.776 | 0.714 | 0.692 | 0.39 |
| 2 | 8 | 0.608 | 0.782 | 0.667 | 0.579 | 0.46 |
| 1, colour cast | 4 | 0.629 | 0.767 | 0.621 | 0.566 | 0.44 |
| 2, colour cast | 6 | 0.618 | 0.736 | 0.602 | 0.560 | 0.34 |

Balanced accuracy is almost the same, but **melanoma recall differs by 11 points**. Run 1 finds more melanomas
and raises more false alarms; run 2 does the opposite. A single run would have hidden this.

In each run, the epoch was chosen on the same validation set, so the scores are slightly optimistic.

<details>
<summary><b>ResNet-18 confusion matrix (run 1, validation images)</b></summary>

Rows are the true class, columns the prediction.

| | akiec | bcc | bkl | df | mel | nv | vasc | Recall |
|---|---|---|---|---|---|---|---|---|
| **akiec** | **34** | 2 | 10 | 0 | 1 | 0 | 0 | 0.72 |
| **bcc** | 4 | **64** | 1 | 1 | 2 | 1 | 1 | 0.86 |
| **bkl** | 7 | 4 | **102** | 3 | 27 | 14 | 0 | 0.65 |
| **df** | 1 | 0 | 0 | **12** | 0 | 3 | 0 | 0.75 |
| **mel** | 3 | 5 | 11 | 1 | **110** | 27 | 2 | 0.69 |
| **nv** | 6 | 4 | 26 | 1 | 143 | **770** | 8 | 0.80 |
| **vasc** | 0 | 0 | 0 | 0 | 0 | 1 | **19** | 0.95 |

Balanced accuracy is the mean of the recall column.

</details>

## The problem

A dermoscope is a magnifying device used to photograph skin lesions. Given one such photo, the model picks
one of 7 diagnoses. Three things make this harder than ordinary image classification:

- **The classes are very unequal.** There are 58 nevi for every dermatofibroma.
- **The mistakes are not equally bad.** Calling a melanoma a harmless mole is far worse than the reverse.
- **The images carry hidden hints.** Camera and clinic are linked to the diagnosis, so a model can score well
  for the wrong reason.

Most design decisions below respond to one of these points.

## Data

[HAM10000](https://doi.org/10.7910/DVN/DBW86T): 10,015 images of 7,470 lesions, all 600x450 pixels.

| Code | Diagnosis | Group | Images | Lesions | Share |
|---|---|---|---|---|---|
| nv | Melanocytic nevus (mole) | benign | 6,705 | 5,403 | 66.9% |
| mel | Melanoma | malignant | 1,113 | 614 | 11.1% |
| bkl | Benign keratosis | benign | 1,099 | 727 | 11.0% |
| bcc | Basal cell carcinoma | malignant | 514 | 327 | 5.1% |
| akiec | Actinic keratosis / intraepithelial carcinoma | malignant or pre-cancer | 327 | 228 | 3.3% |
| vasc | Vascular lesion | benign | 142 | 98 | 1.4% |
| df | Dermatofibroma | benign | 115 | 73 | 1.1% |

### What the exploration found

The full analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

| Finding | Evidence | Consequence |
|---|---|---|
| Lesions are photographed more than once | 1.34 images per lesion, 1.81 for melanoma | Split by lesion, not by image |
| The image source predicts the diagnosis | 94% of the `vidir_molemax` images are nevi; 90% of akiec comes from `rosendahl` | Vary zoom and colour in training; evaluate per source |
| Labels differ in quality | Every mel, bcc and akiec was confirmed by histopathology, but only 37% of nevi | Many nevi are easy cases, so scores may be higher than in a clinic |
| Age differs by class | Median age 45 for nevi, 60 for melanoma, 70 for bcc and akiec | Skin shows age, so evaluate per age group |
| Missing values take different forms | Empty cells, the text "unknown", and some suspicious ages of 0 | Metadata is not used as model input |

## Design decisions

### Split by lesion

Two photos of the same lesion look almost the same. If one is in training and the other in validation, the
model can recognise the lesion instead of the disease, and the score is too high.

`StratifiedGroupKFold` keeps all photos of a lesion in one split and keeps the class shares similar. The result
is 7,153 training, 1,431 validation and 1,431 test images (about 71/14/14). No lesion is in more than one split.
The split is saved in [data/splits.csv](data/splits.csv), so every model uses the same one.

### Balanced accuracy as the main metric

Balanced accuracy is the average recall over the 7 classes, so each class counts the same whatever its size.
A model that ignores the image scores 1/7 = 0.143, which gives a clear zero point.

It is always read together with **melanoma recall** (how many melanomas are found), **macro-F1** (which also
punishes false alarms) and the confusion matrix.

### Baselines before deep learning

Each model answers one question, and the next one has to beat it:

1. **Dummy models:** what score needs no learning at all?
2. **Logistic regression on 24 colour values:** how far does colour alone go? Each image becomes a histogram with
   8 bins per RGB channel.
3. **ResNet-18:** does learning from the pixels add anything?

### ResNet-18 with transfer learning

The training set has only 82 dermatofibroma images, which is very little for a network that starts from
nothing. ResNet-18 starts from weights learned on ImageNet, so it already responds to edges, colours and
textures. Its 1,000-class output layer is replaced with a 7-class one, and all 11.2 million parameters are
fine-tuned.

ResNet-18 was chosen over larger networks because it fits a 4 GB laptop GPU, trains in minutes per epoch, and
is a widely used reference. How much the ImageNet weights help here has not been measured yet.

### Class-weighted loss

Without weights, 67% of the training signal comes from nevi. Each class gets the weight

```
weight = training images / (7 * images in the class)
```

| akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|
| 4.37 | 2.79 | 1.30 | 12.46 | 1.29 | 0.21 | 10.02 |

Every class then has the same total weight. The cost is more false alarms: the model is less reluctant to
predict a rare class. The weights are computed from the training split only.

### Random images for training, fixed images for validation

| Step | Training | Validation | Why |
|---|---|---|---|
| Crop | Random area, 40 to 75% of the image, resized to 224x224 | Short side to 256, centre crop of 224x224 | Sources differ in zoom, so zoom should not be a clue |
| Flip | Horizontal and vertical, 50% each | None | A lesion has no natural "up" |
| Colour | Brightness, contrast and saturation ±20%, hue ±0.02 | None | Sources differ in colour. Hue changes stay small because colour is also diagnostic |
| Tint (main models) | Red, green and blue each multiplied by a random factor from 0.75 to 1.25 | None | Makes camera colour a useless clue, see [The colour shortcut](#the-colour-shortcut) |
| Normalise | ImageNet mean and standard deviation | Same | The pretrained weights expect it |

The crop stays nearly square (ratio 0.9 to 1.1), because stretching would change the lesion's shape.
Validation has no randomness, so a change in score comes from the model and not from the images.

### The best epoch is chosen by validation loss

Some classes have only 10 to 14 lesions in validation, so recall jumps when a few images change. The loss also
reflects how confident the model is and moves more smoothly. The epoch with the lowest validation loss is saved.

### The test set was opened once

Every choice made by looking at validation makes that score a little too optimistic. The test set was kept for
one final measurement: `make_loaders` returns no test loader, so it could not be used by accident during
development. `final_score.py --split test` was then run once.

## Pipeline

```mermaid
flowchart LR
    A[HAM10000<br/>download + checksum] --> B[Split<br/>grouped by lesion]
    B --> C[Dataset +<br/>transforms]
    C --> D[DataLoader<br/>batches of 32]
    D --> E[ResNet-18]
    E --> F[Weighted loss]
    F -->|update weights| E
    E --> G[Validation<br/>metrics]
    G --> H[MLflow<br/>+ best model]
```

```
src/skinlesion/
  labels.py            class codes and their fixed order
  metrics.py           metrics and confusion table, shared by every model
  features.py          colour histogram for the logistic regression
  engine.py            one epoch of training, and evaluation
  train.py             training script with MLflow tracking
  gradcam.py           heatmap for one image and one class
  explain.py           Grad-CAM picture grids for groups of images
  subgroups.py         scores per image source and age group
  color_shortcut.py    recolours images and predicts again
  final_score.py       scores the four final models on validation or test
  data/
    download.py        download and checksum
    split.py           split grouped by lesion
    dataset.py         one image and its label
    transforms.py      training and validation preprocessing
    loaders.py         batches for training and validation
  models/
    dummy.py           baselines without learning
    logreg.py          logistic regression
    resnet.py          ResNet-18 with a new output layer
    loss.py            class weights
tests/                 pytest tests
notebooks/             data exploration
reports/               final scores and predictions for every image
docs/                  picture used in this README
data/                  splits.csv; the images are tracked with DVC, not Git
```

## Training run

AdamW, learning rate 1e-4, batch size 32, 10 epochs, seed 42. This is run 1:

| Epoch | Train loss | Val loss | Balanced accuracy | Melanoma recall |
|---|---|---|---|---|
| 1 | 1.170 | 0.914 | 0.648 | 0.478 |
| 2 | 0.800 | 0.710 | 0.723 | 0.547 |
| 3 | 0.681 | 0.860 | 0.681 | 0.560 |
| 4 | 0.633 | 0.654 | 0.746 | 0.623 |
| 5 | 0.542 | 0.672 | 0.725 | 0.547 |
| 6 | 0.468 | 0.645 | 0.758 | 0.547 |
| **7 (saved)** | 0.463 | **0.603** | **0.776** | **0.692** |
| 8 | 0.434 | 0.811 | 0.749 | 0.528 |
| 9 | 0.417 | 0.825 | 0.733 | 0.535 |
| 10 | 0.370 | 0.967 | 0.709 | 0.585 |

- **Starting point:** with equal scores for all 7 classes, the loss is ln 7 = 1.95. The untrained network
  started there.
- **Overfitting:** after epoch 7 the training loss keeps falling while the validation loss rises. The model is
  starting to memorise the training images.
- **Instability:** the validation scores move a lot between epochs. A learning rate that shrinks during
  training is a natural next experiment.

Run 2 behaved the same way: its best epoch was 8, and its validation loss rose to 1.125 by epoch 10.

The runs took 48 and 30 minutes on a laptop with a 4 GB Quadro P1000.

## The colour shortcut

![The same melanoma photo with its original colours, predicted as melanoma, and with changed colours, predicted as a harmless mole](docs/colour_shortcut.png)

The overall scores hide a problem: **the model partly relies on the colour of the photo, not only on the
lesion.** It was found in three steps, all on validation images.

### 1. Grad-CAM: the model looks at the lesion

In the heatmaps that were inspected, the highlighted area is mostly on the lesion, not on the background or on
hair. This is also true for melanomas that both runs missed. Grad-CAM cannot show a colour problem, though,
because the colour covers the lesion as well.

### 2. Scores per source: one camera system is far too easy

| Image source | Nevi | Nevi recognised (run 1 / run 2) |
|---|---|---|
| `vidir_molemax` | 521 | **99% / 99%** |
| `rosendahl` | 124 | 53% / 55% |
| `vidir_modern` | 252 | 60% / 59% |
| `vienna_dias` | 61 | 59% / 59% |

Without the MoleMax images, the share of recognised nevi falls from 80% to 58%, and balanced accuracy from 0.78
to 0.74. Two explanations are possible: MoleMax nevi are easier (they were monitored, not biopsied), or the model
recognises the pink tint of MoleMax photos.

### 3. Recolouring: colour alone changes the answer

To separate the two, the photos were recoloured so that their average colour matches another source. The lesion
itself stays the same. The table shows how often the model answers "nevus" (run 1 / run 2):

| Images | Original | `vidir_modern` colours | MoleMax colours |
|---|---|---|---|
| **Melanomas**, other sources | 16% / 10% | 14% / 8% | **49% / 43%** |
| Nevi, other sources | 58% / 58% | 54% / 53% | 86% / 86% |
| Nevi, MoleMax | 99% / 99% | 84% / 80% | 99% / 99% |

- **Colour is a shortcut.** With MoleMax colours, melanomas are called nevi three to four times as often.
- **MoleMax nevi also seem easier.** With `vidir_modern` colours, 80 to 84% are still recognised, compared with
  53 to 54% of the other nevi.

The recolouring scales the red, green and blue channels, so it only imitates another camera. The `vidir_modern`
column is a check that recolouring by itself does not confuse the model, but it is a smaller colour change.

### Age

Melanomas of patients under 50 are called nevus more often (36% / 26%) than at ages 50 to 69 (12% / 4%) or from 70
(9% / 6%). This rests on only 19 lesions under 50, so it is a hint and not a conclusion.

### The fix: a random tint during training

`train.py --colour-cast 0.25` multiplies the red, green and blue channels of every training photo by separate
random factors between 0.75 and 1.25, so that colour becomes a useless clue. Two conditions were set before
training: melanomas with MoleMax colours must be called nevus clearly less often than 49% / 43%, and balanced
accuracy should stay near 0.78.

| Melanomas from other sources called nevus (run 1 / run 2) | Original colours | MoleMax colours |
|---|---|---|
| Before the fix | 16% / 10% | **49% / 43%** |
| After the fix | 16% / 10% | **18% / 13%** |

- **The shortcut is nearly gone:** the colour of the photo now changes the answer very little.
- **It cost some accuracy on validation:** balanced accuracy fell to 0.767 and 0.736, so the second condition
  was not fully met. More melanomas are now called benign keratosis, which looks similar.
- **On the test set the cost is smaller:** 0.704 and 0.667, against 0.705 and 0.702 without the fix.
- **What this does not show:** the tint in the test resembles the tint used in training. It shows that the model
  no longer depends on this colour difference, not that it would work with any camera.

The colour-cast version is the main model. A model that can miss a melanoma because the photo is pinker is
not acceptable, even if it scores slightly higher.

## Limits

- **Missed melanomas:** on the test set, the main models miss 42 to 44% of the 159 melanoma images. 35 and 26 of
  them are called nevus, the most dangerous mistake.
- **False alarms:** only 36 to 48% of the melanoma predictions are correct.
- **Unstable results:** identical settings give different models. Melanoma recall varied by 11 points on
  validation, and balanced accuracy by 4 points on the test set. Two runs per version are too few for a reliable
  average.
- **Very small classes:** dermatofibroma has 17 test images and vascular lesions 20. Their recall is a rough
  indication only.
- **Shortcuts:** the colour shortcut was reduced for one kind of colour change only. Other camera differences and
  the age of the skin may still be used.
- **One dataset:** all images come from HAM10000. Nothing here shows how the model would do with other cameras,
  clinics or groups of patients.

## Tools

| Tool | Used for | Why |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python environment | `uv.lock` pins every version, so others get the same environment |
| PyTorch, torchvision | Model and training | Full control of the training loop, and pretrained models |
| scikit-learn | Split, baselines, metrics | Tested implementations instead of own versions |
| [DVC](https://dvc.org/) | Data versioning | 2.8 GB of images do not belong in Git; DVC stores their fingerprint |
| [MLflow](https://mlflow.org/) | Experiment tracking | Records settings, scores per epoch and the model of every run |
| pytest | Tests | Catches silent errors, such as mixed-up labels or a random validation transform |
| pre-commit, ruff | Code style | Formatting and import order are fixed before each commit |
| nbstripout | Notebooks | Removes outputs, so changes stay readable |
| GitHub Actions | CI | Runs the style checks and tests on a clean machine after every push |

The tests use small generated images, so they need neither the dataset nor a GPU.

## How to run

Requires [uv](https://docs.astral.sh/uv/) and about 6 GB of free disk space for the dataset download. A CUDA GPU
is recommended for training; without one the code uses the CPU, which is much slower.

```bash
git clone https://github.com/Samad-Ullah/skin-lesion-classifier.git
cd skin-lesion-classifier
uv sync                                          # install the environment
uv run pytest                                    # run the tests

uv run python -m skinlesion.data.download        # download HAM10000 and check the files
uv run python -m skinlesion.models.dummy         # baselines without learning
uv run python -m skinlesion.models.logreg        # logistic regression
uv run python -m skinlesion.train --epochs 10 --colour-cast 0.25 --run-name my-run
uv run python -m skinlesion.final_score --split val     # score the four models listed in final_score.py
```

The best model is saved to `models/resnet18_best.pt`. To compare runs in the browser:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://localhost:5000
```

The analysis scripts `skinlesion.explain`, `skinlesion.subgroups` and `skinlesion.color_shortcut` compare two
trained models. Set their paths in `RUN_1` and `RUN_2` at the top of `explain.py`.

`train.py` also accepts `--lr`, `--colour-cast` and `--out`. The seed is fixed, but GPU training still varies slightly between runs.

## Roadmap

- [x] Leakage-free split, data exploration, baselines, tests and CI
- [x] ResNet-18 with transfer learning
- [x] Experiment tracking with MLflow
- [x] Grad-CAM, to see which part of the image drives a prediction
- [x] Scores per image source and age group
- [x] Colour shortcut measured by recolouring images
- [x] Training with random colour tints, to reduce the shortcut
- [x] Final score on the test set

Possible extensions: ResNet-18 with a frozen backbone and without pretraining, hyperparameter tuning, ONNX
export, an API with Docker, deployment and monitoring.

## Licence

The code is released under the [MIT licence](LICENSE). The HAM10000 images are not part of this repository and
have their own licence, see below.

## Reference

Tschandl, P., Rosendahl, C. and Kittler, H. "The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions". *Scientific Data* 5, 180161 (2018).
[Dataset on Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). The dataset is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The picture in `docs/` is a cropped and recoloured
image from it (ISIC_0029538).
