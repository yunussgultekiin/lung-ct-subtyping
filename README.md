# EfficientNet Lung CT Cancer Subtyping

Fine-tuned **EfficientNet-B0** model that classifies lung CT-scan images into four categories: `adenocarcinoma`, `large.cell.carcinoma`, `normal` and `squamous.cell.carcinoma`.

> **Research use only.** This is a machine learning research project, not a medical device. It is not intended for clinical use, diagnosis or any healthcare decision-making, and has not been validated for that purpose. Predictions must never be used to make or support real medical decisions without review by a qualified pathologist or radiologist.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Highlights

- **Dataset audit before training.** Exact and perceptual hashing found heavy `normal`-class duplication and cross-split leakage in the original split.
- **Leakage-aware splits.** The data is deduplicated to 824 unique images, with a fixed 165-image held-out test set and a grouped 5-fold cross-validation.
- **Two-stage fine-tuning.** Classifier-head training on a frozen backbone, followed by full fine-tuning with discriminative learning rates.
- **Held-out test.** 0.9333 accuracy and 0.8863 macro F1, with the test set evaluated exactly once.

## Overview

A single script, `run_training.sh`, runs the full pipeline: `model-info` → `audit-data` → `make-splits` → `cv` → `final-train` → `evaluate`. The dataset is audited and deduplicated first, cross-validation gives a leakage-free performance estimate, and the final model is retrained on the whole development pool and evaluated once on the held-out test set.

## Dataset

**Source.** Four-class lung CT-scan classification dataset (`adenocarcinoma`, `large.cell.carcinoma`, `normal`, `squamous.cell.carcinoma`), originally published by Kabil007 on Hugging Face ([Kabil007/LungCancer4Types](https://huggingface.co/datasets/Kabil007/LungCancer4Types), Apache-2.0 license). The raw archive ships 1000 images split into `train` (613), `valid` (72) and `test` (315) folders.

**Audit.** Before trusting that split, `src/data_audit.py` hashes every file (MD5 exact match and perceptual hash via `imagehash.phash`) and clusters duplicates within each class. This found:

- **`normal`-class duplication.** Only 49 of the 215 `normal` files are distinct images (4.39x duplication, via copy-pasted files such as `11.png` / `11 - Copy.png` / `11 - Copy (2).png`). The other three classes are barely affected (~1.01–1.02x).
- **Cross-split leakage.** 85% of the `normal` images in the original `test` folder are exact or near-duplicate copies of images already in `train` / `valid`, so the original split is not a clean, leakage-free holdout for that class.
- **One cross-label duplicate.** A single image is filed under two mutually exclusive labels (`large.cell.carcinoma` and `squamous.cell.carcinoma`). The copies are byte-identical, almost certainly a labeling mistake in the source dataset. Since there is no way to tell which label is correct, both copies are excluded (`data/splits/cross_label_hash_collisions.csv`).
- **Image-level, not patient-level, grouping.** No patient or study identifiers exist anywhere in the dataset (filenames are generic, and class-folder names encode a TNM stage shared by the whole class, not per patient). Cross-validation is therefore grouped by verified duplicate-cluster id as the best available proxy.
- **HF dataset-card row count.** The dataset card's viewer reports "1,001 rows" while the documented split sums to 1000. This project's audit found exactly 1000 image files with 0 corrupted or unreadable files, so the "1,001" figure is almost certainly a benign viewer artifact, not a real data issue.

A visual walkthrough of these findings (duplicate images side by side, the cross-label pair and more) is in [`exploratory_data_analysis.ipynb`](exploratory_data_analysis.ipynb).

**Resulting splits.** The pipeline deduplicates the raw data down to 824 unique images and draws one fixed held-out test set (165 images) plus a 5-fold cross-validation split from the remaining 659-image development pool. Both are grouped by duplicate-cluster id, so no duplicate image can cross a split boundary (`src/splits.py`).

## Model

- **Architecture.** `torchvision.models.efficientnet_b0`, pretrained on ImageNet, with the classifier head rebuilt as `Dropout → Linear(num_classes)` (`src/model.py`).
- **Input size.** 224×224 RGB, normalized with the standard ImageNet mean and standard deviation.
- **Augmentation (train only).** Random horizontal flip, random rotation (±10°), random affine translate / scale (±5% / 90–110%) and brightness / contrast jitter (±15%). Augmentation is kept deliberately mild because these are medical CT images: no vertical flip, and no cutout or erasing that could hide diagnostic regions.

## Method

**Two-stage fine-tuning with discriminative learning rates.** Each model starts from ImageNet-pretrained EfficientNet-B0. Stage 1 freezes the backbone and trains only the classifier head (`freeze_epochs`, tunable; `0` skips straight to stage 2). Stage 2 unfreezes the whole network and trains both parts together, with a lower learning rate for the pretrained backbone and a higher one for the classifier head, so the backbone is nudged gently while the head keeps learning fast (`src/model.py:build_optimizer`, `src/training.py:TwoStageTrainer`). This combination is the standard transfer-learning recipe popularized by ULMFiT (Howard & Ruder, 2018) and the fastai library.

**Learning-rate schedule.** Warmup with cosine decay by default. `ReduceLROnPlateau` and a constant-LR baseline are also selectable (`src/training.py:build_scheduler`).

**5-fold cross-validation.** `src/cross_validation.py:CrossValidationRunner` trains 5 independent models (fresh ImageNet weights each time, no checkpoint carried over between folds) on the grouped, stratified folds described above, and reports per-fold and mean ± std accuracy, macro F1 and per-class F1.

**Hyperparameters.** Fixed by hand rather than searched. With only ~660 development images, an Optuna/TPE search was tried and dropped: an early trial with unremarkable settings already reached 0.90–0.97 macro F1 on 4 of 5 folds within a few dozen epochs, so a full search added a lot of wall-clock time for little expected benefit on a dataset this small. The fixed defaults (`src/config.py:HyperParams`) are informed by that trial and standard transfer-learning practice:

| Hyperparameter | Value |
|---|---:|
| `freeze_epochs` | 4 |
| `backbone_lr` | 5e-5 |
| `head_lr` | 5e-4 |
| `weight_decay` | 1e-4 |
| `dropout` | 0.2 |
| `batch_size` | 16 |
| `scheduler` | cosine |
| `warmup_epochs` | 3 |
| `early_stopping_patience` | 8 |
| `label_smoothing` | 0.05 |

`python -m src.main cv` runs the 5-fold cross-validation with these settings (or an overriding `--params some.json`) only to get an honest, leakage-free performance estimate (mean ± std) and to see roughly how many epochs the model needs before it stops improving. It does not search anything, and it never touches the held-out test set.

**Final model.** One model is retrained on the entire 659-image development pool for a fixed number of epochs, the mean of each fold's best epoch from the `cv` run, because there is no validation split left to early-stop against at this stage. It is then evaluated on the 165-image held-out test set exactly once (`src/cross_validation.py:FinalRetrainer`, `src/evaluate.py`).

## Results

Full pipeline run (`cv` → `final-train` → `evaluate`) with the fixed hyperparameters above and the held-out test set evaluated exactly once. The derived `final_epochs`, the mean best epoch across the CV folds, is **24**.

### 5-Fold Cross-Validation

| Fold | Best epoch | Accuracy | Macro F1 |
|---|---:|---:|---:|
| 0 | 20 | 0.9318 | 0.9490 |
| 1 | 25 | 0.9848 | 0.9776 |
| 2 | 30 | 0.9545 | 0.9605 |
| 3 | 21 | 0.9621 | 0.9342 |
| 4 | 22 | 0.9771 | 0.9689 |
| **Mean ± std** | — | 0.9621 ± 0.0185 | 0.9580 ± 0.0152 |

| Class | F1 (mean ± std across folds) |
|---|---:|
| `adenocarcinoma` | 0.9595 ± 0.0221 |
| `large.cell.carcinoma` | 0.9654 ± 0.0295 |
| `normal` | 0.9396 ± 0.0645 |
| `squamous.cell.carcinoma` | 0.9676 ± 0.0286 |

The `normal` row's standard deviation is 2–3x that of every other class, as expected, since `normal` has only ~8 validation images per fold (see the Limitations section).

### Development Pool vs. Held-Out Test

| Split | Accuracy | Macro F1 |
|---|---:|---:|
| Train (development pool, 659 images) | 0.9788 | 0.9709 |
| Held-out test (165 images) | 0.9333 | 0.8863 |
| **Gap (train − test)** | +0.0454 | +0.0846 |

### Held-Out Test per Class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `adenocarcinoma` | 0.88 | 0.99 | 0.93 | 67 |
| `large.cell.carcinoma` | 0.97 | 0.89 | 0.93 | 37 |
| `normal` | 0.86 | 0.60 | 0.71 | 10 |
| `squamous.cell.carcinoma` | 1.00 | 0.96 | 0.98 | 51 |

**Reading the `normal` row.** Its test recall (0.60) is the weak point of these results: 4 of 10 `normal` test images are misclassified as `adenocarcinoma` (see the confusion matrix below). This is not a training bug. The entire dataset contains only 49 unique `normal` images, so a single extra miss on a 10-image test slice swings recall by 10 points. The CV per-class std for `normal` (0.0645, 2–3x every other class) shows the same instability during cross-validation, before the test set was ever touched. The other three classes, the cancer subtypes that matter most for this task, hold up well: F1 0.93–0.98 on the held-out test, with low variance across CV folds. Fixing the `normal`-class gap would require more genuine `normal`-class CT images; further hyperparameter tuning cannot solve it.

### Plots

![5-fold CV per-class F1](outputs/plots/cv_summary.png)

![Confusion matrix](outputs/plots/confusion_matrix.png)

## Getting Started

### Requirements

Dependencies are listed in `requirements.txt`. If you need a specific CUDA toolkit build of `torch` / `torchvision` (rather than whatever PyPI resolves by default), install those two packages manually per [pytorch.org/get-started](https://pytorch.org/get-started/locally/) before running the script.

### Installation

```bash
git clone https://github.com/yunussgultekiin/lung-ct-subtyping.git
cd lung-ct-subtyping
./run_training.sh
```

This single script creates a local `.venv`, installs `requirements.txt`, checks for a CUDA-capable GPU, downloads the raw dataset from Hugging Face if `data/raw/Data` is missing, and then runs the full pipeline. Every step is idempotent (skipped if its output already exists), so re-running the script after an interruption picks up where it left off.

### Pipeline Commands

| Command | Purpose |
|---|---|
| `python -m src.main audit-data` | Deduplicate the raw dataset and write `data/splits/dataset_manifest.csv` |
| `python -m src.main make-splits` | Draw the held-out test set and 5-fold CV assignment from the manifest |
| `python -m src.main cv` | Run 5-fold cross-validation with a given (or default) hyperparameter set and write `outputs/reports/cv_result.json` |
| `python -m src.main final-train` | Retrain on the full development pool using `outputs/reports/cv_result.json` |
| `python -m src.main evaluate` | Evaluate the final model on the development pool and the held-out test set (run once) |
| `python -m src.main model-info` | Export the model architecture (layers, shapes, parameter counts via `torchinfo`) to `outputs/model_info.json` |
| `python -m src.main predict --path <image_or_folder>` | Run inference with the saved checkpoint |

## Limitations

- **Image-level grouping only.** Grouping by duplicate-cluster id prevents the duplication leakage found in the audit, but it cannot rule out leakage between visually distinct images from the same patient or study. This is not resolvable without patient or study metadata, which the dataset does not provide.
- **Small `normal` class.** The dataset contains only 49 unique `normal` images, so the held-out test set has roughly 10 of them and each CV fold 7–8. Per-class metrics for `normal` should be read with that variance in mind.

## License

Released under the [MIT License](LICENSE). The source dataset is distributed under the Apache-2.0 license.
