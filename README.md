# CIFAR-10 Image Classification with ResNet-18

**A hypothesis-driven, three-stage research workflow**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gnShawon-git/cifar10-resnet18-research/blob/main/notebooks/cifar10_resnet18_research_workflow.ipynb)

**Author:** Golam Nobi Shawon ([website](https://gnshawon.vercel.app/))

**Reference baseline:** Adapted from [`ahmadrezafarvardin/resnet18-cifar10`](https://github.com/ahmadrezafarvardin/resnet18-cifar10)

## Overview

This project applies a reproducible research workflow to CIFAR-10: 50,000 training and 10,000 test RGB images, each at `32 × 32` resolution across 10 classes. It first establishes a CIFAR-10-adapted ResNet-18 baseline, investigates its errors and learned features, then tests two controlled, single-variable changes.

```mermaid
flowchart LR
    A["1 · Baseline<br/>CIFAR-10 ResNet-18"] --> B["2 · Diagnose<br/>Errors and features"]
    B --> C["3 · Ablate<br/>One change at a time"]
    C --> D["A · MLP head<br/>+ dropout"]
    C --> E["B · RandomErasing<br/>input augmentation"]
    D --> F["Compare test accuracy<br/>and Cat/Dog errors"]
    E --> F
```

The model uses a `3 × 3`, stride-1 stem and no initial max-pooling to preserve spatial detail in small images. The analysis covers per-class metrics, confusion matrices, prediction confidence, image sharpness, t-SNE visualization, and a binary linear probe on frozen `512-D` backbone features.

## Experimental results

The notebook uses batch size `128`, 50 epochs, `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`, cosine annealing, and `SEED = 42`. The figures below are the saved evaluation results in the notebook.

| Model / experiment | Change | Parameters | Test accuracy | Cat accuracy | Dog accuracy | Cat ↔ Dog errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | CIFAR-10 ResNet-18 with `Linear(512, 10)` | 11.17M | 93.65% | 84.70% | 90.60% | 131 (74 / 57) |
| **Experiment A** | MLP head (`512 → 256 → 10`) + `Dropout(0.3)` | 11.30M | 94.34% | 87.10% | **90.90%** | **115** (64 / 51) |
| **Experiment B** | `RandomErasing(p=0.5)` | 11.17M | **94.70%** | **89.30%** | 90.30% | 118 (56 / 62) |

### Findings

- **RandomErasing** has the highest test accuracy: `94.70%`, a `1.05` percentage-point gain over baseline, with no added model parameters.
- **The MLP head** has the fewest mutual Cat ↔ Dog errors (`115`, compared with `131` for baseline) and the highest Dog accuracy (`90.90%`).
- The notebook also includes confusion-matrix, confidence, sharpness, and feature-probing analyses; run those cells to generate their diagnostic plots and metrics.

## Run the notebook

Open the notebook in Colab using the badge above, or run it locally:

```powershell
python -m pip install torch torchvision numpy matplotlib scikit-learn jupyter
jupyter notebook notebooks/cifar10_resnet18_research_workflow.ipynb
```

The notebook downloads CIFAR-10 through Torchvision. It uses a CUDA GPU when available and falls back to CPU. Checkpoints and downloaded data are stored under `ML_Research/` (in Google Drive when running in Colab); these files are excluded from Git.

By default, `train_model(..., force_retrain=False)` loads a checkpoint if one exists, otherwise it trains and saves one. Set `force_retrain=True` to train again even when a checkpoint is available.

## Limitations and next steps

- Ablation results use a single seed (`42`). Repeat across multiple seeds to estimate run-to-run variance.
- Test combined interventions (MLP head plus RandomErasing), then compare with methods such as Mixup, CutMix, or label smoothing.

## Repository structure

```text
cifar10-resnet18-research/
├── notebooks/
│   └── cifar10_resnet18_research_workflow.ipynb
├── README.md
└── .gitignore
```
