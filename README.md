# CIFAR-10 Image Classification with ResNet-18

**A hypothesis-driven, three-stage research workflow**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gnShawon-git/cifar10-resnet18-research/blob/main/notebooks/cifar10_resnet18_research_workflow.ipynb)

**Author:** Golam Nobi Shawon ([website](https://gnshawon.vercel.app/))

**Reference baseline:** Adapted from [`ahmadrezafarvardin/resnet18-cifar10`](https://github.com/ahmadrezafarvardin/resnet18-cifar10)

## Overview

This project studies CIFAR-10, a 10-class image dataset with 50,000 training and 10,000 test RGB images at `32 × 32` resolution. It reproduces a ResNet-18 baseline adapted for small images, investigates its errors and features, then evaluates two controlled, single-variable ablations.

```mermaid
flowchart TB
    A["Level 1 · Baseline Reproduction<br/>ResNet18CIFAR · 3×3 stride-1 stem · no initial max-pooling<br/>50 epochs · SGD + CosineAnnealingLR<br/>93.65% test accuracy"] --> B["Level 2 · Error Diagnostics<br/>131 Cat ↔ Dog errors · 67/131 above 90% confidence<br/>Laplacian sharpness: 2016.62 correct vs 2004.01 misclassified<br/>92.10% binary probe on frozen 512-D features"]
    B --> C["Level 3 · Controlled Ablations<br/>SEED = 42"]
    C --> D["Experiment A · MLP head<br/>94.34% test accuracy"]
    C --> E["Experiment B · RandomErasing<br/>94.70% test accuracy"]
```

The CIFAR-10 ResNet-18 uses a `3 × 3`, stride-1 stem and no initial max-pooling. The diagnostics include class-level metrics, confusion matrices, softmax confidence, image sharpness, t-SNE feature visualization, and a binary linear probe on frozen `512-D` backbone features.

## Experimental results

All three runs use batch size `128`, 50 epochs, `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`, `CosineAnnealingLR(T_max=50)`, and `SEED = 42`.

| Model / experiment | Controlled change | Parameters | Train accuracy | Test accuracy | Generalization gap | Cat accuracy | Dog accuracy | Cat ↔ Dog errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `Linear(512, 10)` head | 11.17M | 99.81% | 93.65% | 6.16% | 84.70% | 90.60% | 131 (74 / 57) |
| **Experiment A** | `Linear(512, 256) → ReLU → Dropout(0.3) → Linear(256, 10)` | 11.30M | 99.66% | 94.34% | 5.32% | 87.10% | **90.90%** | **115** (64 / 51) |
| **Experiment B** | `RandomErasing(p=0.5, scale=(0.02, 0.20))` | 11.17M | 98.54% | **94.70%** | **3.84%** | **89.30%** | 90.30% | 118 (56 / 62) |

### Ablation comparison

![Grouped comparison of overall, Cat, and Dog test accuracy across the three experiments](assets/ablation_comparison.png)

![Train and test accuracy alongside the generalization gap for each experiment](assets/generalization_gap.png)

![Stacked counts of Cat-to-Dog and Dog-to-Cat test errors](assets/cat_dog_errors.png)

### Baseline diagnostic summary

On the baseline, the Cat/Dog test-image sharpness means are close (`2016.62` for correctly classified images vs. `2004.01` for misclassified images), so Laplacian sharpness does not explain the Cat/Dog errors. Of the 131 mutual Cat ↔ Dog errors, 67 (`51.1%`) were made with over `90%` softmax confidence. A binary LogisticRegression probe on frozen `512-D` post-AdaptiveAvgPool features achieves `92.10%` accuracy on the 2,000 official Cat/Dog test images.

![Baseline diagnostic summary: Laplacian sharpness, high-confidence errors, and linear-probe accuracy](assets/diagnostic_summary.png)

The notebook also reproduces raw dataset-level plots directly: the confusion matrix, a softmax-confidence histogram for incorrect Cat ↔ Dog predictions, and the `512-D` t-SNE scatter.

### Key takeaways

- **RandomErasing** achieves the highest test accuracy (`94.70%`, a `+1.05` percentage-point gain over baseline), raises Cat accuracy by `4.60` points, reduces the generalization gap to `3.84` points, and adds no parameters.
- **The MLP head** achieves the highest Dog accuracy (`90.90%`) and the fewest mutual Cat ↔ Dog errors (`115`).
- The experiments are single-seed (`42`); multiple seeds are needed to quantify run-to-run variance.

## Quickstart

Open the notebook in Colab using the badge above, or run it locally:

```powershell
python -m pip install torch torchvision numpy matplotlib scikit-learn jupyter
jupyter notebook notebooks/cifar10_resnet18_research_workflow.ipynb
```

Torchvision downloads CIFAR-10 automatically. The notebook uses a CUDA GPU when available and falls back to CPU. In Colab it stores data and checkpoints in Google Drive; locally they are stored under `ML_Research/`. These generated files are excluded from Git.

By default, `train_model(..., force_retrain=False)` loads a checkpoint if one exists, otherwise it trains and saves one. Set `force_retrain=True` to train again even when a checkpoint is available.

Regenerate the README figures from the repository root with:

```powershell
python scripts/generate_figures.py
```

## Repository structure

```text
cifar10-resnet18-research/
├── assets/
│   ├── ablation_comparison.png
│   ├── cat_dog_errors.png
│   ├── diagnostic_summary.png
│   └── generalization_gap.png
├── notebooks/
│   └── cifar10_resnet18_research_workflow.ipynb
├── scripts/
│   └── generate_figures.py
├── .gitignore
└── README.md
```

## Limitations and next steps

- Repeat the ablations across multiple seeds to estimate variability.
- Evaluate combined interventions (MLP head plus RandomErasing) and compare with Mixup, CutMix, or label smoothing.
