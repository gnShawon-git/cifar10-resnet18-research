# CIFAR-10 Image Classification with ResNet-18: A Hypothesis-Driven Research Workflow

**Author:** Golam Nobi Shawon ([gnshawon.vercel.app](https://gnshawon.vercel.app/))\
**Reference Baseline:** Adapted from [`ahmadrezafarvardin/resnet18-cifar10`](https://github.com/ahmadrezafarvardin/resnet18-cifar10)

---

## Overview

This repository documents a complete, reproducible deep learning research workflow on **CIFAR-10** (`50,000` training and `10,000` test RGB images at $32 \times 32$ resolution across 10 balanced classes). Rather than stopping at top-line accuracy, the project progresses systematically through three stages:

1. **Level 1 — Baseline Reproduction:** Adapt ResNet-18 for $32 \times 32$ inputs ($3 \times 3$ stride-1 stem, no initial max-pooling) and reproduce the 50-epoch SGD + Cosine Annealing baseline (`93.65%` test accuracy vs. `99.81%` train accuracy).
2. **Level 2 — Error Analysis & Feature Space Probing:** Diagnose where and why the baseline fails using per-class precision/recall/F1, confusion matrices, softmax error confidence, quantitative image sharpness (Laplacian variance), t-SNE projections, and binary linear probing on `512-D` backbone embeddings.
3. **Level 3 — Controlled Single-Variable Ablations (`SEED = 42`):** Evaluate two targeted hypotheses against the baseline under identical hyperparameters and compute budgets:
   * **Experiment A (Classifier Head Capacity & Regularization):** Replace `Linear(512, 10)` with a 2-layer MLP (`512 → 256 → 10`) + `Dropout(0.3)`.
   * **Experiment B (Input-Space Regularization):** Add `RandomErasing(p=0.5, scale=(0.02, 0.20))` to the training augmentation pipeline.

---

## Experimental Results

All runs use batch size `128`, `50` epochs, `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`, and `CosineAnnealingLR(T_max=50)` with `SEED = 42`.

| Model / Experiment | Controlled Change | Params | Train Acc | Test Acc | Gen. Gap | Cat Acc | Dog Acc | Cat $\leftrightarrow$ Dog Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | CIFAR-10 ResNet-18 (`Linear(512, 10)`) | 11.17M | 99.81% | 93.65% | 6.16% | 84.70% | 90.60% | 131 (74 / 57) |
| **Experiment A** | `+ MLP Head (512→256→10) + Dropout(0.3)` | 11.30M | 99.66% | **94.34%** | 5.32% | 87.10% | **90.90%** | **115** (64 / 51) |
| **Experiment B** | `+ RandomErasing(p=0.5)` | 11.17M | 98.54% | **94.70%** | **3.84%** | **89.30%** | 90.30% | 118 (56 / 62) |

### Key Research Takeaways

* **Diagnostic Bottleneck (`Cat ↔ Dog` & Overfitting):** `Cat` (`84.70%`) and `Dog` (`90.60%`) were the weakest classes in the baseline, generating `131` mutual `Cat ↔ Dog` errors—nearly $4\times$ more than `Automobile ↔ Truck` (`34`). Over half (`51.1%`) of these errors occurred with $>90\%$ softmax confidence.
* **Ruling Out Raw Pixel Blurriness:** Laplacian variance edge-sharpness scores were virtually identical between correctly classified (`2016.62` mean / `1839.26` median) and misclassified (`2004.01` mean / `1857.05` median) Cat/Dog test images, showing that pixel blurriness alone did not drive the errors.
* **Backbone Features vs. Generalization:** A binary `LogisticRegression` probe trained on frozen `512-D` backbone features achieved `92.10%` accuracy on the `2,000` official test Cat/Dog images, confirming strong representations in the convolutional backbone and pointing toward overfitting (`99.81%` train vs. `93.65%` test) as the primary bottleneck.
* **Why `RandomErasing` Performed Best Overall:** While upgrading the classifier head (`Experiment A`) improved test accuracy by `+0.69%` and achieved the lowest mutual `Cat ↔ Dog` confusion (`115` errors), input-space regularization via `RandomErasing` (`Experiment B`) added zero extra parameters, cut the generalization gap by over a third (`6.16% → 3.84%`), boosted overall test accuracy by **`+1.05%`** (`94.70%`), and lifted `Cat` accuracy by **`+4.60%`** (`89.30%`).

---

## Repository Structure

```text
cifar10-resnet18-research/
├── notebooks/
│   └── cifar10_resnet18_research_workflow.ipynb
├── README.md
└── .gitignore
```

---

## How to Run

1. **Open in Google Colab or Jupyter:** Launch `notebooks/cifar10_resnet18_research_workflow.ipynb` on a GPU runtime (e.g., NVIDIA T4).
2. **Automatic Checkpoint Handling:** The notebook includes a `train_model(..., force_retrain=False)` utility that loads saved `.pth` checkpoints if available, or trains from scratch for `50` epochs when `force_retrain=True`.
3. **Dependencies:**
   * Python 3.10+
   * PyTorch & Torchvision
   * NumPy, Matplotlib, Scikit-learn

---

## Limitations & Future Work

* **Single-Seed Runs:** Ablation results reflect single-seed (`SEED = 42`) 50-epoch runs; averaging across `3+` random seeds would quantify run-to-run variance.
* **Combined Interventions:** Evaluating `Experiment A + Experiment B` together (`RandomErasing` + `MLP` classifier head) alongside Mixup/CutMix or label smoothing is a natural next step.