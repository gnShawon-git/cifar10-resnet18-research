#!/usr/bin/env python
"""Generate publication-ready CIFAR-10 ResNet-18 research figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "assets"
ASSET_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["Baseline", "Experiment A", "Experiment B"]
PARAMETERS = ["11.17M params", "11.30M params", "11.17M params"]
TRAIN_ACCURACY = np.array([99.81, 99.66, 98.54])
TEST_ACCURACY = np.array([93.65, 94.34, 94.70])
CAT_ACCURACY = np.array([84.70, 87.10, 89.30])
DOG_ACCURACY = np.array([90.60, 90.90, 90.30])
CAT_TO_DOG = np.array([74, 64, 56])
DOG_TO_CAT = np.array([57, 51, 62])
GENERALIZATION_GAP = TRAIN_ACCURACY - TEST_ACCURACY
SHARPNESS_CORRECT = 2016.62
SHARPNESS_MISCLASSIFIED = 2004.01
CAT_DOG_TEST_IMAGES = 2000
HIGH_CONFIDENCE_ERRORS = 67
TOTAL_CAT_DOG_ERRORS = 131
LINEAR_PROBE_ACCURACY = 92.10

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "teal": "#264653",
    "muted": "#667085",
    "grid": "#E7EAF0",
    "background": "#FFFFFF",
    "panel": "#F6F8FA",
    "ink": "#202938",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.facecolor": COLORS["background"],
        "axes.facecolor": COLORS["background"],
        "axes.edgecolor": "#C9CFD8",
        "axes.labelcolor": COLORS["ink"],
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["ink"],
        "savefig.dpi": 300,
        "savefig.facecolor": COLORS["background"],
        "savefig.bbox": "tight",
    }
)


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(ASSET_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_axis(ax: plt.Axes, *, horizontal_grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9CFD8")
    ax.spines["bottom"].set_color("#C9CFD8")
    if horizontal_grid:
        ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def annotate_bars(ax: plt.Axes, bars, fmt: str, offset: float = 0.18) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="semibold",
            color=COLORS["ink"],
        )


def make_ablation_comparison() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.5), layout="constrained")
    fig.suptitle(
        "CIFAR-10 accuracy by controlled experiment",
        x=0.09,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    x = np.arange(len(MODELS))
    width = 0.22
    metric_data = [
        ("Overall test", TEST_ACCURACY, COLORS["blue"]),
        ("Cat", CAT_ACCURACY, COLORS["orange"]),
        ("Dog", DOG_ACCURACY, COLORS["green"]),
    ]

    for index, (label, values, color) in enumerate(metric_data):
        offset = (index - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        annotate_bars(ax, bars, "{:.2f}%", offset=0.18)

    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 101)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{name}\n{params}" for name, params in zip(MODELS, PARAMETERS)]
    )
    ax.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
    )
    ax.text(
        0,
        -0.22,
        "Training accuracy: 99.81% baseline  ·  99.66% Exp A  ·  98.54% Exp B",
        transform=ax.transAxes,
        fontsize=8,
        color=COLORS["muted"],
    )
    style_axis(ax)
    save_figure(fig, "ablation_comparison.png")


def make_generalization_gap() -> None:
    fig, (accuracy_ax, gap_ax) = plt.subplots(
        1, 2, figsize=(9.0, 4.2), gridspec_kw={"width_ratios": [1.8, 1]}
    )
    x = np.arange(len(MODELS))
    width = 0.32

    train_bars = accuracy_ax.bar(
        x - width / 2,
        TRAIN_ACCURACY,
        width,
        label="Train",
        color=COLORS["muted"],
        zorder=3,
    )
    test_bars = accuracy_ax.bar(
        x + width / 2,
        TEST_ACCURACY,
        width,
        label="Test",
        color=COLORS["blue"],
        zorder=3,
    )
    annotate_bars(accuracy_ax, train_bars, "{:.2f}%", offset=0.12)
    annotate_bars(accuracy_ax, test_bars, "{:.2f}%", offset=0.12)
    accuracy_ax.set_title("Train vs. test accuracy", loc="left")
    accuracy_ax.set_ylabel("Accuracy (%)")
    accuracy_ax.set_ylim(0, 103)
    accuracy_ax.set_yticks(np.arange(0, 101, 20))
    accuracy_ax.set_xticks(x)
    accuracy_ax.set_xticklabels(["Baseline", "Exp A", "Exp B"])
    style_axis(accuracy_ax)

    gap_bars = gap_ax.bar(
        x,
        GENERALIZATION_GAP,
        width=0.55,
        color=[COLORS["muted"], COLORS["orange"], COLORS["green"]],
        zorder=3,
    )
    annotate_bars(gap_ax, gap_bars, "{:.2f}%", offset=0.10)
    gap_ax.set_title("Generalization gap", loc="left")
    gap_ax.set_ylabel("Train − test (percentage points)")
    gap_ax.set_ylim(0, 7.5)
    gap_ax.set_yticks(np.arange(0, 8, 1))
    gap_ax.set_xticks(x)
    gap_ax.set_xticklabels(["Baseline", "Exp A", "Exp B"])
    style_axis(gap_ax)

    fig.suptitle("Generalization across controlled experiments", x=0.06, ha="left", fontsize=13, fontweight="bold")
    fig.legend(
        handles=[train_bars, test_bars],
        labels=["Train", "Test"],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.95),
        frameon=False,
        ncol=2,
    )
    fig.subplots_adjust(top=0.82, wspace=0.34, bottom=0.17)
    save_figure(fig, "generalization_gap.png")


def make_cat_dog_errors() -> None:
    labels = ["Cat", "Dog"]
    cat_to_dog = []
    dog_to_cat = []
    for forward, reverse in zip(CAT_TO_DOG, DOG_TO_CAT):
        y_true = np.concatenate(
            [np.repeat("Cat", forward), np.repeat("Dog", reverse)]
        )
        y_pred = np.concatenate(
            [np.repeat("Dog", forward), np.repeat("Cat", reverse)]
        )
        error_counts = confusion_matrix(y_true, y_pred, labels=labels)
        cat_to_dog.append(error_counts[0, 1])
        dog_to_cat.append(error_counts[1, 0])
    cat_to_dog = np.asarray(cat_to_dog)
    dog_to_cat = np.asarray(dog_to_cat)
    assert np.array_equal(cat_to_dog, CAT_TO_DOG)
    assert np.array_equal(dog_to_cat, DOG_TO_CAT)

    fig, ax = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
    x = np.arange(len(MODELS))
    first = ax.bar(
        x,
        cat_to_dog,
        width=0.56,
        label="Cat → Dog",
        color=COLORS["orange"],
        zorder=3,
    )
    second = ax.bar(
        x,
        dog_to_cat,
        width=0.56,
        bottom=cat_to_dog,
        label="Dog → Cat",
        color=COLORS["blue"],
        zorder=3,
    )
    for forward, reverse, bar in zip(cat_to_dog, dog_to_cat, first):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            forward / 2,
            f"{forward}",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            forward + reverse / 2,
            f"{reverse}",
            ha="center",
            va="center",
            color="white",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            forward + reverse + 2.5,
            f"{forward + reverse}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    ax.set_title("Mutual Cat ↔ Dog test-set errors", loc="left", pad=12)
    ax.set_ylabel("Misclassified images")
    ax.set_ylim(0, 150)
    ax.set_yticks(np.arange(0, 151, 25))
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    style_axis(ax)
    save_figure(fig, "cat_dog_errors.png")


def make_diagnostic_summary() -> None:
    fig = plt.figure(figsize=(10.0, 4.5), layout="constrained")
    fig.patch.set_facecolor(COLORS["background"])
    fig.suptitle(
        "Baseline diagnostics · CIFAR-10 cats and dogs",
        x=0.06,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    grid = fig.add_gridspec(1, 3, left=0.05, right=0.95, bottom=0.1, top=0.78, wspace=0.12)
    cards = [fig.add_subplot(grid[0, i]) for i in range(3)]

    for ax in cards:
        ax.set_facecolor(COLORS["panel"])
        for spine in ax.spines.values():
            spine.set_color("#E3E7ED")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    sharpness_ax, confidence_ax, probe_ax = cards
    sharpness_ax.text(0.08, 0.86, "IMAGE SHARPNESS", fontsize=8, fontweight="bold", color=COLORS["muted"])
    sharpness_ax.text(0.08, 0.67, "Laplacian variance", fontsize=11, fontweight="bold")
    sharp_labels = ["Correct", "Misclassified"]
    sharpness = [SHARPNESS_CORRECT, SHARPNESS_MISCLASSIFIED]
    sharp_y = [0.46, 0.28]
    for label, value, y, color in zip(
        sharp_labels, sharpness, sharp_y, [COLORS["blue"], COLORS["orange"]]
    ):
        sharpness_ax.text(0.08, y + 0.045, label, fontsize=8, color=COLORS["muted"])
        sharpness_ax.text(0.92, y + 0.045, f"{value:,.2f}", ha="right", fontsize=9, fontweight="bold")
        sharpness_ax.add_patch(
            plt.Rectangle((0.08, y - 0.025), 0.84 * value / 2200, 0.035, color=color, linewidth=0)
        )
    sharpness_ax.text(
        0.08,
        0.08,
        f"Across {CAT_DOG_TEST_IMAGES:,} Cat/Dog test images",
        fontsize=8,
        color=COLORS["muted"],
    )

    confidence_ax.text(0.08, 0.86, "ERROR CONFIDENCE", fontsize=8, fontweight="bold", color=COLORS["muted"])
    confidence_ax.text(0.08, 0.67, "High-confidence errors", fontsize=11, fontweight="bold")
    confidence_rate = 100 * HIGH_CONFIDENCE_ERRORS / TOTAL_CAT_DOG_ERRORS
    confidence_ax.text(
        0.08,
        0.37,
        f"{confidence_rate:.1f}%",
        fontsize=25,
        fontweight="bold",
        color=COLORS["orange"],
    )
    confidence_ax.text(
        0.08,
        0.24,
        f"{HIGH_CONFIDENCE_ERRORS} of {TOTAL_CAT_DOG_ERRORS} Cat ↔ Dog errors",
        fontsize=9,
    )
    confidence_ax.text(0.08, 0.12, "assigned >90% softmax confidence", fontsize=8, color=COLORS["muted"])

    probe_ax.text(0.08, 0.86, "FEATURE PROBE", fontsize=8, fontweight="bold", color=COLORS["muted"])
    probe_ax.text(0.08, 0.67, "Frozen 512-D features", fontsize=11, fontweight="bold")
    probe_ax.text(
        0.08,
        0.37,
        f"{LINEAR_PROBE_ACCURACY:.2f}%",
        fontsize=25,
        fontweight="bold",
        color=COLORS["green"],
    )
    probe_ax.text(0.08, 0.24, "Binary LogisticRegression", fontsize=9)
    probe_ax.text(0.08, 0.12, "post-AdaptiveAvgPool features", fontsize=8, color=COLORS["muted"])

    save_figure(fig, "diagnostic_summary.png")


def main() -> None:
    make_ablation_comparison()
    make_generalization_gap()
    make_cat_dog_errors()
    make_diagnostic_summary()
    print(f"Generated four 300-DPI figures in {ASSET_DIR}")


if __name__ == "__main__":
    main()
