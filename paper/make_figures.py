"""Rebuild the paper's vector graphics with `uv run python -m paper.make_figures`."""

import json
from pathlib import Path

from pothole.plots import custom_training_figure, read_yolo_history, yolo_training_figure

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT / "paper" / "figures"

INK, BLUE, GREEN, PAPER = "#182626", "#23497a", "#1d6253", "#edf1f2"


def canvas(height):
    fig, ax = plt.subplots(figsize=(7.16, height))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.02, top=0.98)
    ax.set(xlim=(0, 100), ylim=(0, height * 14))
    ax.axis("off")
    return fig, ax


def block(ax, x, y, width, height, title, detail, fill=PAPER, title_size=9):
    patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.05,rounding_size=0.55",
                           edgecolor=BLUE if fill == PAPER else fill, linewidth=0.6, facecolor=fill)
    ax.add_patch(patch)
    color = INK if fill == PAPER else "white"
    ax.text(x + width / 2, y + height * 0.70, title, ha="center", va="center",
            color=color, size=title_size, weight="bold")
    ax.text(x + width / 2, y + height * 0.29, detail, ha="center", va="center",
            color=color, size=8, linespacing=1.20)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                                 linewidth=0.8, color=INK, shrinkA=0, shrinkB=0))


def pipeline():
    fig, ax = canvas(1.88)
    block(ax, 0.5, 13, 15, 9, "RGB input", "Image or frame")
    block(ax, 19, 13, 21, 9, "OpenCLIP gate", "ViT-B/32\nFive text prompts", BLUE)
    block(ax, 49, 13, 25, 9, "EfficientNetV2-S", "384 × 384 crop\nTwo-class softmax", BLUE)
    block(ax, 81, 13, 18.5, 9, "Road label", "Normal road\nor pothole", GREEN)
    block(ax, 19, 0.8, 21, 7, "Non-road", "Early exit")
    arrow(ax, (15.5, 17.5), (19, 17.5))
    arrow(ax, (40, 17.5), (49, 17.5))
    arrow(ax, (74, 17.5), (81, 17.5))
    arrow(ax, (29.5, 13), (29.5, 7.8))
    ax.text(44.5, 23.1, "Road score ≥ 0.20", ha="center", size=8)
    ax.text(32, 9.9, "Road score < 0.20", ha="left", va="center", size=8)
    ax.text(75.3, 8.9, "Pothole cutoff = 0.1037", ha="left", size=8)
    return fig


def backbone():
    fig, ax = canvas(1.96)
    stages = [
        ("Stem", "3 × 3 conv\n192² × 24"),
        ("Fused ×2", "e = 1\n192² × 24"),
        ("Fused ×4", "e = 4\n96² × 48"),
        ("Fused ×4", "e = 4\n48² × 64"),
        ("MBConv ×6", "e = 4\n24² × 128"),
        ("MBConv ×9", "e = 6\n24² × 160"),
        ("MBConv ×15", "e = 6\n12² × 256"),
        ("Pool + head", "1,280 pooled\n2 logits"),
    ]
    for i, (title, detail) in enumerate(stages):
        x = 0.35 + i * 12.48
        block(ax, x, 8.4, 11.65, 11, title, detail, GREEN if i == 7 else PAPER, title_size=8)
        if i:
            arrow(ax, (x - 0.83, 13.9), (x, 13.9))
    for left, right, label in (
        (12.83, 49.43, "Fused expansion and spatial convolution"),
        (50.27, 86.87, "Depthwise convolution + squeeze-and-excitation"),
    ):
        ax.plot([left, right], [5.3, 5.3], color=BLUE, linewidth=0.8)
        ax.text((left + right) / 2, 2.7, label, size=8, ha="center", va="center", color=INK)
    ax.text(0.4, 23.0, "Input: 384² × 3", color=INK, size=8)
    ax.text(99.4, 23.0, "Output: normal road / pothole", ha="right", color=INK, size=8)
    return fig


def main():
    OUTPUT.mkdir(exist_ok=True)
    custom = json.loads((ARTIFACTS / "custom" / "history.json").read_text())
    yolo = read_yolo_history(ARTIFACTS / "yolo_plots" / "train" / "results.csv")
    for name, figure in (
        ("pipeline", pipeline()), ("backbone", backbone()),
        ("custom-training", custom_training_figure(custom)),
        ("yolo-training", yolo_training_figure(yolo)),
    ):
        if name.endswith("-training"):
            figure.set_size_inches(9, 3.08)
        figure.savefig(OUTPUT / f"{name}.pdf")
        plt.close(figure)


if __name__ == "__main__":
    main()
