"""Regenerate the README figures.

    uv run --with matplotlib --with scikit-learn python docs/make_figures.py

Trains a small PCN on scikit-learn's bundled 8x8 handwritten digits (no download needed)
and draws a schematic of the network.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from pcn_torch import (
    PredictiveCodingNetwork,
    TrainCallback,
    TrainConfig,
    test_pcn,
    train_pcn,
)  # noqa: E402

DOCS = Path(__file__).parent
BLUE, RED, GREEN, GREY, INK = "#2e86ab", "#d1495b", "#3a9d5d", "#8a8f98", "#22262e"


def digits_loaders(batch_size: int = 32, seed: int = 0):
    digits = load_digits()
    x = torch.tensor(digits.data / 16.0, dtype=torch.float32)
    y = torch.tensor(digits.target)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )
    train = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True
    )
    test = DataLoader(TensorDataset(x_test, y_test), batch_size=256)
    return train, test


def training_figure(path: Path, epochs: int = 8) -> None:
    torch.manual_seed(0)
    train, test = digits_loaders()
    model = PredictiveCodingNetwork(
        dims=[64, 256, 32], activation="tanh", output_dim=10, mode="classification"
    )
    config = TrainConfig(
        T_infer=50, lr_infer=0.2, lr_learn=0.01, num_epochs=1, callback=TrainCallback()
    )

    before, after, accuracy = [], [], []
    for _ in range(epochs):
        history = train_pcn(model, train, config)
        before += history.energy.per_batch_pre_learn
        after += history.energy.per_batch
        accuracy.append(test_pcn(model, test, config)["accuracy"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    batches_per_epoch = len(before) / epochs
    steps = [i / batches_per_epoch for i in range(len(before))]
    left.plot(steps, before, color=GREY, lw=1, label="after inference")
    left.plot(steps, after, color=BLUE, lw=1.2, label="after the weight update")
    left.set_yscale("log")
    left.set_xlabel("epoch")
    left.set_ylabel("network energy (sum of squared errors)")
    left.legend(frameon=False, fontsize=9)
    right.plot(range(1, epochs + 1), [100 * a for a in accuracy], "o-", color=GREEN)
    right.set_ylim(0, 100)
    right.set_xlabel("epoch")
    right.set_ylabel("held-out accuracy (%)")
    right.set_title(
        f"{100 * accuracy[-1]:.1f}% after {epochs} epochs, no backprop", fontsize=10
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Training a 64-256-32 PCN on 8x8 handwritten digits", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"accuracy per epoch: {[round(a, 3) for a in accuracy]}")


def box(ax, xy, text, color, width=2.2, height=0.62):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            fc=color,
            ec="none",
            alpha=0.95,
        )
    )
    ax.text(x, y, text, ha="center", va="center", color="white", fontsize=10.5)


def arrow(ax, start, end, color, label=None, offset=(0.12, 0), **kw):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=13, lw=1.6, color=color, **kw
        )
    )
    if label:
        mx, my = (
            (start[0] + end[0]) / 2 + offset[0],
            (start[1] + end[1]) / 2 + offset[1],
        )
        ax.text(mx, my, label, color=color, fontsize=9.5, va="center")


def diagram(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.45, 5.25)
    ax.axis("off")
    layers = [
        (1.0, r"$x^{(0)}$ input (clamped)"),
        (2.4, r"$x^{(1)}$ hidden latent"),
        (3.8, r"$x^{(2)}$ top latent"),
    ]
    for y, label in layers:
        box(ax, (2.2, y), label, INK, width=2.6)
    box(ax, (2.2, 4.75), r"$\hat y$ readout", GREEN, width=2.6, height=0.5)
    arrow(ax, (2.2, 4.12), (2.2, 4.48), GREEN)
    for (y_low, _), (y_high, _) in zip(layers, layers[1:], strict=False):
        arrow(
            ax,
            (2.9, y_high - 0.33),
            (2.9, y_low + 0.33),
            RED,
            r"prediction $f(W x)$",
            offset=(0.1, 0),
        )
        arrow(
            ax,
            (1.5, y_low + 0.33),
            (1.5, y_high - 0.33),
            BLUE,
            r"error $\varepsilon$",
            offset=(-1.05, 0),
        )
    ax.text(
        5.0, 4.35, "Each layer predicts the one below it.", fontsize=10.5, color=INK
    )
    ax.text(
        5.0,
        3.85,
        "Energy = sum of squared prediction errors.",
        fontsize=10.5,
        color=INK,
    )
    ax.text(5.0, 3.05, "1. Inference", fontsize=10.5, color=BLUE, weight="bold")
    ax.text(
        5.0,
        2.6,
        "Adjust the latents x for T steps to lower\nthe energy; weights stay fixed.",
        fontsize=10,
        color=INK,
        va="top",
    )
    ax.text(5.0, 1.55, "2. Learning", fontsize=10.5, color=RED, weight="bold")
    ax.text(
        5.0,
        1.1,
        "Update each W from its own layer's error\n"
        "only: local, no backward pass, no autograd.",
        fontsize=10,
        color=INK,
        va="top",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    diagram(DOCS / "pcn_diagram.png")
    training_figure(DOCS / "digits_training.png")
    print("figures written to", DOCS)
