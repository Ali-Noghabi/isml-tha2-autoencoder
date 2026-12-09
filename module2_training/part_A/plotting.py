from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from .data import FASHION_CLASSES


def plot_loss_curves(
    train_loss: list[float],
    val_loss: list[float],
    out_path: str | Path,
    title: str = "Training vs. Validation MSE",
    best_epoch: int | None = None,
) -> None:
    """Plots training and validation MSE across epochs."""
    epochs = np.arange(1, len(train_loss) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochs, train_loss, label="Train MSE", linewidth=2)
    ax.plot(epochs, val_loss, label="Validation MSE", linewidth=2)

    if best_epoch is not None and 1 <= best_epoch <= len(epochs):
        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            label=f"Best epoch ({best_epoch})",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE ([0, 1] pixel scale)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_reconstructions(
    originals: np.ndarray,
    reconstructions: np.ndarray,
    labels: np.ndarray,
    out_path: str | Path,
    title: str = "Validation Originals (Top) vs. Reconstructions (Bottom)",
) -> None:
    """Plots a 2xN grid comparing original images (top) and reconstructions (bottom)."""
    n = originals.shape[0]
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.4))

    for i in range(n):
        axes[0, i].imshow(originals[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, i].set_title(FASHION_CLASSES[int(labels[i])], fontsize=8)
        axes[0, i].axis("off")

        axes[1, i].imshow(reconstructions[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, i].axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_per_class_mse(
    class_means: np.ndarray,
    class_stds: np.ndarray,
    out_path: str | Path,
) -> None:
    """Plots mean ± std validation MSE for each of the 10 Fashion-MNIST categories."""
    x = np.arange(len(FASHION_CLASSES))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x, class_means, yerr=class_stds, capsize=3, alpha=0.85, color="steelblue")
    ax.set_xticks(x)
    ax.set_xticklabels(FASHION_CLASSES, rotation=30, ha="right")
    ax.set_ylabel("Validation MSE ([0, 1] pixel scale)")
    ax.set_title("Subproblem A.3: Per-Category Validation Reconstruction MSE")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)