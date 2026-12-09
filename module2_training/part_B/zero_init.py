import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from module1_core import nn
from module1_core.autoencoder import Autoencoder
from module2_training.part_A.data import load_data
from module2_training.part_A.plotting import plot_reconstructions
from module2_training.part_A.trainer import train_autoencoder


def plot_b1_loss_comparison(
    b1_train: list[float],
    b1_val: list[float],
    parta_val_mse: float,
    mean_img_mse: float,
    out_path: Path,
) -> None:
    """Plots B.1 Zero-Init loss curves alongside Part A's best Val MSE and Mean-Image MSE."""
    epochs = np.arange(1, len(b1_train) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    ax.plot(epochs, b1_train, label="B.1 Zero-Init Train MSE", linewidth=2)
    ax.plot(epochs, b1_val, "--", label="B.1 Zero-Init Val MSE", linewidth=2)
    ax.axhline(
        mean_img_mse,
        color="tab:orange",
        linestyle=":",
        linewidth=1.8,
        label=f"Constant Mean-Image MSE ({mean_img_mse:.4f})",
    )
    ax.axhline(
        parta_val_mse,
        color="tab:green",
        linestyle="-.",
        linewidth=1.8,
        label=f"Part A Xavier Best Val MSE ({parta_val_mse:.4f})",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE ([0, 1] pixel scale)")
    ax.set_title("Subproblem B.1: Zero Initialization vs. Part A Baseline")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_part_b1(
    train_path: str = "data/THA2train.csv",
    val_path: str = "data/THA2validate.csv",
    part_a_dir: str = "results/part_A",
    results_dir: str = "results/part_B1",
) -> dict:
    """
    B.1: Trains the identical autoencoder architecture with all weights
    and biases initialized to zero, verifies symmetry empirically, and compares
    loss and reconstructions against Part A.
    """
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load Part A's saved hyperparameters so only initialization changes
    cfg = json.loads((Path(part_a_dir) / "best_partA_config.json").read_text())
    X_train, _, X_val, y_val = load_data(train_path, val_path)

    # Trivial baseline: always predicting the average training image
    mean_train_img = X_train.mean(axis=0, keepdims=True)
    mean_img_val_mse = float(np.mean((X_val - mean_train_img) ** 2))

    # Build the exact same architecture, but set BOTH winit and binit to zeros
    model = Autoencoder(
        input_dim=cfg["input_dim"],
        hidden_dims=tuple(cfg["hidden_dims"]),
        latent_dim=cfg["latent_dim"],
        seed=cfg["seed"],
        winit=nn.init.zeros,
        binit=nn.init.zeros,
    )

    # Train for the exact same 60 epochs (patience=None so it runs all 60 epochs)
    history = train_autoencoder(
        model=model,
        X_train=X_train,
        X_val=X_val,
        lr=cfg["lr"],
        batch_size=cfg["batch_size"],
        max_epochs=cfg["max_epochs"],
        seed=cfg["seed"],
        patience=None,
        verbose=True,
    )

    # Plot loss curves comparing Zero Init against Part A and Mean-Image MSE
    plot_b1_loss_comparison(
        b1_train=history["train_loss"],
        b1_val=history["val_loss"],
        parta_val_mse=cfg["best_val_mse"],
        mean_img_mse=mean_img_val_mse,
        out_path=out / "partB1_loss_comparison.png",
    )

    # Reconstruct the exact same 10 validation images from Part A
    sample_indices = [int(np.where(y_val == c)[0][0]) for c in range(10)]
    X_samples = X_val[sample_indices]
    X_samples_hat = model(X_samples)
    plot_reconstructions(
        originals=X_samples,
        reconstructions=X_samples_hat,
        labels=y_val[sample_indices],
        out_path=out / "partB1_reconstructions.png",
        title="Subproblem B.1: Zero-Init Originals (Top) vs. Reconstructions (Bottom)",
    )

    # Check parameter values and neuron symmetry after 60 epochs
    param_rows = []
    for idx, (param, _) in enumerate(model.parameters()):
        if param.ndim == 2:
            # Check max difference across neurons in the same layer
            max_neuron_diff = float(np.max(np.ptp(param, axis=1)))
            kind = f"W_{idx // 2 + 1} {param.shape}"
        else:
            max_neuron_diff = float(np.ptp(param))
            kind = f"b_{idx // 2 + 1} {param.shape}"

        param_rows.append(
            {
                "parameter": kind,
                "max_abs_value": float(np.max(np.abs(param))),
                "max_neuron_diff": max_neuron_diff,
            }
        )

    param_df = pd.DataFrame(param_rows)
    param_df.to_csv(out / "partB1_symmetry_check.csv", index=False)

    max_output_diff_across_images = float(np.max(np.ptp(X_samples_hat, axis=0)))

    print("\n[B.1 Parameter & Symmetry Check after 60 Epochs]")
    print(param_df.to_string(index=False))
    print(f"\nMax pixel difference across 10 different garment inputs: {max_output_diff_across_images:.2e}")
    print(f"B.1 Zero-Init Final Val MSE : {history['val_loss'][-1]:.6f}")
    print(f"Constant Mean-Image Val MSE : {mean_img_val_mse:.6f}")
    print(f"Part A Xavier Best Val MSE  : {cfg['best_val_mse']:.6f}")

    summary = {
        "b1_final_train_mse": float(history["train_loss"][-1]),
        "b1_final_val_mse": float(history["val_loss"][-1]),
        "constant_mean_img_val_mse": mean_img_val_mse,
        "partA_best_val_mse": cfg["best_val_mse"],
        "max_output_diff_across_images": max_output_diff_across_images,
    }
    (out / "partB1_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_part_b1()