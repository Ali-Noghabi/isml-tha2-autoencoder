import json
from pathlib import Path
import time
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from module1_core import nn
from module1_core.autoencoder import Autoencoder
from module2_training.part_A.data import load_data
from module2_training.part_A.trainer import train_autoencoder


def plot_lr_init_heatmap(
    grid: np.ndarray,
    lrs: list[float],
    sigma2_list: list[float],
    baseline_mse: float,
    out_path: Path,
) -> None:
    """
    Plots the 2D validation MSE heatmap (x-axis: sigma^2, y-axis: learning rate).
    Diverged runs (NaN / Inf) are left without numbers and colored dark grey.
    """
    masked_grid = np.ma.masked_invalid(grid)
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad(color="#3a3a3a")

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    im = ax.imshow(masked_grid, aspect="auto", cmap=cmap)

    ax.set_xticks(np.arange(len(sigma2_list)))
    ax.set_xticklabels([f"{s:.1f}" for s in sigma2_list])
    ax.set_yticks(np.arange(len(lrs)))
    ax.set_yticklabels([f"{lr:g}" for lr in lrs])

    ax.set_xlabel(r"Initialization Variance $\sigma^2$ in $\mathcal{N}(0, \sigma^2)$")
    ax.set_ylabel("Learning Rate (log-spaced)")
    ax.set_title(
        f"Subproblem B.2: Validation MSE Heatmap\n"
        f"(Reference Mean-Image Baseline MSE = {baseline_mse:.4f})"
    )

    median_val = float(np.nanmedian(grid)) if np.any(np.isfinite(grid)) else 0.1
    for r in range(len(lrs)):
        for c in range(len(sigma2_list)):
            val = grid[r, c]
            # Leave diverged cells blank (no number), as requested in the assignment
            if np.isfinite(val):
                text_color = "white" if val > median_val else "black"
                ax.text(c, r, f"{val:.4f}", ha="center", va="center", fontsize=8, color=text_color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Validation MSE ([0, 1] pixel scale)")

    nan_patch = mpatches.Patch(color="#3a3a3a", label="Diverged / Overflow (NaN or Inf)")
    ax.legend(handles=[nan_patch], loc="upper right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_part_b2(
    train_path: str = "data/THA2train.csv",
    val_path: str = "data/THA2validate.csv",
    part_a_dir: str = "results/part_A",
    results_dir: str = "results/part_B2",
    fixed_epochs: int = 20,
) -> None:
    """
    Subproblem B.2: Trains the baseline autoencoder across a 2D grid of
    learning rates and N(0, sigma^2) initializations for a fixed number of epochs,
    generates the validation MSE heatmap, and saves best/worst trainable snapshots
    for Subproblem B.3.
    """
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load Part A's architecture, batch size, and seed so all other settings match
    cfg = json.loads((Path(part_a_dir) / "best_partA_config.json").read_text())
    X_train, _, X_val, _ = load_data(train_path, val_path)

    seed = cfg["seed"]
    batch_size = cfg["batch_size"]

    # Compute the trivial mean-training-image reference MSE
    mean_train_img = X_train.mean(axis=0, keepdims=True)
    baseline_mse = float(np.mean((X_val - mean_train_img) ** 2))
    print(f"Reference Constant Mean-Image Validation MSE: {baseline_mse:.6f}\n")

    # Define the exact sigma^2 values from the assignment and log-spaced learning rates
    sigma2_list = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    candidate_lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

    active_lrs = []
    grid_rows = []
    csv_records = []

    best_trainable = {"val_mse": float("inf"), "lr": None, "sigma2": None, "snapshots": None}
    worst_trainable = {"val_mse": -float("inf"), "lr": None, "sigma2": None, "snapshots": None}

    # Sweep across learning rates and initialization variances
    for lr in candidate_lrs:
        row_vals = []
        all_diverged_in_row = True

        for sigma2 in sigma2_list:
            t0 = time.perf_counter()
            init_fn = nn.init.normal(sigma2)

            # Initialize BOTH weights and biases from N(0, sigma^2) as specified in B.2
            model = Autoencoder(
                input_dim=cfg["input_dim"],
                hidden_dims=tuple(cfg["hidden_dims"]),
                latent_dim=cfg["latent_dim"],
                seed=seed,
                winit=init_fn,
                binit=init_fn,
            )

            history = train_autoencoder(
                model=model,
                X_train=X_train,
                X_val=X_val,
                lr=lr,
                batch_size=batch_size,
                max_epochs=fixed_epochs,
                seed=seed,
                patience=None,
                verbose=False,
            )
            elapsed = time.perf_counter() - t0

            diverged = history["diverged"] or (len(history["val_loss"]) == 0) or (not np.isfinite(history["val_loss"][-1]))
            if diverged:
                val_mse = np.nan
                train_mse = np.nan
            else:
                all_diverged_in_row = False
                val_mse = float(history["val_loss"][-1])
                train_mse = float(history["train_loss"][-1])

                # Track best and worst finite (non-diverged) models for Subproblem B.3
                if val_mse < best_trainable["val_mse"]:
                    best_trainable = {
                        "val_mse": val_mse,
                        "lr": lr,
                        "sigma2": sigma2,
                        "snapshots": history["snapshots"],
                    }
                if val_mse > worst_trainable["val_mse"]:
                    worst_trainable = {
                        "val_mse": val_mse,
                        "lr": lr,
                        "sigma2": sigma2,
                        "snapshots": history["snapshots"],
                    }

            row_vals.append(val_mse)
            csv_records.append(
                {
                    "lr": lr,
                    "sigma2": sigma2,
                    "diverged": diverged,
                    "final_train_mse": train_mse,
                    "final_val_mse": val_mse,
                    "baseline_mean_mse": baseline_mse,
                    "seconds": round(elapsed, 2),
                }
            )
            status = "DIVERGED" if diverged else f"{val_mse:.6f}"
            print(f"lr={lr:<7g} | sigma2={sigma2:<3.1f} | val_mse={status:<10} | {elapsed:.2f}s")

        active_lrs.append(lr)
        grid_rows.append(row_vals)

        # Stop increasing lr once an entire row clearly fails/diverges
        if all_diverged_in_row:
            print(f"\nAll models diverged at lr={lr:g}; stopping upward lr search.")
            break

    # Save grid CSV, heatmap plot, and init/half/end weight snapshots for B.3
    pd.DataFrame(csv_records).to_csv(out / "heatmap_grid.csv", index=False)

    for tag, cell in [("best", best_trainable), ("worst", worst_trainable)]:
        if cell["snapshots"] is not None:
            flat = {}
            for stage, param_list in cell["snapshots"].items():
                if param_list is not None:
                    for idx, arr in enumerate(param_list):
                        flat[f"{stage}_param_{idx}"] = arr
            np.savez(out / f"b2_{tag}_snapshots.npz", **flat)

    meta = {
        "fixed_epochs": fixed_epochs,
        "baseline_mean_mse": baseline_mse,
        "best_trainable": {
            "lr": best_trainable["lr"],
            "sigma2": best_trainable["sigma2"],
            "val_mse": best_trainable["val_mse"],
        },
        "worst_trainable": {
            "lr": worst_trainable["lr"],
            "sigma2": worst_trainable["sigma2"],
            "val_mse": worst_trainable["val_mse"],
        },
    }
    (out / "heatmap_meta.json").write_text(json.dumps(meta, indent=2))

    plot_lr_init_heatmap(
        grid=np.array(grid_rows, dtype=np.float64),
        lrs=active_lrs,
        sigma2_list=sigma2_list,
        baseline_mse=baseline_mse,
        out_path=out / "partB2_lr_init_heatmap.png",
    )
    print(f"\n[B.2 Done] Heatmap saved to {out / 'partB2_lr_init_heatmap.png'}")
    print(f"Best trainable : lr={best_trainable['lr']}, sigma2={best_trainable['sigma2']} (val_mse={best_trainable['val_mse']:.6f})")
    print(f"Worst trainable: lr={worst_trainable['lr']}, sigma2={worst_trainable['sigma2']} (val_mse={worst_trainable['val_mse']:.6f})")


if __name__ == "__main__":
    run_part_b2()
    