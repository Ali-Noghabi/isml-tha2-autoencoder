import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from module1_core import nn
from module1_core.autoencoder import Autoencoder
from .data import FASHION_CLASSES, load_data
from .plotting import plot_loss_curves, plot_per_class_mse, plot_reconstructions
from .trainer import train_autoencoder


def run_a2_exploration(
    train_path: str = "data/THA2train.csv",
    val_path: str = "data/THA2validate.csv",
    results_dir: str = "results",
    seed: int = 42,
    explore_epochs: int = 25,
) -> tuple[float, int]:
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load normalized [0, 1] images
    X_train, _, X_val, _ = load_data(train_path, val_path)

    lrs = [0.01, 0.05, 0.1, 0.5]
    batch_sizes = [32, 64, 128, 256]

    records = []
    best_lr, best_bs = 0.1, 64
    best_val_mse = float("inf")

    # Test all 16 (lr, batch_size) combinations with Xavier initialization
    for lr in lrs:
        for bs in batch_sizes:
            t0 = time.perf_counter()
            model = Autoencoder(
                input_dim=784,
                hidden_dims=(128,),
                latent_dim=16,
                seed=seed,
                winit=nn.init.xavier_uniform,
            )
            hist = train_autoencoder(
                model=model,
                X_train=X_train,
                X_val=X_val,
                lr=lr,
                batch_size=bs,
                max_epochs=explore_epochs,
                seed=seed,
                patience=None,
                verbose=False,
            )
            elapsed = time.perf_counter() - t0

            val_mse = float("nan") if hist["diverged"] else float(hist["val_loss"][-1])
            train_mse = float("nan") if hist["diverged"] else float(hist["train_loss"][-1])

            records.append(
                {
                    "init": "xavier_uniform",
                    "lr": lr,
                    "batch_size": bs,
                    "diverged": hist["diverged"],
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "seconds": round(elapsed, 2),
                }
            )
            print(f"xavier | lr={lr:<5} | bs={bs:<3} | val_mse={val_mse:.6f} | {elapsed:.2f}s")

            # Keep track of the lowest validation MSE seen so far
            if not hist["diverged"] and val_mse < best_val_mse:
                best_val_mse = val_mse
                best_lr, best_bs = lr, bs

    # Compare Gaussian initializations at the winning (best_lr, best_bs)
    for var in (0.01, 0.05):
        t0 = time.perf_counter()
        model = Autoencoder(
            input_dim=784,
            hidden_dims=(128,),
            latent_dim=16,
            seed=seed,
            winit=nn.init.normal(var),
        )
        hist = train_autoencoder(
            model=model,
            X_train=X_train,
            X_val=X_val,
            lr=best_lr,
            batch_size=best_bs,
            max_epochs=explore_epochs,
            seed=seed,
            patience=None,
            verbose=False,
        )
        elapsed = time.perf_counter() - t0

        val_mse = float("nan") if hist["diverged"] else float(hist["val_loss"][-1])
        train_mse = float("nan") if hist["diverged"] else float(hist["train_loss"][-1])

        records.append(
            {
                "init": f"normal({var})",
                "lr": best_lr,
                "batch_size": best_bs,
                "diverged": hist["diverged"],
                "train_mse": train_mse,
                "val_mse": val_mse,
                "seconds": round(elapsed, 2),
            }
        )
        print(f"normal({var}) | lr={best_lr:<5} | bs={best_bs:<3} | val_mse={val_mse:.6f} | {elapsed:.2f}s")

    # Save all results to CSV and return the winning pair
    pd.DataFrame(records).to_csv(out / "partA_a2_exploration.csv", index=False)
    print(f"\nSelected for A.3: init=xavier_uniform, lr={best_lr}, batch_size={best_bs} (val_mse={best_val_mse:.6f})")
    return best_lr, best_bs


if __name__ == "__main__":
    run_a2_exploration()

def run_a3_baseline(
    train_path: str = "data/THA2train.csv",
    val_path: str = "data/THA2validate.csv",
    results_dir: str = "results",
    lr: float = 0.5,
    batch_size: int = 32,
    max_epochs: int = 60,
    patience: int = 8,
    seed: int = 42,
) -> dict:
    """
    A.3: Trains the baseline autoencoder with the winning A.2 settings,
    generates the three required diagnostic plots, and saves weights/config for Part B.
    """
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load normalized [0, 1] images and validation labels (for evaluation plots only)
    X_train, _, X_val, y_val = load_data(train_path, val_path)

    # Instantiate and train the baseline architecture (784 -> 128 -> 16 -> 128 -> 784)
    model = Autoencoder(
        input_dim=784,
        hidden_dims=(128,),
        latent_dim=16,
        seed=seed,
        winit=nn.init.xavier_uniform,
    )
    history = train_autoencoder(
        model=model,
        X_train=X_train,
        X_val=X_val,
        lr=lr,
        batch_size=batch_size,
        max_epochs=max_epochs,
        seed=seed,
        patience=patience,
        verbose=True,
    )

    # Plot 1: Training vs. Validation MSE learning curves
    plot_loss_curves(
        train_loss=history["train_loss"],
        val_loss=history["val_loss"],
        out_path=out / "partA_loss_curves.png",
        title=f"Subproblem A.3: Baseline AE (lr={lr}, batch_size={batch_size})",
        best_epoch=history["best_epoch"],
    )

    # Plot 2: 1 validation image each category (0 to 9) vs. its reconstruction
    sample_indices = [int(np.where(y_val == c)[0][0]) for c in range(10)]
    X_samples = X_val[sample_indices]
    X_samples_hat = model(X_samples)
    plot_reconstructions(
        originals=X_samples,
        reconstructions=X_samples_hat,
        labels=y_val[sample_indices],
        out_path=out / "partA_reconstructions.png",
    )

    # Plot 3 and Table: each category validation MSE (mean and std across each class)
    X_val_hat = model(X_val)
    per_sample_mse = np.mean((X_val - X_val_hat) ** 2, axis=1)

    class_means = np.array([per_sample_mse[y_val == c].mean() for c in range(10)])
    class_stds = np.array([per_sample_mse[y_val == c].std() for c in range(10)])

    per_class_df = pd.DataFrame(
        {
            "class_id": np.arange(10),
            "class_name": FASHION_CLASSES,
            "mean_val_mse": class_means,
            "std_val_mse": class_stds,
        }
    )
    per_class_df.to_csv(out / "partA_per_class_mse.csv", index=False)
    plot_per_class_mse(class_means, class_stds, out / "partA_per_class_mse.png")

    print("\n[A.3 Per-Category Validation MSE]")
    print(per_class_df.to_string(index=False))

    # Save model parameters and config so Part B and Module 3 can load them directly
    param_dict = {f"param_{i}": p.copy() for i, (p, _) in enumerate(model.parameters())}
    np.savez(out / "best_partA.npz", **param_dict)

    config = {
        "input_dim": 784,
        "hidden_dims": [128],
        "latent_dim": 16,
        "lr": lr,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "patience": patience,
        "seed": seed,
        "best_epoch": int(history["best_epoch"]),
        "best_val_mse": float(history["best_val_loss"]),
        "final_train_mse": float(history["train_loss"][history["best_epoch"] - 1]),
    }
    (out / "best_partA_config.json").write_text(json.dumps(config, indent=2))
    print(f"\n[A.3 Done] Best epoch = {config['best_epoch']}, Best val MSE = {config['best_val_mse']:.6f}")
    return config


if __name__ == "__main__":
    run_a3_baseline()