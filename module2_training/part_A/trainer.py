import numpy as np
from module1_core import nn
from module1_core.autoencoder import Autoencoder


def clone_params(model: nn.Module) -> list[np.ndarray]:
    """Creates deep copies of all weights and biases in the model."""
    return [param.copy() for param, _ in model.parameters()]


def load_params(model: nn.Module, saved_params: list[np.ndarray]) -> None:
    """Restores saved weights and biases into the model in-place."""
    for (param, _), saved in zip(model.parameters(), saved_params):
        param[...] = saved


def train_autoencoder(
    model: Autoencoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    lr: float,
    batch_size: int,
    max_epochs: int,
    seed: int = 42,
    patience: int | None = None,
    verbose: bool = True,
) -> dict:
    """
    Trains an Autoencoder using Mini-Batch SGD and Backpropagation.

    - Shuffles training samples each epoch with a reproducible RNG.
    - Evaluates full-dataset Train MSE and Validation MSE after every epoch.
    - Detects NaN/Inf divergence cleanly (needed for B.2).
    - Stores parameter snapshots at 'init', 'half', and 'end' (needed for B.3).
    """
    criterion = nn.MSELoss()
    optimizer = nn.SGD(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n_train = X_train.shape[0]

    history = {
        "train_loss": [],
        "val_loss": [],
        "diverged": False,
        "best_epoch": 0,
        "best_val_loss": float("inf"),
        "snapshots": {
            "init": clone_params(model),
            "half": None,
            "end": None,
        },
    }

    best_params = clone_params(model)
    epochs_without_improvement = 0
    half_epoch = max(1, max_epochs // 2)

    with np.errstate(over="ignore", invalid="ignore"):
        for epoch in range(1, max_epochs + 1):
            # Shuffle training data at the start of every epoch
            perm = rng.permutation(n_train)
            X_shuffled = X_train[perm]

            # Iterate over mini-batches of size B
            for start in range(0, n_train, batch_size):
                batch = X_shuffled[start : start + batch_size]

                # Forward pass: x -> h(0) -> z -> h(1) -> x_hat
                x_hat = model(batch)
                batch_loss = criterion(x_hat, batch)

                # Guard against numerical overflow / NaN (for large lr in B.2)
                if not np.isfinite(batch_loss):
                    history["diverged"] = True
                    history["snapshots"]["end"] = clone_params(model)
                    if verbose:
                        print(f"[Epoch {epoch}] Training diverged (NaN/Inf loss).")
                    return history

                # Backward pass: clear previous batch gradients, backprop, update weights
                optimizer.zero_grad()
                model.backward(criterion.backward())
                optimizer.step()

            # Evaluate MSE on full training and validation sets at end of epoch
            train_mse = criterion(model(X_train), X_train)
            val_mse = criterion(model(X_val), X_val)

            if not (np.isfinite(train_mse) and np.isfinite(val_mse)):
                history["diverged"] = True
                history["snapshots"]["end"] = clone_params(model)
                return history

            history["train_loss"].append(train_mse)
            history["val_loss"].append(val_mse)

            # Save midpoint snapshot for Subproblem B.3
            if epoch == half_epoch:
                history["snapshots"]["half"] = clone_params(model)

            # Track best validation loss (for early stopping in A.3)
            if val_mse < history["best_val_loss"] - 1e-6:
                history["best_val_loss"] = val_mse
                history["best_epoch"] = epoch
                best_params = clone_params(model)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == max_epochs):
                print(
                    f"Epoch {epoch:3d}/{max_epochs} | "
                    f"Train MSE: {train_mse:.6f} | Val MSE: {val_mse:.6f}"
                )

            # Early stopping check (only active when patience is set)
            if patience is not None and epochs_without_improvement >= patience:
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(best epoch: {history['best_epoch']}, "
                        f"best val MSE: {history['best_val_loss']:.6f})."
                    )
                break

    history["snapshots"]["end"] = clone_params(model)

    # Restore the best checkpoint if early stopping was used
    if patience is not None and not history["diverged"]:
        load_params(model, best_params)

    return history