import numpy as np
import pandas as pd

# Fashion-MNIST class names corresponding to labels y = 0..9 (for plot only)
FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

def load_data(train_path: str = "data/THA2train.csv", val_path: str = "data/THA2validate.csv"):
    """
    Loads training and validation sets, separates pixel features x from labels y,
    and applies min-max normalization [0, 255] -> [0, 1] to match the Sigmoid output.
    """

    # Read the CSV files into DataFrames (each row = 1 flattened 28x28 image + label y)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    # Extract the first 784 columns (x0..x783) as float64 and normalize to [0, 1]
    X_train = train_df.iloc[:, :784].to_numpy(dtype=np.float64) / 255.0
    X_val = val_df.iloc[:, :784].to_numpy(dtype=np.float64) / 255.0

    # Extract labels y separately
    y_train = train_df["y"].to_numpy(dtype=np.int64)
    y_val = val_df["y"].to_numpy(dtype=np.int64)

    return X_train, y_train, X_val, y_val