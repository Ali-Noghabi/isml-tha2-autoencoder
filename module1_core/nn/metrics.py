import numpy as np


def _residual(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or not y_true.size:
        raise ValueError("prediction and target must have the same nonempty shape")
    dtype = np.result_type(y_true.dtype, y_pred.dtype, np.float32) # force floating ops
    return np.subtract(y_pred, y_true, dtype=dtype)


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.square(_residual(y_true, y_pred))))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(_residual(y_true, y_pred))))
