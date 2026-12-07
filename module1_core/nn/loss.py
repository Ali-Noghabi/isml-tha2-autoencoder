import numpy as np

from module1_core.nn.metrics import _residual


class MSELoss:
    def __init__(self):
        self._diff = None

    def __call__(self, prediction: np.ndarray, target: np.ndarray) -> float:
        return self.forward(prediction, target)

    def forward(self, prediction: np.ndarray, target: np.ndarray) -> float:
        self._diff = _residual(target, prediction)
        return float(np.mean(np.square(self._diff)))

    def backward(self) -> np.ndarray:
        """returns the gradient w.r.t. prediction."""
        if self._diff is None:
            raise RuntimeError("call MSELoss.forward before MSELoss.backward.")
        diff = self._diff
        self._diff = None
        return (2.0 / diff.size) * diff

