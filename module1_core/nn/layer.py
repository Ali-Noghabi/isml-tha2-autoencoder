from collections.abc import Iterator

import numpy as np

from module1_core.nn import init
from module1_core.nn.module import DifferentiableModule, ParameterPair


class Linear(DifferentiableModule):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: np.floating = np.float64,
        seed: int | np.random.Generator | None = None,
        winit: init.Initializer = init.xavier_uniform,
        binit: init.Initializer = init.zeros,
    ):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("feature counts must be positive")
        rng = np.random.default_rng(seed)
        shape = (in_features, out_features)
        self.weights = np.asarray(winit(shape, rng, dtype), dtype=dtype)
        self.d_weights = np.zeros_like(self.weights)

        self.bias = None
        self.d_bias = None
        if bias:
            self.bias = np.asarray(binit((out_features,), rng, dtype), dtype=dtype)
            self.d_bias = np.zeros_like(self.bias)
        self._input = None

    def parameters(self) -> Iterator[ParameterPair]:
        yield self.weights, self.d_weights
        if self.bias is not None:
            yield self.bias, self.d_bias

    def forward(self, input_: np.ndarray) -> np.ndarray:
        x = np.asarray(input_, dtype=self.weights.dtype) # cast to the dtype we need
        if x.ndim == 0 or x.shape[-1] != self.weights.shape[0]:
            raise ValueError(f"expected last input dimension {self.weights.shape[0]}. got {x.shape[-1]}.")
        out = x @ self.weights
        if self.bias is not None:
            out += self.bias
        self._input = x
        return out

    def _backward(self, d_out: np.ndarray) -> np.ndarray:
        x = self._input
        if x is None:
            raise RuntimeError("Linear.backward requires a new forward pass")
        in_features, out_features = self.weights.shape
        grad = np.asarray(d_out, dtype=self.weights.dtype)
        if grad.shape != (*x.shape[:-1], out_features):
            raise ValueError("gradient shape must match the Linear output")

        # Sum parameter contributions over all examples; the loss handles averaging.
        rows = grad.reshape(-1, out_features)
        self.d_weights += x.reshape(-1, in_features).T @ rows
        if self.bias is not None:
            self.d_bias += rows.sum(axis=0)
        self._input = None
        return grad @ self.weights.T

