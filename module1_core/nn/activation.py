import numpy as np

from module1_core.nn.module import DifferentiableModule


class ReLU(DifferentiableModule):
    def __init__(self):
        self.mask = None

    def forward(self, input_: np.ndarray) -> np.ndarray:
        self.mask = input_ > 0
        return np.maximum(input_, 0)

    def _backward(self, d_out: np.ndarray) -> np.ndarray:
        if self.mask is None:
            raise RuntimeError("run ReLU:forward before ReLU:backward")
        if d_out.shape != self.mask.shape:
            raise ValueError("gradient shape must match the ReLU output")
        d_input = self.mask * d_out
        self.mask = None
        return d_input


class Sigmoid(DifferentiableModule):
    def __init__(self):
        self.out = None

    # from https://stackoverflow.com/questions/51976461/optimal-way-of-defining-a-numerically-stable-sigmoid-function-for-a-list-in-pyth
    def forward(self, input_: np.ndarray) -> np.ndarray:
        if not np.issubdtype(input_.dtype, np.floating):
            input_ = input_.astype(np.result_type(input_.dtype, np.float32))
        exp = np.exp(-np.abs(input_))
        self.out = np.where(input_ >= 0, 1.0 / (1.0 + exp), exp / (1.0 + exp))
        return self.out

    def _backward(self, d_out: np.ndarray) -> np.ndarray:
        if self.out is None:
            raise RuntimeError("run Sigmoid:forward before Sigmoid:backward")
        if d_out.shape != self.out.shape:
            raise ValueError("gradient shape must match the Sigmoid output")
        d_input = d_out * self.out * (1.0 - self.out)
        self.out = None
        return d_input

