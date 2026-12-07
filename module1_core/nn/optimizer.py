from collections.abc import Iterable

import numpy as np

from module1_core.nn.module import ParameterPair


class SGD:
    """taken from https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html#torch.optim.SGD"""
    def __init__(self, parameters: Iterable[ParameterPair], lr: float):
        if not np.isfinite(lr) or lr < 0:
            raise ValueError("lr must be finite and nonnegative")
        self.parameters = tuple(parameters)
        self.lr = lr

    def zero_grad(self) -> None:
        for _, grad in self.parameters:
            grad.fill(0)

    def step(self) -> None:
        for param, grad in self.parameters:
            param -= self.lr * grad
