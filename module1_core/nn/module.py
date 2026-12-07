import abc
from collections.abc import Iterator

import numpy as np

ParameterPair = tuple[np.ndarray, np.ndarray]


class Module(abc.ABC):
    @abc.abstractmethod
    def forward(self, input_: np.ndarray) -> np.ndarray:
        ...

    def __call__(self, input_: np.ndarray) -> np.ndarray:
        return self.forward(input_)

    def children(self) -> tuple["Module", ...]:
        return ()

    def modules(self) -> Iterator["Module"]:
        yield self
        for child in self.children():
            yield from child.modules()

    def parameters(self) -> Iterator[ParameterPair]:
        for child in self.children():
            yield from child.parameters()


class DifferentiableModule(Module):
    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return self._backward(d_out)

    @abc.abstractmethod
    def _backward(self, d_out: np.ndarray) -> np.ndarray:
        ...


class Sequential(DifferentiableModule):
    def __init__(self, *layers: DifferentiableModule):
        if not all(isinstance(layer, DifferentiableModule) for layer in layers):
            raise TypeError("All layers must be DifferentiableModule.")
        self.layers = layers
        nodes = [id(node) for layer in layers for node in layer.modules()]
        if len(set(nodes)) != len(nodes):
            raise ValueError("Use a distinct layer instance at each position for backpropagation to work.")

    def children(self) -> tuple[DifferentiableModule, ...]:
        return self.layers

    def forward(self, input_: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            input_ = layer(input_)
        return input_

    def _backward(self, d_out: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out

