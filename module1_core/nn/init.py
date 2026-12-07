from collections.abc import Callable

import numpy as np

Initializer = Callable[[tuple[int, ...], np.random.Generator, np.dtype], np.ndarray]


def zeros(shape, rng, dtype):
    return np.zeros(shape, dtype=dtype)


def xavier_uniform(shape, rng, dtype):
    """from https://docs.pytorch.org/docs/2.15/nn.init.html#torch.nn.init.xavier_uniform_"""
    fan_in, fan_out = shape
    bound = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-bound, bound, size=shape).astype(dtype)


def normal(variance: float) -> Initializer:
    """frmo https://docs.pytorch.org/docs/2.15/nn.init.html#torch.nn.init.normal_"""
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("variance must be finite and nonnegative")
    std = np.sqrt(variance)

    def initialize(shape, rng, dtype):
        return rng.normal(0.0, std, size=shape).astype(dtype)

    return initialize
