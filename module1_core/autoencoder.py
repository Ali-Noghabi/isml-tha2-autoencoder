from collections.abc import Callable, Sequence

import numpy as np

from . import nn


class Autoencoder(nn.Sequential):
    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: Sequence[int] = (128,),
        latent_dim: int = 16,
        *,
        decoder_hidden_dims: Sequence[int] | None = None,
        activations: Sequence[Callable[[], nn.DifferentiableModule]] | None = None,
        dtype: np.dtype = np.float64,
        seed: int | np.random.Generator | None = 42,
        winit: nn.init.Initializer = nn.init.xavier_uniform,
        binit: nn.init.Initializer = nn.init.zeros,
    ):
        encoder_dims = (*hidden_dims, latent_dim)
        if decoder_hidden_dims is None:
            decoder_hidden_dims = tuple(reversed(hidden_dims))
        widths = (*encoder_dims, *decoder_hidden_dims, input_dim)
        if activations is None:
            activations = (nn.ReLU,) * (len(widths) - 1) + (nn.Sigmoid,)
        if len(activations) != len(widths):
            raise ValueError("provide one activation factory per Linear layer")

        rng = np.random.default_rng(seed)
        stages = []
        in_features = input_dim
        for out_features, activation in zip(widths, activations):
            linear = nn.Linear(
                in_features, out_features, dtype=dtype, seed=rng, winit=winit, binit=binit
            )
            stages.append(nn.Sequential(linear, activation()))
            in_features = out_features

        split = len(encoder_dims)
        self.encoder = nn.Sequential(*stages[:split])
        self.decoder = nn.Sequential(*stages[split:])
        super().__init__(self.encoder, self.decoder)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self.encoder(x)

    def decode(self, z: np.ndarray) -> np.ndarray:
        return self.decoder(z)

    def forward_with_activations(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        states = {}
        *encoder_hidden, bottleneck = self.encoder.layers
        for i, stage in enumerate(encoder_hidden):
            x = stage(x)
            states[f"encoder_hidden_{i}"] = x
        x = bottleneck(x)
        states["bottleneck"] = x
        *decoder_hidden, output = self.decoder.layers
        for i, stage in enumerate(decoder_hidden):
            x = stage(x)
            states[f"decoder_hidden_{i}"] = x
        return output(x), states