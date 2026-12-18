"""Построение классификаторов, возвращающих logits."""

import random
from dataclasses import dataclass
from math import prod

import numpy as np
import torch
from torch import nn

from ..config import CNN, MLP, CustomCNN, RunConfig, Synthetic

FIXED_CNN = CustomCNN(
    blocks=2, channels=16, kernel=3, activation="relu", pooling="max", batch_norm=False
)

ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
    "leaky_relu": nn.LeakyReLU,
}


def build(config: RunConfig, *, seed: bool = True) -> nn.Module:
    spec = config.model
    if seed:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
    if not isinstance(spec, MLP):
        # cnn_v1 сохраняет исходные имена слоёв и ключи state_dict.
        cnn = FIXED_CNN if isinstance(spec, CNN) else spec
        inputs, size, _ = config.input_shape
        model = nn.Sequential()
        pool = nn.MaxPool2d if cnn.pooling == "max" else nn.AvgPool2d
        for i, width in enumerate(cnn.widths):
            model.add_module(
                f"conv_{i}",
                nn.Conv2d(inputs, width, cnn.kernel, padding=cnn.kernel // 2),
            )
            if cnn.batch_norm:
                model.add_module(f"norm_{i}", nn.BatchNorm2d(width))
            model.add_module(f"{cnn.activation}_{i}", ACTIVATIONS[cnn.activation]())
            model.add_module(f"pool_{i}", pool(2))
            inputs, size = width, size // 2
        model.add_module("flatten", nn.Flatten())
        model.add_module("dropout", nn.Dropout(config.dropout))
        model.add_module("output", nn.Linear(inputs * size**2, 10))
        return model
    inputs = prod(config.input_shape)
    classes = config.dataset.classes if isinstance(config.dataset, Synthetic) else 10
    activation = ACTIVATIONS[spec.activation]
    model = nn.Sequential()
    model.add_module("flatten", nn.Flatten())
    for i in range(spec.depth):
        model.add_module(f"hidden_{i}", nn.Linear(inputs, spec.width))
        model.add_module(f"activation_{i}", activation())
        model.add_module(f"dropout_{i}", nn.Dropout(config.dropout))
        inputs = spec.width
    model.add_module("output", nn.Linear(inputs, classes))
    return model


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass(frozen=True)
class Layer:
    name: str
    shape: tuple[int, ...]
    parameters: int


def preview(config: RunConfig) -> list[Layer]:
    """Вычислить формы без данных, выделения памяти под веса и смены seed."""
    with torch.device("meta"), torch.inference_mode():
        model = build(config, seed=False).eval()
        x = torch.empty(1, *config.input_shape)
        layers = []
        for layer in model:
            x = layer(x)
            name = type(layer).__name__
            if isinstance(layer, nn.Conv2d):
                name += f" {layer.kernel_size[0]}×{layer.kernel_size[1]}"
            if isinstance(layer, nn.Dropout):
                name += f" (p={layer.p:g})"
            layers.append(Layer(name, tuple(x.shape[1:]), parameter_count(layer)))
        return layers
