"""Построение классификаторов, возвращающих logits."""

import random

import numpy as np
import torch
from torch import nn

from ..config import CIFAR10, MLP, RunConfig, Synthetic


def build(config: RunConfig, *, seed: bool = True) -> nn.Module:
    spec = config.model
    if seed:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
    channels, size = (3, 32) if isinstance(config.dataset, CIFAR10) else (1, 28)
    if not isinstance(spec, MLP):
        model = nn.Sequential()
        for i, (start, end) in enumerate(((channels, 16), (16, 32))):
            model.add_module(f"conv_{i}", nn.Conv2d(start, end, 3, padding=1))
            model.add_module(f"relu_{i}", nn.ReLU())
            model.add_module(f"pool_{i}", nn.MaxPool2d(2))
        model.add_module("flatten", nn.Flatten())
        model.add_module("dropout", nn.Dropout(config.dropout))
        model.add_module("output", nn.Linear(32 * (size // 4) ** 2, 10))
        return model
    inputs, classes = (
        (2, config.dataset.classes)
        if isinstance(config.dataset, Synthetic)
        else (channels * size**2, 10)
    )
    activation = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
        "sigmoid": nn.Sigmoid,
        "leaky_relu": nn.LeakyReLU,
    }[spec.activation]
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
