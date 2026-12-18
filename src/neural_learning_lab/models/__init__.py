"""Построение классификаторов, возвращающих logits."""

import random

import numpy as np
import torch
from torch import nn

from ..config import MLP, RunConfig, TwoMoons


def build(config: RunConfig, *, seed: bool = True) -> nn.Module:
    spec = config.model
    if not isinstance(spec, MLP):
        raise NotImplementedError("Пока поддерживается только MLP.")
    if seed:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
    inputs, classes = (2, 2) if isinstance(config.dataset, TwoMoons) else (784, 10)
    activation = nn.ReLU if spec.activation == "relu" else nn.Tanh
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
