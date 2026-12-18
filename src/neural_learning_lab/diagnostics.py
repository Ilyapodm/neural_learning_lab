"""Диагностика после обратного распространения."""

import math

import torch
from torch import nn


def gradient_norms(model: nn.Module) -> dict[str, float]:
    norms = {}
    for name, layer in model.named_modules():
        grads = [
            torch.linalg.vector_norm(p.grad)
            for p in layer.parameters(recurse=False)
            if p.requires_grad and p.grad is not None
        ]
        if grads:
            value = torch.linalg.vector_norm(torch.stack(grads)).item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Неконечная норма градиента слоя {name}.")
            norms[name or "output"] = value
    return norms
