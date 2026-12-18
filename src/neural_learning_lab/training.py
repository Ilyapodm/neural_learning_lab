"""Общий цикл классификации. Итоговая тестовая выборка в fit не передаётся."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import RunConfig
from .diagnostics import gradient_norms


@dataclass
class TrainingResult:
    epochs: list[dict]
    seconds: float


def _pass(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None
):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    count = correct = 0
    total_loss = 0.0
    norms = {}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Значение loss не является конечным числом.")
        if optimizer is not None:
            loss.backward()
            if count == 0:
                norms = gradient_norms(model)
            optimizer.step()
        total_loss += value * len(y)
        correct += (logits.detach().argmax(dim=1) == y).sum().item()
        count += len(y)
    if not count:
        raise ValueError("Выборка пуста.")
    return {"loss": total_loss / count, "accuracy": correct / count}, norms


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    metrics, _ = _pass(model, loader, None)
    return metrics


def fit(
    model: nn.Module,
    train: DataLoader,
    val: DataLoader,
    config: RunConfig,
    on_epoch: Callable[[dict], None] | None = None,
) -> TrainingResult:
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна, выберите CPU.")
    model.to(config.device)
    options = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if config.optimizer in ("sgd", "sgd_momentum"):
        optimizer = torch.optim.SGD(
            model.parameters(), momentum=config.momentum or 0.0, **options
        )
    else:
        optimizer_cls = (
            torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
        )
        optimizer = optimizer_cls(model.parameters(), **options)

    def timestamp() -> float:
        if config.device == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    history = []
    start = timestamp()
    for epoch in range(1, config.epochs + 1):
        metrics, norms = _pass(model, train, optimizer)
        validation = evaluate(model, val)
        end = timestamp()
        record = {
            "epoch": epoch,
            "train": metrics,
            "validation": validation,
            "gradient_l2": {"rule": "first_batch_after_backward", "layers": norms},
        }
        history.append(record)
        if on_epoch is not None:
            on_epoch(record)
    return TrainingResult(history, end - start)
