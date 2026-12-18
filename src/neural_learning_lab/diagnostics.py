"""Нормы градиентов и диагностика классификации."""

import math
from dataclasses import dataclass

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


@dataclass
class Predictions:
    samples: torch.Tensor
    actual: torch.Tensor
    predicted: torch.Tensor
    confidence: torch.Tensor
    matrix: torch.Tensor

    def matching(
        self,
        correct: bool | None = None,
        actual: int | None = None,
        predicted: int | None = None,
    ) -> list[int]:
        mask = torch.ones_like(self.actual, dtype=torch.bool)
        if correct is not None:
            mask &= (self.actual == self.predicted) == correct
        if actual is not None:
            mask &= self.actual == actual
        if predicted is not None:
            mask &= self.predicted == predicted
        return mask.nonzero().flatten().tolist()


@torch.inference_mode()
def classify(model, samples, actual, classes, preprocessing, batch_size=128):
    model.eval()
    values, labels = [], []
    for batch in samples.split(batch_size):
        if preprocessing["name"] == "scale_0_1":
            batch = batch.float() / 255
        elif preprocessing["name"] == "standardize":
            batch = (
                batch - batch.new_tensor(preprocessing["mean"])
            ) / batch.new_tensor(preprocessing["scale"])
        confidence, predicted = model(batch.float()).softmax(dim=1).max(dim=1)
        values.append(confidence)
        labels.append(predicted)
    predictions = torch.cat(labels)
    counts = torch.bincount(actual * classes + predictions, minlength=classes**2)
    return Predictions(
        samples,
        actual,
        predictions,
        torch.cat(values),
        counts.reshape(classes, classes),
    )


def validation_predictions(model, config, metadata):
    from .config import Images

    indices = metadata["indices"]["validation"]
    if isinstance(config.dataset, Images):
        from .data.images import validation_examples

        samples, actual = validation_examples(config.dataset.name, indices)
    else:
        from .data import generate

        x, y = generate(config.dataset, config.seed)
        samples, actual = (
            torch.from_numpy(x[indices]),
            torch.as_tensor(y[indices], dtype=torch.long),
        )
    return classify(
        model,
        samples,
        actual,
        len(metadata["classes"]),
        metadata["preprocessing"],
        config.batch_size,
    )
