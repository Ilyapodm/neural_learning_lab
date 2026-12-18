import json
import math
from itertools import chain

import numpy as np
import pytest
import torch
from sklearn.datasets import make_moons
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from neural_learning_lab import RunConfig, data, models, training
from neural_learning_lab.config import MLP, FashionMNIST, TwoMoons
from neural_learning_lab.diagnostics import gradient_norms
from neural_learning_lab.plots import loss_plot


@pytest.mark.parametrize("size", [100, 103, 2000])
def test_split_and_scaling(size):
    config = RunConfig(dataset=TwoMoons(samples=size))
    bundle = data.prepare(config)
    parts = bundle.indices
    assert parts == data.prepare(config).indices
    assert sorted(chain.from_iterable(parts.values())) == list(range(size))
    assert len(parts["train"]) == size * 3 // 5
    assert len(parts["validation"]) == (size - size * 3 // 5) // 2
    x, y = make_moons(n_samples=size, noise=0.2, random_state=config.seed)
    train = x[parts["train"]]
    np.testing.assert_allclose(bundle.preprocessing["mean"], train.mean(0))
    np.testing.assert_allclose(bundle.preprocessing["scale"], train.std(0))
    for name, indices in parts.items():
        features, labels = getattr(bundle, name).dataset.tensors
        assert abs(y[indices].mean() - 0.5) <= 1 / len(indices)
        np.testing.assert_allclose(
            features, (x[indices] - train.mean(0)) / train.std(0), rtol=1e-6
        )
        np.testing.assert_array_equal(labels, y[indices])


def test_shuffle_independent_of_model():
    config = RunConfig(dataset=TwoMoons(preprocessing="none"))
    a, b = data.prepare(config), data.prepare(config)
    x, _ = make_moons(n_samples=2000, noise=0.2, random_state=42)
    np.testing.assert_allclose(a.train.dataset.tensors[0], x[a.indices["train"]])
    models.build(config)
    first = next(iter(a.train))[0]
    models.build(RunConfig(model=MLP(depth=5)))
    assert torch.equal(first, next(iter(b.train))[0])


def test_mlp_shapes_and_size():
    model = models.build(RunConfig())
    assert models.parameter_count(model) == (2 + 1) * 64 + (64 + 1) * 64 + (64 + 1) * 2
    assert model(torch.zeros(3, 2)).shape == (3, 2)
    assert isinstance(model[-1], nn.Linear)
    other = models.build(
        RunConfig(dataset=FashionMNIST(), model=MLP(depth=1, activation="tanh"))
    )
    assert other(torch.zeros(1, 1, 28, 28)).shape == (1, 10)
    assert isinstance(other.activation_0, nn.Tanh)


def test_evaluation_uses_sample_counts_and_inference_mode():
    model = nn.Linear(2, 2, bias=False)
    model.weight.data.copy_(torch.eye(2))
    before = model.weight.detach().clone()
    calls = []

    def inspect(module, args, output):
        calls.append((module.training, torch.is_inference_mode_enabled()))

    model.register_forward_hook(inspect)
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [3.0, 0.0]])
    loader = DataLoader(TensorDataset(x, torch.tensor([0, 1, 1])), batch_size=2)
    scores = training.evaluate(model, loader)
    expected = (2 * math.log1p(math.exp(-1)) + math.log1p(math.exp(3))) / 3
    assert scores == pytest.approx({"loss": expected, "accuracy": 2 / 3})
    assert calls == [(False, True)] * 2
    assert torch.equal(before, model.weight)
    assert model.weight.grad is None


def test_gradient_includes_weight_and_bias():
    model = nn.Linear(1, 1)
    model.weight.grad = torch.tensor([[3.0]])
    model.bias.grad = torch.tensor([4.0])
    assert gradient_norms(model) == {"output": 5}
    model.bias.grad.fill_(float("inf"))
    with pytest.raises(FloatingPointError, match="градиента"):
        gradient_norms(model)


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_repeatable_training(optimizer):
    config = RunConfig(
        dataset=TwoMoons(samples=151),
        batch_size=32,
        epochs=3,
        optimizer=optimizer,
        dropout=0.2,
        weight_decay=0.01,
    )

    def run():
        bundle = data.prepare(config)
        model = models.build(config)
        before = model.output.weight.detach().clone()
        events = []
        result = training.fit(
            model, bundle.train, bundle.validation, config, events.append
        )
        assert result.seconds > 0
        assert not torch.equal(before, model.output.weight)
        assert result.epochs == events
        assert [r["epoch"] for r in events] == [1, 2, 3]
        json.dumps(events, allow_nan=False)
        for record in events:
            assert set(record["gradient_l2"]["layers"]) == {
                "hidden_0",
                "hidden_1",
                "output",
            }
            assert record["gradient_l2"]["rule"] == "first_batch_after_backward"
        return events

    a, b = run(), run()
    for left, right in zip(a, b, strict=True):
        for split in ("train", "validation"):
            assert left[split] == pytest.approx(right[split], abs=1e-5)
    assert len(loss_plot(a).axes[0].lines) == 2


def test_invalid_loss_stops_before_callback():
    config = RunConfig(epochs=1)
    bundle = data.prepare(config)
    model = models.build(config)
    model.output.weight.data.fill_(float("nan"))
    events = []
    with pytest.raises(FloatingPointError, match="loss"):
        training.fit(model, bundle.train, bundle.validation, config, events.append)
    assert not events
