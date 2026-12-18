import subprocess
import sys

import pytest
from pydantic import ValidationError

from neural_learning_lab import RunConfig
from neural_learning_lab.config import (
    CNN,
    MLP,
    FashionMNIST,
    TwoMoons,
    check_environment,
    config_errors,
)


@pytest.mark.parametrize(
    "config",
    [
        RunConfig(),
        RunConfig(
            dataset=FashionMNIST(), model=MLP(activation="tanh"), optimizer="sgd"
        ),
        RunConfig(dataset=FashionMNIST(), model=CNN(), device="cuda"),
    ],
)
def test_round_trip(config):
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    ("schema", "field", "low", "high"),
    [
        (TwoMoons, "samples", 100, 10000),
        (MLP, "depth", 1, 5),
        (MLP, "width", 8, 512),
        (RunConfig, "batch_size", 1, 128),
        (RunConfig, "epochs", 1, 100),
        (RunConfig, "seed", 0, 4294967295),
    ],
)
def test_integer_ranges(schema, field, low, high):
    for value in (low, high):
        assert getattr(schema(**{field: value}), field) == value
    for value in (low - 1, high + 1, True, float(low), str(low)):
        with pytest.raises(ValidationError) as error:
            schema(**{field: value})
        assert field in config_errors(error.value)[0]


@pytest.mark.parametrize(
    ("schema", "field", "valid", "invalid"),
    [
        (TwoMoons, "noise", 0, [-0.1]),
        (RunConfig, "learning_rate", 1e-6, [0, -1]),
        (RunConfig, "dropout", 0.999, [-0.1, 1]),
        (RunConfig, "weight_decay", 0, [-1]),
    ],
)
def test_float_ranges(schema, field, valid, invalid):
    schema(**{field: valid})
    for value in [*invalid, float("nan"), float("inf"), -float("inf"), True, "0.1"]:
        with pytest.raises(ValidationError):
            schema(**{field: value})


@pytest.mark.parametrize(
    "data",
    [
        {"model": {"name": "cnn_v1"}},
        {"dataset": {"name": "fashion_mnist", "noise": 0}},
        {"dataset": {"name": "fashion_mnist"}, "model": {"name": "cnn_v1", "width": 8}},
        {"model": {"name": "mlp", "activation": "unknown"}},
        {"device": "mps"},
        {"optimizer": "unknown"},
        {"epoch": 2},
    ],
)
def test_incompatible_settings(data):
    with pytest.raises(ValidationError) as error:
        RunConfig.model_validate(data)
    assert config_errors(error.value)[0]


def test_output_directory(tmp_path):
    root = tmp_path / "runs"
    check_environment(RunConfig(), root)
    assert list(root.iterdir()) == []
    file = root / "file"
    file.touch()
    with pytest.raises(ValueError, match="запись невозможна"):
        check_environment(RunConfig(), file)


def test_unavailable_cuda(monkeypatch, tmp_path):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="выберите CPU"):
        check_environment(RunConfig(device="cuda"), tmp_path)


def test_import_without_ui():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, neural_learning_lab; assert 'streamlit' not in sys.modules",
        ],
        check=True,
    )


def test_cpu_dependencies():
    import torch
    import torchvision
    from sklearn.datasets import make_moons

    features, _ = make_moons(n_samples=100)
    assert torch.from_numpy(features).shape == (100, 2)
    assert torchvision.datasets.FashionMNIST
