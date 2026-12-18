import pytest
import torch
from pydantic import ValidationError

from neural_learning_lab import RunConfig, models
from neural_learning_lab.config import CIFAR10, CNN, MLP, MNIST, Blobs, CustomCNN


@pytest.mark.parametrize(
    "config",
    [
        RunConfig(),
        RunConfig(dataset=Blobs(centers=6), model=MLP(depth=5)),
        RunConfig(dataset=CIFAR10(), model=MLP()),
        RunConfig(dataset=MNIST(), model=CNN()),
        RunConfig(dataset=CIFAR10(), model=CNN()),
        RunConfig(
            dataset=MNIST(), model=CustomCNN(blocks=1, channels=8, activation="tanh")
        ),
        RunConfig(dataset=CIFAR10(), model=CustomCNN(blocks=2, channels=64, kernel=5)),
        RunConfig(
            dataset=MNIST(),
            model=CustomCNN(
                blocks=3,
                channels=32,
                kernel=5,
                pooling="avg",
                activation="gelu",
                batch_norm=True,
            ),
            dropout=0.3,
        ),
    ],
)
def test_preview(config):
    state = torch.random.get_rng_state()
    layers = models.preview(config)
    assert torch.equal(state, torch.random.get_rng_state())
    model = models.build(config).eval()
    x = torch.zeros(2, *config.input_shape)
    with torch.inference_mode():
        for actual, row in zip(model, layers, strict=True):
            x = actual(x)
            assert row.shape == x.shape[1:]
            assert row.name.startswith(type(actual).__name__)
            assert row.parameters == models.parameter_count(actual)
    assert sum(row.parameters for row in layers) == models.parameter_count(model)
    assert RunConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    "options",
    [
        {"blocks": 0},
        {"blocks": 4},
        {"channels": 12},
        {"kernel": 4},
        {"channels": 8.0},
        {"kernel": 3.0},
        {"activation": "sigmoid"},
        {"pooling": "sum"},
        {"batch_norm": 1},
    ],
)
def test_invalid_cnn(options):
    with pytest.raises(ValidationError):
        CustomCNN(**options)


def test_cnn_limits():
    with pytest.raises(ValidationError, match="1 000 000"):
        RunConfig(dataset=CIFAR10(), model=CustomCNN(blocks=3, channels=64, kernel=5))
    with pytest.raises(ValidationError, match="изображений"):
        RunConfig(model=CustomCNN())
    with pytest.raises(ValueError, match="размер"):
        CustomCNN(blocks=3).validate_size(1, 7)
    config = RunConfig(
        dataset=CIFAR10(),
        model=CustomCNN(blocks=3, channels=64, kernel=3, batch_norm=True),
    )
    assert models.parameter_count(models.build(config)) < 1_000_000


def test_over_limit_before_launch(tmp_path):
    from streamlit.testing.v1 import AppTest

    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()
    ui.selectbox[0].select("CIFAR-10").run()
    ui.selectbox[1].select("CNN").run()
    next(w for w in ui.number_input if w.label == "Свёрточные блоки").set_value(3)
    next(w for w in ui.selectbox if w.label == "Начальные каналы").select(64)
    next(w for w in ui.selectbox if w.label == "Размер ядра").select(5)
    for label in ["Показать архитектуру", "Запустить обучение"]:
        next(w for w in ui.button if w.label == label).click().run()
        assert not ui.exception and "1 000 000" in ui.error[0].value
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("dataset", [MNIST(), CIFAR10()])
def test_standard_cnn_preserves_original_weights(dataset):
    original = models.build(RunConfig(dataset=dataset, model=CNN()))
    standard = models.build(RunConfig(dataset=dataset, model=models.FIXED_CNN))
    assert repr(original) == repr(standard)
    torch.testing.assert_close(original.state_dict(), standard.state_dict())
