"""Дополнения 5.2. Никаких загрузок из сети."""

from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook

from neural_learning_lab import RunConfig, data, experiments, plots, storage
from neural_learning_lab.comparison import grouped_differences
from neural_learning_lab.config import (
    CIFAR10,
    CNN,
    MLP,
    MNIST,
    Blobs,
    TwoCircles,
)
from neural_learning_lab.data import images


@pytest.mark.parametrize(
    "settings",
    [
        {"dataset": TwoCircles(), "model": CNN()},
        {"dataset": Blobs(), "model": CNN()},
        {"dataset": {"name": "two_circles", "factor": 1.0}},
        {"dataset": {"name": "two_circles", "factor": 0.0}},
        {"dataset": {"name": "blobs", "centers": 2}},
        {"dataset": {"name": "blobs", "centers": 7}},
        {"optimizer": "sgd_momentum"},
        {"optimizer": "sgd_momentum", "momentum": 0.0},
        {"optimizer": "sgd_momentum", "momentum": 1.0},
        {"optimizer": "adamw", "momentum": 0.5},
    ],
)
def test_invalid_combinations(settings):
    with pytest.raises(ValidationError):
        RunConfig(**settings)


@pytest.mark.parametrize(
    "dataset", [TwoCircles(samples=103), Blobs(samples=103, centers=6)]
)
def test_synthetic(dataset, tmp_path):
    config = RunConfig(dataset=dataset, epochs=1)
    bundle = data.prepare(config)
    assert bundle.indices == data.prepare(config).indices
    assert sorted(i for part in bundle.indices.values() for i in part) == list(
        range(dataset.samples)
    )
    for loader in [bundle.train, bundle.validation, bundle.test]:
        x, y = loader.dataset.tensors
        assert set(y.tolist()) == set(range(dataset.classes))
        assert x.shape[1] == 2
    key = experiments.run(config, tmp_path)
    saved = storage.load_run(tmp_path, key)
    model = storage.load_model(tmp_path, key)
    assert model(x).shape == (len(x), dataset.classes)
    figure = plots.decision_boundary(model, saved.config, saved.data)
    assert len(figure.axes[0].get_legend().get_texts()) == dataset.classes


@pytest.mark.parametrize(
    ("activation", "layer"),
    [("gelu", nn.GELU), ("sigmoid", nn.Sigmoid), ("leaky_relu", nn.LeakyReLU)],
)
def test_optimizers_and_activations(tmp_path, activation, layer):
    seen = []

    def record(optimizer, args, kwargs):
        seen.append((type(optimizer), optimizer.param_groups[0].get("momentum")))

    hook = register_optimizer_step_post_hook(record)
    try:
        keys = []
        for options in (
            {"optimizer": "adamw"},
            {"optimizer": "sgd_momentum", "momentum": 0.8},
        ):
            cfg = RunConfig(
                model=MLP(activation=activation),
                epochs=1,
                dataset=Blobs(samples=100),
                weight_decay=0.02,
                **options,
            )
            key = experiments.run(cfg, tmp_path)
            keys.append(key)
            assert isinstance(storage.load_model(tmp_path, key).activation_0, layer)
            assert storage.load_run(tmp_path, key).config == cfg
        assert (torch.optim.AdamW, None) in seen and (torch.optim.SGD, 0.8) in seen
        diff = experiments.compare(tmp_path, *keys)["differences"]
        assert diff["config.momentum"] == [None, 0.8]
        assert "Коэффициент Momentum" in str(dict(grouped_differences(diff)))
    finally:
        hook.remove()


@pytest.fixture
def image_sources(monkeypatch):
    def fake(rgb):
        def read(root, *, train, download):
            assert not download
            n = 60 if train else 10
            if rgb:
                pixels = torch.zeros(n, 32, 32, 3, dtype=torch.uint8)
                pixels[:, :, :, 0] = 255
                pixels[:, :, :, 2] = 51
                pixels = pixels.numpy()
            else:
                pixels = torch.zeros(n, 28, 28, dtype=torch.uint8)
            return SimpleNamespace(data=pixels, targets=[i % 10 for i in range(n)])

        return read

    monkeypatch.setattr(images, "MNIST", fake(False))
    monkeypatch.setattr(images, "CIFAR10", fake(True))


@pytest.mark.parametrize(
    ("dataset", "shape", "size"),
    [(MNIST(), (1, 28, 28), 50), (CIFAR10(), (3, 32, 32), 54)],
)
def test_image_models(dataset, shape, size, image_sources, tmp_path):
    keys = []
    for model in [MLP(), CNN()]:
        cfg = RunConfig(dataset=dataset, model=model, epochs=1, batch_size=16)
        bundle = data.prepare(cfg)
        assert len(bundle.indices["train"]) == size
        assert set(bundle.indices["train"]).isdisjoint(bundle.indices["validation"])
        assert bundle.indices["test"] == list(range(10))
        x, y = next(iter(bundle.validation))
        assert x.shape[1:] == shape and x.dtype == torch.float32
        if shape[0] == 3:
            torch.testing.assert_close(x[0, :, 0, 0], torch.tensor([1.0, 0.0, 0.2]))
        key = experiments.run(cfg, tmp_path)
        keys.append(key)
        assert storage.load_model(tmp_path, key)(x).shape == (len(y), 10)
        assert not storage.load_run(tmp_path, key).test
    assert not experiments.compare(tmp_path, *keys)["warnings"]
    assert experiments.evaluate_test(tmp_path, keys[-1])["metrics"]["loss"] >= 0


def test_new_form(tmp_path, image_sources):
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()

    def choose(label, value):
        next(w for w in ui.selectbox if w.label == label).select(value).run()
        assert not ui.exception and not ui.error

    choose("Набор данных", "Blobs")
    choose("Оптимизатор", "SGD с Momentum")
    next(w for w in ui.number_input if w.label == "Количество классов").set_value(5)
    next(w for w in ui.number_input if w.label == "Эпохи").set_value(1)
    next(w for w in ui.selectbox if w.label == "Активация").select("LeakyReLU")
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    assert not ui.exception and not ui.error
    (entry,) = storage.list_runs(tmp_path)
    saved = storage.load_run(tmp_path, entry["run_id"])
    assert saved.config.dataset.centers == 5 and saved.config.momentum == 0.9
    assert saved.config.model.activation == "leaky_relu"
    choose("Набор данных", "CIFAR-10")
    choose("Модель", "CNN")
    choose("Оптимизатор", "AdamW")
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    assert (
        not ui.exception and not ui.error and len(ui.image) == 7
    )  # матрица и шесть примеров
    ui.toggle[0].set_value(True).run()
    assert ui.warning and not ui.exception


def test_legacy_format_and_metadata(tmp_path):
    import json

    config = RunConfig(epochs=1)
    key = experiments.run(config, tmp_path)
    path = tmp_path / key / "config.json"
    assert "momentum" not in json.loads(path.read_text(encoding="utf-8"))["config"]
    assert storage.load_run(tmp_path, key).config == config
    assert storage.load_model(tmp_path, key)(torch.zeros(1, 2)).shape == (1, 2)
