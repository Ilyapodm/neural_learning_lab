from types import SimpleNamespace

import pytest
import torch
from streamlit.testing.v1 import AppTest

from neural_learning_lab import RunConfig, data, experiments, models, storage
from neural_learning_lab.config import CNN, MLP, FashionMNIST
from neural_learning_lab.data import images as fashion


@pytest.fixture
def local(monkeypatch):
    def dataset(root, *, train, download):
        assert download is False
        size = 60 if train else 10
        pixels = torch.arange(size * 784).reshape(size, 28, 28).to(torch.uint8)
        return SimpleNamespace(data=pixels, targets=torch.arange(size) % 10)

    monkeypatch.setattr(fashion, "FashionMNIST", dataset)


def test_split_and_prediction(local):
    a, b = [
        data.prepare(RunConfig(dataset=FashionMNIST(), model=m)) for m in (MLP(), CNN())
    ]
    assert a.indices == b.indices
    assert sorted(a.indices["train"] + a.indices["validation"]) == list(range(60))
    assert len(a.indices["validation"]) == 10
    assert a.indices["test"] == list(range(10))
    x, y = next(iter(a.validation))
    assert x.shape == (10, 1, 28, 28) and x.dtype == torch.float32
    assert x.min() == 0 and x.max() == 1
    assert y.dtype == torch.long
    images, labels = fashion.examples("fashion_mnist", a.indices["validation"])
    assert torch.equal(images, x[:8]) and torch.equal(labels, y[:8])
    for spec in (MLP(), CNN()):
        model = models.build(RunConfig(dataset=FashionMNIST(), model=spec))
        assert model(images).shape == (8, 10)
        if isinstance(spec, CNN):
            assert models.parameter_count(model) == 20490


def test_mlp_vs_cnn(local, tmp_path):
    ids = []
    for spec in (MLP(), CNN()):
        config = RunConfig(dataset=FashionMNIST(), model=spec, epochs=1, batch_size=16)
        key = experiments.run(config, tmp_path)
        ids.append(key)
        assert storage.load_model(tmp_path, key)(torch.zeros(1, 1, 28, 28)).shape == (
            1,
            10,
        )
        assert storage.load_run(tmp_path, key).test is None
    result = experiments.compare(tmp_path, *ids)
    assert not result["warnings"]
    assert result["differences"]["config.model.name"] == ["mlp", "cnn_v1"]
    assert experiments.evaluate_test(tmp_path, ids[1])["metrics"]["loss"] >= 0


def test_ui_cnn(local, tmp_path):
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()
    ui.selectbox[0].select("Fashion-MNIST").run()
    ui.selectbox[1].select("CNN").run()
    assert "Скрытые слои" not in [w.label for w in ui.number_input]
    ui.button[0].click().run()
    assert not ui.exception and not ui.error
    assert len(ui.image) == 8
    assert sum(item.value.startswith("Класс ·") for item in ui.caption) == 8


def test_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(fashion, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="uv run"):
        data.prepare(RunConfig(dataset=FashionMNIST()))
