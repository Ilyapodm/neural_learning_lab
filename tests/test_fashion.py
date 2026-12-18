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
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    assert not ui.exception and not ui.error
    assert len(ui.image) == 9  # матрица и восемь примеров
    assert sum(item.value.startswith("Класс ·") for item in ui.caption) == 8


def test_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(fashion, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="uv run"):
        data.prepare(RunConfig(dataset=FashionMNIST()))


def test_custom_form(local, tmp_path):
    from neural_learning_lab.config import CustomCNN

    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()

    def widget(group, label):
        return next(w for w in group if w.label == label)

    widget(ui.selectbox, "Набор данных").select("Fashion-MNIST").run()
    widget(ui.selectbox, "Модель").select("CNN").run()
    widget(ui.number_input, "Свёрточные блоки").set_value(3)
    widget(ui.selectbox, "Начальные каналы").select(8)
    widget(ui.selectbox, "Размер ядра").select(5)
    widget(ui.selectbox, "Активация").select("GELU")
    widget(ui.selectbox, "Пулинг").select("AvgPool")
    widget(ui.checkbox, "Batch Normalization").check()
    widget(ui.number_input, "Dropout").set_value(0.2)
    widget(ui.button, "Показать архитектуру").click().run()
    assert not ui.exception and not ui.error and not storage.list_runs(tmp_path)
    assert ui.table and "BatchNorm2d" in str(ui.table[0].value)
    widget(ui.button, "Запустить обучение").click().run()
    assert not ui.exception and not ui.error
    (entry,) = storage.list_runs(tmp_path)
    key = entry["run_id"]
    saved = storage.load_run(tmp_path, key)
    assert saved.config.model == CustomCNN(
        blocks=3,
        channels=8,
        kernel=5,
        activation="gelu",
        pooling="avg",
        batch_norm=True,
    )
    assert saved.config.dropout == 0.2
    assert saved.data["architecture"] == "cnn_v2"
    model = storage.load_model(tmp_path, key)
    assert model.norm_0.num_batches_tracked.item() > 0
    assert model.output.in_features == 32 * 3 * 3
    assert isinstance(model.pool_0, torch.nn.AvgPool2d)
    assert saved.status["parameters"] == models.parameter_count(model)
    widget(ui.selectbox, "Модель").select("MLP").run()
    widget(ui.button, "Загрузить настройки").click().run()
    assert widget(ui.selectbox, "Модель").value == "CNN"
    assert widget(ui.selectbox, "Размер ядра").value == 5
    assert widget(ui.checkbox, "Batch Normalization").value
    assert widget(ui.selectbox, "Модель").options == ["MLP", "CNN"]
    assert widget(ui.selectbox, "Фильтр по модели").options == [
        "Все модели",
        "MLP",
        "CNN",
    ]
    widget(ui.number_input, "Эпохи").set_value(7)
    widget(ui.number_input, "Weight decay").set_value(0.01)
    widget(ui.number_input, "Seed").set_value(17)
    widget(ui.selectbox, "Начальные каналы").select(64)
    widget(ui.button, "Сбросить к стандартной архитектуре").click().run()
    assert not ui.error and not ui.exception and len(storage.list_runs(tmp_path)) == 1
    assert not ui.warning, [w.value for w in ui.warning]
    assert widget(ui.number_input, "Свёрточные блоки").value == 2
    assert widget(ui.selectbox, "Начальные каналы").value == 16
    assert widget(ui.selectbox, "Размер ядра").value == 3
    assert widget(ui.selectbox, "Активация").value == "ReLU"
    assert widget(ui.selectbox, "Пулинг").value == "MaxPool"
    assert not widget(ui.checkbox, "Batch Normalization").value
    assert widget(ui.number_input, "Dropout").value == 0
    assert widget(ui.number_input, "Weight decay").value == 0.0
    assert widget(ui.number_input, "Эпохи").value == 7
    assert widget(ui.number_input, "Seed").value == 17
    widget(ui.button, "Запустить обучение").click().run()
    assert not ui.error and not ui.exception
    new_key = next(
        e["run_id"] for e in storage.list_runs(tmp_path) if e["run_id"] != key
    )
    new = storage.load_run(tmp_path, new_key)
    assert new.config.weight_decay == new.config.dropout == 0
    assert new.config.model == models.FIXED_CNN and new.status["parameters"] == 20490
    assert storage.load_run(tmp_path, key).config == saved.config


def test_compare_cnn_versions(local, tmp_path):
    from neural_learning_lab.comparison import grouped_differences
    from neural_learning_lab.config import CustomCNN

    keys = [
        experiments.run(
            RunConfig(dataset=FashionMNIST(), model=spec, epochs=1), tmp_path
        )
        for spec in (
            CNN(),
            CustomCNN(blocks=1, channels=8, batch_norm=True, pooling="avg"),
        )
    ]
    report = experiments.compare(tmp_path, *keys)
    rows = dict(grouped_differences(report["differences"]))["Архитектура модели"]
    values = {row["Параметр"]: row["B"] for row in rows}
    assert "Модель" not in values and "Размер ядра" not in values
    assert report["differences"]["config.model.blocks"] == [2, 1]
    assert values["Свёрточные блоки"] == "1"
    assert values["Пулинг"] == "AvgPool"
    assert values["Batch Normalization"] == "Да"
    assert not report["warnings"]
