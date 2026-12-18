import pytest
from streamlit.testing.v1 import AppTest

from neural_learning_lab import RunConfig, experiments, storage
from neural_learning_lab.comparison import grouped_differences, summary_rows
from neural_learning_lab.config import MLP, TwoMoons

CONFIG = RunConfig(
    epochs=1,
    learning_rate=0.02,
    seed=17,
    optimizer="sgd",
    dataset=TwoMoons(samples=150, noise=0.32, preprocessing="none"),
    model=MLP(depth=3, width=32, activation="tanh"),
)


def test_deltas():
    a = {
        "state": "completed",
        "train": None,
        "validation": {"accuracy": 0.89, "loss": 0.2},
        "test": None,
        "seconds": 0,
        "parameters": 100,
        "epochs": 1,
    }
    b = {
        **a,
        "validation": {"accuracy": 0.92, "loss": 0.1},
        "test": {"accuracy": 1, "loss": 0.01},
        "seconds": 1,
        "parameters": 75,
    }

    def delta(pair, **opts):
        return {
            row["Показатель"]: row["Разница (B − A)"]
            for row in summary_rows(pair, **opts)
        }

    forward = delta([a, b])
    assert forward["Точность · валидация"] == ":green[+3,00 п.п.]"
    assert forward["Ошибка · валидация"] == ":green[−0,1000]"
    assert forward["Ошибка · тест"] == "—"
    assert forward["Время обучения"] == ":red[+1,000 с]"
    assert forward["Обучаемые параметры"] == "−25 (−25,0%)"
    assert forward["Завершено эпох"] == ":gray[0]"
    assert delta([b, a])["Точность · валидация"] == ":red[−3,00 п.п.]"
    assert delta([a, b], comparable=False)["Ошибка · валидация"] == "−0,1000"


def test_friendly_labels():
    groups = dict(
        grouped_differences(
            {
                "config.model.name": ["mlp", "cnn_v1"],
                "config.model.width": [64, None],
                "config.learning_rate": [0.01, 0.1],
                "data.split_hash": ["hash1", "hash2"],
            }
        )
    )
    assert groups["Архитектура модели"] == [
        {"Параметр": "Модель", "A": "MLP", "B": "CNN"},
        {"Параметр": "Нейронов в слое", "A": "64", "B": "Не применяется"},
    ]
    assert groups["Параметры обучения"] == [
        {"Параметр": "Скорость обучения", "A": "0,01", "B": "0,1"}
    ]
    assert "hash" not in str(groups)


def test_annotation_and_trash(tmp_path):
    def active(_):
        (entry,) = storage.list_runs(tmp_path)
        with pytest.raises(storage.RunError, match="Дождитесь"):
            storage.trash_run(tmp_path, entry["run_id"])

    key = experiments.run(CONFIG, tmp_path, active)
    other = experiments.run(CONFIG, tmp_path)
    assert storage.load_run(tmp_path, key).annotation.title == ""
    storage.annotate(tmp_path, key, " Первый ", "Заметка")
    storage.annotate(tmp_path, key, "Второй", "Заметка")
    assert storage.load_run(tmp_path, key).annotation.title == "Второй"
    assert not experiments.compare(tmp_path, key, other)["differences"]
    (tmp_path / key / "annotation.json").write_bytes(b"bad")
    assert storage.load_run(tmp_path, key).annotation_error
    with pytest.raises(storage.RunError):
        storage.trash_run(tmp_path, "../other")
    storage.trash_run(tmp_path, key)
    assert (tmp_path / ".trash" / key / "last.pt").exists()
    assert [r["run_id"] for r in storage.list_runs(tmp_path)] == [other]


def test_edit_filter_load_and_delete(tmp_path):
    key = experiments.run(CONFIG, tmp_path)
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()

    def click(label):
        next(b for b in ui.button if b.label == label).click().run()
        assert not ui.error and not ui.exception

    ui.text_input[0].set_value("Контроль")
    ui.text_area[0].set_value("Описание")
    click("Сохранить изменения")
    assert storage.load_run(tmp_path, key).annotation.note == "Описание"
    click("Загрузить настройки")
    assert (
        next(w for w in ui.number_input if w.label == "Скорость обучения").value == 0.02
    )
    assert next(w for w in ui.number_input if w.label == "Скрытые слои").value == 3
    assert not next(
        w for w in ui.checkbox if w.label == "Стандартизация по train"
    ).value
    assert len(storage.list_runs(tmp_path)) == 1
    ui.selectbox(key="filter_model").select("CNN").run()
    assert not ui.exception and "нет запусков" in ui.info[0].value
    ui.selectbox(key="filter_model").select("Все модели").run()
    ui.selectbox(key="filter_data").select("Fashion-MNIST").run()
    assert "нет запусков" in ui.info[0].value
    ui.selectbox(key="filter_data").select("Все наборы").run()
    assert all(b.label != "Удалить запуск" for b in ui.button)
    ui.checkbox(key=f"confirm_{key}").check().run()
    ui.checkbox(key=f"confirm_{key}").uncheck().run()
    assert (tmp_path / key).exists()
    ui.checkbox(key=f"confirm_{key}").check().run()
    click("Удалить запуск")
    assert not storage.list_runs(tmp_path)
