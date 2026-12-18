from streamlit.testing.v1 import AppTest

from neural_learning_lab import storage


def test_interactive_run(tmp_path):
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()
    assert not ui.exception and not storage.list_runs(tmp_path)
    ui.number_input[0].set_value(2)
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    assert not ui.exception and not ui.error
    (first,) = storage.list_runs(tmp_path)
    assert first["epochs"] == 2
    ui.run()
    assert storage.list_runs(tmp_path) == [first]
    assert not (tmp_path / first["run_id"] / "test.json").exists()
    next(b for b in ui.button if b.label == "Оценить на test").click().run()
    assert storage.load_run(tmp_path, first["run_id"]).test
    next(b for b in ui.button if b.label == "Повторить обучение").click().run()
    assert not ui.exception and len(storage.list_runs(tmp_path)) == 2
    ui.toggle[0].set_value(True).run()
    assert not ui.exception and not ui.error
    assert len(ui.table) >= 1
    a, b = ui.session_state["selection"], ui.session_state["second"]
    assert a != b
    next(
        btn for btn in ui.button if btn.label == "Поменять A и B местами"
    ).click().run()
    assert not ui.exception and not ui.error
    assert (ui.session_state["selection"], ui.session_state["second"]) == (b, a)


def test_invalid_rate_does_not_train(tmp_path):
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()
    ui.number_input[2].set_value(0.0)
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    assert not ui.exception and "learning_rate" in ui.error[0].value
    assert not storage.list_runs(tmp_path)


def test_mlp_reset(tmp_path):
    from neural_learning_lab.config import MLP

    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()
    numbers = {w.label: w for w in ui.number_input}
    for label, value in {
        "Скрытые слои": 4,
        "Нейронов в слое": 128,
        "Dropout": 0.2,
        "Weight decay": 0.01,
        "Эпохи": 1,
        "Seed": 32,
        "Скорость обучения": 0.02,
    }.items():
        numbers[label].set_value(value)
    next(w for w in ui.selectbox if w.label == "Активация").select("GELU")
    next(
        b for b in ui.button if b.label == "Сбросить к стандартной архитектуре"
    ).click().run()
    assert (
        not ui.exception
        and not ui.error
        and not ui.warning
        and not storage.list_runs(tmp_path)
    )
    next(b for b in ui.button if b.label == "Запустить обучение").click().run()
    (entry,) = storage.list_runs(tmp_path)
    cfg = storage.load_run(tmp_path, entry["run_id"]).config
    assert cfg.model == MLP() and cfg.dropout == cfg.weight_decay == 0
    assert (cfg.epochs, cfg.seed, cfg.learning_rate) == (1, 32, 0.02)
