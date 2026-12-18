import pytest
import torch
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from neural_learning_lab import (
    RunConfig,
    data,
    diagnostics,
    experiments,
    storage,
    training,
)
from neural_learning_lab.config import TwoMoons


def test_matrix_and_filters():
    batches = []

    class Classifier(torch.nn.Module):
        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            batches.append(len(x))
            return x

    scores = torch.tensor(
        [[3.0, 0, 0], [0.0, 3, 0], [0.0, 3, 0], [3.0, 0, 0], [0.0, 0, 3]]
    )
    labels = torch.tensor([0, 0, 1, 2, 2])
    report = diagnostics.classify(Classifier(), scores, labels, 3, {"name": "none"}, 2)
    assert batches == [2, 2, 1]
    assert report.matrix.tolist() == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert report.matching() == list(range(5))
    assert report.matching(True) == [0, 2, 4]
    assert report.matching(False) == [1, 3]
    assert report.matching(False, 0, 1) == [1]
    assert report.matching(predicted=0) == [0, 3]
    assert report.matching(True, 2, 0) == []
    torch.testing.assert_close(report.confidence, scores.softmax(1).amax(1))


@pytest.mark.parametrize("value", [0, -1, 101, True, 2.0])
def test_bad_patience(value):
    with pytest.raises(ValidationError):
        RunConfig(patience=value)


def test_stopping_and_test_weights(tmp_path, monkeypatch):
    original = training.evaluate
    snapshots = []

    def scripted(model, loader):
        snapshots.append(model(torch.ones(1, 2)).detach().clone())
        return {
            "loss": [1.0, 1.0, 0.8, 0.8, 0.9][len(snapshots) - 1],
            "accuracy": len(snapshots) / 10,
        }

    monkeypatch.setattr(training, "evaluate", scripted)
    cfg = RunConfig(dataset=TwoMoons(samples=100), epochs=10, patience=2)
    key = experiments.run(cfg, tmp_path)
    run = storage.load_run(tmp_path, key)
    assert len(snapshots) == len(run.epochs) == run.status["last_epoch"] == 5
    assert run.status["stop_reason"] == "early_stopping"
    assert run.selected_epoch == run.status["best_epoch"] == 3
    assert run.test is None and run.checkpoint == "best"
    for choice, n in [(None, 3), ("best", 3), ("last", 5)]:
        model = storage.load_model(tmp_path, key, choice)
        torch.testing.assert_close(model(torch.ones(1, 2)), snapshots[n - 1])
    monkeypatch.setattr(training, "evaluate", original)
    result = experiments.evaluate_test(tmp_path, key)
    assert result["checkpoint"] == "best" and result["epoch"] == 3
    assert result["checkpoint_sha256"] == storage.digest(tmp_path / key / "best.pt")
    assert result["metrics"] == original(
        storage.load_model(tmp_path, key, "best"), data.prepare(cfg).test
    )
    other = experiments.run(RunConfig(dataset=cfg.dataset, epochs=2), tmp_path)
    report = experiments.compare(tmp_path, key, other)
    assert [len(x) for x in report["series"]] == [5, 2]
    assert report["differences"]["config.patience"] == [2, None]
    assert report["summary"][0]["validation"]["accuracy"] == 0.3
    assert storage.load_run(tmp_path, other).checkpoint == "last"
    assert not report["warnings"]
    storage.write_json(tmp_path / key / "test.json", {**result, "checkpoint": "last"})
    with pytest.raises(storage.RunError, match="checkpoint"):
        storage.load_run(tmp_path, key)
    storage.write_json(tmp_path / key / "test.json", result)
    (tmp_path / key / "best.pt").write_bytes(b"bad")
    with pytest.raises(storage.RunError, match="best.pt"):
        storage.load_run(tmp_path, key)


def test_limit_and_old_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training, "evaluate", lambda *args: {"loss": 1.0, "accuracy": 0.5}
    )
    for patience in [1, None]:
        key = experiments.run(RunConfig(epochs=2, patience=patience), tmp_path)
        run = storage.load_run(tmp_path, key)
        assert (
            run.status["stop_reason"] == "epoch_limit" and run.status["best_epoch"] == 1
        )
        assert run.selected_epoch == (1 if patience else 2)
    status = run.status
    for field in ("best_epoch", "best_sha256", "last_epoch", "stop_reason"):
        del status[field]
    storage.write_json(tmp_path / key / "status.json", status)
    (tmp_path / key / "best.pt").unlink()
    assert storage.load_model(tmp_path, key)(torch.ones(1, 2)).shape == (1, 2)
    with pytest.raises(storage.RunError):
        storage.load_model(tmp_path, key, "best")


def test_ui_stopping_and_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training, "evaluate", lambda *args: {"loss": 1.0, "accuracy": 0.5}
    )
    ui = AppTest.from_string(
        f"from pathlib import Path\nfrom neural_learning_lab.ui import app\napp(Path({str(tmp_path)!r}))",
        default_timeout=60,
    ).run()

    def widget(items, label):
        return next(w for w in items if w.label == label)

    widget(ui.checkbox, "Включить Early Stopping").check()
    widget(ui.number_input, "Эпох без улучшения (patience)").set_value(1)
    widget(ui.button, "Запустить обучение").click().run()
    assert not ui.exception and not ui.error
    (entry,) = storage.list_runs(tmp_path)
    assert entry["epochs"] == 2 and entry["best_epoch"] == 1
    assert any("test" in c.value and "best.pt" in c.value for c in ui.caption)
    widget(ui.number_input, "Страница из 50").set_value(2).run()
    assert any("9–16 из 400" in c.value for c in ui.caption)
    widget(ui.radio, "Прогнозы").set_value("Ошибочные").run()
    widget(ui.selectbox, "Истинный класс").select("0").run()
    widget(ui.selectbox, "Предсказанный класс").select("0").run()
    assert any("нет примеров" in c.value for c in ui.info)
    assert not ui.exception and not (tmp_path / entry["run_id"] / "test.json").exists()


def test_image_diagnostics_reads_only_saved_validation(monkeypatch):
    from neural_learning_lab.config import MNIST
    from neural_learning_lab.data import images

    def source(name, train):
        assert name == "mnist" and train
        samples = torch.arange(10, dtype=torch.uint8).reshape(10, 1, 1, 1)
        return torch.utils.data.TensorDataset(samples, torch.arange(10))

    monkeypatch.setattr(images, "_local", source)
    metadata = {
        "indices": {"train": [0, 1], "validation": [8, 4, 5], "test": [9]},
        "classes": list(map(str, range(10))),
        "preprocessing": {"name": "scale_0_1"},
    }
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(1, 10))
    report = diagnostics.validation_predictions(
        model, RunConfig(dataset=MNIST(), batch_size=2), metadata
    )
    assert report.actual.tolist() == [8, 4, 5]
    assert report.samples.flatten().tolist() == [8, 4, 5]
    assert report.matrix.sum().item() == 3
