import json
import shutil
import subprocess
import sys

import pytest
import torch

from neural_learning_lab import RunConfig, experiments, storage, training
from neural_learning_lab.config import TwoMoons

CONFIG = RunConfig(dataset=TwoMoons(samples=121), epochs=2, batch_size=32)


def test_restore_repeat_and_explicit_test(tmp_path, monkeypatch):
    calls = []
    original = training.fit

    def capture(model, *args):
        result = original(model, *args)
        calls.append(model(torch.ones(3, 2)).detach())
        return result

    monkeypatch.setattr(training, "fit", capture)
    first = experiments.run(CONFIG, tmp_path)
    assert not (tmp_path / first / "test.json").exists()
    loaded = storage.load_run(tmp_path, first)
    assert loaded.config == CONFIG and loaded.status["state"] == "completed"
    assert loaded.test is None
    restored = storage.load_model(tmp_path, first)
    assert not restored.training
    torch.testing.assert_close(
        restored(torch.ones(3, 2)), calls[0], atol=1e-6, rtol=1e-5
    )
    second = experiments.run(loaded.config, tmp_path)
    assert second != first
    repeat = storage.load_run(tmp_path, second)
    assert repeat.data == loaded.data
    assert len(repeat.epochs) == len(loaded.epochs) == 2
    for a, b in zip(loaded.epochs, repeat.epochs, strict=True):
        for split in ("train", "validation"):
            assert a[split] == pytest.approx(b[split], abs=1e-5)
    test = experiments.evaluate_test(tmp_path, first)
    assert test["checkpoint_sha256"] == loaded.status["checkpoint_sha256"]
    assert storage.load_run(tmp_path, first).test == test
    assert len(calls) == 2


def test_comparison_and_damage(tmp_path):
    first = experiments.run(CONFIG, tmp_path)
    second = experiments.run(
        CONFIG.model_copy(update={"seed": 43, "epochs": 1}), tmp_path
    )
    folder = tmp_path / second
    path = folder / "epochs/0001.json"
    epoch = json.loads(path.read_text())
    del epoch["gradient_l2"]
    storage.write_json(path, epoch)
    comparison = experiments.compare(tmp_path, first, second)
    assert comparison["differences"]["config.seed"] == [42, 43]
    assert "data.split_hash" in comparison["differences"]
    assert comparison["warnings"]
    assert [len(series) for series in comparison["series"]] == [2, 1]
    assert comparison["series"][1][0].get("gradient_l2") is None
    assert comparison["summary"][1]["test"] is None
    for name in (
        "last.pt",
        "config.json",
        "epochs/0001.json",
        "environment.json",
        "data.json",
        "status.json",
    ):
        file = folder / name
        original = file.read_bytes()
        file.write_bytes(b"broken")
        entries = {r["run_id"]: r["state"] for r in storage.list_runs(tmp_path)}
        assert entries == {first: "completed", second: "damaged"}
        file.write_bytes(original)
    header = json.loads((folder / "config.json").read_text())
    header["format_version"] = 2
    storage.write_json(folder / "config.json", header)
    with pytest.raises(storage.RunError, match="версия"):
        storage.load_run(tmp_path, second)
    header["format_version"] = 1
    del header["config"]["model"]["width"]
    storage.write_json(folder / "config.json", header)
    with pytest.raises(storage.RunError, match="неполна"):
        storage.load_run(tmp_path, second)


def test_live_lock_and_exception(tmp_path):
    def stop(record):
        assert record["epoch"] == 1
        (entry,) = storage.list_runs(tmp_path)
        assert entry["state"] == "running" and entry["epochs"] == 1
        with pytest.raises(storage.RunError, match="Уже выполняется"):
            experiments.run(CONFIG, tmp_path)
        raise RuntimeError("сбой обучения")

    with pytest.raises(RuntimeError, match="сбой обучения"):
        experiments.run(CONFIG, tmp_path, stop)
    (entry,) = storage.list_runs(tmp_path)
    assert entry["state"] == "failed" and entry["error"] == "сбой обучения"
    assert entry["epochs"] == 1
    with pytest.raises(storage.RunError, match="завершённый"):
        storage.load_model(tmp_path, entry["run_id"])


def test_write_failure(tmp_path, monkeypatch):
    original = experiments.write_json

    def fail(path, value):
        if path.name == "0002.json":
            raise OSError("диск заполнен")
        original(path, value)

    monkeypatch.setattr(experiments, "write_json", fail)
    with pytest.raises(storage.RunError, match="диск заполнен"):
        experiments.run(CONFIG, tmp_path)
    (entry,) = storage.list_runs(tmp_path)
    assert entry["state"] == "failed" and entry["epochs"] == 1
    path = tmp_path / "file.json"
    original(path, {"value": 1})
    with pytest.raises(ValueError):
        original(path, {"value": float("nan")})
    assert json.loads(path.read_text()) == {"value": 1}


def test_process_exit_after_epoch(tmp_path):
    good = experiments.run(CONFIG, tmp_path)
    code = """
import os, sys
from pathlib import Path
from neural_learning_lab import experiments, RunConfig
experiments.run(RunConfig(epochs=2), Path(sys.argv[1]), lambda record: os._exit(17))
"""
    process = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], check=False, timeout=120
    )
    assert process.returncode == 17
    (interrupted,) = [r for r in storage.list_runs(tmp_path) if r["run_id"] != good]
    assert interrupted["state"] == "interrupted" and interrupted["epochs"] == 1
    assert storage.load_run(tmp_path, interrupted["run_id"]).config.epochs == 2
    assert storage.load_run(tmp_path, good).status["state"] == "completed"


def test_portable_history_in_new_process(tmp_path):
    root = tmp_path / "runs"
    first = experiments.run(CONFIG, root)
    second = experiments.run(CONFIG.model_copy(update={"learning_rate": 0.01}), root)
    dest = tmp_path / "copy"
    shutil.copytree(root, dest)
    code = """
import sys, torch
from pathlib import Path
from neural_learning_lab import experiments, storage
root, a, b = sys.argv[1:]
root = Path(root)
result = experiments.compare(root,a,b)
assert not result["warnings"]
assert result["differences"] == {"config.learning_rate":[0.001,0.01]}
for run_id in (a,b):
    model = storage.load_model(root,run_id)
    assert model(torch.ones(1,2)).shape == (1,2)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(dest), first, second], check=True, timeout=120
    )


def test_invalid_timestamp_is_isolated(tmp_path):
    good = experiments.run(CONFIG, tmp_path)
    damaged = experiments.run(CONFIG, tmp_path)
    path = tmp_path / damaged / "environment.json"
    env = json.loads(path.read_text(encoding="utf-8"))
    storage.write_json(path, {**env, "started_at": "invalid"})
    states = {item["run_id"]: item["state"] for item in storage.list_runs(tmp_path)}
    assert states == {good: "completed", damaged: "damaged"}


def test_training_never_iterates_test_split(tmp_path, monkeypatch):
    original = experiments.data.prepare

    class Forbidden:
        def __iter__(self):
            pytest.fail("Обучение обратилось к test")

    def prepare(config):
        bundle = original(config)
        bundle.test = Forbidden()
        return bundle

    monkeypatch.setattr(experiments.data, "prepare", prepare)
    key = experiments.run(CONFIG, tmp_path)
    assert storage.load_run(tmp_path, key).test is None


def test_nonfinite_loss_keeps_previous_epoch(tmp_path, monkeypatch):
    original = training.evaluate

    def poison_after_validation(model, loader):
        scores = original(model, loader)
        with torch.no_grad():
            model.output.weight.fill_(float("nan"))
        return scores

    monkeypatch.setattr(training, "evaluate", poison_after_validation)
    with pytest.raises(FloatingPointError, match="loss"):
        experiments.run(CONFIG, tmp_path)
    (entry,) = storage.list_runs(tmp_path)
    assert entry["state"] == "failed" and entry["epochs"] == 1
    assert not (tmp_path / entry["run_id"] / "last.pt").exists()
