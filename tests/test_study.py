"""Проверка журналов исследований без скачивания данных и обучения."""

import json
from pathlib import Path

import pytest

from neural_learning_lab import RunConfig, models, storage

STUDY = Path(__file__).resolve().parents[1] / "docs" / "study"


@pytest.mark.parametrize(
    "factor,variants", [("activation", {"relu", "sigmoid"}), ("blocks", {1, 2})]
)
def test_paired_study(factor, variants):
    records = json.loads((STUDY / f"{factor}.json").read_text(encoding="utf-8"))
    assert len(records) == len({r["run_id"] for r in records}) == 6
    for seed in (42, 43, 44):
        pair = [r for r in records if r["config"]["seed"] == seed]
        assert len(pair) == 2
        assert pair[0]["split_hash"] == pair[1]["split_hash"]
        assert {r["config"]["model"][factor] for r in pair} == variants
        controls = []
        for r in pair:
            cfg = RunConfig.model_validate(r["config"])
            assert cfg.patience is None and r.get("test") is None
            assert r["status"]["state"] == "completed"
            assert [storage.Epoch.model_validate(e).epoch for e in r["epochs"]] == list(
                range(1, cfg.epochs + 1)
            )
            assert (
                sum(layer.parameters for layer in models.preview(cfg))
                == r["status"]["parameters"]
            )
            controls.append(cfg.model_dump(exclude={"model": {factor}}))
        assert controls[0] == controls[1]


def test_original_study_repeat():
    a, b, repeat = json.loads((STUDY / "repeat.json").read_text(encoding="utf-8"))
    original = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    assert a["config"] == repeat["config"]
    assert a["split_hash"] == repeat["split_hash"] == b["split_hash"]
    assert a["epochs"] == repeat["epochs"] == original[0]["epochs"]
    assert b["epochs"] == original[1]["epochs"]
    assert a["epochs"][-1]["validation"]["loss"] < b["epochs"][-1]["validation"]["loss"]
    assert a["test"]["checkpoint_sha256"] == a["status"]["checkpoint_sha256"]
    assert b["test"] is None and repeat["test"] is None
