"""Повтор контролируемого опыта на Two Moons. Test по умолчанию не используется."""

import argparse
import json
from pathlib import Path

import torch

from neural_learning_lab import RunConfig, experiments, storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    ids = []
    for name in ("a", "b"):
        path = Path(__file__).resolve().parents[1] / "docs" / "study" / f"{name}.json"
        config = RunConfig.model_validate_json(path.read_text(encoding="utf-8"))
        ids.append(experiments.run(config, args.root))
    report = experiments.compare(args.root, *ids)
    if set(report["differences"]) != {"config.learning_rate"} or report["warnings"]:
        raise RuntimeError("Проверьте условия сравнения.")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    selected = min(report["summary"], key=lambda row: row["validation"]["loss"])
    print("Минимальный validation loss на последней эпохе:", selected["run_id"])
    original = storage.load_run(args.root, ids[0])
    repeat = storage.load_run(args.root, experiments.run(original.config, args.root))
    delta = max(
        abs(a[split][metric] - b[split][metric])
        for a, b in zip(original.epochs, repeat.epochs, strict=True)
        for split in ("train", "validation")
        for metric in ("loss", "accuracy")
    )
    print("Повтор A:", repeat.run_id, "Максимальное расхождение:", delta)
    if delta > 1e-5 or original.data != repeat.data:
        raise RuntimeError("Нарушена повторяемость на CPU.")


if __name__ == "__main__":
    main()
