"""Парные опыты с активациями MLP и глубиной CNN. Только train и validation."""

import argparse
import json
from pathlib import Path

import torch

from neural_learning_lab import RunConfig, experiments, storage
from neural_learning_lab.config import MLP, CustomCNN, FashionMNIST


def configurations(factor, seed):
    if factor == "activation":
        return [
            RunConfig(seed=seed, model=MLP(depth=5, activation=name))
            for name in ("relu", "sigmoid")
        ]
    return [
        RunConfig(
            dataset=FashionMNIST(),
            model=CustomCNN(blocks=n),
            seed=seed,
            batch_size=128,
            epochs=3,
        )
        for n in (1, 2)
    ]


def study(root, factor):
    records = []
    for seed in (42, 43, 44):
        pair = configurations(factor, seed)
        if seed % 2:
            pair.reverse()
        ids = []
        for cfg in pair:
            key = experiments.run(cfg, root)
            ids.append(key)
            run = storage.load_run(root, key)
            print(
                factor,
                seed,
                getattr(cfg.model, factor),
                key,
                run.epochs[-1]["validation"],
                flush=True,
            )
            records.append(
                {
                    "run_id": key,
                    "config": cfg.model_dump(exclude_none=True),
                    "split_hash": run.data["split_hash"],
                    "environment": run.environment,
                    "status": run.status,
                    "epochs": run.epochs,
                }
            )
        report = experiments.compare(root, *ids)
        if report["warnings"] or set(report["differences"]) != {
            f"config.model.{factor}"
        }:
            raise RuntimeError(f"Нарушены условия сравнения при seed {seed}.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/.study"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    for factor in ("activation", "blocks"):
        records = study(args.root, factor)
        path = args.output / f"{factor}.json"
        path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
