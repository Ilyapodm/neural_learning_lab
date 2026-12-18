"""Первое обучение на CPU без обращения к тестовой выборке."""

from pathlib import Path

from neural_learning_lab import RunConfig, experiments, storage
from neural_learning_lab.plots import loss_plot


def main():
    config = RunConfig()
    root = Path("runs")
    run_id = experiments.run(config, root)
    saved = storage.load_run(root, run_id)
    print(f"Запуск: {run_id}")
    print(
        f"Параметров: {saved.status['parameters']}, время: {saved.status['seconds']:.3f} с"
    )
    print(saved.epochs[-1])
    path = root / run_id / "loss.png"
    loss_plot(saved.epochs).savefig(path, dpi=140)
    print(path)


if __name__ == "__main__":
    main()
