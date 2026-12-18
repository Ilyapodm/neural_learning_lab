"""Первое обучение на CPU без обращения к тестовой выборке."""

from pathlib import Path

from neural_learning_lab import RunConfig, data, models, training
from neural_learning_lab.config import check_environment
from neural_learning_lab.plots import loss_plot


def main():
    config = RunConfig()
    root = Path("runs")
    check_environment(config, root)
    bundle = data.prepare(config)
    model = models.build(config)
    result = training.fit(model, bundle.train, bundle.validation, config)
    print(f"Параметров: {models.parameter_count(model)}, время: {result.seconds:.3f} с")
    print(result.epochs[-1])
    path = root / "two_moons_loss.png"
    loss_plot(result.epochs).savefig(path, dpi=140)
    print(path)


if __name__ == "__main__":
    main()
