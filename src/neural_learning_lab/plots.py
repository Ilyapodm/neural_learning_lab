"""Графики без зависимости от пользовательского интерфейса."""

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def loss_plot(history: list[dict]) -> Figure:
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    ax = figure.subplots()
    for key, label, color in [
        ("train", "Обучение", "#1261a0"),
        ("validation", "Валидация", "#bc4d17"),
    ]:
        ax.plot(
            [r["epoch"] for r in history],
            [r[key]["loss"] for r in history],
            label=label,
            color=color,
            marker="o",
            markersize=4,
        )
    ax.set(
        xlabel="Эпоха", ylabel="Кросс-энтропия", title="Ошибка классификации по эпохам"
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    ax.legend()
    return figure
