"""Графики без зависимости от пользовательского интерфейса."""

from matplotlib.colors import ListedColormap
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


def decision_boundary(model, config, metadata: dict) -> Figure:
    """Граница в исходных координатах. Показываем только validation."""
    import numpy as np
    import torch

    from .data import generate

    x, y = generate(config.dataset, config.seed)
    indices = metadata["indices"]["validation"]
    x, y = x[indices], y[indices]
    margin = np.ptp(x, axis=0) * 0.1
    axes = np.linspace(x.min(axis=0) - margin, x.max(axis=0) + margin, 150)
    xx, yy = np.meshgrid(*axes.T)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    transform = metadata["preprocessing"]
    if transform["name"] == "standardize":
        points = (points - transform["mean"]) / transform["scale"]
    model.eval()
    with torch.inference_mode():
        scores = []
        for batch in torch.as_tensor(points, dtype=torch.float32).split(128):
            logits = model(batch)
            scores.append(logits.argmax(dim=1))
    z = torch.cat(scores).numpy().reshape(xx.shape)
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    ax = fig.subplots()
    colors = ["#215fb9", "#be5014", "#008361", "#823bb2", "#ac2b60", "#807113"][
        : len(metadata["classes"])
    ]
    ax.pcolormesh(
        xx,
        yy,
        z,
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=len(colors) - 1,
        alpha=0.16,
        shading="nearest",
    )
    for label, color in enumerate(colors):
        mask = z == label
        if mask.any() and not mask.all():
            ax.contour(xx, yy, mask, levels=[0.5], colors="#203849", linewidths=1)
        points = x[y == label]
        ax.scatter(
            *points.T,
            s=16,
            c=color,
            edgecolors="white",
            linewidths=0.4,
            label=f"Класс {label}",
        )
    ax.legend(ncol=2, fontsize=8)
    ax.set(xlabel="Признак 1", ylabel="Признак 2")
    return fig


def confusion_matrix(counts, classes) -> Figure:
    n = len(classes)
    fig = Figure(figsize=(6, 5.5 if n > 6 else 4), layout="constrained")
    ax = fig.subplots()
    peak = max(int(counts.max()), 1)
    ax.imshow(counts, cmap="BuGn", vmin=0, vmax=peak)
    ax.set_xticks(
        range(n),
        classes,
        rotation=40 if n > 6 else 0,
        ha="right" if n > 6 else "center",
    )
    ax.set_yticks(range(n), classes)
    ax.set(xlabel="Прогноз", ylabel="Истинный класс")
    ax.tick_params(length=0, labelsize=9)
    for i in range(n):
        for j in range(n):
            value = int(counts[i, j])
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                fontsize=9,
                color="white"
                if value > 0.55 * peak
                else "#963520"
                if value and i != j
                else "#334851",
                fontweight="bold" if value else "normal",
            )
    return fig
