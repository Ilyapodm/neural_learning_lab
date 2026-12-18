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


def decision_boundary(model, config, metadata: dict) -> Figure:
    """Граница в исходных координатах. Показываем только validation."""
    import numpy as np
    import torch
    from sklearn.datasets import make_moons

    x, y = make_moons(
        n_samples=config.dataset.samples,
        noise=config.dataset.noise,
        random_state=config.seed,
    )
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
            scores.append(logits[:, 1] - logits[:, 0])
        z = torch.cat(scores).numpy().reshape(xx.shape)
    fig = Figure(figsize=(6, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.contourf(xx, yy, z >= 0, levels=[-0.5, 0.5, 1.5], colors=["#d9e9ff", "#ffe7d4"])
    if z.min() < 0 < z.max():
        ax.contour(xx, yy, z, levels=[0], colors="#203849", linewidths=1.5)
    for label, color in enumerate(["#215fb9", "#be5014"]):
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
