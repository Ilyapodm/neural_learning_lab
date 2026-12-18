"""Построение графиков двух парных исследований из журналов без переобучения."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def plot(directory, factor):
    records = json.loads((directory / f"{factor}.json").read_text(encoding="utf-8"))
    activation = factor == "activation"
    variants = (
        {"relu": "ReLU", "sigmoid": "Sigmoid"}
        if activation
        else {1: "1 блок", 2: "2 блока"}
    )
    fig = Figure(figsize=(10, 6), layout="constrained")
    loss, accuracy, first, last = fig.subplots(2, 2).flat
    loss.set_title("Кросс-энтропия на валидации")
    accuracy.set_title("Точность на валидации, %")
    if activation:
        for ax, layer in [(first, 1), (last, 5)]:
            ax.set_title(f"L2-норма градиента · скрытый слой {layer}")
            ax.set_yscale("log")
    else:
        first.set_title("Обучаемые параметры")
        last.set_title("Время обучения, с")
    for i, (value, label) in enumerate(variants.items()):
        color = ["#11685F", "#AE4818"][i]
        runs = sorted(
            [r for r in records if r["config"]["model"][factor] == value],
            key=lambda r: r["config"]["seed"],
        )

        def curve(ax, series, color=color, label=label):
            xs = np.arange(1, len(series[0]) + 1)
            ax.fill_between(
                xs, np.min(series, 0), np.max(series, 0), color=color, alpha=0.13
            )
            ax.plot(xs, np.mean(series, 0), label=label, color=color, marker="o", ms=3)
            ax.set(xticks=[1, 5, 10, 15, 20] if activation else xs, xlabel="Эпоха")

        for ax, key, scale in [(loss, "loss", 1), (accuracy, "accuracy", 100)]:
            curve(
                ax, [[e["validation"][key] * scale for e in r["epochs"]] for r in runs]
            )
        if activation:
            for ax, key in [(first, "hidden_0"), (last, "hidden_4")]:
                curve(
                    ax,
                    [
                        [e["gradient_l2"]["layers"][key] for e in r["epochs"]]
                        for r in runs
                    ],
                )
        else:
            for ax, key in [(first, "parameters"), (last, "seconds")]:
                vals = [r["status"][key] for r in runs]
                bars = ax.bar(i, np.mean(vals), color=color, width=0.54)
                ax.bar_label(
                    bars, fmt="%.2f" if key == "seconds" else "%.0f", padding=4
                )
                ax.set_xticks([0, 1], list(variants.values()))
                ax.margins(y=0.2)
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.lines:
            ax.legend(fontsize=9, frameon=False)
    fig.savefig(directory / f"{factor}.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/.study"))
    args = parser.parse_args()
    for factor in ("activation", "blocks"):
        plot(args.directory, factor)
