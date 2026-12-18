"""Локальный интерфейс лаборатории."""

from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from pydantic import ValidationError

from . import experiments, plots, storage
from .config import CNN, MLP, FashionMNIST, RunConfig, TwoMoons, config_errors

STATES = {
    "completed": "Завершён",
    "running": "Выполняется",
    "interrupted": "Прерван",
    "failed": "Ошибка",
    "damaged": "Повреждён",
}
COLORS = ["#086B62", "#B95016", "#3859B0", "#944A95"]


def _form() -> RunConfig | None:
    st.subheader("Новый эксперимент")
    fashion = (
        st.selectbox("Набор данных", ["Two Moons", "Fashion-MNIST"]) == "Fashion-MNIST"
    )
    cnn = fashion and st.selectbox("Модель", ["MLP", "CNN"]) == "CNN"
    if fashion:
        st.caption("10 классов · 28 × 28 · 50 000 обучающих примеров")
    else:
        st.caption("MLP · 2 класса")
    with st.form(f"training_{fashion}_{cnn}", border=False, enter_to_submit=False):
        left, right = st.columns(2)
        epochs = left.number_input("Эпохи", 1, 100, 2 if fashion else 20)
        batch = right.number_input("Размер пакета", 1, 128, 128 if fashion else 64)
        lr = st.number_input(
            "Скорость обучения", value=0.001, step=0.001, format="%.6f"
        )
        optimizer = st.selectbox("Оптимизатор", ["Adam", "SGD"])
        with st.expander("Архитектура и регуляризация"):
            if not cnn:
                depth = st.number_input("Скрытые слои", 1, 5, 2)
                width = st.number_input("Нейронов в слое", 8, 512, 64)
                activation = st.selectbox("Активация", ["ReLU", "Tanh"])
            dropout = st.number_input(
                "Dropout", 0.0, 0.999999, 0.0, step=0.05, format="%.6f"
            )
            decay = st.number_input(
                "Weight decay", 0.0, value=0.0, step=0.0001, format="%.6f"
            )
        with st.expander("Данные и устройство"):
            if not fashion:
                samples = st.number_input("Количество точек", 100, 10000, 2000)
                noise = st.number_input("Шум", 0.0, value=0.2, step=0.05)
                scale = st.checkbox("Стандартизация по train", value=True)
            seed = st.number_input("Seed", 0, 4294967295, 42)
            device = st.selectbox(
                "Устройство", ["CPU", "CUDA"] if torch.cuda.is_available() else ["CPU"]
            )
        if not st.form_submit_button(
            "Запустить обучение", type="primary", width="stretch"
        ):
            return None
    return RunConfig(
        dataset=FashionMNIST()
        if fashion
        else TwoMoons(
            samples=samples,
            noise=noise,
            preprocessing="standardize" if scale else "none",
        ),
        model=CNN()
        if cnn
        else MLP(depth=depth, width=width, activation=activation.lower()),
        epochs=epochs,
        batch_size=batch,
        learning_rate=lr,
        optimizer=optimizer.lower(),
        dropout=dropout,
        weight_decay=decay,
        seed=seed,
        device=device.lower(),
    )


def _chart(title, rows, colors=None):
    st.markdown(f"**{title}**")
    labels = list(dict.fromkeys(k for row in rows for k in row if k != "Эпоха"))
    values = [
        {"Эпоха": row["Эпоха"], "Ряд": key, "Значение": row.get(key)}
        for row in rows
        for key in labels
    ]
    st.vega_lite_chart(
        values,
        {
            "height": 310,
            "mark": {"type": "line", "point": len(rows) <= 25},
            "encoding": {
                "x": {
                    "field": "Эпоха",
                    "type": "quantitative",
                    "axis": {"tickMinStep": 1},
                    "scale": {"zero": False},
                },
                "y": {
                    "field": "Значение",
                    "type": "quantitative",
                    "title": None,
                    "scale": {"zero": False},
                },
                "color": {
                    "field": "Ряд",
                    "type": "nominal",
                    "legend": {"orient": "bottom", "title": None, "columns": 2},
                    "scale": {
                        "domain": labels,
                        "range": colors
                        or (COLORS + ["#886510", "#52718B"])[: len(labels)],
                    },
                },
                "tooltip": [
                    {"field": "Эпоха", "type": "quantitative"},
                    {"field": "Ряд", "type": "nominal"},
                    {"field": "Значение", "type": "quantitative", "format": ".5f"},
                ],
            },
        },
        width="stretch",
    )


def _metrics(series):
    for col, metric, title in zip(
        st.columns(2),
        ("loss", "accuracy"),
        ("Ошибка · loss", "Точность · accuracy"),
        strict=True,
    ):
        rows = {}
        for prefix, history in series.items():
            for entry in history:
                n = entry["epoch"]
                row = rows.setdefault(n, {"Эпоха": n})
                for split, label in (
                    ("train", "Обучение"),
                    ("validation", "Валидация"),
                ):
                    row[prefix + label] = entry[split][metric]
        if rows:
            with col:
                _chart(title, list(rows.values()), COLORS[: 2 * len(series)])


def _gradients(history):
    rows = [
        {"Эпоха": e["epoch"], **((e.get("gradient_l2") or {}).get("layers", {}))}
        for e in history
    ]
    if any(len(row) == 1 for row in rows):
        st.caption("Для части эпох нет данных о градиентах.")
    if any(len(row) > 1 for row in rows):
        _chart("Нормы градиентов · L2", rows)
        rules = {(e.get("gradient_l2") or {}).get("rule") for e in history}
        if rules == {"first_batch_after_backward"}:
            st.caption("Первый пакет каждой эпохи после обратного распространения.")
        else:
            st.caption("Правило измерения · " + ", ".join(sorted(filter(None, rules))))
    else:
        st.caption("Нормы градиентов · нет данных")


def _train(root, config):
    progress = st.progress(0, text="Подготовка данных")
    area = st.empty()
    history = []

    def update(record):
        history.append(record)
        n = record["epoch"]
        progress.progress(
            n / config.epochs,
            text=f"Эпоха {n} из {config.epochs} · точность на валидации {record['validation']['accuracy']:.2%}",
        )
        with area.container():
            _metrics({"": history})
            _gradients(history)

    run_id = experiments.run(config, root, update)
    st.session_state["selection"] = run_id
    st.session_state["compare_mode"] = False
    st.rerun()


def _predictions(root, saved):
    model = storage.load_model(root, saved.run_id)
    if isinstance(saved.config.dataset, FashionMNIST):
        from .data.fashion import examples

        st.markdown("**Предсказания на валидации**")
        try:
            images, labels = examples(saved.data["indices"]["validation"])
        except ValueError as exc:
            st.warning(str(exc))
            return
        with torch.inference_mode():
            predictions = model(images).argmax(1)
        classes = saved.data["classes"]
        for start in range(0, len(images), 4):
            for col, i in zip(
                st.columns(4), range(start, min(start + 4, len(images))), strict=False
            ):
                col.image(images[i, 0].numpy(), width="stretch", clamp=True)
                actual, predicted = classes[labels[i]], classes[predictions[i]]
                col.caption(f"Класс · {actual}")
                col.markdown(
                    f":{'green' if actual == predicted else 'red'}[→ {predicted}]"
                )
        return
    st.markdown("**Граница решений**")
    st.pyplot(plots.decision_boundary(model, saved.config, saved.data))
    st.caption("Фон — прогноз модели. Точки — истинные классы валидационной выборки.")


def _result(root, saved):
    status = saved.status
    config = saved.config
    st.markdown(
        f"**{config.dataset.name.replace('fashion_mnist', 'Fashion-MNIST').replace('two_moons', 'Two Moons')} · {config.model.name.upper()}**"
    )
    st.caption(
        f"{STATES[status['state']]} · {len(saved.epochs)} из {config.epochs} эпох · {config.optimizer.upper()} · шаг {config.learning_rate:g} · seed {config.seed}"
    )
    if status.get("error"):
        st.error(status["error"])
    if saved.epochs:
        last = saved.epochs[-1]["validation"]
        for col, (label, value) in zip(
            st.columns(4),
            [
                ("Точность · валидация", f"{last['accuracy']:.2%}"),
                ("Ошибка · валидация", f"{last['loss']:.4f}"),
                ("Параметры", status.get("parameters", "—")),
                ("Время", f"{status['seconds']:.2f} с"),
            ],
            strict=True,
        ):
            col.metric(label, value, border=True)
        _metrics({"": saved.epochs})
        left, right = st.columns(2)
        with left:
            _gradients(saved.epochs)
        if status["state"] == "completed":
            with right:
                _predictions(root, saved)
    with st.expander("Конфигурация и окружение"):
        st.code(saved.run_id, language=None)
        st.json(config.model_dump())
        st.json(saved.environment)
        if saved.data:
            st.json({k: v for k, v in saved.data.items() if k != "indices"})
    if st.button(
        "Повторить обучение", help="Создать новый запуск с теми же параметрами"
    ):
        st.session_state["repeat_config"] = config
        st.rerun()
    if status["state"] == "completed":
        st.divider()
        st.subheader("Итоговая оценка")
        if saved.test:
            scores = saved.test["metrics"]
            st.success(
                f"Test · точность {scores['accuracy']:.2%} · ошибка {scores['loss']:.4f}"
            )
            st.caption(f"SHA-256 весов · {saved.test['checkpoint_sha256']}")
        else:
            st.caption("Используйте test только после выбора модели по валидации.")
            if st.button("Оценить на test"):
                experiments.evaluate_test(root, saved.run_id)
                st.rerun()


def _comparison(root, a, b):
    report = experiments.compare(root, a, b)
    for message in report["warnings"]:
        st.warning(message)
    rows = []
    for label, item in zip(("A", "B"), report["summary"], strict=True):
        val = item["validation"]
        rows.append(
            {
                "Запуск": label,
                "Статус": STATES[item["state"]],
                "Эпохи": item["epochs"],
                "Параметры": item["parameters"],
                "Время, с": round(item["seconds"], 3),
                "Ошибка (val)": f"{val['loss']:.4f}" if val else "нет данных",
                "Точность (val)": f"{val['accuracy']:.2%}" if val else "нет данных",
                "Точность (test)": f"{item['test']['accuracy']:.2%}"
                if item["test"]
                else "нет данных",
            }
        )
    st.table(rows)
    st.markdown("**Различия условий**")
    if report["differences"]:
        st.table(
            [
                {
                    "Параметр": key,
                    "A": str(x) if x is not None else "нет данных",
                    "B": str(y) if y is not None else "нет данных",
                }
                for key, (x, y) in report["differences"].items()
            ]
        )
    else:
        st.caption("Условия совпадают.")
    _metrics(dict(zip(("A · ", "B · "), report["series"], strict=True)))
    for col, label, key in zip(st.columns(2), ("A", "B"), (a, b), strict=True):
        with col:
            saved = storage.load_run(root, key)
            st.subheader(f"{label} · {saved.config.model.name.upper()} · {key[:8]}")
            _gradients(saved.epochs)
            if saved.status["state"] == "completed":
                _predictions(root, saved)


def _history(root):
    entries = storage.list_runs(root)
    labels = {}
    for entry in entries:
        key = entry["run_id"]
        if entry["state"] == "damaged":
            st.warning(entry["error"])
            continue
        date = datetime.fromisoformat(entry["started_at"]).astimezone()
        labels[key] = f"{date:%d.%m.%Y %H:%M:%S} · {key[:8]} · {STATES[entry['state']]}"
    if not labels:
        st.info(
            "История пуста. Настройте эксперимент в боковой панели и нажмите «Запустить обучение»."
        )
        return
    comparing = st.toggle(
        "Сравнить два запуска", key="compare_mode", disabled=len(labels) < 2
    )
    if st.session_state.get("selection") not in labels:
        st.session_state["selection"] = next(iter(labels))
    left, right = st.columns(2) if comparing else (st, None)
    first = left.selectbox(
        "Запуск A" if comparing else "История запусков",
        list(labels),
        format_func=labels.get,
        key="selection",
    )
    if comparing and len(labels) > 1:
        second = right.selectbox(
            "Запуск B", [k for k in labels if k != first], format_func=labels.get
        )
        _comparison(root, first, second)
    else:
        _result(root, storage.load_run(root, first))


def app(root: Path):
    st.set_page_config(
        page_title="Neural Learning Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("Neural Learning Lab")
    try:
        with st.sidebar:
            config = _form()
        config = st.session_state.pop("repeat_config", None) or config
        if config is not None:
            _train(root, config)
        _history(root)
    except ValidationError as exc:
        for message in config_errors(exc):
            st.error(message)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        st.error(f"Не удалось выполнить действие. {exc}")
