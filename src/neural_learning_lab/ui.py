"""Локальный интерфейс лаборатории."""

from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from pydantic import ValidationError

from . import experiments, models, plots, storage
from .comparison import (
    ACTIVATIONS,
    DATASETS,
    MODELS,
    OPTIMIZERS,
    POOLING,
    STATES,
    grouped_differences,
    summary_rows,
)
from .config import (
    DATASET_TYPES,
    MLP,
    Blobs,
    CustomCNN,
    Images,
    RunConfig,
    TwoCircles,
    config_errors,
)

COLORS = ["#086B62", "#B95016", "#3859B0", "#944A95"]


def _load_settings(config):
    # Меняем ключи формы, чтобы сбросить и ещё не отправленные правки.
    st.session_state["preset"] = config
    st.session_state["form_version"] = st.session_state.get("form_version", 0) + 1


def _choice(label, options, current, **kwargs):
    values = list(options.values())
    selected = st.selectbox(label, values, index=list(options).index(current), **kwargs)
    return list(options)[values.index(selected)]


def _reset_architecture(key):
    # Обновляем ключи только у полей раздела, сохраняя остальные правки формы.
    st.session_state[key] = st.session_state.get(key, 0) + 1


def _custom_cnn(preset, prefix):
    spec = preset if isinstance(preset, CustomCNN) else models.FIXED_CNN
    blocks = st.number_input(
        "Свёрточные блоки", 1, 3, spec.blocks, key=prefix + "blocks"
    )
    widths = [8, 16, 32, 64]
    channels = st.selectbox(
        "Начальные каналы",
        widths,
        index=widths.index(spec.channels),
        key=prefix + "channels",
        help="Каждый следующий блок удваивает число каналов.",
    )
    kernel = st.selectbox(
        "Размер ядра", [3, 5], index=[3, 5].index(spec.kernel), key=prefix + "kernel"
    )
    activation = _choice(
        "Активация",
        {k: ACTIVATIONS[k] for k in ("relu", "tanh", "gelu")},
        spec.activation,
        key=prefix + "activation",
    )
    pooling = _choice("Пулинг", POOLING, spec.pooling, key=prefix + "pooling")
    batch_norm = st.checkbox(
        "Batch Normalization", value=spec.batch_norm, key=prefix + "batch_norm"
    )
    return CustomCNN(
        blocks=blocks,
        channels=channels,
        kernel=kernel,
        activation=activation,
        pooling=pooling,
        batch_norm=batch_norm,
    )


@st.dialog("Архитектура модели", width="large")
def _preview(config: RunConfig):
    layers = models.preview(config)
    total = sum(layer.parameters for layer in layers)

    def shape(dims):
        return " × ".join(map(str, dims))

    st.markdown(f"**{DATASETS[config.dataset.name]} · {MODELS[config.model.name]}**")
    st.metric("Обучаемые параметры", f"{total:,}".replace(",", " "))
    st.caption(
        "Формы приведены для одного примера. Для изображений указаны каналы, высота и ширина."
    )
    nodes = [("Вход", config.input_shape)] + [
        (layer.name, layer.shape) for layer in layers
    ]
    cards = "".join(
        f'<div style="display:flex;align-items:center;gap:6px">{"→" if i else ""}'
        f'<div style="border:1px solid #699c97;border-radius:8px;padding:6px 10px;text-align:center;'
        f'background:{"#15968220" if i in (0, len(nodes) - 1) else "#8888880d"}">'
        f"<strong>{name}</strong><br>{shape(dims)}</div></div>"
        for i, (name, dims) in enumerate(nodes)
    )
    st.html(
        f'<div style="display:flex;flex-wrap:wrap;gap:8px;font-size:14px">{cards}</div>'
    )
    rows = [
        {
            "Слой": f"{i}. {layer.name}",
            "Форма выхода": shape(layer.shape),
            "Параметры": layer.parameters,
        }
        for i, layer in enumerate(layers, 1)
    ]
    rows.append({"Слой": "Итого", "Форма выхода": "", "Параметры": total})
    st.table(rows)


def _form() -> RunConfig | None:
    st.subheader("Новый эксперимент")
    version = st.session_state.get("form_version", 0)
    preset = st.session_state.get("preset", RunConfig())
    name = _choice(
        "Набор данных", DATASETS, preset.dataset.name, key=f"dataset_{version}"
    )
    dataset = DATASET_TYPES[name]()
    image_data = isinstance(dataset, Images)
    if name != preset.dataset.name:
        preset = RunConfig(
            dataset=dataset,
            epochs=2 if image_data else 20,
            batch_size=128 if image_data else 64,
        )
    model_options = list(dict.fromkeys(MODELS.values()))
    model_name = (
        st.selectbox(
            "Модель",
            model_options,
            index=model_options.index(MODELS[preset.model.name]),
            key=f"model_{version}_{name}",
        )
        if image_data
        else "MLP"
    )
    reset_key = f"architecture_{model_name}_{version}_{name}"
    revision = st.session_state.get(reset_key, 0)
    prefix = f"{reset_key}_{revision}_"
    architecture = RunConfig() if revision else preset
    if image_data:
        st.caption(
            "10 классов · RGB 32 × 32 · 45 000 обучающих примеров"
            if name == "cifar10"
            else "10 классов · 28 × 28 · 50 000 обучающих примеров"
        )
        with st.expander("Как подготовить данные"):
            st.caption("Один раз выполните команду из корня проекта с доступом к сети.")
            st.code(
                f"uv run --locked python -m neural_learning_lab.data.images {name}",
                language="bash",
                wrap_lines=True,
            )
    else:
        st.caption("MLP · 3–6 классов" if name == "blobs" else "MLP · 2 класса")
    optimizer = _choice(
        "Оптимизатор", OPTIMIZERS, preset.optimizer, key=f"optimizer_{version}_{name}"
    )
    spec = architecture.model if isinstance(architecture.model, MLP) else MLP()
    devices = ["CPU", "CUDA"] if torch.cuda.is_available() else ["CPU"]
    if preset.device.upper() not in devices:
        st.warning("CUDA недоступна. Для нового запуска выбран CPU.")
    with st.form(
        f"training_{version}_{name}_{model_name}", border=False, enter_to_submit=False
    ):
        left, right = st.columns(2)
        epochs = left.number_input("Эпохи", 1, 100, preset.epochs)
        batch = right.number_input("Размер пакета", 1, 128, preset.batch_size)
        lr = st.number_input(
            "Скорость обучения", value=preset.learning_rate, step=0.001, format="%.6f"
        )
        momentum = None
        if optimizer == "sgd_momentum":
            momentum = st.number_input(
                "Коэффициент Momentum",
                value=preset.momentum or 0.9,
                step=0.05,
                format="%.4f",
            )
        with st.expander("Архитектура и регуляризация"):
            if model_name == "CNN":
                model = _custom_cnn(architecture.model, prefix)
            else:
                depth = st.number_input(
                    "Скрытые слои", 1, 5, spec.depth, key=prefix + "depth"
                )
                width = st.number_input(
                    "Нейронов в слое", 8, 512, spec.width, key=prefix + "width"
                )
                activation = _choice(
                    "Активация", ACTIVATIONS, spec.activation, key=prefix + "activation"
                )
                model = MLP(depth=depth, width=width, activation=activation)
            dropout = st.number_input(
                "Dropout",
                0.0,
                value=architecture.dropout,
                step=0.05,
                format="%.6f",
                key=prefix + "dropout",
            )
            decay = st.number_input(
                "Weight decay",
                0.0,
                value=architecture.weight_decay,
                step=0.0001,
                format="%.6f",
                key=prefix + "weight_decay",
            )
            st.form_submit_button(
                "Сбросить к стандартной архитектуре",
                on_click=_reset_architecture,
                args=(reset_key,),
                width="stretch",
                help="Восстановить стандартные слои и обнулить Dropout и Weight decay. Остальные настройки сохранятся.",
            )
        with st.expander("Данные и устройство"):
            options = {}
            if not image_data:
                samples = st.number_input(
                    "Количество точек", 100, 10000, preset.dataset.samples
                )
                noise = st.number_input(
                    "Шум", 0.0, value=preset.dataset.noise, step=0.05
                )
                if isinstance(dataset, Blobs):
                    options["centers"] = st.number_input(
                        "Количество классов", 3, 6, preset.dataset.centers
                    )
                if isinstance(dataset, TwoCircles):
                    options["factor"] = st.number_input(
                        "Отношение радиусов", value=preset.dataset.factor, step=0.05
                    )
                scale = st.checkbox(
                    "Стандартизация по train",
                    value=preset.dataset.preprocessing == "standardize",
                )
            seed = st.number_input("Seed", 0, 4294967295, preset.seed)
            device = st.selectbox(
                "Устройство",
                devices,
                index=int(preset.device == "cuda" and len(devices) > 1),
            )
        preview = st.form_submit_button("Показать архитектуру", width="stretch")
        if (
            not st.form_submit_button(
                "Запустить обучение", type="primary", width="stretch"
            )
            and not preview
        ):
            return None
    config = RunConfig(
        dataset=dataset
        if image_data
        else DATASET_TYPES[name](
            **options,
            samples=samples,
            noise=noise,
            preprocessing="standardize" if scale else "none",
        ),
        model=model,
        epochs=epochs,
        batch_size=batch,
        learning_rate=lr,
        optimizer=optimizer,
        momentum=momentum,
        dropout=dropout,
        weight_decay=decay,
        seed=seed,
        device=device.lower(),
    )
    if preview:
        _preview(config)
        return None
    return config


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
    st.session_state["filter_data"] = "Все наборы"
    st.session_state["filter_model"] = "Все модели"
    st.session_state["selection"] = run_id
    st.session_state["compare_mode"] = False
    st.rerun()


def _predictions(root, saved):
    model = storage.load_model(root, saved.run_id)
    if isinstance(saved.config.dataset, Images):
        from .data.images import examples

        st.markdown("**Предсказания на валидации**")
        try:
            images, labels = examples(
                saved.config.dataset.name, saved.data["indices"]["validation"]
            )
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
                image = (
                    images[i, 0] if images.shape[1] == 1 else images[i].permute(1, 2, 0)
                )
                col.image(image.numpy(), width="stretch", clamp=True)
                actual, predicted = classes[labels[i]], classes[predictions[i]]
                col.caption(f"Класс · {actual}")
                col.markdown(
                    f":{'green' if actual == predicted else 'red'}[→ {predicted}]"
                )
        return
    st.markdown("**Граница решений**")
    st.pyplot(plots.decision_boundary(model, saved.config, saved.data))
    st.caption("Фон — прогноз модели. Точки — истинные классы валидационной выборки.")


def _manage(root, saved):
    key = saved.run_id
    if saved.annotation_error:
        st.warning(saved.annotation_error)
    if saved.annotation.note:
        st.text(saved.annotation.note)
    left, right = st.columns(2)
    left.button(
        "Загрузить настройки",
        on_click=_load_settings,
        args=(saved.config,),
        help="Заполнить форму слева без обучения",
        width="stretch",
    )
    if right.button(
        "Повторить обучение",
        help="Сразу обучить заново с теми же параметрами",
        width="stretch",
    ):
        st.session_state["repeat_config"] = saved.config
        st.rerun()
    if saved.status["state"] == "running":
        return
    with st.expander("Название, заметка и удаление"):
        with st.form(f"edit_{key}", border=False):
            title = st.text_input(
                "Название эксперимента", saved.annotation.title, max_chars=100
            )
            note = st.text_area("Заметка", saved.annotation.note, max_chars=2000)
            if st.form_submit_button("Сохранить изменения"):
                storage.annotate(root, key, title, note)
                st.rerun()
        if st.checkbox(
            f"Подтверждаю удаление запуска {key[:8]} из истории", key=f"confirm_{key}"
        ):
            st.caption(
                "Папка со всеми результатами и весами переместится в runs/.trash/."
            )
            if st.button("Удалить запуск", key=f"delete_{key}"):
                storage.trash_run(root, key)
                st.rerun()


def _result(root, saved):
    status = saved.status
    config = saved.config
    st.markdown(f"**{DATASETS[config.dataset.name]} · {MODELS[config.model.name]}**")
    _manage(root, saved)
    st.caption(
        f"{STATES[status['state']]} · {len(saved.epochs)} из {config.epochs} эпох · {OPTIMIZERS[config.optimizer]} · шаг {config.learning_rate:g} · seed {config.seed}"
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
        st.json(config.model_dump(exclude_none=True))
        st.json(saved.environment)
        if saved.data:
            st.json({k: v for k, v in saved.data.items() if k != "indices"})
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
    st.table(
        summary_rows(report["summary"], comparable=not report["warnings"]),
        hide_index=True,
    )
    st.caption(
        "Разница — B минус A. Изменение точности дано в процентных пунктах. В скобках — изменение относительно A. Прочерк означает отсутствие данных."
    )
    st.subheader("Различия условий")
    if report["differences"]:
        groups = list(grouped_differences(report["differences"]))
        if not groups:
            st.caption("Различаются только технические сведения.")
        for group, rows in groups:
            st.markdown(f"**{group}**")
            st.table(rows, hide_index=True)
        with st.expander("Технические подробности"):
            st.json(report["differences"])
    else:
        st.caption("Условия совпадают.")
    _metrics(dict(zip(("A · ", "B · "), report["series"], strict=True)))
    for col, label, key in zip(st.columns(2), ("A", "B"), (a, b), strict=True):
        with col:
            saved = storage.load_run(root, key)
            st.subheader(f"{label} · {MODELS[saved.config.model.name]} · {key[:8]}")
            _gradients(saved.epochs)
            if saved.status["state"] == "completed":
                _predictions(root, saved)


def _swap_runs():
    state = st.session_state
    state["selection"], state["second"] = state["second"], state["selection"]


def _history(root):
    entries = storage.list_runs(root)
    valid = []
    for entry in entries:
        if entry["state"] == "damaged":
            st.warning(entry["error"])
        else:
            valid.append(entry)
    if not valid:
        st.info(
            "История пуста. Настройте эксперимент в боковой панели и нажмите «Запустить обучение»."
        )
        return
    left, right = st.columns(2)
    dataset = left.selectbox(
        "Фильтр по данным",
        ["Все наборы", *DATASETS.values()],
        key="filter_data",
        label_visibility="collapsed",
    )
    model = right.selectbox(
        "Фильтр по модели",
        ["Все модели", *dict.fromkeys(MODELS.values())],
        key="filter_model",
        label_visibility="collapsed",
    )
    labels = {}
    for entry in valid:
        data_name = DATASETS[entry["dataset"]]
        model_name = MODELS[entry["model"]]
        if dataset not in ("Все наборы", data_name) or model not in (
            "Все модели",
            model_name,
        ):
            continue
        key = entry["run_id"]
        date = datetime.fromisoformat(entry["started_at"]).astimezone()
        title = " · ".join(filter(None, (entry["title"], data_name, model_name)))
        score = entry["accuracy"]
        info = (
            f"{score:.2%}"
            if score is not None and entry["state"] == "completed"
            else STATES[entry["state"]]
        )
        labels[key] = f"{title} · {info} · {date:%d.%m.%Y %H:%M} · {key[:8]}"
    if not labels:
        st.info(
            "Для выбранных фильтров нет запусков. Измените набор данных или модель."
        )
        return
    if len(labels) < 2:
        st.session_state["compare_mode"] = False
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
        options = [k for k in labels if k != first]
        if st.session_state.get("second") not in options:
            st.session_state["second"] = options[0]
        second = right.selectbox(
            "Запуск B", options, format_func=labels.get, key="second"
        )
        st.button("Поменять A и B местами", on_click=_swap_runs)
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
