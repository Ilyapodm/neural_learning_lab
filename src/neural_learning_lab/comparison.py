"""Представление сравнения в русскоязычной таблице Streamlit."""

STATES = {
    "completed": "Завершён",
    "failed": "Ошибка",
    "running": "Выполняется",
    "interrupted": "Прерван",
    "damaged": "Повреждён",
}
DATASETS = {
    "two_moons": "Two Moons",
    "two_circles": "Two Circles",
    "blobs": "Blobs",
    "fashion_mnist": "Fashion-MNIST",
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
}
OPTIMIZERS = {
    "adam": "Adam",
    "sgd": "SGD",
    "adamw": "AdamW",
    "sgd_momentum": "SGD с Momentum",
}
ACTIVATIONS = {
    "relu": "ReLU",
    "tanh": "Tanh",
    "sigmoid": "Sigmoid",
    "gelu": "GELU",
    "leaky_relu": "LeakyReLU",
}
MODELS = {"mlp": "MLP", "cnn_v1": "CNN", "cnn_v2": "CNN"}
POOLING = {"max": "MaxPool", "avg": "AvgPool"}
VALUES = {
    **POOLING,
    **DATASETS,
    **MODELS,
    **OPTIMIZERS,
    **ACTIVATIONS,
    "cpu": "CPU",
    "cuda": "CUDA",
    "standardize": "Стандартизация по train",
    "none": "Без преобразования",
    "scale_0_1": "Масштабирование от 0 до 1",
    "first_batch_after_backward": "Первый пакет после обратного распространения",
}
GROUPS = {
    "Данные и предобработка": {
        "config.dataset.name": "Набор данных",
        "config.dataset.samples": "Количество точек",
        "config.dataset.noise": "Шум",
        "config.dataset.centers": "Количество классов",
        "config.dataset.factor": "Отношение радиусов",
        "config.dataset.preprocessing": "Предобработка",
    },
    "Архитектура модели": {
        "config.model.name": "Модель",
        "config.model.blocks": "Свёрточные блоки",
        "config.model.channels": "Начальные каналы",
        "config.model.kernel": "Размер ядра",
        "config.model.pooling": "Пулинг",
        "config.model.batch_norm": "Batch Normalization",
        "config.model.depth": "Скрытые слои",
        "config.model.width": "Нейронов в слое",
        "config.model.activation": "Активация",
        "config.dropout": "Dropout",
    },
    "Параметры обучения": {
        "config.optimizer": "Оптимизатор",
        "config.momentum": "Коэффициент Momentum",
        "config.learning_rate": "Скорость обучения",
        "config.batch_size": "Размер пакета",
        "config.epochs": "Эпохи",
        "config.patience": "Досрочная остановка · patience",
        "config.seed": "Seed",
        "config.weight_decay": "Weight decay",
        "gradient_rules": "Измерение градиентов",
    },
    "Вычислительное окружение": {
        "config.device": "Устройство",
        "environment.os": "Операционная система",
        "environment.machine": "Архитектура процессора",
        "environment.threads": "Потоки CPU",
        "environment.deterministic": "Детерминированные алгоритмы",
        "environment.app": "Версия приложения",
        "environment.python": "Python",
        "environment.torch": "PyTorch",
        "environment.torchvision": "torchvision",
        "environment.numpy": "NumPy",
        "environment.sklearn": "scikit-learn",
    },
}


def _label(value):
    if isinstance(value, list):
        return ", ".join(_label(v) for v in value)
    if isinstance(value, bool):
        return "Да" if value else "Нет"
    if isinstance(value, float):
        return str(value).replace(".", ",")
    return VALUES.get(value, str(value))


def grouped_differences(differences):
    for group, fields in GROUPS.items():
        rows = []
        for field, label in fields.items():
            if field not in differences:
                continue
            missing = (
                "Не применяется"
                if field.startswith(("config.model.", "config.dataset."))
                or field == "config.momentum"
                else "Нет данных"
            )
            if field == "config.patience":
                missing = "Выключена"
            a, b = [missing if v is None else _label(v) for v in differences[field]]
            if field == "config.model.name" and a == b:
                continue
            rows.append({"Параметр": label, "A": a, "B": b})
        if rows:
            yield group, rows


def _number(value, precision, signed=False):
    if value is None:
        return "—"
    sign = "+" if signed and value > 0 else ""
    text = f"{value:,.{precision}f}"
    if value and float(text.replace(",", "")) == 0:
        text = f"{value:.3g}"
    return sign + text.replace(",", " ").replace(".", ",").replace("-", "−")


def summary_rows(summary, *, comparable=True):
    a, b = summary
    rows = [
        {
            "Показатель": "Статус",
            "A": STATES[a["state"]],
            "B": STATES[b["state"]],
            "Разница (B − A)": "—",
        }
    ]
    comparable = comparable and a["state"] == b["state"] == "completed"

    def add(label, x, y, precision, direction=0, unit="", relative=False):
        def format_value(v):
            return _number(v, precision) + unit if v is not None else "—"

        difference = "—"
        if x is not None and y is not None:
            delta = round(y - x, 12)
            difference = _number(delta, precision, True) + (
                " п.п." if unit == "%" else unit
            )
            if relative and x:
                difference += f" ({_number(100 * delta / x, 1, True)}%)"
            if delta == 0:
                difference = f":gray[{difference}]"
            elif direction and comparable:
                color = "green" if direction * delta > 0 else "red"
                difference = f":{color}[{difference}]"
        rows.append(
            {
                "Показатель": label,
                "A": format_value(x),
                "B": format_value(y),
                "Разница (B − A)": difference,
            }
        )

    for split, title in (
        ("validation", "валидация"),
        ("train", "обучение"),
        ("test", "тест"),
    ):
        x, y = a[split], b[split]
        add(
            f"Точность · {title}",
            x and 100 * x["accuracy"],
            y and 100 * y["accuracy"],
            2,
            1,
            "%",
        )
        add(f"Ошибка · {title}", x and x["loss"], y and y["loss"], 4, -1)
    add("Время обучения", a["seconds"], b["seconds"], 3, -1, " с", True)
    add("Обучаемые параметры", a["parameters"], b["parameters"], 0, relative=True)
    add("Завершено эпох", a["epochs"], b["epochs"], 0)
    add("Эпоха для оценки", a.get("selected_epoch"), b.get("selected_epoch"), 0)
    return rows
