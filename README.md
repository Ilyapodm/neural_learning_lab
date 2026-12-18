# Neural Learning Lab

Локальная лаборатория для воспроизводимых экспериментов с нейросетями.
В браузере и из Python можно обучать MLP на Two Moons, восстанавливать модели
и сравнивать эксперименты. [План реализации MVP](Agents.md).

## Запуск лаборатории

Из корня проекта с установленным uv выполните

```sh
uv sync --locked
uv run --locked streamlit run main.py
```

Откройте [локальное приложение](http://127.0.0.1:8501) или адрес из терминала.
Интерфейс доступен только на этом компьютере. Для остановки нажмите Ctrl+C.

1. В боковой панели оставьте настройки по умолчанию и нажмите «Запустить обучение».
   После каждой эпохи обновляются графики. После завершения появится граница
   решений. Цвет фона показывает прогноз, точки — реальные классы validation.
2. Измените только скорость обучения с 0.001 на 0.01 и запустите ещё раз.
   Включите «Сравнить два запуска». Выберите оба ID и проверьте таблицу
   различий, графики и итоговые метрики. Сравнивайте модели по validation.
3. Перезапустите приложение и выберите запуск в истории. Графики и модель
   восстановятся из `runs/`. Панель слева задаёт параметры нового запуска.
   Кнопка «Повторить обучение» берёт параметры из выбранной записи.
4. Для выбранной по validation модели нажмите «Оценить на test».
   В каталоге запуска появится `test.json` с метриками и SHA-256 весов.

## Проверка окружения

Из корня репозитория с установленным uv (проверено с 0.9.18) выполните команды ниже.
Первая установка требует доступа к сети. Версия Python 3.13.11 задана в `.python-version`.

```sh
uv sync --locked
uv run --locked python -c "from neural_learning_lab import RunConfig; print(RunConfig().model_dump_json(indent=2))"
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

В выводе появится конфигурация MLP для Two Moons на CPU. Тесты проверяют
зависимости и настройки без загрузки Fashion-MNIST.
Подробнее о [границах модулей и формате данных](docs/architecture.md).


## Первый эксперимент на CPU

После установки выполните из корня проекта

```sh
uv run --locked python examples/two_moons.py
```

Пример создаёт 2 000 точек Two Moons с шумом 0.2 и seed 42. MLP с двумя
скрытыми слоями по 64 нейрона обучается 20 эпох с Adam и шагом 0.001.
В терминале появятся число параметров, время обучения, метрики и нормы
градиентов последней эпохи. Обе кривые loss сохраняются в
`runs/<run_id>/loss.png`. Каждый повтор создаёт новый каталог.
Оценка на test не выполняется.

## История и сравнение из Python

Запустите пример выше хотя бы один раз. Затем в `uv run --locked python`
можно открыть последний успешный запуск и сравнить его с новым.

```python
from pathlib import Path
from neural_learning_lab import RunConfig, experiments, storage

root = Path("runs")
first = next(
    item["run_id"] for item in storage.list_runs(root) if item["state"] == "completed"
)
saved = storage.load_run(root, first)
model = storage.load_model(root, first)  # CPU, eval(), без обучения
settings = saved.config.model_dump()
settings["learning_rate"] = 0.01
second = experiments.run(RunConfig.model_validate(settings), root)
report = experiments.compare(root, first, second)
print(report["summary"], report["differences"], report["warnings"])
```

Чтобы повторить исходный запуск, вызовите `experiments.run(saved.config, root)`.
Выбирайте модель по validation. Только после выбора вызовите
`experiments.evaluate_test(root, выбранный_id)`, передав строку с ID.
Для переноса закройте обучение и скопируйте весь каталог запуска с его
исходным именем в другую папку `runs/`. Локальная история исключена из Git.
