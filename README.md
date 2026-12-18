# Neural Learning Lab

Локальная лаборатория для воспроизводимых экспериментов с нейросетями.
Сейчас можно обучить MLP на Two Moons из Python. История запусков и интерфейс
появятся на следующих этапах [плана MVP](Agents.md).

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
`runs/two_moons_loss.png`. Повторный запуск заменяет этот график.
Оценка на test не выполняется.
