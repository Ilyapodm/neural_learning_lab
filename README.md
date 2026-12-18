# Neural Learning Lab

Локальная лаборатория для воспроизводимых экспериментов с нейросетями.
Сейчас готовы окружение и проверка конфигураций. Обучение и интерфейс запланированы
на следующих этапах [плана MVP](Agents.md).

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
