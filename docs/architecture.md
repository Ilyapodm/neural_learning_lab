# Архитектура Neural Learning Lab

## Реализовано на этапе 0

Пакет `neural_learning_lab` устанавливается из `src/`. В `config.py` описаны
неизменяемые модели Pydantic. Поле `name` однозначно определяет набор допустимых
параметров. Например, у CNN нет ширины MLP. Лишние поля, строки вместо чисел,
бесконечности и несовместимые пары отклоняются. Для русских сообщений передай
исключение `ValidationError` в `config_errors`.

```python
from pathlib import Path
from neural_learning_lab import RunConfig
from neural_learning_lab.config import check_environment

config = RunConfig()
payload = config.model_dump_json(indent=2)
restored = RunConfig.model_validate_json(payload)
assert restored == config
check_environment(restored, Path("runs"))
```

Проверка среды отдельно проверяет доступность выбранной CUDA и пробную запись
в каталог. Её вызывают перед стартом обучения. Это позволяет читать параметры
запуска с GPU на машине без CUDA. Для базовой установки на Windows и Linux
используется индекс CPU PyTorch, на macOS — сборки PyPI.

## Обучение на этапе 1

Для Two Moons используются два стратифицированных разбиения с одним seed.
Из N точек в train идут ⌊3N/5⌋, половина остатка с округлением вниз идёт
в validation, остальные — в test. Индексы относятся к исходному порядку
make_moons. При стандартизации StandardScaler вычисляет среднее и масштаб
только по train. DataBundle содержит индексы и параметры преобразования.

Для повтора создай заново DataBundle, затем модель и вызови fit.
build задаёт seed Python, NumPy и PyTorch. Каждый DataLoader имеет отдельный
генератор и num_workers=0. Только train перемешивается. Сравнивать численно
повторы следует в одном CPU-окружении. Равенство между версиями и устройствами
не гарантируется.

MLP разворачивает вход, повторяет Linear → ReLU или Tanh → Dropout и выдаёт
logits последним Linear. Обучение использует CrossEntropyLoss, SGD или Adam.
Метрики train считаются по прогнозам до обновления весов на каждом batch,
validation — после эпохи в eval и inference_mode. Средний loss взвешен по числу
примеров в batch. Норма слоя объединяет градиенты весов и смещений.
TrainingResult содержит записи эпох и секунды от начала цикла до конца
последней валидации, включая обработчики предыдущих эпох. Подготовка данных,
создание оптимизатора и построение итогового графика в замер не входят.
На CUDA перед считыванием времени выполняется синхронизация.

## Контракты модулей

Первые три функции доступны для Two Moons и MLP. Хранение и управление
запусками запланированы на этап 2.


| Модуль | Вход и результат |
|---|---|
| `data.prepare(config) → DataBundle` | Данные train, validation, test, индексы, параметры преобразований и названия классов. Статистики вычисляются по train |
| `models.build(config) → nn.Module` | MLP или CNN возвращает logits формы [B, 2] или [B, 10] |
| `training.fit(model, train, val, config, on_epoch)` | Обновляет переданную модель. Передаёт одну запись на завершённую эпоху. Не получает test |
| `experiments.run(config, root, on_progress=None) → run_id` | Проверяет среду, подготавливает данные, сохраняет условия и каждую эпоху до уведомления интерфейса, затем финальные веса и статус |
| `storage.list_runs(root)`, `load_run(root, run_id)`, `load_model(root, run_id)` | Читают историю, детали и веса по отдельности. При восстановлении проверяют версию и полноту сохранённых полей до применения схемы конфигурации |
| `experiments.compare(root, left_id, right_id)` | Возвращает ряды метрик, различия условий и предупреждения |
| `experiments.evaluate_test(root, run_id)` | По отдельному запросу оценивает выбранный checkpoint и сохраняет результат с идентификатором весов |

Интерфейс Streamlit вызывает Python API. Ядро не импортирует UI.
Только слой хранения определяет пути внутри `runs/<run_id>/`.

### Пример записи эпохи

Условные значения для проверки формата, не результат эксперимента.
Нумерация эпох начинается с единицы. Loss усредняется по объектам, accuracy
хранится как доля. Нормы измеряются после backward первого batch до шага оптимизатора.

```json
{
  "epoch": 1,
  "train": {"loss": 0.64, "accuracy": 0.68},
  "validation": {"loss": 0.61, "accuracy": 0.71},
  "gradient_l2": {
    "rule": "first_batch_after_backward",
    "layers": {"hidden_0": 0.12, "hidden_1": 0.16, "output": 0.21}
  }
}
```
