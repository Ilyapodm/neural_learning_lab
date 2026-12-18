# Проверка новых наборов данных

Для повторения подготовьте MNIST и CIFAR-10 по [инструкции](../README.md).
В приложении выберите CPU, seed 42, AdamW, скорость обучения 0.001,
weight decay 0.01, Dropout 0 и пакет 128. У MLP два скрытых слоя по 64 нейрона.

- Для Two Circles и Blobs задайте 10 эпох и LeakyReLU. Оставьте 2 000 точек
  и стандартизацию. У Two Circles шум 0.08 и отношение радиусов 0.5.
  У Blobs три класса и стандартное отклонение 1.5.
- Для каждого набора изображений запустите одну эпоху MLP с GELU,
  затем одну эпоху фиксированной CNN с ReLU. Выберите набор в фильтре
  истории и сравните запуски. Убедитесь, что разбиения совпадают.

| Данные | Модель | Точность validation | Loss validation | Время, с | Локальный ID |
|---|---|---:|---:|---:|---|
| Two Circles | MLP | 99,50% | 0,0701 | 0,101 | 694027ad-ca1a-4fad-ac8f-7301fd1243d2 |
| Blobs | MLP | 100,00% | 0,0148 | 0,082 | e0d1e60c-1247-48a2-99ea-201a03354c0a |
| MNIST | MLP | 91,99% | 0,2690 | 0,528 | ce703100-09a5-47d6-a3bc-694522839869 |
| MNIST | CNN | 95,30% | 0,1559 | 6,021 | 897d131f-5de1-4d3e-867b-2c3b51478022 |
| CIFAR-10 | MLP | 35,80% | 1,7868 | 0,763 | 190cd579-0681-4d61-b5ff-af32e20e680d |
| CIFAR-10 | CNN | 47,98% | 1,4601 | 7,143 | cf5298c5-bb7e-461a-8cdf-8887aaa11183 |

Проверка использовала полные обучающие и валидационные части. Оценку на test
не запускали. Для каждой записи проверено восстановление конфигурации и весов.
У моделей изображений проверен выход 8×10 на восьми примерах validation.
Один seed и одна эпоха на изображениях позволяют проверить работу приложения.
Для вывода о качестве архитектур нужны повторные эксперименты.
Время зависит от компьютера. При повторении приложение создаёт новые ID.

Для быстрой проверки без сети выполните из корня проекта
`uv run --locked --offline pytest -q` после установки зависимостей.
Тесты используют небольшие локальные примеры вместо скачивания изображений.

## Проверка архитектуры и восстановления CNN

В Chrome выполнен [сценарий предпросмотра](../README.md#как-посмотреть-архитектуру-до-обучения)
с полным Fashion-MNIST. Модель cnn_v2 содержит три блока по 8, 16 и 32 канала
с ядром 3×3, Batch Normalization, GELU и AvgPool. Dropout равен 0.2.
Использовались CPU, seed 42, Adam, шаг 0.001, weight decay 0, пакет 128 и одна эпоха.

Локальный запуск `f9028227-dc2c-45f2-9b2d-38455a2af3d2` занял 9,51 с.
В схеме и обученной модели по 8 890 параметров. При повторной оценке через
`storage.load_model` и `training.evaluate` на validation получены те же
83,00% точности и loss 0,4675. Test не использовался.

Для старых cnn_v1 на Fashion-MNIST (`1f5864f4-7d7d-468b-b4f0-0a67db291518`)
и CIFAR-10 (`cf5298c5-bb7e-461a-8cdf-8887aaa11183`) после восстановления
сохранилась точность 86,16% и 47,98% соответственно.
Проверки форм, лимита параметров, сравнения и загрузки настроек можно повторить
командой `uv run --locked --offline pytest -q tests/test_architecture.py tests/test_fashion.py`.

## Досрочная остановка и диагностика

Контрольный запуск `a13cc48b-03b1-4e39-8b1f-2e9f724b183a` выполнен
на CPU. Из корня проекта в `uv run --locked --offline python` можно повторить его.

~~~python
from pathlib import Path
from neural_learning_lab import (
    RunConfig,
    data,
    diagnostics,
    experiments,
    storage,
    training,
)
from neural_learning_lab.config import TwoMoons

root = Path("runs")
cfg = RunConfig(dataset=TwoMoons(noise=0.35), epochs=40, patience=3, learning_rate=0.01)
key = experiments.run(cfg, root)
saved = storage.load_run(root, key)
print(key, saved.status)
validation = data.prepare(cfg).validation
for name in ("best", "last"):
    model = storage.load_model(root, key, name)
    print(name, training.evaluate(model, validation))
report = diagnostics.validation_predictions(
    storage.load_model(root, key), cfg, saved.data
)
print(report.matrix, len(report.matching(False)))
~~~

Для MLP 2×64 с ReLU, Adam, batch 64 и seed 42 обучение заняло 0,19 с.
После трёх эпох без улучшений оно завершилось на эпохе 13 из 40.

| Веса | Эпоха | Loss на валидации | Точность |
|---|---:|---:|---:|
| best.pt | 10 | 0,2450 | 90,50% |
| last.pt | 13 | 0,2623 | 90,00% |

После восстановления обоих файлов метрики совпали с записями эпох.
Для лучших весов матрица содержит 400 примеров и 38 ошибок. Test не оценивался.
В старых запусках CNN на Fashion-MNIST (1f5864f4 и f9028227) обнаружено
1 384 и 1 700 ошибок из 10 000, на CIFAR-10 (cf5298c5) — 2 601 из 5 000.
Это согласуется с сохранённой точностью. При повторении на другом устройстве
метрики и момент остановки могут отличаться.
