"""Локальные эксперименты v1. Один каталог на запуск."""

import hashlib
import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

import torch
from filelock import FileLock, Timeout
from pydantic import Field

from . import models
from .config import RunConfig, Settings
from .training import StoppingRule


class RunError(ValueError):
    """Ошибка чтения или записи отдельного эксперимента."""


class Annotation(Settings):
    title: str = Field(default="", max_length=100)
    note: str = Field(default="", max_length=2000)


class Scores(Settings):
    loss: float = Field(ge=0)
    accuracy: float = Field(ge=0, le=1)


class Gradients(Settings):
    rule: str
    layers: dict[str, float]


class Epoch(Settings):
    epoch: int = Field(ge=1)
    train: Scores
    validation: Scores
    gradient_l2: Gradients | None = None


@dataclass
class Run:
    run_id: str
    config: RunConfig
    status: dict
    environment: dict
    data: dict | None
    epochs: list[dict]
    test: dict | None
    annotation: Annotation
    annotation_error: str | None = None

    @property
    def checkpoint(self) -> str:
        if self.status["state"] == "completed" and self.config.patience is not None:
            return "best"
        return "last"

    @property
    def selected_epoch(self) -> int:
        return (
            self.status["best_epoch"] if self.checkpoint == "best" else len(self.epochs)
        )

    @property
    def selected_hash(self) -> str:
        return self.status[
            "best_sha256" if self.checkpoint == "best" else "checkpoint_sha256"
        ]


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    with atomic_path(path) as tmp:
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )


def _read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise TypeError
        return value
    except (OSError, ValueError, TypeError) as exc:
        raise RunError(
            f"Не удалось прочитать {path.name}. Проверьте файл и права доступа."
        ) from exc


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _status(folder: Path) -> dict:
    path = folder / "status.json"
    status = _read(path)
    if (
        not isinstance(status["seconds"], (float, int))
        or not math.isfinite(status["seconds"])
        or status["seconds"] < 0
        or status["state"]
        not in (
            "running",
            "completed",
            "failed",
            "interrupted",
        )
    ):
        raise RunError("Неизвестный статус запуска.")
    if status["state"] == "running":
        try:
            with FileLock(folder / ".active.lock", timeout=0):
                status = _read(path)
                if status["state"] == "running":
                    status["state"] = "interrupted"
                    write_json(path, status)
        except Timeout:
            pass
    return status


def _check_completed(folder, config, status, epochs):
    if not epochs or len(epochs) > config.epochs:
        raise RunError("Неверное число сохранённых эпох.")
    rule = StoppingRule(config.patience)
    for entry in epochs:
        stop = rule.observe(entry["epoch"], entry["validation"]["loss"])
        if stop and entry["epoch"] < len(epochs):
            raise RunError("Есть эпохи после досрочной остановки.")
    if len(epochs) < config.epochs and not stop:
        raise RunError("Сохранены не все эпохи.")
    if digest(folder / "last.pt") != status["checkpoint_sha256"]:
        raise RunError("Повреждён checkpoint last.pt.")
    # В старом формате v1 сохранялась только последняя эпоха.
    if config.patience is None and not {
        "best_epoch",
        "best_sha256",
        "last_epoch",
        "stop_reason",
    }.intersection(status):
        return
    reason = "epoch_limit" if len(epochs) == config.epochs else "early_stopping"
    if (
        status["last_epoch"] != len(epochs)
        or status["best_epoch"] != rule.best_epoch
        or status["stop_reason"] != reason
    ):
        raise RunError("Сведения об остановке не совпадают с историей эпох.")
    if digest(folder / "best.pt") != status["best_sha256"]:
        raise RunError("Повреждён checkpoint best.pt.")


def _load(folder: Path) -> Run:
    status = _status(folder)
    header = _read(folder / "config.json")
    if header["format_version"] != 1 or header["run_id"] != folder.name:
        raise RunError("Несовместимая версия формата или неверный ID запуска.")
    config = RunConfig.model_validate(header["config"])
    if (
        config.model_dump(exclude_none=True) != header["config"]
        or fingerprint(header) != status["config_hash"]
    ):
        raise RunError("Сохранённая конфигурация неполна.")
    env = _read(folder / "environment.json")
    if not isinstance(env.get("started_at"), str) or (
        not {"python", "torch", "app", "os", "machine", "started_at", "deterministic"}
        <= env.keys()
    ):
        raise RunError("Неполное описание окружения.")
    try:
        datetime.fromisoformat(env["started_at"]).astimezone()
    except (ValueError, OverflowError, OSError) as exc:
        raise RunError("Некорректная дата запуска в environment.json.") from exc
    done = status["state"] == "completed"
    data = None
    if done or "data_hash" in status:
        data = _read(folder / "data.json")
        if (
            fingerprint(data["indices"]) != data["split_hash"]
            or fingerprint(data) != status["data_hash"]
        ):
            raise RunError("Повреждено описание данных или разбиение.")
    epochs = []
    for path in sorted((folder / "epochs").glob("*.json")):
        record = _read(path)
        Epoch.model_validate(record)
        if record["epoch"] != len(epochs) + 1 or path.stem != f"{record['epoch']:04d}":
            raise RunError(f"Нарушена последовательность эпох в {path.name}.")
        epochs.append(record)
    if done:
        _check_completed(folder, config, status, epochs)
    run = Run(folder.name, config, status, env, data, epochs, None, Annotation())
    test = None
    if (folder / "test.json").exists():
        test = _read(folder / "test.json")
        Scores.model_validate(test["metrics"])
        if (
            test["run_id"] != folder.name
            or not done
            or test["checkpoint_sha256"] != run.selected_hash
            or test.get("checkpoint", "last") != run.checkpoint
            or test.get("epoch", len(epochs)) != run.selected_epoch
        ):
            raise RunError("Итоговая оценка относится к другому checkpoint.")
    annotation = Annotation()
    warning = None
    if (folder / "annotation.json").exists():
        try:
            annotation = Annotation.model_validate(_read(folder / "annotation.json"))
        except ValueError:
            warning = "Не удалось прочитать название и заметку. Сохраните их заново."
    run.test, run.annotation, run.annotation_error = test, annotation, warning
    return run


def load_run(root: Path, run_id: str) -> Run:
    try:
        if str(UUID(run_id)) != run_id:
            raise RunError("Некорректный идентификатор.")
        return _load(root / run_id)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise RunError(f"Ошибка чтения запуска {run_id}: {exc}") from exc


def list_runs(root: Path) -> list[dict]:
    if not root.exists():
        return []
    entries = []
    for folder in root.iterdir():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            run = load_run(root, folder.name)
            entries.append(
                {
                    "run_id": run.run_id,
                    **run.status,
                    "started_at": run.environment["started_at"],
                    "epochs": len(run.epochs),
                    "dataset": run.config.dataset.name,
                    "model": run.config.model.name,
                    "title": run.annotation.title,
                    "accuracy": run.epochs[run.selected_epoch - 1]["validation"][
                        "accuracy"
                    ]
                    if run.epochs
                    else None,
                }
            )
        except RunError as exc:
            entries.append(
                {"run_id": folder.name, "state": "damaged", "error": str(exc)}
            )
    return sorted(entries, key=lambda item: item.get("started_at", ""), reverse=True)


def load_model(
    root: Path, run_id: str, checkpoint: str | None = None
) -> torch.nn.Module:
    run = load_run(root, run_id)
    if run.status["state"] != "completed":
        raise RunError("Для восстановления нужен завершённый запуск.")
    if checkpoint is None:
        checkpoint = run.checkpoint
    if checkpoint not in ("last", "best") or (
        checkpoint == "best" and "best_sha256" not in run.status
    ):
        raise RunError("Запрошенные веса отсутствуют в этом запуске.")
    try:
        weights = torch.load(
            root / run_id / f"{checkpoint}.pt", map_location="cpu", weights_only=True
        )
        with torch.device("meta"):
            model = models.build(run.config, seed=False)
        model.load_state_dict(weights, strict=True, assign=True)
        return model.eval()
    except Exception as exc:
        raise RunError(f"Не удалось восстановить веса запуска {run_id}.") from exc


@contextmanager
def _editable(root: Path, run_id: str) -> Iterator[Path]:
    try:
        with FileLock(root / ".training.lock", timeout=0):
            run = load_run(root, run_id)
            folder = root / run_id
            if folder.is_symlink() or run.status["state"] == "running":
                raise RunError("Нельзя изменить этот запуск.")
            yield folder
    except Timeout as exc:
        raise RunError("Дождитесь завершения обучения.") from exc


def annotate(root: Path, run_id: str, title: str, note: str) -> None:
    annotation = Annotation(title=title.strip(), note=note.strip())
    with _editable(root, run_id) as folder:
        write_json(folder / "annotation.json", annotation.model_dump())


def trash_run(root: Path, run_id: str) -> None:
    """Скрыть запуск из истории с возможностью ручного восстановления."""
    with _editable(root, run_id) as folder:
        trash = root / ".trash"
        trash.mkdir(exist_ok=True)
        if trash.is_symlink() or (trash / run_id).exists():
            raise RunError("Проверьте каталог корзины. Запуск оставлен в истории.")
        folder.rename(trash / run_id)
