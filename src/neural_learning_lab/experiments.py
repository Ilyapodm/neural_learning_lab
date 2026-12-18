"""Запуск обучения, самостоятельная итоговая оценка и сравнение."""

import platform
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from filelock import FileLock, Timeout

from . import data, models, storage, training
from .config import RunConfig, Synthetic, check_environment
from .storage import RunError, fingerprint, load_model, load_run, write_json


def _environment() -> dict:
    return {
        "started_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "app": version("neural-learning-lab"),
        "os": platform.platform(),
        "machine": platform.machine(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "threads": torch.get_num_threads(),
        "numpy": version("numpy"),
        "sklearn": version("scikit-learn"),
        "torchvision": version("torchvision"),
    }


def _metadata(config: RunConfig, bundle: data.DataBundle) -> dict:
    return {
        "dataset_id": config.dataset.name,
        "dataset_version": version("scikit-learn")
        if isinstance(config.dataset, Synthetic)
        else {
            "fashion_mnist": "Fashion-MNIST-v1",
            "mnist": "MNIST-v1",
            "cifar10": "CIFAR-10-v1",
        }[config.dataset.name],
        "indices": bundle.indices,
        "split_hash": fingerprint(bundle.indices),
        "preprocessing": bundle.preprocessing,
        "classes": bundle.classes,
        "architecture": "mlp_v1" if config.model.name == "mlp" else config.model.name,
        "loader": {"num_workers": 0, "shuffle_train": True, "seed": config.seed},
    }


def run(
    config: RunConfig, root: Path, on_progress: Callable[[dict], None] | None = None
) -> str:
    check_environment(config, root)
    lock = FileLock(root / ".training.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RunError("Уже выполняется обучение. Дождитесь его завершения.") from exc
    try:
        run_id = str(uuid4())
        folder = root / run_id
        folder.mkdir()
        with FileLock(folder / ".active.lock"):
            _execute(config, folder, on_progress)
        return run_id
    except OSError as exc:
        raise RunError(
            f"Ошибка работы с файлами запуска {run_id}. Проверьте права и место на диске: {exc}"
        ) from exc
    finally:
        lock.release()


def _execute(config: RunConfig, folder: Path, on_progress: Callable | None) -> None:
    status = {"state": "running", "seconds": 0.0}

    def save_epoch(record: dict) -> None:
        write_json(folder / "epochs" / f"{record['epoch']:04d}.json", record)
        status["seconds"] = perf_counter() - started
        write_json(folder / "status.json", status)
        if on_progress is not None:
            on_progress(record)

    try:
        header = {
            "format_version": 1,
            "run_id": folder.name,
            "config": config.model_dump(exclude_none=True),
        }
        write_json(folder / "config.json", header)
        write_json(folder / "environment.json", _environment())
        status["config_hash"] = fingerprint(header)
        write_json(folder / "status.json", status)
        (folder / "epochs").mkdir()
        bundle = data.prepare(config)
        metadata = _metadata(config, bundle)
        write_json(folder / "data.json", metadata)
        model = models.build(config)
        status.update(
            data_hash=fingerprint(metadata), parameters=models.parameter_count(model)
        )
        write_json(folder / "status.json", status)
        started = perf_counter()
        result = training.fit(
            model, bundle.train, bundle.validation, config, save_epoch
        )
        if (
            len(result.epochs) != config.epochs
            and result.stop_reason != "early_stopping"
        ):
            raise RunError("Обучение завершилось до последней эпохи.")
        best = folder / "best.pt"
        with storage.atomic_path(best) as tmp:
            torch.save(result.best_weights, tmp)
        checkpoint = folder / "last.pt"
        with storage.atomic_path(checkpoint) as tmp:
            torch.save(model.state_dict(), tmp)
        write_json(
            folder / "status.json",
            {
                **status,
                "state": "completed",
                "seconds": result.seconds,
                "checkpoint_sha256": storage.digest(checkpoint),
                "best_sha256": storage.digest(best),
                "best_epoch": result.best_epoch,
                "last_epoch": len(result.epochs),
                "stop_reason": result.stop_reason,
            },
        )
    except Exception as exc:
        status.update(state="failed", error=str(exc) or type(exc).__name__)
        try:
            write_json(folder / "status.json", status)
        except OSError as write_error:
            exc.add_note(f"Ошибка сохранения статуса: {write_error}")
        raise


def evaluate_test(root: Path, run_id: str) -> dict:
    saved = load_run(root, run_id)
    model = load_model(root, run_id)
    bundle = data.prepare(saved.config)
    if _metadata(saved.config, bundle) != saved.data:
        raise RunError("Не удалось воспроизвести сохранённые данные и разбиение.")
    result = {
        "run_id": run_id,
        "checkpoint": saved.checkpoint,
        "epoch": saved.selected_epoch,
        "checkpoint_sha256": saved.selected_hash,
        "metrics": training.evaluate(model, bundle.test),
    }
    write_json(root / run_id / "test.json", result)
    return result


def _flatten(values: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in values.items():
        if isinstance(value, dict):
            result.update(_flatten(value, f"{prefix}{key}."))
        else:
            result[prefix + key] = value
    return result


def _conditions(saved: storage.Run) -> dict:
    metadata = {k: v for k, v in (saved.data or {}).items() if k != "indices"}
    environment = {k: v for k, v in saved.environment.items() if k != "started_at"}
    rules = sorted(
        {(e.get("gradient_l2") or {}).get("rule", "нет данных") for e in saved.epochs}
    )
    config = saved.config.model_dump(exclude_none=True)
    if config["model"]["name"] == "cnn_v1":
        # В старых записях параметры стандартной CNN заданы её версией.
        config["model"] = (
            models.FIXED_CNN.model_dump(exclude={"name"}) | config["model"]
        )
    return _flatten(
        {
            "config": config,
            "data": metadata,
            "environment": environment,
            "gradient_rules": rules or None,
        }
    )


def compare(root: Path, left_id: str, right_id: str) -> dict:
    pair = [load_run(root, i) for i in (left_id, right_id)]
    a, b = map(_conditions, pair)
    differences = {
        k: [a.get(k), b.get(k)]
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    }
    warnings = []
    if any(r.data is None for r in pair) or any(
        k.startswith(
            (
                "config.dataset.",
                "data.dataset_",
                "data.split_hash",
                "data.preprocessing.",
            )
        )
        for k in differences
    ):
        warnings.append(
            "Различаются или неизвестны данные, разбиение или предобработка. Сопоставимость ограничена."
        )
    if "gradient_rules" in differences:
        warnings.append("Нормы градиентов измерены по разным правилам или отсутствуют.")
    rows = []
    for saved in pair:
        selected = saved.epochs[saved.selected_epoch - 1] if saved.epochs else {}
        rows.append(
            {
                "run_id": saved.run_id,
                "state": saved.status["state"],
                "epochs": len(saved.epochs),
                "seconds": saved.status["seconds"],
                "parameters": saved.status.get("parameters"),
                "selected_epoch": saved.selected_epoch if saved.epochs else None,
                "train": selected.get("train"),
                "validation": selected.get("validation"),
                "test": saved.test["metrics"] if saved.test else None,
            }
        )
    return {
        "summary": rows,
        "series": [r.epochs for r in pair],
        "differences": differences,
        "warnings": warnings,
    }
