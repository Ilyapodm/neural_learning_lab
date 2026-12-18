"""Конфигурация эксперимента и проверка среды перед запуском."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )


class TwoMoons(Settings):
    name: Literal["two_moons"] = "two_moons"
    samples: int = Field(default=2000, ge=100, le=10000)
    noise: float = Field(default=0.2, ge=0)
    preprocessing: Literal["standardize", "none"] = "standardize"


class FashionMNIST(Settings):
    name: Literal["fashion_mnist"] = "fashion_mnist"
    preprocessing: Literal["scale_0_1"] = "scale_0_1"


class MLP(Settings):
    name: Literal["mlp"] = "mlp"
    depth: int = Field(default=2, ge=1, le=5)
    width: int = Field(default=64, ge=8, le=512)
    activation: Literal["relu", "tanh"] = "relu"


class CNN(Settings):
    name: Literal["cnn_v1"] = "cnn_v1"


class RunConfig(Settings):
    dataset: TwoMoons | FashionMNIST = Field(
        default_factory=TwoMoons, discriminator="name"
    )
    model: MLP | CNN = Field(default_factory=MLP, discriminator="name")
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = Field(default=0.001, gt=0)
    batch_size: int = Field(default=64, ge=1, le=128)
    epochs: int = Field(default=20, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=4294967295)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    device: Literal["cpu", "cuda"] = "cpu"

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if self.model.name == "cnn_v1" and self.dataset.name == "two_moons":
            raise ValueError(
                "Для Two Moons выберите MLP. CNN доступна для Fashion-MNIST."
            )
        return self


def config_errors(error: ValidationError) -> list[str]:
    """Сообщения для формы ввода без зависимости от Streamlit."""
    messages = []
    for issue in error.errors():
        field = ".".join(map(str, issue["loc"])) or "model"
        ctx = issue.get("ctx") or {}
        reason = {
            "int_type": "требуется целое число",
            "float_type": "требуется число",
            "finite_number": "требуется конечное число",
            "greater_than": f"значение должно быть > {ctx.get('gt')}",
            "greater_than_equal": f"значение должно быть ≥ {ctx.get('ge')}",
            "less_than": f"значение должно быть < {ctx.get('lt')}",
            "less_than_equal": f"значение должно быть ≤ {ctx.get('le')}",
            "literal_error": f"допустимые варианты — {ctx.get('expected')}",
            "extra_forbidden": "лишнее поле, удалите его",
            "union_tag_not_found": "укажите поле name",
            "union_tag_invalid": f"допустимые name — {ctx.get('expected_tags')}",
            "value_error": str(ctx.get("error")),
        }.get(issue["type"], "проверьте формат данных")
        messages.append(f"{field} — {reason}")
    return messages


def check_environment(config: RunConfig, root: Path) -> None:
    """Проверять перед обучением, чтобы историю CUDA можно было читать на CPU."""
    if config.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("device — CUDA недоступна, выберите CPU.")
    try:
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as directory:
            (Path(directory) / "probe").write_bytes(b"ok")
    except OSError as exc:
        raise ValueError(
            f"Каталог результатов {root} — запись невозможна. "
            "Проверьте путь, права и свободное место."
        ) from exc
