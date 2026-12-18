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


class Synthetic(Settings):
    samples: int = Field(default=2000, ge=100, le=10000)
    noise: float = Field(default=0.2, ge=0)
    preprocessing: Literal["standardize", "none"] = "standardize"

    @property
    def classes(self) -> int:
        return 2


class TwoMoons(Synthetic):
    name: Literal["two_moons"] = "two_moons"


class TwoCircles(Synthetic):
    name: Literal["two_circles"] = "two_circles"
    noise: float = Field(default=0.08, ge=0)
    factor: float = Field(default=0.5, gt=0, lt=1)


class Blobs(Synthetic):
    name: Literal["blobs"] = "blobs"
    centers: int = Field(default=3, ge=3, le=6)
    noise: float = Field(default=1.5, ge=0)

    @property
    def classes(self) -> int:
        return self.centers


class Images(Settings):
    preprocessing: Literal["scale_0_1"] = "scale_0_1"


class FashionMNIST(Images):
    name: Literal["fashion_mnist"] = "fashion_mnist"


class MNIST(Images):
    name: Literal["mnist"] = "mnist"


class CIFAR10(Images):
    name: Literal["cifar10"] = "cifar10"


DATASET_TYPES = {
    spec().name: spec
    for spec in (TwoMoons, TwoCircles, Blobs, FashionMNIST, MNIST, CIFAR10)
}


class MLP(Settings):
    name: Literal["mlp"] = "mlp"
    depth: int = Field(default=2, ge=1, le=5)
    width: int = Field(default=64, ge=8, le=512)
    activation: Literal["relu", "tanh", "sigmoid", "gelu", "leaky_relu"] = "relu"


class CNN(Settings):
    name: Literal["cnn_v1"] = "cnn_v1"


class CustomCNN(Settings):
    name: Literal["cnn_v2"] = "cnn_v2"
    blocks: int = Field(default=2, ge=1, le=3)
    channels: int = 16
    kernel: int = 3
    activation: Literal["relu", "tanh", "gelu"] = "relu"
    pooling: Literal["max", "avg"] = "max"
    batch_norm: bool = False

    @model_validator(mode="after")
    def check_options(self) -> Self:
        if self.channels not in (8, 16, 32, 64):
            raise ValueError("Начальные каналы — выберите 8, 16, 32 или 64.")
        if self.kernel not in (3, 5):
            raise ValueError("Размер ядра — выберите 3 или 5.")
        return self

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(self.channels * 2**i for i in range(self.blocks))

    def validate_size(self, inputs: int, side: int) -> None:
        count = 0
        for width in self.widths:
            # Свёртка сохраняет размер, pooling делит его пополам.
            side //= 2
            if side < 1:
                raise ValueError(
                    "Недостаточный размер изображения. Уменьшите число блоков."
                )
            count += (inputs * self.kernel**2 + 1) * width
            if self.batch_norm:
                count += 2 * width
            inputs = width
        count += (inputs * side**2 + 1) * 10
        if count > 1_000_000:
            raise ValueError(
                f"CNN содержит {count} обучаемых параметров при лимите 1 000 000. "
                "Уменьшите число каналов, размер ядра или число блоков."
            )


class RunConfig(Settings):
    dataset: TwoMoons | TwoCircles | Blobs | FashionMNIST | MNIST | CIFAR10 = Field(
        default_factory=TwoMoons, discriminator="name"
    )
    model: MLP | CNN | CustomCNN = Field(default_factory=MLP, discriminator="name")
    optimizer: Literal["adam", "sgd", "adamw", "sgd_momentum"] = "adam"
    momentum: float | None = Field(default=None, gt=0, lt=1)
    learning_rate: float = Field(default=0.001, gt=0)
    batch_size: int = Field(default=64, ge=1, le=128)
    epochs: int = Field(default=20, ge=1, le=100)
    patience: int | None = Field(default=None, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=4294967295)
    dropout: float = Field(default=0.0, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    device: Literal["cpu", "cuda"] = "cpu"

    @property
    def input_shape(self) -> tuple[int, ...]:
        if isinstance(self.dataset, Synthetic):
            return (2,)
        return (3, 32, 32) if isinstance(self.dataset, CIFAR10) else (1, 28, 28)

    @model_validator(mode="after")
    def check_pair(self) -> Self:
        if (self.optimizer == "sgd_momentum") != (self.momentum is not None):
            raise ValueError(
                "Только для SGD с Momentum укажите коэффициент строго между 0 и 1."
            )
        if self.model.name != "mlp" and isinstance(self.dataset, Synthetic):
            raise ValueError(
                "Для синтетических данных выберите MLP. CNN доступна для изображений."
            )
        if isinstance(self.model, CustomCNN):
            self.model.validate_size(*self.input_shape[:2])
        return self


def config_errors(error: ValidationError) -> list[str]:
    """Сообщения для формы ввода без зависимости от Streamlit."""
    messages = []
    for issue in error.errors():
        field = ".".join(map(str, issue["loc"])) or "Настройки"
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
