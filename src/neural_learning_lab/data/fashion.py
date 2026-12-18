"""Локальная копия Fashion-MNIST и подготовка пакетов на CPU."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, default_collate
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import download_and_extract_archive

from ..config import RunConfig
from . import DataBundle

ROOT = Path("data")
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
CLASSES = [
    "Футболка",
    "Брюки",
    "Пуловер",
    "Платье",
    "Пальто",
    "Сандалии",
    "Рубашка",
    "Кроссовки",
    "Сумка",
    "Ботильоны",
]


def download() -> None:
    folder = ROOT / "FashionMNIST" / "raw"
    for name, checksum in FashionMNIST.resources:
        download_and_extract_archive(f"{SOURCE}/{name}", str(folder), md5=checksum)
    print(f"Fashion-MNIST готов · {folder}")


def _local(train: bool) -> TensorDataset:
    try:
        source = FashionMNIST(ROOT, train=train, download=False)
    except (RuntimeError, OSError, ValueError, AssertionError) as exc:
        raise ValueError(
            "Fashion-MNIST отсутствует или повреждён. Выполните из корня проекта "
            "uv run --locked python -m neural_learning_lab.data.fashion"
        ) from exc
    return TensorDataset(source.data, source.targets)


def _batch(items):
    images, labels = default_collate(items)
    return images.unsqueeze(1).float().div_(255), labels.long()


def prepare(config: RunConfig) -> DataBundle:
    source = _local(True)
    test = _local(False)
    order = torch.randperm(
        len(source), generator=torch.Generator().manual_seed(config.seed)
    ).tolist()
    boundary = len(order) * 5 // 6
    indices = {
        "train": order[:boundary],
        "validation": order[boundary:],
        "test": list(range(len(test))),
    }

    def loader(part):
        dataset = test if part == "test" else Subset(source, indices[part])
        return DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=part == "train",
            generator=torch.Generator().manual_seed(config.seed),
            collate_fn=_batch,
        )

    return DataBundle(
        loader("train"),
        loader("validation"),
        loader("test"),
        indices,
        {"name": "scale_0_1", "divisor": 255},
        CLASSES,
    )


def examples(indices: list[int]):
    source = _local(True)
    return _batch([source[i] for i in indices[:8]])


if __name__ == "__main__":
    download()
