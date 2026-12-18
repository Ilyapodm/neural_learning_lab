"""Подготовка изображений. Сеть используется только в команде загрузки."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset, default_collate
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST
from torchvision.datasets.utils import download_and_extract_archive

from ..config import RunConfig
from . import DataBundle

ROOT = Path("data")
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
FASHION_CLASSES = [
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


CLASSES = {
    "fashion_mnist": FASHION_CLASSES,
    "mnist": [str(i) for i in range(10)],
    "cifar10": [
        "Самолёт",
        "Автомобиль",
        "Птица",
        "Кошка",
        "Олень",
        "Собака",
        "Лягушка",
        "Лошадь",
        "Корабль",
        "Грузовик",
    ],
}


def download(name: str) -> None:
    if name == "fashion_mnist":
        folder = ROOT / "FashionMNIST" / "raw"
        for filename, checksum in FashionMNIST.resources:
            download_and_extract_archive(
                f"{SOURCE}/{filename}", str(folder), md5=checksum
            )
    else:
        cls = {"mnist": MNIST, "cifar10": CIFAR10}[name]
        for train in (True, False):
            cls(ROOT, train=train, download=True)
    print(f"{name} готов · {ROOT}")


def _local(name: str, train: bool) -> TensorDataset:
    try:
        cls = {"mnist": MNIST, "cifar10": CIFAR10, "fashion_mnist": FashionMNIST}[name]
        source = cls(ROOT, train=train, download=False)
        pixels = torch.as_tensor(source.data)
        if name == "cifar10":
            pixels = pixels.permute(0, 3, 1, 2)
        else:
            pixels = pixels.unsqueeze(1)
        return TensorDataset(pixels, torch.as_tensor(source.targets, dtype=torch.long))
    except (RuntimeError, OSError, ValueError, AssertionError) as exc:
        raise ValueError(
            f"Набор {name} отсутствует или повреждён. Выполните из корня проекта "
            f"uv run --locked python -m neural_learning_lab.data.images {name}"
        ) from exc


def _batch(items):
    images, labels = default_collate(items)
    return images.float().div_(255), labels


def prepare(config: RunConfig) -> DataBundle:
    name = config.dataset.name
    source = _local(name, True)
    test = _local(name, False)
    order = torch.randperm(
        len(source), generator=torch.Generator().manual_seed(config.seed)
    ).tolist()
    boundary = len(order) * 9 // 10 if name == "cifar10" else len(order) * 5 // 6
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
        CLASSES[name],
    )


def examples(name: str, indices: list[int]):
    source = _local(name, True)
    return _batch([source[i] for i in indices[:8]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=CLASSES)
    try:
        download(parser.parse_args().dataset)
    except (RuntimeError, OSError) as exc:
        parser.exit(
            1, f"Ошибка загрузки. Проверьте подключение и место на диске. {exc}\n"
        )


def validation_examples(name: str, indices: list[int]):
    """Выбрать только валидационные примеры в исходном uint8."""
    pixels, labels = _local(name, True).tensors
    return pixels[indices], labels[indices]
