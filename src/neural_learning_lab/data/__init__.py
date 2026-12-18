"""Воспроизводимые выборки для эксперимента."""

from dataclasses import dataclass

import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ..config import RunConfig, TwoMoons


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    indices: dict[str, list[int]]
    preprocessing: dict
    classes: list[str]


def prepare(config: RunConfig) -> DataBundle:
    dataset = config.dataset
    if not isinstance(dataset, TwoMoons):
        raise NotImplementedError("Пока поддерживается только Two Moons.")
    x, y = make_moons(
        n_samples=dataset.samples, noise=dataset.noise, random_state=config.seed
    )
    train, rest = train_test_split(
        range(len(y)), train_size=3 * len(y) // 5, stratify=y, random_state=config.seed
    )
    validation, test = train_test_split(
        rest, train_size=len(rest) // 2, stratify=y[rest], random_state=config.seed
    )
    preprocessing = {"name": dataset.preprocessing}
    if dataset.preprocessing == "standardize":
        scaler = StandardScaler().fit(x[train])
        x = scaler.transform(x)
        preprocessing.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())

    def loader(indices: list[int], shuffle: bool = False) -> DataLoader:
        tensors = TensorDataset(
            torch.tensor(x[indices], dtype=torch.float32),
            torch.tensor(y[indices], dtype=torch.long),
        )
        return DataLoader(
            tensors,
            batch_size=config.batch_size,
            shuffle=shuffle,
            generator=torch.Generator().manual_seed(config.seed),
        )

    return DataBundle(
        train=loader(train, shuffle=True),
        validation=loader(validation),
        test=loader(test),
        indices={"train": train, "validation": validation, "test": test},
        preprocessing=preprocessing,
        classes=["0", "1"],
    )
