"""Воспроизводимые выборки для эксперимента."""

from dataclasses import dataclass

import torch
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ..config import Blobs, RunConfig, Synthetic, TwoCircles


@dataclass
class DataBundle:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    indices: dict[str, list[int]]
    preprocessing: dict
    classes: list[str]


def generate(dataset: Synthetic, seed: int):
    if isinstance(dataset, TwoCircles):
        return make_circles(
            n_samples=dataset.samples,
            noise=dataset.noise,
            factor=dataset.factor,
            random_state=seed,
        )
    if isinstance(dataset, Blobs):
        return make_blobs(
            n_samples=dataset.samples,
            centers=dataset.centers,
            cluster_std=dataset.noise,
            random_state=seed,
        )
    return make_moons(n_samples=dataset.samples, noise=dataset.noise, random_state=seed)


def prepare(config: RunConfig) -> DataBundle:
    dataset = config.dataset
    if not isinstance(dataset, Synthetic):
        from . import images

        return images.prepare(config)
    x, y = generate(dataset, config.seed)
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
        classes=[str(i) for i in range(dataset.classes)],
    )
