"""Совместимость с исходной командой загрузки Fashion-MNIST."""

from .images import download

if __name__ == "__main__":
    download("fashion_mnist")
