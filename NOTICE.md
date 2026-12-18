# Уведомления о сторонних компонентах

Лицензия [MIT](LICENSE) проекта Neural Learning Lab распространяется на собственные материалы проекта. Пакеты Python устанавливаются отдельно через uv. Версии и источники зафиксированы в [uv.lock](uv.lock), список прямых зависимостей — в [pyproject.toml](pyproject.toml). Тексты лицензий и уведомления поставщиков входят в устанавливаемые пакеты либо опубликованы в их исходных проектах. При распространении готового окружения необходимо сохранить относящиеся к его сборкам уведомления, включая сведения о вложенных библиотеках.

## Прямые зависимости проверенной установки CPU

| Компонент | Версия | Лицензия или сведения поставщика |
|---|---|---|
| filelock | 4.6.2 | [MIT](https://pypi.org/project/filelock/4.6.2/) |
| Matplotlib | 3.11.2 | [Matplotlib License](https://matplotlib.org/stable/project/license.html) |
| NumPy | 2.5.4 | [BSD и уведомления о дополнительных компонентах](https://numpy.org/doc/stable/license.html) |
| Pydantic | 2.14.4 | [MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| scikit-learn | 1.10.0 | [BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Streamlit | 1.65.0 | [Apache-2.0](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| PyTorch | 2.16.0 | [Лицензия и уведомления о включённых компонентах](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| torchvision | 0.29.2 | [BSD](https://github.com/pytorch/vision/blob/main/LICENSE) |

При разработке и проверке используются [uv и uv_build](https://github.com/astral-sh/uv), [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE), [Ruff](https://github.com/astral-sh/ruff/blob/main/LICENSE) и [psutil](https://github.com/giampaolo/psutil/blob/master/LICENSE). Редактируемые документы подготовлены в формате [Prelum](https://prelum.ru/).

## Наборы данных и иллюстрации

Генераторы двумерных точек входят в scikit-learn. Архивы изображений в репозиторий не включены. Пользователь загружает выбранный набор отдельно.

- [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) — Yann LeCun, Corinna Cortes, Christopher J. C. Burges.
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) — Alex Krizhevsky. Learning Multiple Layers of Features from Tiny Images. University of Toronto, 2009.
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) — Han Xiao, Kashif Rasul, Roland Vollgraf. Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms, 2017. Снимки интерфейса в документации содержат примеры из этого набора. Ниже приведено уведомление [правообладателя](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE).

### Fashion-MNIST

The MIT License (MIT)

Copyright © 2017 Zalando SE, https://tech.zalando.com

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
