"""Локальная настройка и запуск одного защищённого HTTP-туннеля Tuna."""

import getpass
import json
import os
import re
import stat
import sys
import warnings
from http.client import HTTPConnection
from pathlib import Path

DIRECTORY = Path.home() / ".config" / "neural-learning-lab"
CLIENT = Path.home() / ".local/lib/neural-learning-lab/tuna-0.46.0"
TARGET = "127.0.0.1:8501"


FIELDS = {
    "subdomain": (r"[a-z0-9]+-[a-z0-9]+-[0-9]{4}", "Бесплатный поддомен Tuna"),
    "key": (r"[!-~]{16,1024}", "API-ключ Tuna без пробелов"),
    "login": (r"[A-Za-z0-9_.-]{1,64}", "Логин Basic Auth (латиница, цифры, _.-)"),
    "password": (
        r"[A-Za-z0-9_!@%+.-]{15,128}",
        "Уникальный пароль (15–128 знаков A-Za-z0-9_!@%+.-)",
    ),
}


def valid(name, value):
    return isinstance(value, str) and re.fullmatch(FIELDS[name][0], value)


def validate(settings):
    if not isinstance(settings, dict) or settings.keys() != FIELDS.keys():
        raise ValueError
    if not all(valid(name, value) for name, value in settings.items()):
        raise ValueError
    if settings["password"] == settings["key"]:
        raise ValueError


def prompt(name):
    label = FIELDS[name][1]
    while True:
        if name == "subdomain":
            value = (
                input(label + ": ").strip().lower().removeprefix("https://").rstrip("/")
            )
            value = value.removesuffix(".a.tuna.free").removesuffix(".a.2na.am")
        else:
            value = getpass.getpass(label + ": ")
            if name == "key":
                value = value.strip()
        if valid(name, value):
            return value
        print("Проверьте поле «" + label + "». Повторите ввод.")
        if name == "subdomain":
            print("Введите имя без зоны в формате слово-слово-1234.")


def private(info, mode):
    if info.st_uid != os.getuid() or info.st_mode != mode:
        raise ValueError


def configure():
    if not sys.stdin.isatty():
        raise ValueError
    DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    private(DIRECTORY.lstat(), stat.S_IFDIR | 0o700)
    warnings.simplefilter("error", getpass.GetPassWarning)
    path = DIRECTORY / "tuna.json"
    if path.exists():
        raise FileExistsError
    settings = {name: prompt(name) for name in ("subdomain", "key", "login")}
    while True:
        password = prompt("password")
        if password == settings["key"]:
            print("Для входа нужен отдельный пароль.")
        elif password != getpass.getpass("Повторите пароль: "):
            print("Пароли не совпали. Введите пароль ещё раз.")
        else:
            settings["password"] = password
            break
    validate(settings)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as file:
        json.dump(settings, file)
    print("Настройки сохранены. Туннель не запущен.")


def read_settings():
    private(DIRECTORY.lstat(), stat.S_IFDIR | 0o700)
    fd = os.open(DIRECTORY / "tuna.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd) as file:
        info = os.fstat(fd)
        private(info, stat.S_IFREG | 0o600)
        if info.st_nlink != 1:
            raise ValueError
        settings = json.load(file)
    validate(settings)
    return settings


def ready():
    connection = HTTPConnection(TARGET, timeout=3)
    try:
        connection.request("GET", "/_stcore/health")
        response = connection.getresponse()
        return response.status == 200 and response.read(3) == b"ok"
    finally:
        connection.close()


def start():
    settings = read_settings()
    if not ready():
        raise ValueError
    env = {
        "HOME": str(DIRECTORY),
        "PATH": os.defpath,
        "TUNA_API_KEY": settings["key"],
        "TUNA_BASIC_AUTH": f"{settings['login']}:{settings['password']}",
    }
    args = [
        str(CLIENT),
        "http",
        TARGET,
        "--subdomain=" + settings["subdomain"],
        "--https-redirect",
        "--inspect=false",
        "--log-level=error",
    ]
    launch(args, env)


def launch(args, env):
    os.chdir(DIRECTORY)
    with open(os.devnull, "r+") as sink:
        for fd in (0, 1, 2):
            os.dup2(sink.fileno(), fd)
    os.execve(CLIENT, args, env)


if __name__ == "__main__":
    try:
        if os.geteuid() == 0:
            raise ValueError
        if sys.argv[1:] == ["configure"]:
            configure()
        elif sys.argv[1:] == ["start"]:
            start()
        else:
            sys.exit("Выберите configure или start.")
    except FileExistsError:
        sys.exit("Файл настроек уже существует. Перезапись отменена.")
    except (OSError, ValueError, EOFError, getpass.GetPassWarning):
        if sys.argv[1:] == ["configure"]:
            sys.exit(
                "Не удалось сохранить настройки. Проверьте терминал и права каталога."
            )
        sys.exit("Проверьте настройки, права доступа и готовность Streamlit.")
