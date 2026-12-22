"""Проверка ограничений запуска Tuna без сети и реальных настроек."""

import importlib.util
import json
import secrets
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Ubuntu deployment")


@pytest.fixture
def setup_tunnel(tmp_path):
    script = Path(__file__).resolve().parents[1] / "deploy" / "online.py"
    spec = importlib.util.spec_from_file_location("online", script)
    online = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(online)
    online.DIRECTORY = tmp_path
    tmp_path.chmod(0o700)
    online.ready = Mock(return_value=True)
    online.launch = Mock()
    settings = {
        "subdomain": "example-test-1234",
        "login": "test",
        "password": secrets.token_urlsafe(24),
        "key": secrets.token_urlsafe(24),
    }
    return online, tmp_path / "tuna.json", settings


@pytest.mark.parametrize("field", ["subdomain", "login", "password", "key"])
def test_incomplete_credentials(setup_tunnel, field):
    online, path, settings = setup_tunnel
    settings[field] = ""
    path.write_text(json.dumps(settings))
    path.chmod(0o600)
    with pytest.raises(ValueError):
        online.start()
    online.ready.assert_not_called()
    online.launch.assert_not_called()


def test_no_file_or_unsafe_permissions(setup_tunnel):
    online, path, settings = setup_tunnel
    with pytest.raises(FileNotFoundError):
        online.start()
    path.write_text(json.dumps(settings))
    path.chmod(0o644)
    with pytest.raises(ValueError):
        online.start()
    path.chmod(0o600)
    path.rename(path.with_suffix(".bak"))
    path.symlink_to(path.with_suffix(".bak"))
    with pytest.raises(OSError):
        online.start()
    online.launch.assert_not_called()


def test_only_protected_http(setup_tunnel, monkeypatch):
    online, path, settings = setup_tunnel
    path.write_text(json.dumps(settings))
    path.chmod(0o600)
    monkeypatch.setenv("TUNA_FILE_SERVER", ".")
    online.ready.return_value = False
    with pytest.raises(ValueError):
        online.start()
    online.launch.assert_not_called()
    online.ready.return_value = True
    online.start()
    args, env = online.launch.call_args.args
    assert args[1:] == [
        "http",
        "127.0.0.1:8501",
        "--subdomain=" + settings["subdomain"],
        "--https-redirect",
        "--inspect=false",
        "--log-level=error",
    ]
    assert set(env) == {"HOME", "PATH", "TUNA_API_KEY", "TUNA_BASIC_AUTH"}
    assert env["TUNA_BASIC_AUTH"] == settings["login"] + ":" + settings["password"]
    assert env["TUNA_API_KEY"] == settings["key"]


def test_configure_retries_only_invalid_field(setup_tunnel, monkeypatch, capsys):
    online, path, settings = setup_tunnel
    settings["password"] = secrets.token_hex(8)[:15]
    password = settings["password"]
    values = iter(
        [
            settings["key"],
            settings["login"],
            password[:14],
            password,
            password[::-1] + "x",
            password,
            password,
        ]
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        "builtins.input", lambda _: "https://example-test-1234.a.tuna.free/"
    )
    monkeypatch.setattr(online.getpass, "getpass", lambda _: next(values))
    online.configure()
    assert online.read_settings() == settings
    assert path.stat().st_mode & 0o777 == 0o600
    output = capsys.readouterr().out
    assert "Повторите ввод" in output and "не совпали" in output
    assert password not in output and settings["key"] not in output
    online.launch.assert_not_called()
