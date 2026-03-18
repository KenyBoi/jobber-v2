from __future__ import annotations

import json
from pathlib import Path

from brokers.rithmic.config import load_rithmic_config
from brokers.rithmic.protocol_client import RithmicProtocolClient


def test_load_rithmic_config_prefers_environment(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "rithmic_config.json"
    config_path.write_text(
        json.dumps(
            {
                "email": "file@example.com",
                "password": "file-password",
                "system_name": "File System",
                "websocket_url": "wss://file.example.test",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("RITHMIC_EMAIL", "env@example.com")
    monkeypatch.setenv("RITHMIC_PASSWORD", "env-password")
    monkeypatch.setenv("RITHMIC_SYSTEM_NAME", "Env System")
    monkeypatch.setenv("RITHMIC_WEBSOCKET_URL", "wss://env.example.test")

    config = load_rithmic_config(str(config_path))

    assert config["email"] == "env@example.com"
    assert config["password"] == "env-password"
    assert config["system_name"] == "Env System"
    assert config["websocket_url"] == "wss://env.example.test"


def test_protocol_client_prefers_env_websocket_url(monkeypatch) -> None:
    monkeypatch.setenv("RITHMIC_WEBSOCKET_URL", "wss://env.example.test")

    client = RithmicProtocolClient(
        email="user@example.com",
        password="secret",
        system_name="Env System",
    )

    assert client.websocket_url == "wss://env.example.test"
