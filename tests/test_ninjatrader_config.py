from __future__ import annotations

from brokers.ninjatrader.config import (
    DEFAULT_LIVE_PORT,
    DEFAULT_SIM_PORT,
    get_api_base_url,
    is_paper_mode,
    load_config,
    validate_config,
)


def test_load_config_uses_paper_defaults() -> None:
    config = load_config()

    assert config["host"] == "127.0.0.1"
    assert config["mode"] == "paper"
    assert config["port"] == DEFAULT_SIM_PORT
    assert config["timeout_seconds"] == 30
    assert config["heartbeat_interval_seconds"] == 30


def test_load_config_environment_overrides_input_dict(monkeypatch) -> None:
    monkeypatch.setenv("NINJATRADER_HOST", "10.0.0.5")
    monkeypatch.setenv("NINJATRADER_MODE", "live")
    monkeypatch.setenv("NINJATRADER_TIMEOUT", "45")

    config = load_config(
        {
            "host": "127.0.0.1",
            "mode": "paper",
            "port": DEFAULT_SIM_PORT,
            "timeout_seconds": 10,
        }
    )

    assert config["host"] == "10.0.0.5"
    assert config["mode"] == "live"
    assert config["timeout_seconds"] == 45.0
    assert config["port"] == DEFAULT_SIM_PORT


def test_load_config_live_mode_without_port_uses_live_default() -> None:
    config = load_config({"mode": "live"})

    assert config["port"] == DEFAULT_LIVE_PORT


def test_validate_config_accepts_normalized_live_config() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": DEFAULT_LIVE_PORT,
            "mode": "live",
            "timeout_seconds": 5,
            "reconnect_interval_seconds": 1,
            "heartbeat_interval_seconds": 10,
            "position_cache_ttl_seconds": 2,
            "order_timeout_seconds": 8,
            "account": "Sim101",
        }
    )

    assert is_valid is True
    assert reason == ""


def test_validate_config_rejects_invalid_mode() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": DEFAULT_SIM_PORT,
            "mode": "replay",
        }
    )

    assert is_valid is False
    assert reason == 'mode must be "live" or "paper"'


def test_validate_config_rejects_boolean_numeric_values() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": True,
            "mode": "paper",
            "timeout_seconds": False,
        }
    )

    assert is_valid is False
    assert reason == "port must be an integer"


def test_get_api_base_url_uses_host_and_port() -> None:
    assert get_api_base_url({"host": "localhost", "port": 45000}) == "http://localhost:45000"


def test_is_paper_mode_reports_mode() -> None:
    assert is_paper_mode({"mode": "paper"}) is True
    assert is_paper_mode({"mode": "live"}) is False
