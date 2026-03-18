from __future__ import annotations

from brokers.ninjatrader.config import (
    MIN_BRIDGE_SECRET_LENGTH,
    load_config,
    validate_bridge_identity,
    validate_config,
)


def test_load_config_reads_bridge_auth_and_allowlists_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("NINJATRADER_BRIDGE_AUTH_MODE", "shared_secret")
    monkeypatch.setenv("NINJATRADER_BRIDGE_SHARED_SECRET", "s" * MIN_BRIDGE_SECRET_LENGTH)
    monkeypatch.setenv("NINJATRADER_ACCOUNT_ALLOWLIST", "Sim101, Sim102, Sim101")
    monkeypatch.setenv("NINJATRADER_CONNECTION_ALLOWLIST", "Primary, Backup")
    monkeypatch.setenv("NINJATRADER_CONNECTION_NAME", "Primary")

    config = load_config()

    assert config["auth_mode"] == "shared_secret"
    assert config["shared_secret"] == "s" * MIN_BRIDGE_SECRET_LENGTH
    assert config["account_allowlist"] == ("Sim101", "Sim102")
    assert config["connection_allowlist"] == ("Primary", "Backup")
    assert config["connection_name"] == "Primary"


def test_validate_config_rejects_shared_secret_mode_without_long_enough_secret() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": 36974,
            "mode": "paper",
            "auth_mode": "shared_secret",
            "shared_secret": "short-secret",
        }
    )

    assert is_valid is False
    assert reason == f"shared_secret must be a string with at least {MIN_BRIDGE_SECRET_LENGTH} characters"


def test_validate_config_rejects_signed_handshake_without_signing_key() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": 36974,
            "mode": "paper",
            "auth_mode": "signed_handshake",
            "signing_key": "tiny",
        }
    )

    assert is_valid is False
    assert reason == f"signing_key must be a string with at least {MIN_BRIDGE_SECRET_LENGTH} characters"


def test_validate_config_rejects_static_account_outside_allowlist() -> None:
    is_valid, reason = validate_config(
        {
            "host": "127.0.0.1",
            "port": 36974,
            "mode": "paper",
            "auth_mode": "shared_secret",
            "shared_secret": "s" * MIN_BRIDGE_SECRET_LENGTH,
            "account": "Live001",
            "account_allowlist": ("Sim101", "Sim102"),
        }
    )

    assert is_valid is False
    assert reason == "Configured account 'Live001' is not in account_allowlist"


def test_validate_bridge_identity_requires_and_enforces_allowed_account_name() -> None:
    config = load_config(
        {
            "account_allowlist": ("Sim101",),
            "connection_allowlist": ("Primary",),
        }
    )

    is_valid, reason = validate_bridge_identity(
        config,
        account_name=None,
        connection_name="Primary",
    )
    assert is_valid is False
    assert reason == "account_name is required when account_allowlist is configured"

    is_valid, reason = validate_bridge_identity(
        config,
        account_name="Live001",
        connection_name="Primary",
    )
    assert is_valid is False
    assert reason == "account_name 'Live001' is not allowed"


def test_validate_bridge_identity_rejects_connection_name_outside_allowlist() -> None:
    config = load_config(
        {
            "connection_allowlist": ("Primary", "Backup"),
        }
    )

    is_valid, reason = validate_bridge_identity(
        config,
        account_name="Sim101",
        connection_name="Disallowed",
    )

    assert is_valid is False
    assert reason == "connection_name 'Disallowed' is not allowed"


def test_validate_bridge_identity_accepts_allowed_account_and_connection() -> None:
    config = load_config(
        {
            "auth_mode": "signed_handshake",
            "signing_key": "k" * MIN_BRIDGE_SECRET_LENGTH,
            "signing_key_id": "nt-bridge-key-1",
            "account_allowlist": ("Sim101",),
            "connection_allowlist": ("Primary",),
        }
    )

    is_valid, reason = validate_config(config)
    assert is_valid is True
    assert reason == ""

    identity_valid, identity_reason = validate_bridge_identity(
        config,
        account_name="Sim101",
        connection_name="Primary",
    )
    assert identity_valid is True
    assert identity_reason == ""
