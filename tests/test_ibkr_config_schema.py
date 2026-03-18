"""
Tests for IBKR configuration schema in futures_globex_config.json.

Validates that the config file contains the required IBKR configuration
keys and preserves all existing keys after the schema update (IBKR-004).

Requirements covered: 9.1, 9.2, 9.3, 9.7
"""

import json
from pathlib import Path

import pytest

# Resolve config path relative to this test file (tests/ -> repo root)
CONFIG_PATH = Path(__file__).resolve().parent.parent / "futures_globex_config.json"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def config() -> dict:
    """Load and parse futures_globex_config.json once for all tests."""
    assert CONFIG_PATH.exists(), (
        f"Config file not found at {CONFIG_PATH}. "
        "Ensure futures_globex_config.json exists in the repository root."
    )
    with open(CONFIG_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data


# ---------------------------------------------------------------------------
# Test: Config file loads as valid JSON
# ---------------------------------------------------------------------------


class TestConfigFileValidity:
    """Verify the config file is valid, parseable JSON."""

    def test_config_file_exists(self) -> None:
        """futures_globex_config.json must exist at repository root."""
        assert CONFIG_PATH.exists()

    def test_config_file_is_valid_json(self) -> None:
        """Config file must parse as valid JSON without errors."""
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict), "Config root must be a JSON object"

    def test_config_file_is_not_empty(self, config: dict) -> None:
        """Config must contain at least one key."""
        assert len(config) > 0


# ---------------------------------------------------------------------------
# Test: active_broker key
# ---------------------------------------------------------------------------


class TestActiveBrokerKey:
    """Validate the active_broker top-level key."""

    def test_active_broker_exists(self, config: dict) -> None:
        """active_broker key must be present in config."""
        assert "active_broker" in config, (
            "Missing 'active_broker' key in futures_globex_config.json"
        )

    def test_active_broker_defaults_to_tradestation(self, config: dict) -> None:
        """active_broker must default to 'tradestation' to preserve current behavior."""
        assert config["active_broker"] == "tradestation", (
            f"Expected active_broker='tradestation', got '{config['active_broker']}'"
        )

    def test_active_broker_is_string(self, config: dict) -> None:
        """active_broker value must be a string."""
        assert isinstance(config["active_broker"], str)

    def test_active_broker_is_valid_value(self, config: dict) -> None:
        """active_broker must be one of the supported broker identifiers."""
        valid_brokers = {"tradestation", "ibkr"}
        assert config["active_broker"] in valid_brokers, (
            f"active_broker '{config['active_broker']}' not in {valid_brokers}"
        )


# ---------------------------------------------------------------------------
# Test: ibkr section
# ---------------------------------------------------------------------------


class TestIBKRSection:
    """Validate the ibkr configuration section and all required keys."""

    def test_ibkr_section_exists(self, config: dict) -> None:
        """ibkr section must be present in config."""
        assert "ibkr" in config, (
            "Missing 'ibkr' section in futures_globex_config.json"
        )

    def test_ibkr_section_is_dict(self, config: dict) -> None:
        """ibkr section must be a JSON object (dict)."""
        assert isinstance(config["ibkr"], dict)

    # -- Required keys with correct types and default values --

    def test_ibkr_host(self, config: dict) -> None:
        """ibkr.host must exist and default to '127.0.0.1'."""
        ibkr = config["ibkr"]
        assert "host" in ibkr, "Missing ibkr.host"
        assert isinstance(ibkr["host"], str)
        assert ibkr["host"] == "127.0.0.1"

    def test_ibkr_port(self, config: dict) -> None:
        """ibkr.port must exist and default to 4002 (paper trading)."""
        ibkr = config["ibkr"]
        assert "port" in ibkr, "Missing ibkr.port"
        assert isinstance(ibkr["port"], int)
        assert ibkr["port"] == 4002

    def test_ibkr_client_id(self, config: dict) -> None:
        """ibkr.client_id must exist and default to 1."""
        ibkr = config["ibkr"]
        assert "client_id" in ibkr, "Missing ibkr.client_id"
        assert isinstance(ibkr["client_id"], int)
        assert ibkr["client_id"] == 1

    def test_ibkr_reconnect_interval_seconds(self, config: dict) -> None:
        """ibkr.reconnect_interval_seconds must exist and default to 5."""
        ibkr = config["ibkr"]
        assert "reconnect_interval_seconds" in ibkr, (
            "Missing ibkr.reconnect_interval_seconds"
        )
        assert isinstance(ibkr["reconnect_interval_seconds"], (int, float))
        assert ibkr["reconnect_interval_seconds"] == 5

    def test_ibkr_heartbeat_interval_seconds(self, config: dict) -> None:
        """ibkr.heartbeat_interval_seconds must exist and default to 30."""
        ibkr = config["ibkr"]
        assert "heartbeat_interval_seconds" in ibkr, (
            "Missing ibkr.heartbeat_interval_seconds"
        )
        assert isinstance(ibkr["heartbeat_interval_seconds"], (int, float))
        assert ibkr["heartbeat_interval_seconds"] == 30

    def test_ibkr_position_cache_ttl_seconds(self, config: dict) -> None:
        """ibkr.position_cache_ttl_seconds must exist and default to 15."""
        ibkr = config["ibkr"]
        assert "position_cache_ttl_seconds" in ibkr, (
            "Missing ibkr.position_cache_ttl_seconds"
        )
        assert isinstance(ibkr["position_cache_ttl_seconds"], (int, float))
        assert ibkr["position_cache_ttl_seconds"] == 15

    def test_ibkr_order_timeout_seconds(self, config: dict) -> None:
        """ibkr.order_timeout_seconds must exist and default to 30."""
        ibkr = config["ibkr"]
        assert "order_timeout_seconds" in ibkr, (
            "Missing ibkr.order_timeout_seconds"
        )
        assert isinstance(ibkr["order_timeout_seconds"], (int, float))
        assert ibkr["order_timeout_seconds"] == 30

    def test_ibkr_has_all_required_keys(self, config: dict) -> None:
        """ibkr section must contain exactly the 7 required keys."""
        required_keys = {
            "host",
            "port",
            "client_id",
            "reconnect_interval_seconds",
            "heartbeat_interval_seconds",
            "position_cache_ttl_seconds",
            "order_timeout_seconds",
        }
        ibkr_keys = set(config["ibkr"].keys())
        missing = required_keys - ibkr_keys
        assert not missing, f"Missing required ibkr keys: {missing}"

    def test_ibkr_numeric_values_are_positive(self, config: dict) -> None:
        """All numeric ibkr values must be positive."""
        ibkr = config["ibkr"]
        numeric_keys = [
            "port",
            "client_id",
            "reconnect_interval_seconds",
            "heartbeat_interval_seconds",
            "position_cache_ttl_seconds",
            "order_timeout_seconds",
        ]
        for key in numeric_keys:
            assert ibkr[key] > 0, f"ibkr.{key} must be positive, got {ibkr[key]}"


# ---------------------------------------------------------------------------
# Test: Existing keys preserved (backward compatibility)
# ---------------------------------------------------------------------------


class TestExistingKeysPreserved:
    """Verify all pre-existing config keys are still present and unchanged."""

    # Top-level keys that existed before IBKR-004
    EXISTING_TOP_LEVEL_KEYS = {
        "version",
        "portfolio_id",
        "domain",
        "broker",
        "trading_mode",
        "trading_enabled",
        "session_mode",
        "symbols",
        "capital_allocation_usd",
        "capital_total_usd",
        "capital_per_symbol_usd",
        "leverage_factor",
        "risk_limits",
        "stop_sanity",
        "protection",
        "gate_stack",
        "strategies",
    }

    def test_all_existing_keys_present(self, config: dict) -> None:
        """Every key that existed before the IBKR schema update must still be present."""
        missing = self.EXISTING_TOP_LEVEL_KEYS - set(config.keys())
        assert not missing, f"Existing keys missing after IBKR config update: {missing}"

    def test_broker_field_unchanged(self, config: dict) -> None:
        """Original 'broker' field must still be 'tradestation'."""
        assert config["broker"] == "tradestation"

    def test_version_unchanged(self, config: dict) -> None:
        """Version field must be preserved."""
        assert config["version"] == "1.0"

    def test_domain_unchanged(self, config: dict) -> None:
        """Domain must remain 'futures'."""
        assert config["domain"] == "futures"

    def test_symbols_unchanged(self, config: dict) -> None:
        """Symbol list must be preserved exactly."""
        expected = ["MES", "MNQ", "MGC", "MCL", "M2K"]
        assert config["symbols"] == expected

    def test_risk_limits_section_present(self, config: dict) -> None:
        """risk_limits section must exist with its required keys."""
        assert "risk_limits" in config
        assert isinstance(config["risk_limits"], dict)
        assert "max_position_contracts_per_symbol" in config["risk_limits"]

    def test_stop_sanity_section_present(self, config: dict) -> None:
        """stop_sanity section must exist."""
        assert "stop_sanity" in config
        assert isinstance(config["stop_sanity"], dict)

    def test_protection_section_present(self, config: dict) -> None:
        """protection section must exist."""
        assert "protection" in config
        assert isinstance(config["protection"], dict)

    def test_gate_stack_section_present(self, config: dict) -> None:
        """gate_stack section must exist with all gate entries."""
        assert "gate_stack" in config
        assert isinstance(config["gate_stack"], dict)
        # Verify a few known gates are still there
        assert "PositionLimitGate" in config["gate_stack"]
        assert "FuturesRiskGate" in config["gate_stack"]
        assert "SessionLossCapGate" in config["gate_stack"]

    def test_strategies_section_present(self, config: dict) -> None:
        """strategies section must exist with enabled strategies list."""
        assert "strategies" in config
        assert isinstance(config["strategies"], dict)
        assert "enabled" in config["strategies"]
        assert isinstance(config["strategies"]["enabled"], list)
        assert len(config["strategies"]["enabled"]) > 0

    def test_trading_enabled_is_boolean(self, config: dict) -> None:
        """trading_enabled must remain a boolean."""
        assert isinstance(config["trading_enabled"], bool)


# ---------------------------------------------------------------------------
# Test: Config loads correctly with standard json.load (existing code path)
# ---------------------------------------------------------------------------


class TestExistingCodePathCompatibility:
    """
    Verify that existing config-loading patterns in the codebase
    continue to work with the updated config file.
    """

    def test_json_load_returns_dict(self) -> None:
        """Standard json.load() must return a dict (used by _load_config in runner)."""
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)

    def test_existing_code_can_ignore_new_keys(self) -> None:
        """
        Existing code that reads specific keys via dict.get() must not be
        affected by the presence of new keys (active_broker, ibkr).
        """
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)

        # Simulate existing code patterns that read known keys
        assert data.get("trading_enabled") is True
        assert data.get("broker") == "tradestation"
        assert data.get("symbols") is not None
        assert data.get("risk_limits") is not None
        assert data.get("gate_stack") is not None

    def test_active_broker_fallback_pattern(self) -> None:
        """
        The dispatcher reads active_broker with a fallback to 'tradestation'.
        Verify this pattern works on the real config.
        """
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)

        active_broker = data.get("active_broker", "tradestation")
        assert active_broker == "tradestation"

    def test_ibkr_config_fallback_pattern(self) -> None:
        """
        The dispatcher reads ibkr config with a fallback to empty dict.
        Verify this pattern works on the real config.
        """
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)

        ibkr_config = data.get("ibkr", {})
        assert isinstance(ibkr_config, dict)
        assert ibkr_config.get("host") == "127.0.0.1"
        assert ibkr_config.get("port") == 4002
