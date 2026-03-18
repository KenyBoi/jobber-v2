#!/usr/bin/env python3
"""
Tests for BrokerCapabilities — PROTECTIVE_EXIT_CONTRACT_V1

Covers:
  - Config loading with all flag combinations
  - Default-safe: missing config -> BROKER_REQUIRED, false
  - Entry permission logic: 6 scenarios
"""

import json
import os
import sys
import tempfile
import pytest

if os.environ.get('ALGOTRENDY_ENV') == 'production':
    raise RuntimeError("Tests must not run in production environment")

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from broker_capabilities import BrokerCapabilities


class TestBrokerCapabilitiesDefaults:
    """Test safe default behavior."""

    def test_default_protection_mode(self):
        bc = BrokerCapabilities()
        assert bc.get_protection_mode() == "BROKER_REQUIRED"

    def test_default_no_stop_support(self):
        bc = BrokerCapabilities()
        assert bc.supports_stop_orders() is False

    def test_default_entry_denied(self):
        bc = BrokerCapabilities()
        assert bc.is_entry_allowed_without_protection() is False

    def test_default_retry_settings(self):
        bc = BrokerCapabilities()
        assert bc.exit_retry_max_attempts == 10
        assert bc.exit_retry_max_seconds == 60
        assert bc.reconciliation_repair_enabled is True


class TestBrokerCapabilitiesConfigLoading:
    """Test loading from config files."""

    def test_load_from_real_config(self):
        bc = BrokerCapabilities.load_from_config("futures_globex_config.json")
        assert bc.get_protection_mode() == "BROKER_REQUIRED"
        assert bc.supports_stop_orders() is False
        assert bc.is_entry_allowed_without_protection() is False

    def test_load_missing_config_returns_safe_defaults(self):
        bc = BrokerCapabilities.load_from_config("/nonexistent/config.json")
        assert bc.get_protection_mode() == "BROKER_REQUIRED"
        assert bc.supports_stop_orders() is False

    def test_load_config_missing_protection_section(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"version": "1.0"}, f)
            f.flush()
            bc = BrokerCapabilities.load_from_config(f.name)
        os.unlink(f.name)
        assert bc.get_protection_mode() == "BROKER_REQUIRED"
        assert bc.supports_stop_orders() is False

    def test_load_config_all_flags(self):
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": True,
                "unsafe_allow_local_exits": True,
                "exit_retry_max_attempts": 5,
                "exit_retry_max_seconds": 30,
                "reconciliation_repair_enabled": False,
            }
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config, f)
            f.flush()
            bc = BrokerCapabilities.load_from_config(f.name)
        os.unlink(f.name)

        assert bc.get_protection_mode() == "LOCAL_ALLOWED"
        assert bc.supports_stop_orders() is True
        assert bc.unsafe_allow_local_exits is True
        assert bc.exit_retry_max_attempts == 5
        assert bc.exit_retry_max_seconds == 30
        assert bc.reconciliation_repair_enabled is False


class TestEntryPermission:
    """Test entry permission logic — 6 scenarios."""

    def test_broker_required_supported(self):
        """BROKER_REQUIRED + broker supports stops -> ALLOW"""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=True,
        )
        assert bc.is_entry_allowed_without_protection() is True

    def test_broker_required_unsupported_no_override(self):
        """BROKER_REQUIRED + no support + no override -> DENY"""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=False,
        )
        assert bc.is_entry_allowed_without_protection() is False

    def test_broker_required_unsupported_with_override(self):
        """BROKER_REQUIRED + no support + unsafe_allow -> ALLOW"""
        bc = BrokerCapabilities(
            protection_mode="BROKER_REQUIRED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=True,
        )
        assert bc.is_entry_allowed_without_protection() is True

    def test_local_allowed_supported(self):
        """LOCAL_ALLOWED + broker supports -> ALLOW"""
        bc = BrokerCapabilities(
            protection_mode="LOCAL_ALLOWED",
            broker_protection_supported=True,
        )
        assert bc.is_entry_allowed_without_protection() is True

    def test_local_allowed_unsupported(self):
        """LOCAL_ALLOWED + no broker support -> ALLOW"""
        bc = BrokerCapabilities(
            protection_mode="LOCAL_ALLOWED",
            broker_protection_supported=False,
        )
        assert bc.is_entry_allowed_without_protection() is True

    def test_local_allowed_no_override(self):
        """LOCAL_ALLOWED always allows regardless of override flag"""
        bc = BrokerCapabilities(
            protection_mode="LOCAL_ALLOWED",
            broker_protection_supported=False,
            unsafe_allow_local_exits=False,
        )
        assert bc.is_entry_allowed_without_protection() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
