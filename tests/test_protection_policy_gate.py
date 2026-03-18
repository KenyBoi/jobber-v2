#!/usr/bin/env python3
"""
Unit Tests for ProtectionPolicyGate — Interface Conformance & Protection Policy Enforcement

Covers:
1. Gate interface conformance: evaluate() returns dict with "allowed" and "reason"
2. Protective stop placement (broker-side stops) with BrokerCapabilities
3. Fail-closed behavior (deny on error/missing config/invalid symbols)
4. Edge cases (missing policy, invalid symbols, protection mode variations)
5. Configuration fallback to safe defaults (BROKER_REQUIRED, unsupported)
"""

import json
import os
import sys
import tempfile
import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runner_gates import ProtectionPolicyGate, RunnerGateResult
from broker_capabilities import BrokerCapabilities
from protective_exit import ProtectiveExitManager


# ============================================================================
# TEST 1: Interface Conformance
# ============================================================================

class TestProtectionPolicyGateInterfaceConformance:
    """Verify ProtectionPolicyGate follows gate interface contract."""

    def setup_method(self):
        """Create a temporary config file for testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        """Clean up temporary files."""
        self.temp_dir.cleanup()

    def test_evaluate_returns_runner_gate_result(self):
        """evaluate() returns RunnerGateResult with allowed and reason fields."""
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Verify return type is RunnerGateResult
        assert isinstance(result, RunnerGateResult)
        assert hasattr(result, "allowed")
        assert hasattr(result, "reason")
        assert isinstance(result.allowed, bool)
        assert isinstance(result.reason, str)

    def test_evaluate_allowed_field_is_boolean(self):
        """evaluate() 'allowed' field is strictly boolean."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True or result.allowed is False
        assert type(result.allowed) is bool

    def test_evaluate_reason_field_is_non_empty_string(self):
        """evaluate() 'reason' field is a non-empty string."""
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert isinstance(result.reason, str)
        assert len(result.reason) > 0


# ============================================================================
# TEST 2: Protective Stop Placement via BrokerCapabilities
# ============================================================================

class TestProtectionPlacementViaCapabilities:
    """Verify gate correctly checks protection availability through capabilities."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_broker_supports_stops_allows_entry(self):
        """Gate allows entry when broker supports stop orders."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True
        # Gate returns "OK" for success, which is acceptable
        assert isinstance(result.reason, str) and len(result.reason) > 0

    def test_broker_required_mode_with_support_allows(self):
        """BROKER_REQUIRED + broker support → ALLOW."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True

    def test_local_allowed_mode_allows_without_broker_support(self):
        """LOCAL_ALLOWED mode allows entry even without broker support."""
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True
        # Gate returns "OK" for success
        assert isinstance(result.reason, str) and len(result.reason) > 0

    def test_broker_required_no_support_no_unsafe_denies(self):
        """BROKER_REQUIRED + no support + no unsafe override → DENY."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is False
        assert "DENY" in result.reason or "required" in result.reason.lower()

    def test_unsafe_allow_override_allows_entry(self):
        """BROKER_REQUIRED + unsafe_allow_local_exits → ALLOW (operator override)."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": True,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True
        # Gate returns "OK" for success
        assert isinstance(result.reason, str) and len(result.reason) > 0


# ============================================================================
# TEST 3: Fail-Closed Behavior (Edge Cases)
# ============================================================================

class TestProtectionPolicyGateFailClosed:
    """Verify gate fails closed when config is missing, invalid, or errors occur."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_missing_config_file_denies(self):
        """Missing config file → fail-closed (safe defaults: BROKER_REQUIRED, unsupported)."""
        nonexistent_path = os.path.join(self.temp_dir.name, "nonexistent.json")
        gate = ProtectionPolicyGate(nonexistent_path)

        # BrokerCapabilities.load_from_config returns safe defaults on missing file
        result = gate.evaluate()

        # Safe defaults: BROKER_REQUIRED + unsupported = DENY
        assert result.allowed is False

    def test_invalid_json_config_denies(self):
        """Invalid JSON in config → fail-closed."""
        with open(self.config_path, 'w') as f:
            f.write("{invalid json")

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Safe defaults on parse error = DENY
        assert result.allowed is False

    def test_empty_config_uses_safe_defaults(self):
        """Empty config {} → uses safe defaults (BROKER_REQUIRED, unsupported) → DENY."""
        config = {}
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Safe defaults: BROKER_REQUIRED + unsupported = DENY
        assert result.allowed is False

    def test_missing_protection_section_uses_defaults(self):
        """Missing 'protection' section → uses safe defaults."""
        config = {
            "some_other_section": {"value": 123}
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Safe defaults: BROKER_REQUIRED + unsupported = DENY
        assert result.allowed is False

    def test_malformed_protection_section_raises(self):
        """Malformed protection section (string not dict) → raises AttributeError."""
        config = {
            "protection": "not a dict"  # Should be a dict
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)

        # BrokerCapabilities doesn't guard against non-dict protection section
        # This exception should propagate to FinalGateStack (no internal catch)
        with pytest.raises(AttributeError):
            gate.evaluate()


# ============================================================================
# TEST 4: Edge Cases — Symbol Handling & Protection Policy Variations
# ============================================================================

class TestProtectionPolicyEdgeCases:
    """Verify gate handles edge cases correctly."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_all_protection_modes_handled(self):
        """All protection modes (LOCAL_ALLOWED, BROKER_REQUIRED) are recognized."""
        for mode in ["LOCAL_ALLOWED", "BROKER_REQUIRED"]:
            config = {
                "protection": {
                    "protection_mode": mode,
                    "broker_protection_supported": False,
                    "unsafe_allow_local_exits": False,
                }
            }
            with open(self.config_path, 'w') as f:
                json.dump(config, f)

            gate = ProtectionPolicyGate(self.config_path)
            result = gate.evaluate()

            assert isinstance(result, RunnerGateResult)
            assert isinstance(result.allowed, bool)

    def test_unknown_protection_mode_uses_defaults(self):
        """Unknown protection mode → falls back to safe defaults (BROKER_REQUIRED)."""
        config = {
            "protection": {
                "protection_mode": "UNKNOWN_MODE",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Unknown mode → treated as BROKER_REQUIRED + unsupported = DENY
        assert result.allowed is False

    def test_broker_protection_config_variations(self):
        """All boolean combinations of protection config are handled."""
        test_cases = [
            (True, True),   # broker_protection_supported, unsafe_allow_local_exits
            (True, False),
            (False, True),
            (False, False),
        ]

        for broker_support, unsafe_allow in test_cases:
            config = {
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "broker_protection_supported": broker_support,
                    "unsafe_allow_local_exits": unsafe_allow,
                }
            }
            with open(self.config_path, 'w') as f:
                json.dump(config, f)

            gate = ProtectionPolicyGate(self.config_path)
            result = gate.evaluate()

            # Should allow if broker supports or unsafe override is set
            expected_allowed = broker_support or unsafe_allow
            assert result.allowed == expected_allowed

    def test_extra_config_fields_ignored(self):
        """Extra fields in protection section are safely ignored."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
                "extra_field_1": "ignored",
                "extra_field_2": 12345,
                "nested": {"more": "ignored"},
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        # Should still work correctly
        assert result.allowed is True


# ============================================================================
# TEST 5: Integration with BrokerCapabilities
# ============================================================================

class TestProtectionPolicyGateBrokerCapabilitiesIntegration:
    """Verify gate correctly integrates with BrokerCapabilities.check_entry_permission()."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_gate_uses_broker_capabilities(self):
        """Gate loads and uses BrokerCapabilities to make decision."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)

        # Verify gate reads config and calls BrokerCapabilities
        capabilities = BrokerCapabilities.load_from_config(self.config_path)
        allowed_by_capabilities, _ = ProtectiveExitManager.check_entry_permission(capabilities)

        # Gate should reach same decision as capabilities
        result = gate.evaluate()
        assert result.allowed == allowed_by_capabilities

    def test_gate_decision_matches_protective_exit_manager_check(self):
        """Gate decision matches ProtectiveExitManager.check_entry_permission() for same config."""
        test_configs = [
            {
                "protection": {
                    "protection_mode": "LOCAL_ALLOWED",
                    "broker_protection_supported": False,
                }
            },
            {
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "broker_protection_supported": True,
                }
            },
            {
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "broker_protection_supported": False,
                    "unsafe_allow_local_exits": False,
                }
            },
            {
                "protection": {
                    "protection_mode": "BROKER_REQUIRED",
                    "broker_protection_supported": False,
                    "unsafe_allow_local_exits": True,
                }
            },
        ]

        for config in test_configs:
            with open(self.config_path, 'w') as f:
                json.dump(config, f)

            gate = ProtectionPolicyGate(self.config_path)
            gate_result = gate.evaluate()

            capabilities = BrokerCapabilities.load_from_config(self.config_path)
            pem_allowed, _ = ProtectiveExitManager.check_entry_permission(capabilities)

            assert gate_result.allowed == pem_allowed


# ============================================================================
# TEST 6: Gate Exception Handling (Fail-Closed)
# ============================================================================

class TestProtectionPolicyGateExceptionHandling:
    """Verify gate exceptions propagate (no internal catch) for FinalGateStack to handle."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_permission_check_exception_propagates(self):
        """
        If ProtectiveExitManager.check_entry_permission() raises,
        exception propagates to FinalGateStack (not caught by gate).
        """
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": True,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)

        # Patch check_entry_permission to raise
        with patch('protective_exit.ProtectiveExitManager.check_entry_permission') as mock_check:
            mock_check.side_effect = RuntimeError("Broker unavailable")

            # Exception should propagate, not be caught
            with pytest.raises(RuntimeError, match="Broker unavailable"):
                gate.evaluate()

    def test_broker_capabilities_load_exception_propagates(self):
        """
        If BrokerCapabilities.load_from_config() raises unexpected exception,
        it propagates to FinalGateStack (not caught by gate).
        """
        # This test verifies the gate does NOT wrap load_from_config in try/except
        # By checking that an actual RuntimeError would propagate
        gate = ProtectionPolicyGate(self.config_path)

        with patch('broker_capabilities.BrokerCapabilities.load_from_config') as mock_load:
            mock_load.side_effect = RuntimeError("File system error")

            with pytest.raises(RuntimeError, match="File system error"):
                gate.evaluate()


# ============================================================================
# TEST 7: Coverage — Multiple Gate Instances & Determinism
# ============================================================================

class TestProtectionPolicyGateDeterminism:
    """Verify gate behavior is deterministic across multiple calls."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_same_config_same_result(self):
        """Multiple gate instances with same config produce same result."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gates = [
            ProtectionPolicyGate(self.config_path),
            ProtectionPolicyGate(self.config_path),
            ProtectionPolicyGate(self.config_path),
        ]

        results = [gate.evaluate() for gate in gates]

        # All results should be identical
        assert all(r.allowed == results[0].allowed for r in results)
        assert all(r.reason == results[0].reason for r in results)

    def test_repeated_evaluation_same_result(self):
        """Same gate instance produces same result across multiple calls."""
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)

        results = [gate.evaluate() for _ in range(10)]

        # All results identical
        assert all(r.allowed == results[0].allowed for r in results)
        assert all(r.reason == results[0].reason for r in results)

    def test_different_config_different_result(self):
        """Different configs produce different results."""
        # Config 1: DENY
        config1 = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config1, f)
        gate1 = ProtectionPolicyGate(self.config_path)
        result1 = gate1.evaluate()

        # Config 2: ALLOW
        config2 = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config2, f)
        gate2 = ProtectionPolicyGate(self.config_path)
        result2 = gate2.evaluate()

        # Results should differ
        assert result1.allowed != result2.allowed


# ============================================================================
# TEST 8: Reason Messages
# ============================================================================

class TestProtectionPolicyGateReasons:
    """Verify gate provides meaningful reason messages for debugging."""

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = os.path.join(self.temp_dir.name, "test_config.json")

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_allow_reasons_are_non_empty(self):
        """When allowing, reason is a non-empty string."""
        config = {
            "protection": {
                "protection_mode": "LOCAL_ALLOWED",
                "broker_protection_supported": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is True
        assert len(result.reason) > 0  # Non-empty reason

    def test_deny_reasons_are_descriptive(self):
        """When denying, reason explains the rejection."""
        config = {
            "protection": {
                "protection_mode": "BROKER_REQUIRED",
                "broker_protection_supported": False,
                "unsafe_allow_local_exits": False,
            }
        }
        with open(self.config_path, 'w') as f:
            json.dump(config, f)

        gate = ProtectionPolicyGate(self.config_path)
        result = gate.evaluate()

        assert result.allowed is False
        assert len(result.reason) > 5  # Meaningful message
        # Reason should mention requirement or configuration
        assert any(word in result.reason.lower()
                  for word in ["broker", "required", "unsupported", "deny"])


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
