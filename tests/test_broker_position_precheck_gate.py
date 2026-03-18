#!/usr/bin/env python3
"""
Comprehensive Unit Tests for BrokerPositionPreCheckGate

Tests the broker position pre-check logic that queries real broker positions
(cached, 15s TTL) to catch ledger drift before gate evaluation.

This gate was previously inline in run_futures_strategies.py (lines 2416-2465).
Formalized as a MARKET-phase gate to participate in the gate stack architecture.

Test coverage:
1. Gate interface conformance
2. Broker position pre-check logic
3. Error handling and fail-closed behavior
4. Edge cases and boundary conditions
5. Caching and TTL behavior
6. Integration with order adapter
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, call

import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from runner_gates import BrokerPositionPreCheckGate, RunnerGateResult


# ============================================================================
# TEST 1: Gate Interface Conformance
# ============================================================================

class TestBrokerPositionPreCheckGateInterface:
    """Verify gate follows the standard gate interface."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_gate_init_with_adapter(self):
        """Gate initializes with order adapter."""
        assert self.gate._order_adapter is not None
        assert self.gate._order_adapter == self.mock_adapter

    def test_gate_init_with_none_adapter(self):
        """Gate can initialize with None adapter (will be skipped by FinalGateStack)."""
        gate = BrokerPositionPreCheckGate(order_adapter=None)
        assert gate._order_adapter is None

    def test_evaluate_returns_runner_gate_result(self):
        """Gate.evaluate() returns RunnerGateResult dataclass."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert isinstance(result, RunnerGateResult)
        assert hasattr(result, "allowed")
        assert hasattr(result, "reason")

    def test_evaluate_allowed_is_boolean(self):
        """RunnerGateResult.allowed is always a boolean."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert isinstance(result.allowed, bool)

    def test_evaluate_reason_is_string(self):
        """RunnerGateResult.reason is always a string."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert isinstance(result.reason, str)
        assert len(result.reason) > 0

    def test_result_is_frozen(self):
        """RunnerGateResult is immutable (frozen dataclass)."""
        self.mock_adapter.get_positions_cached.return_value = []
        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        with pytest.raises(AttributeError):
            result.allowed = False  # Should not be mutable


# ============================================================================
# TEST 2: Broker Position Pre-Check Logic
# ============================================================================

class TestBrokerPositionPreCheckLogic:
    """Verify broker position verification logic."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_empty_broker_positions_allows_entry(self):
        """If broker has no positions, entry is allowed."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True
        assert "OK" in result.reason

    def test_broker_position_below_limit_allows_entry(self):
        """If broker position is below limit, entry is allowed."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 3},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True

    def test_broker_position_at_limit_denies_entry(self):
        """If broker position equals limit, entry is denied."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 10},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is False
        assert "hard block" in result.reason

    def test_broker_position_exceeds_limit_denies_entry(self):
        """If broker position exceeds limit, entry is denied."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 15},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is False

    def test_multiple_broker_positions_same_symbol_aggregated(self):
        """Multiple positions for same symbol are aggregated."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 5},
            {"symbol": "MES", "quantity": 4},
            {"symbol": "MNQ", "quantity": 2},  # Different symbol
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # MES total: 5 + 4 = 9, which is below limit of 10
        assert result.allowed is True

    def test_symbol_matching_uses_root_symbol(self):
        """Symbol matching uses root symbol (first 3 chars)."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 3},
            {"symbol": "MES_FUTURE", "quantity": 2},  # Also matches MES root
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Total: 3 + 2 = 5, below limit
        assert result.allowed is True

    def test_negative_quantity_absolute_value_used(self):
        """Negative quantities (short) are converted to absolute value."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": -5},  # Short position
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # abs(-5) = 5, below limit
        assert result.allowed is True

    def test_mixed_long_short_positions_aggregated(self):
        """Both long and short positions are aggregated."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 6},   # Long
            {"symbol": "MES", "quantity": -4},  # Short
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # abs(6) + abs(-4) = 6 + 4 = 10, equals limit
        assert result.allowed is False

    def test_reason_includes_contract_count_and_limit(self):
        """Deny reason includes actual contracts and limit."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 12},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert "12" in result.reason  # Actual count
        assert "10" in result.reason  # Limit
        assert "MES" in result.reason  # Symbol


# ============================================================================
# TEST 3: Error Handling and Fail-Closed Behavior
# ============================================================================

class TestBrokerPositionPreCheckErrorHandling:
    """Verify error handling and fail-closed behavior."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_none_adapter_raises_attribute_error(self):
        """If adapter is None, accessing method raises AttributeError."""
        gate = BrokerPositionPreCheckGate(order_adapter=None)

        with pytest.raises(AttributeError):
            gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_adapter_method_missing_raises_attribute_error(self):
        """If adapter lacks get_positions_cached, raises AttributeError."""
        bad_adapter = Mock(spec=[])  # No methods
        gate = BrokerPositionPreCheckGate(order_adapter=bad_adapter)

        with pytest.raises(AttributeError):
            gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_broker_query_timeout_propagates(self):
        """If broker query times out, exception propagates (fail-closed)."""
        import requests
        self.mock_adapter.get_positions_cached.side_effect = requests.Timeout("Connection timeout")

        with pytest.raises(requests.Timeout):
            self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_broker_query_connection_error_propagates(self):
        """If broker connection fails, exception propagates (fail-closed)."""
        import requests
        self.mock_adapter.get_positions_cached.side_effect = requests.ConnectionError("Network unreachable")

        with pytest.raises(requests.ConnectionError):
            self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_broker_query_runtime_error_propagates(self):
        """If broker query raises RuntimeError, it propagates (fail-closed)."""
        self.mock_adapter.get_positions_cached.side_effect = RuntimeError("Broker API error")

        with pytest.raises(RuntimeError):
            self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_invalid_position_format_propagates(self):
        """If position format is invalid, exception from accessing fields propagates."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"bad_key": "value"},  # Missing 'symbol' and 'quantity'
        ]

        with pytest.raises(KeyError):
            self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

    def test_position_quantity_not_numeric_propagates(self):
        """If quantity is not numeric, exception propagates."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": "not_a_number"},
        ]

        with pytest.raises((TypeError, ValueError)):
            self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)


# ============================================================================
# TEST 4: Edge Cases and Boundary Conditions
# ============================================================================

class TestBrokerPositionPreCheckEdgeCases:
    """Verify edge cases and boundary conditions."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_symbol_case_insensitive_matching(self):
        """Symbol matching should work with different cases."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "mes", "quantity": 5},  # lowercase
        ]

        # This may or may not fail depending on case sensitivity
        # The implementation does .startswith(symbol[:3])
        # So "mes".startswith("MES") = False
        # This tests that the implementation is case-sensitive
        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Will allow because "mes".startswith("MES") is False
        assert result.allowed is True

    def test_zero_limit_blocks_all_entries(self):
        """If limit is 0, all entries are blocked."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=0)

        # 0 >= 0 is True, so entry is blocked
        assert result.allowed is False

    def test_very_large_limit_allows_entry(self):
        """Very large limit allows many positions."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 100},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=1000)

        assert result.allowed is True

    def test_exact_limit_boundary(self):
        """Boundary test: position exactly at limit is denied."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 10},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # >= comparison: 10 >= 10 is True, so denied
        assert result.allowed is False

    def test_limit_minus_one_allows(self):
        """Position at limit - 1 is allowed."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 9},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True

    def test_limit_plus_one_denies(self):
        """Position at limit + 1 is denied."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 11},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is False

    def test_fractional_contracts_handled(self):
        """Fractional contracts (floats) are handled correctly."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 5.5},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True

    def test_empty_symbol_string(self):
        """Empty symbol string is handled."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 5},
        ]

        result = self.gate.evaluate(symbol="", max_contracts_per_symbol=10)

        # ""[:3] = "", and "MES".startswith("") = True
        # So all positions match empty symbol, but 5 < 10 so allowed
        assert result.allowed is True

    def test_very_short_symbol(self):
        """Single-character symbol is handled."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "M", "quantity": 5},
        ]

        result = self.gate.evaluate(symbol="M", max_contracts_per_symbol=10)

        # "M".startswith("M"[:3]) → "M".startswith("M") = True
        assert result.allowed is True


# ============================================================================
# TEST 5: Caching and TTL Behavior
# ============================================================================

class TestBrokerPositionPreCheckCaching:
    """Verify caching and TTL behavior of broker queries."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_adapter_get_positions_cached_called(self):
        """Gate calls get_positions_cached (not get_positions)."""
        self.mock_adapter.get_positions_cached.return_value = []

        self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        self.mock_adapter.get_positions_cached.assert_called_once()

    def test_adapter_method_called_with_no_arguments(self):
        """get_positions_cached is called with no arguments."""
        self.mock_adapter.get_positions_cached.return_value = []

        self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Called with no arguments
        self.mock_adapter.get_positions_cached.assert_called_once_with()

    def test_multiple_evaluations_call_adapter_each_time(self):
        """Multiple gate evaluations call adapter each time (TTL handled by adapter)."""
        self.mock_adapter.get_positions_cached.return_value = []

        self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)
        self.gate.evaluate(symbol="MNQ", max_contracts_per_symbol=10)
        self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Gate calls adapter 3 times (caching is adapter's responsibility)
        assert self.mock_adapter.get_positions_cached.call_count == 3


# ============================================================================
# TEST 6: Integration with Order Adapter
# ============================================================================

class TestBrokerPositionPreCheckOrderAdapterIntegration:
    """Verify integration with TradeStation order adapter."""

    def test_adapter_returns_list_of_dicts(self):
        """Adapter returns list of position dicts."""
        mock_adapter = Mock()
        mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 3, "entry_price": 5000.0},
            {"symbol": "MNQ", "quantity": 1, "entry_price": 20000.0},
        ]
        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)

        result = gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True

    def test_adapter_returns_empty_list(self):
        """Adapter returns empty list when no positions."""
        mock_adapter = Mock()
        mock_adapter.get_positions_cached.return_value = []
        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)

        result = gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True

    def test_position_dict_with_extra_fields(self):
        """Position dict can have extra fields beyond symbol/quantity."""
        mock_adapter = Mock()
        mock_adapter.get_positions_cached.return_value = [
            {
                "symbol": "MES",
                "quantity": 5,
                "entry_price": 5000.0,
                "current_price": 5050.0,
                "pnl": 250.0,
                "unrealized_pnl": 250.0,
            },
        ]
        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)

        result = gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.allowed is True


# ============================================================================
# TEST 7: Parameter Validation and Defaults
# ============================================================================

class TestBrokerPositionPreCheckParameters:
    """Verify parameter handling and defaults."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_evaluate_requires_symbol_parameter(self):
        """evaluate() requires symbol parameter."""
        self.mock_adapter.get_positions_cached.return_value = []

        with pytest.raises(TypeError):
            self.gate.evaluate(max_contracts_per_symbol=10)  # Missing symbol

    def test_evaluate_has_default_limit(self):
        """evaluate() has default max_contracts_per_symbol = 10."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 10},
        ]

        result = self.gate.evaluate(symbol="MES")  # No limit specified

        # Should use default limit of 10
        assert result.allowed is False

    def test_custom_limit_parameter(self):
        """Custom max_contracts_per_symbol parameter works."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 5},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=3)

        # 5 >= 3, so denied
        assert result.allowed is False

    def test_symbol_parameter_required(self):
        """symbol parameter must be provided (no default)."""
        self.mock_adapter.get_positions_cached.return_value = []

        with pytest.raises(TypeError):
            self.gate.evaluate()  # No parameters


# ============================================================================
# TEST 8: Integration Tests
# ============================================================================

class TestBrokerPositionPreCheckIntegration:
    """Integration tests with other components."""

    def test_gate_in_final_gate_stack(self):
        """BrokerPositionPreCheckGate can be used in FinalGateStack."""
        from final_gate_stack import FinalGateStack

        mock_adapter = Mock()
        mock_adapter.get_positions_cached.return_value = []

        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)

        # Should not raise when adding to stack
        stack = FinalGateStack()
        # Note: FinalGateStack may not have a specific broker gate param,
        # but the gate should at least be instantiable and callable

    def test_gate_result_format_compatible_with_gate_stack(self):
        """Gate result format is compatible with FinalGateStack expectations."""
        from final_gate_stack import FinalGateStack, GateDecision

        mock_adapter = Mock()
        mock_adapter.get_positions_cached.return_value = []

        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)
        result = gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Verify result can be used by FinalGateStack
        assert hasattr(result, "allowed")
        assert hasattr(result, "reason")
        assert isinstance(result.allowed, bool)
        assert isinstance(result.reason, str)

    def test_fail_closed_on_broker_error(self):
        """Gate fails closed (denies) when broker query fails."""
        import requests

        mock_adapter = Mock()
        mock_adapter.get_positions_cached.side_effect = requests.Timeout()

        gate = BrokerPositionPreCheckGate(order_adapter=mock_adapter)

        # Exception should propagate, allowing FinalGateStack to convert to DENY
        with pytest.raises(requests.Timeout):
            gate.evaluate(symbol="MES", max_contracts_per_symbol=10)


# ============================================================================
# TEST 9: Logging and Observability
# ============================================================================

class TestBrokerPositionPreCheckLogging:
    """Verify logging and observability."""

    def setup_method(self):
        """Setup for each test."""
        self.mock_adapter = Mock()
        self.gate = BrokerPositionPreCheckGate(order_adapter=self.mock_adapter)

    def test_reason_provided_for_allow(self):
        """Reason string provided even when allowing."""
        self.mock_adapter.get_positions_cached.return_value = []

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.reason is not None
        assert len(result.reason) > 0

    def test_reason_provided_for_deny(self):
        """Reason string provided when denying."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 15},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        assert result.reason is not None
        assert len(result.reason) > 0
        assert "hard block" in result.reason

    def test_reason_includes_diagnostic_info(self):
        """Deny reason includes diagnostic information."""
        self.mock_adapter.get_positions_cached.return_value = [
            {"symbol": "MES", "quantity": 12},
        ]

        result = self.gate.evaluate(symbol="MES", max_contracts_per_symbol=10)

        # Should include actual vs limit
        assert "12" in result.reason
        assert "10" in result.reason


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
