"""
Tests for Guardrails AI Trade Intent Validators

TASK: INFRA-002 - Guardrails AI Validators for Trade Intents

Tests cover:
1. Valid trade intents pass validation
2. Invalid side values are rejected
3. Invalid contracts (0, negative, >10) are rejected
4. Invalid symbols are rejected
5. Edge cases and error message clarity
"""

import pytest
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from infrastructure.guardrails_validators import (
    validate_trade_intent,
    validate_trade_intent_detailed,
    TradeIntentSchema,
    TradeIntentGuard,
    ValidationResult,
    VALID_SYMBOLS,
    VALID_SIDES,
    VALID_ORDER_TYPES,
    MIN_CONTRACTS,
    MAX_CONTRACTS,
    get_valid_symbols,
    get_valid_sides,
    get_valid_order_types,
    get_contract_limits,
)


# =============================================================================
# TEST FIXTURES
# =============================================================================

@pytest.fixture
def valid_market_intent():
    """Valid market order intent."""
    return {
        "side": "BUY",
        "contracts": 2,
        "symbol": "ES",
        "order_type": "MARKET",
    }


@pytest.fixture
def valid_limit_intent():
    """Valid limit order intent."""
    return {
        "side": "SELL",
        "contracts": 5,
        "symbol": "NQ",
        "order_type": "LIMIT",
        "limit_price": 18500.00,
    }


@pytest.fixture
def valid_stop_intent():
    """Valid stop order intent."""
    return {
        "side": "BUY",
        "contracts": 1,
        "symbol": "MES",
        "order_type": "STOP",
        "stop_price": 5000.00,
    }


# =============================================================================
# VALID INTENT TESTS
# =============================================================================

class TestValidIntents:
    """Tests for valid trade intents."""

    def test_valid_market_buy_intent(self, valid_market_intent):
        """Valid market BUY intent should pass validation."""
        is_valid, error_msg = validate_trade_intent(valid_market_intent)
        assert is_valid is True
        assert error_msg == ""

    def test_valid_market_sell_intent(self):
        """Valid market SELL intent should pass validation."""
        intent = {
            "side": "SELL",
            "contracts": 3,
            "symbol": "NQ",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is True
        assert error_msg == ""

    def test_valid_limit_intent(self, valid_limit_intent):
        """Valid limit order intent should pass validation."""
        is_valid, error_msg = validate_trade_intent(valid_limit_intent)
        assert is_valid is True
        assert error_msg == ""

    def test_valid_stop_intent(self, valid_stop_intent):
        """Valid stop order intent should pass validation."""
        is_valid, error_msg = validate_trade_intent(valid_stop_intent)
        assert is_valid is True
        assert error_msg == ""

    def test_all_valid_symbols(self):
        """All defined valid symbols should pass validation."""
        for symbol in VALID_SYMBOLS:
            intent = {
                "side": "BUY",
                "contracts": 1,
                "symbol": symbol,
                "order_type": "MARKET",
            }
            is_valid, error_msg = validate_trade_intent(intent)
            assert is_valid is True, f"Symbol {symbol} should be valid: {error_msg}"

    def test_min_contracts(self):
        """Minimum contract count (1) should pass validation."""
        intent = {
            "side": "BUY",
            "contracts": MIN_CONTRACTS,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is True
        assert error_msg == ""

    def test_max_contracts(self):
        """Maximum contract count (10) should pass validation."""
        intent = {
            "side": "BUY",
            "contracts": MAX_CONTRACTS,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is True
        assert error_msg == ""

    def test_all_valid_order_types(self):
        """All defined valid order types should pass validation."""
        for order_type in VALID_ORDER_TYPES:
            intent = {
                "side": "BUY",
                "contracts": 1,
                "symbol": "ES",
                "order_type": order_type,
            }
            is_valid, error_msg = validate_trade_intent(intent)
            assert is_valid is True, f"Order type {order_type} should be valid: {error_msg}"

    def test_lowercase_symbol_accepted(self):
        """Lowercase symbols should be accepted and normalized."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "es",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is True

    def test_extra_fields_allowed(self):
        """Extra fields should be allowed for extensibility."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
            "strategy_id": "test_strategy",
            "reason": "test entry",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is True


# =============================================================================
# INVALID SIDE TESTS
# =============================================================================

class TestInvalidSide:
    """Tests for invalid side values."""

    def test_invalid_side_rejected(self):
        """Invalid side value should be rejected."""
        intent = {
            "side": "INVALID",
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "side" in error_msg.lower()

    def test_empty_side_rejected(self):
        """Empty side should be rejected."""
        intent = {
            "side": "",
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "side" in error_msg.lower()

    def test_none_side_rejected(self):
        """None side should be rejected."""
        intent = {
            "side": None,
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_lowercase_side_rejected(self):
        """Lowercase side (without normalization) should be rejected."""
        intent = {
            "side": "buy",  # Should be "BUY"
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_numeric_side_rejected(self):
        """Numeric side should be rejected."""
        intent = {
            "side": 1,
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_missing_side_rejected(self):
        """Missing side field should be rejected."""
        intent = {
            "contracts": 1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "side" in error_msg.lower()


# =============================================================================
# INVALID CONTRACTS TESTS
# =============================================================================

class TestInvalidContracts:
    """Tests for invalid contract values."""

    def test_zero_contracts_rejected(self):
        """Zero contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 0,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "contracts" in error_msg.lower()

    def test_negative_contracts_rejected(self):
        """Negative contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": -1,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "contracts" in error_msg.lower()

    def test_large_negative_contracts_rejected(self):
        """Large negative contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": -100,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_contracts_exceeds_max_rejected(self):
        """Contracts exceeding max (10) should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 11,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "contracts" in error_msg.lower() or "10" in error_msg

    def test_very_large_contracts_rejected(self):
        """Very large contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1000,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_float_contracts_rejected(self):
        """Float contracts should be rejected (must be integer)."""
        intent = {
            "side": "BUY",
            "contracts": 1.5,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_string_contracts_rejected(self):
        """String contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": "2",
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_none_contracts_rejected(self):
        """None contracts should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": None,
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_missing_contracts_rejected(self):
        """Missing contracts field should be rejected."""
        intent = {
            "side": "BUY",
            "symbol": "ES",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False


# =============================================================================
# INVALID SYMBOL TESTS
# =============================================================================

class TestInvalidSymbol:
    """Tests for invalid symbol values."""

    def test_invalid_symbol_rejected(self):
        """Invalid symbol should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "XYZ",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "symbol" in error_msg.lower()

    def test_empty_symbol_rejected(self):
        """Empty symbol should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "",
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_none_symbol_rejected(self):
        """None symbol should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": None,
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_numeric_symbol_rejected(self):
        """Numeric symbol should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": 123,
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_missing_symbol_rejected(self):
        """Missing symbol field should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False

    def test_partial_symbol_rejected(self):
        """Partial/similar symbol should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "ESS",  # Not valid, even though similar
            "order_type": "MARKET",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False


# =============================================================================
# INVALID ORDER TYPE TESTS
# =============================================================================

class TestInvalidOrderType:
    """Tests for invalid order type values."""

    def test_invalid_order_type_rejected(self):
        """Invalid order type should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "ES",
            "order_type": "INVALID",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        assert "order_type" in error_msg.lower()

    def test_lowercase_order_type_rejected(self):
        """Lowercase order type should be rejected."""
        intent = {
            "side": "BUY",
            "contracts": 1,
            "symbol": "ES",
            "order_type": "market",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False


# =============================================================================
# EDGE CASES AND ERROR MESSAGE TESTS
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error message clarity."""

    def test_none_intent_rejected(self):
        """None intent should be rejected with clear message."""
        is_valid, error_msg = validate_trade_intent(None)
        assert is_valid is False
        assert "none" in error_msg.lower() or "cannot" in error_msg.lower()

    def test_empty_dict_rejected(self):
        """Empty dictionary should be rejected."""
        is_valid, error_msg = validate_trade_intent({})
        assert is_valid is False
        assert "empty" in error_msg.lower() or "cannot" in error_msg.lower()

    def test_non_dict_rejected(self):
        """Non-dictionary input should be rejected."""
        is_valid, error_msg = validate_trade_intent("not a dict")
        assert is_valid is False
        assert "dictionary" in error_msg.lower()

    def test_list_input_rejected(self):
        """List input should be rejected."""
        is_valid, error_msg = validate_trade_intent([{"side": "BUY"}])
        assert is_valid is False

    def test_multiple_errors_reported(self):
        """Multiple validation errors should be reported."""
        intent = {
            "side": "INVALID",
            "contracts": 0,
            "symbol": "XYZ",
            "order_type": "INVALID",
        }
        is_valid, error_msg = validate_trade_intent(intent)
        assert is_valid is False
        # Should report at least one error
        assert len(error_msg) > 0

    def test_detailed_validation_returns_list(self):
        """Detailed validation should return list of errors."""
        intent = {
            "side": "INVALID",
            "contracts": 0,
            "symbol": "ES",
        }
        is_valid, errors = validate_trade_intent_detailed(intent)
        assert is_valid is False
        assert isinstance(errors, list)
        assert len(errors) > 0
        # Each error should have field and message
        for error in errors:
            assert "field" in error
            assert "message" in error


# =============================================================================
# GUARD CLASS TESTS
# =============================================================================

class TestTradeIntentGuard:
    """Tests for TradeIntentGuard class."""

    def test_guard_valid_intent(self, valid_market_intent):
        """Guard should accept valid intent."""
        guard = TradeIntentGuard()
        result = guard.validate(valid_market_intent)
        assert result.is_valid is True
        assert result.error_message == ""
        assert result.validated_intent == valid_market_intent

    def test_guard_invalid_intent(self):
        """Guard should reject invalid intent."""
        guard = TradeIntentGuard()
        intent = {"side": "INVALID", "contracts": 0, "symbol": "XYZ"}
        result = guard.validate(intent)
        assert result.is_valid is False
        assert result.error_message != ""
        assert result.validated_intent is None

    def test_guard_boolean_context(self, valid_market_intent):
        """ValidationResult should work in boolean context."""
        guard = TradeIntentGuard()
        result = guard.validate(valid_market_intent)
        assert bool(result) is True

        bad_result = guard.validate({"side": "INVALID"})
        assert bool(bad_result) is False


# =============================================================================
# HELPER FUNCTION TESTS
# =============================================================================

class TestHelperFunctions:
    """Tests for helper functions."""

    def test_get_valid_symbols(self):
        """get_valid_symbols should return sorted list."""
        symbols = get_valid_symbols()
        assert isinstance(symbols, list)
        assert len(symbols) == len(VALID_SYMBOLS)
        assert symbols == sorted(symbols)
        assert "ES" in symbols
        assert "NQ" in symbols

    def test_get_valid_sides(self):
        """get_valid_sides should return sorted list."""
        sides = get_valid_sides()
        assert isinstance(sides, list)
        assert "BUY" in sides
        assert "SELL" in sides

    def test_get_valid_order_types(self):
        """get_valid_order_types should return sorted list."""
        order_types = get_valid_order_types()
        assert isinstance(order_types, list)
        assert "MARKET" in order_types
        assert "LIMIT" in order_types

    def test_get_contract_limits(self):
        """get_contract_limits should return dict with min and max."""
        limits = get_contract_limits()
        assert isinstance(limits, dict)
        assert "min" in limits
        assert "max" in limits
        assert limits["min"] == MIN_CONTRACTS
        assert limits["max"] == MAX_CONTRACTS


# =============================================================================
# SCHEMA VALIDATION TESTS
# =============================================================================

class TestTradeIntentSchema:
    """Tests for TradeIntentSchema Pydantic model."""

    def test_schema_creates_valid_instance(self):
        """Schema should create valid instance from dict."""
        schema = TradeIntentSchema(
            side="BUY",
            contracts=2,
            symbol="ES",
            order_type="MARKET",
        )
        assert schema.side.value == "BUY"
        assert schema.contracts == 2
        assert schema.symbol == "ES"
        assert schema.order_type.value == "MARKET"

    def test_schema_normalizes_symbol(self):
        """Schema should normalize lowercase symbol."""
        schema = TradeIntentSchema(
            side="BUY",
            contracts=1,
            symbol="es",
            order_type="MARKET",
        )
        assert schema.symbol == "ES"


# =============================================================================
# RUN TESTS
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
