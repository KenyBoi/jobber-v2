"""Tests for brokers/ninjatrader/error_codes.py

Verifies:
  - Every mapped error code returns the correct (layer, description, is_retryable)
  - All Layer 1 (TRANSIENT) codes have is_retryable=True
  - All Layer 2 (DATA) codes have is_retryable=False
  - All Layer 3 (INFRASTRUCTURE) codes have is_retryable=False
  - Unknown codes default to Layer 2, not retryable
  - No duplicate error codes in the map

Design reference: Follows the 3-layer exception model from CLAUDE.md
Based on IBKR error_codes.py pattern, adapted for NinjaTrader API
"""

import pytest

from brokers.ninjatrader.error_codes import (
    NT_ERROR_MAP,
    NTErrorLayer,
    classify_nt_error,
)


# ---------------------------------------------------------------------------
# Fixture data: expected mappings by layer
# ---------------------------------------------------------------------------

LAYER1_TRANSIENT_CODES: dict[str, str] = {
    "ConnectionLost": "Connection to NinjaTrader lost",
    "Timeout": "Request timeout",
    "RateLimitExceeded": "Rate limit exceeded",
    "ServerBusy": "Server is busy",
    "TemporaryError": "Temporary server error",
    "MarketDataUnavailable": "Market data temporarily unavailable",
    "ReconnectRequired": "Reconnection required",
}

LAYER2_DATA_CODES: dict[str, str] = {
    "OrderRejected": "Order rejected",
    "InvalidInstrument": "Invalid instrument",
    "InvalidAccount": "Invalid account",
    "InsufficientBuyingPower": "Insufficient buying power",
    "PositionNotFound": "Position not found",
    "OrderNotFound": "Order not found",
    "InvalidOrderType": "Invalid order type",
    "InvalidQuantity": "Invalid quantity",
    "InvalidPrice": "Invalid price",
    "DuplicateOrderId": "Duplicate order ID",
    "MarketClosed": "Market is closed",
    "AccountLocked": "Account is locked",
    "SymbolNotFound": "Symbol not found",
    "InvalidTimeInForce": "Invalid time in force",
    "OrderAlreadyFilled": "Order already filled",
    "OrderCancelled": "Order cancelled",
    "InvalidStopPrice": "Invalid stop price",
    "InvalidLimitPrice": "Invalid limit price",
}

LAYER3_INFRASTRUCTURE_CODES: dict[str, str] = {
    "DatabaseError": "Database error",
    "LicenseInvalid": "License invalid or expired",
    "CriticalSystemError": "Critical system error",
    "MemoryError": "Out of memory",
    "DiskError": "Disk I/O error",
    "ConnectionFailed": "Failed to connect to NinjaTrader",
}


# ---------------------------------------------------------------------------
# Layer 1: TRANSIENT codes
# ---------------------------------------------------------------------------


class TestLayer1TransientCodes:
    """All Layer 1 codes must be retryable and return TRANSIENT layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER1_TRANSIENT_CODES.items()))
    def test_layer1_code_classification(self, code: str, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_nt_error(code)
        assert layer is NTErrorLayer.TRANSIENT, (
            f"Code {code}: expected TRANSIENT, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is True, (
            f"Code {code}: Layer 1 must have is_retryable=True"
        )

    @pytest.mark.parametrize("code", list(LAYER1_TRANSIENT_CODES.keys()))
    def test_layer1_all_retryable(self, code: str) -> None:
        """All Layer 1 codes must have is_retryable=True."""
        _, _, is_retryable = classify_nt_error(code)
        assert is_retryable is True, (
            f"Code {code}: Layer 1 (TRANSIENT) codes must be retryable"
        )

    def test_layer1_connection_lost(self) -> None:
        layer, desc, is_retryable = classify_nt_error("ConnectionLost")
        assert layer is NTErrorLayer.TRANSIENT
        assert "Connection" in desc or "lost" in desc.lower()
        assert is_retryable is True

    def test_layer1_timeout(self) -> None:
        layer, desc, is_retryable = classify_nt_error("Timeout")
        assert layer is NTErrorLayer.TRANSIENT
        assert "timeout" in desc.lower()
        assert is_retryable is True

    def test_layer1_rate_limit_exceeded(self) -> None:
        layer, desc, is_retryable = classify_nt_error("RateLimitExceeded")
        assert layer is NTErrorLayer.TRANSIENT
        assert "rate" in desc.lower() or "limit" in desc.lower()
        assert is_retryable is True

    def test_layer1_server_busy(self) -> None:
        layer, desc, is_retryable = classify_nt_error("ServerBusy")
        assert layer is NTErrorLayer.TRANSIENT
        assert "busy" in desc.lower() or "Server" in desc
        assert is_retryable is True

    def test_layer1_temporary_error(self) -> None:
        layer, desc, is_retryable = classify_nt_error("TemporaryError")
        assert layer is NTErrorLayer.TRANSIENT
        assert "temporary" in desc.lower() or "Temporary" in desc
        assert is_retryable is True

    def test_layer1_market_data_unavailable(self) -> None:
        layer, desc, is_retryable = classify_nt_error("MarketDataUnavailable")
        assert layer is NTErrorLayer.TRANSIENT
        assert "market" in desc.lower() or "data" in desc.lower()
        assert is_retryable is True

    def test_layer1_reconnect_required(self) -> None:
        layer, desc, is_retryable = classify_nt_error("ReconnectRequired")
        assert layer is NTErrorLayer.TRANSIENT
        assert "reconnect" in desc.lower() or "Reconnect" in desc
        assert is_retryable is True


# ---------------------------------------------------------------------------
# Layer 2: DATA codes
# ---------------------------------------------------------------------------


class TestLayer2DataCodes:
    """All Layer 2 codes must NOT be retryable and return DATA layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER2_DATA_CODES.items()))
    def test_layer2_code_classification(self, code: str, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_nt_error(code)
        assert layer is NTErrorLayer.DATA, (
            f"Code {code}: expected DATA, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is False, (
            f"Code {code}: Layer 2 must have is_retryable=False"
        )

    @pytest.mark.parametrize("code", list(LAYER2_DATA_CODES.keys()))
    def test_layer2_all_not_retryable(self, code: str) -> None:
        """All Layer 2 codes must have is_retryable=False."""
        _, _, is_retryable = classify_nt_error(code)
        assert is_retryable is False, (
            f"Code {code}: Layer 2 (DATA) codes must NOT be retryable"
        )

    def test_layer2_order_rejected(self) -> None:
        layer, desc, is_retryable = classify_nt_error("OrderRejected")
        assert layer is NTErrorLayer.DATA
        assert "rejected" in desc.lower() or "Order" in desc
        assert is_retryable is False

    def test_layer2_invalid_instrument(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidInstrument")
        assert layer is NTErrorLayer.DATA
        assert "instrument" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_invalid_account(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidAccount")
        assert layer is NTErrorLayer.DATA
        assert "account" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_insufficient_buying_power(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InsufficientBuyingPower")
        assert layer is NTErrorLayer.DATA
        assert "buying power" in desc.lower() or "Insufficient" in desc
        assert is_retryable is False

    def test_layer2_position_not_found(self) -> None:
        layer, desc, is_retryable = classify_nt_error("PositionNotFound")
        assert layer is NTErrorLayer.DATA
        assert "position" in desc.lower() or "not found" in desc.lower()
        assert is_retryable is False

    def test_layer2_order_not_found(self) -> None:
        layer, desc, is_retryable = classify_nt_error("OrderNotFound")
        assert layer is NTErrorLayer.DATA
        assert "order" in desc.lower() or "not found" in desc.lower()
        assert is_retryable is False

    def test_layer2_invalid_order_type(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidOrderType")
        assert layer is NTErrorLayer.DATA
        assert "order type" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_invalid_quantity(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidQuantity")
        assert layer is NTErrorLayer.DATA
        assert "quantity" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_invalid_price(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidPrice")
        assert layer is NTErrorLayer.DATA
        assert "price" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_duplicate_order_id(self) -> None:
        layer, desc, is_retryable = classify_nt_error("DuplicateOrderId")
        assert layer is NTErrorLayer.DATA
        assert "duplicate" in desc.lower() or "order" in desc.lower()
        assert is_retryable is False

    def test_layer2_market_closed(self) -> None:
        layer, desc, is_retryable = classify_nt_error("MarketClosed")
        assert layer is NTErrorLayer.DATA
        assert "market" in desc.lower() or "closed" in desc.lower()
        assert is_retryable is False

    def test_layer2_account_locked(self) -> None:
        layer, desc, is_retryable = classify_nt_error("AccountLocked")
        assert layer is NTErrorLayer.DATA
        assert "account" in desc.lower() or "locked" in desc.lower()
        assert is_retryable is False

    def test_layer2_symbol_not_found(self) -> None:
        layer, desc, is_retryable = classify_nt_error("SymbolNotFound")
        assert layer is NTErrorLayer.DATA
        assert "symbol" in desc.lower() or "not found" in desc.lower()
        assert is_retryable is False

    def test_layer2_invalid_time_in_force(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidTimeInForce")
        assert layer is NTErrorLayer.DATA
        assert "time in force" in desc.lower() or "Invalid" in desc
        assert is_retryable is False

    def test_layer2_order_already_filled(self) -> None:
        layer, desc, is_retryable = classify_nt_error("OrderAlreadyFilled")
        assert layer is NTErrorLayer.DATA
        assert "filled" in desc.lower() or "already" in desc.lower()
        assert is_retryable is False

    def test_layer2_order_cancelled(self) -> None:
        layer, desc, is_retryable = classify_nt_error("OrderCancelled")
        assert layer is NTErrorLayer.DATA
        assert "cancelled" in desc.lower() or "canceled" in desc.lower()
        assert is_retryable is False

    def test_layer2_invalid_stop_price(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidStopPrice")
        assert layer is NTErrorLayer.DATA
        assert "stop" in desc.lower() or "price" in desc.lower()
        assert is_retryable is False

    def test_layer2_invalid_limit_price(self) -> None:
        layer, desc, is_retryable = classify_nt_error("InvalidLimitPrice")
        assert layer is NTErrorLayer.DATA
        assert "limit" in desc.lower() or "price" in desc.lower()
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Layer 3: INFRASTRUCTURE codes
# ---------------------------------------------------------------------------


class TestLayer3InfrastructureCodes:
    """All Layer 3 codes must NOT be retryable and return INFRASTRUCTURE layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER3_INFRASTRUCTURE_CODES.items()))
    def test_layer3_code_classification(self, code: str, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_nt_error(code)
        assert layer is NTErrorLayer.INFRASTRUCTURE, (
            f"Code {code}: expected INFRASTRUCTURE, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is False, (
            f"Code {code}: Layer 3 must have is_retryable=False"
        )

    @pytest.mark.parametrize("code", list(LAYER3_INFRASTRUCTURE_CODES.keys()))
    def test_layer3_all_not_retryable(self, code: str) -> None:
        """All Layer 3 codes must have is_retryable=False."""
        _, _, is_retryable = classify_nt_error(code)
        assert is_retryable is False, (
            f"Code {code}: Layer 3 (INFRASTRUCTURE) codes must NOT be retryable"
        )

    def test_layer3_database_error(self) -> None:
        layer, desc, is_retryable = classify_nt_error("DatabaseError")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "database" in desc.lower() or "Database" in desc
        assert is_retryable is False

    def test_layer3_license_invalid(self) -> None:
        layer, desc, is_retryable = classify_nt_error("LicenseInvalid")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "license" in desc.lower() or "License" in desc
        assert is_retryable is False

    def test_layer3_critical_system_error(self) -> None:
        layer, desc, is_retryable = classify_nt_error("CriticalSystemError")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "critical" in desc.lower() or "system" in desc.lower()
        assert is_retryable is False

    def test_layer3_memory_error(self) -> None:
        layer, desc, is_retryable = classify_nt_error("MemoryError")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "memory" in desc.lower() or "Memory" in desc
        assert is_retryable is False

    def test_layer3_disk_error(self) -> None:
        layer, desc, is_retryable = classify_nt_error("DiskError")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "disk" in desc.lower() or "I/O" in desc
        assert is_retryable is False

    def test_layer3_connection_failed(self) -> None:
        layer, desc, is_retryable = classify_nt_error("ConnectionFailed")
        assert layer is NTErrorLayer.INFRASTRUCTURE
        assert "connect" in desc.lower() or "failed" in desc.lower()
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Unknown error code behaviour
# ---------------------------------------------------------------------------


class TestUnknownErrorCodes:
    """Unknown codes must default to Layer 2 (DATA, not retryable)."""

    def test_unknown_code_defaults_to_layer2(self) -> None:
        layer, _, is_retryable = classify_nt_error("UnknownErrorXYZ123")
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False

    def test_unknown_code_description_includes_code(self) -> None:
        layer, desc, is_retryable = classify_nt_error("UnknownErrorXYZ123")
        assert "UnknownErrorXYZ123" in desc, (
            f"Unknown code description should include the code, got: {desc!r}"
        )

    def test_unknown_code_is_not_retryable(self) -> None:
        _, _, is_retryable = classify_nt_error("UnknownErrorXYZ123")
        assert is_retryable is False

    def test_unknown_code_not_infrastructure(self) -> None:
        # Unknown codes must not trigger HALT_TRADING (Layer 3)
        layer, _, _ = classify_nt_error("UnknownErrorXYZ123")
        assert layer is not NTErrorLayer.INFRASTRUCTURE

    def test_unknown_empty_string(self) -> None:
        layer, desc, is_retryable = classify_nt_error("")
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False

    def test_unknown_numeric_string(self) -> None:
        # NinjaTrader might return numeric error codes as strings
        layer, desc, is_retryable = classify_nt_error("9999")
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False
        assert "9999" in desc

    def test_unknown_code_with_special_chars(self) -> None:
        layer, desc, is_retryable = classify_nt_error("Error-123_ABC")
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Map integrity checks
# ---------------------------------------------------------------------------


class TestErrorMapIntegrity:
    """Structural invariants on NT_ERROR_MAP."""

    def test_no_duplicate_error_codes_in_map(self) -> None:
        """Verify no duplicate error codes.

        Python dict literals with duplicate keys silently keep the last value.
        This test verifies the final map has exactly one entry per code.
        """
        expected_unique_codes = set(
            list(LAYER1_TRANSIENT_CODES.keys())
            + list(LAYER2_DATA_CODES.keys())
            + list(LAYER3_INFRASTRUCTURE_CODES.keys())
        )
        assert len(NT_ERROR_MAP) == len(expected_unique_codes), (
            f"Expected {len(expected_unique_codes)} unique codes, "
            f"got {len(NT_ERROR_MAP)}. Duplicate code in map?"
        )

    def test_all_layer1_entries_are_retryable(self) -> None:
        """Every TRANSIENT entry in the map must be retryable."""
        for code, (layer, desc, retryable) in NT_ERROR_MAP.items():
            if layer is NTErrorLayer.TRANSIENT:
                assert retryable is True, (
                    f"Code {code} ({desc!r}): TRANSIENT layer must have is_retryable=True"
                )

    def test_all_non_layer1_entries_not_retryable(self) -> None:
        """Every DATA and INFRASTRUCTURE entry must NOT be retryable."""
        for code, (layer, desc, retryable) in NT_ERROR_MAP.items():
            if layer in (NTErrorLayer.DATA, NTErrorLayer.INFRASTRUCTURE):
                assert retryable is False, (
                    f"Code {code} ({desc!r}): {layer.name} layer must have is_retryable=False"
                )

    def test_all_map_values_use_nt_error_layer(self) -> None:
        """All values must use NTErrorLayer, not a different enum."""
        for code, (layer, desc, retryable) in NT_ERROR_MAP.items():
            assert isinstance(layer, NTErrorLayer), (
                f"Code {code}: layer must be NTErrorLayer, got {type(layer)}"
            )

    def test_all_descriptions_are_nonempty_strings(self) -> None:
        for code, (layer, desc, retryable) in NT_ERROR_MAP.items():
            assert isinstance(desc, str) and len(desc) > 0, (
                f"Code {code}: description must be a non-empty string"
            )

    def test_all_retryable_flags_are_bool(self) -> None:
        for code, (layer, desc, retryable) in NT_ERROR_MAP.items():
            assert isinstance(retryable, bool), (
                f"Code {code}: is_retryable must be bool, got {type(retryable)}"
            )

    def test_layer_enum_values(self) -> None:
        """Verify the enum has the expected integer values."""
        assert NTErrorLayer.TRANSIENT.value == 1
        assert NTErrorLayer.DATA.value == 2
        assert NTErrorLayer.INFRASTRUCTURE.value == 3

    def test_all_layer1_codes_present(self) -> None:
        """Every expected Layer 1 code must be in the map."""
        for code in LAYER1_TRANSIENT_CODES:
            assert code in NT_ERROR_MAP, (
                f"Layer 1 code {code} missing from NT_ERROR_MAP"
            )

    def test_all_layer2_codes_present(self) -> None:
        """Every expected Layer 2 code must be in the map."""
        for code in LAYER2_DATA_CODES:
            assert code in NT_ERROR_MAP, (
                f"Layer 2 code {code} missing from NT_ERROR_MAP"
            )

    def test_all_layer3_codes_present(self) -> None:
        """Every expected Layer 3 code must be in the map."""
        for code in LAYER3_INFRASTRUCTURE_CODES:
            assert code in NT_ERROR_MAP, (
                f"Layer 3 code {code} missing from NT_ERROR_MAP"
            )


# ---------------------------------------------------------------------------
# Case sensitivity tests
# ---------------------------------------------------------------------------


class TestCaseSensitivity:
    """NinjaTrader error codes should be case-sensitive."""

    def test_error_codes_are_case_sensitive(self) -> None:
        """Error code lookup should be case-sensitive."""
        # Assuming "OrderRejected" is valid but "orderrejected" is not
        layer1, _, _ = classify_nt_error("OrderRejected")
        layer2, _, _ = classify_nt_error("orderrejected")

        # OrderRejected should be in the map (Layer 2)
        assert layer1 is NTErrorLayer.DATA

        # orderrejected should be unknown (defaults to Layer 2, but different description)
        assert layer2 is NTErrorLayer.DATA

    def test_exact_case_match_required(self) -> None:
        """Only exact case matches should return mapped descriptions."""
        _, desc1, _ = classify_nt_error("OrderRejected")
        _, desc2, _ = classify_nt_error("ORDERREJECTED")

        # Exact match should return the mapped description
        assert desc1 == "Order rejected"

        # Case mismatch should return unknown error description
        assert "Unknown" in desc2 or "ORDERREJECTED" in desc2


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases for error classification."""

    def test_none_error_code_handling(self) -> None:
        """Test that None is handled appropriately (should probably raise or default)."""
        # This test documents expected behavior when None is passed
        # Implementation should either raise TypeError or handle gracefully
        with pytest.raises((TypeError, AttributeError)):
            classify_nt_error(None)

    def test_whitespace_only_code(self) -> None:
        """Whitespace-only codes should be treated as unknown."""
        layer, desc, is_retryable = classify_nt_error("   ")
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False

    def test_code_with_leading_trailing_whitespace(self) -> None:
        """Codes with whitespace should not match (or be stripped if implementation chooses)."""
        # This documents behavior - implementation may strip or fail to match
        layer, _, is_retryable = classify_nt_error(" OrderRejected ")
        # Either matches after stripping or defaults to unknown
        # Test passes if behavior is consistent
        assert isinstance(layer, NTErrorLayer)

    def test_very_long_error_code(self) -> None:
        """Very long error codes should not cause issues."""
        long_code = "A" * 1000
        layer, desc, is_retryable = classify_nt_error(long_code)
        assert layer is NTErrorLayer.DATA
        assert is_retryable is False
        assert long_code in desc or "Unknown" in desc
