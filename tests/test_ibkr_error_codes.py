"""Tests for brokers/ibkr/error_codes.py

Verifies:
  - Every mapped error code returns the correct (layer, description, is_retryable)
  - All Layer 1 (TRANSIENT) codes have is_retryable=True
  - All Layer 2 (DATA) codes have is_retryable=False
  - All Layer 3 (INFRASTRUCTURE) codes have is_retryable=False
  - Unknown codes default to Layer 2, not retryable
  - No duplicate error code 201 (judge fix W-3)

Design reference: design.md Section 11 -- Error Handling Matrix
"""

import pytest

from brokers.ibkr.error_codes import (
    IBKR_ERROR_MAP,
    IBKRErrorLayer,
    classify_ibkr_error,
)


# ---------------------------------------------------------------------------
# Fixture data: expected mappings by layer
# ---------------------------------------------------------------------------

LAYER1_TRANSIENT_CODES: dict[int, str] = {
    504:  "Not connected",
    1100: "Connectivity lost",
    1300: "Socket port reset",
    162:  "Pacing violation",
    2110: "Connectivity lost",
    1102: "Connectivity restored, data lost",
    2104: "Market data farm connection OK",
    2106: "HMDS data farm connection OK",
    2158: "Sec-def data farm connection OK",
}

LAYER2_DATA_CODES: dict[int, str] = {
    200:   "No security definition found",
    201:   "Order rejected",
    202:   "Order cancelled",
    203:   "Security not available",
    110:   "Price does not conform to min tick",
    135:   "Cannot find order",
    399:   "Order message threshold reached",
    10147: "OrderId already in use",
    10148: "Order cannot be cancelled (terminal state)",
    105:   "Order size too small",
    103:   "Duplicate order id",
    161:   "Cancel attempted when order not in cancellable state",
}

LAYER3_INFRASTRUCTURE_CODES: dict[int, str] = {
    502:   "Couldn't connect to TWS",
    503:   "TWS socket error",
    1101:  "Connectivity restored",
    2105:  "HMDS data farm disconnected",
    10225: "Bust event notification",
}


# ---------------------------------------------------------------------------
# Layer 1: TRANSIENT codes
# ---------------------------------------------------------------------------


class TestLayer1TransientCodes:
    """All Layer 1 codes must be retryable and return TRANSIENT layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER1_TRANSIENT_CODES.items()))
    def test_layer1_code_classification(self, code: int, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_ibkr_error(code)
        assert layer is IBKRErrorLayer.TRANSIENT, (
            f"Code {code}: expected TRANSIENT, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is True, (
            f"Code {code}: Layer 1 must have is_retryable=True"
        )

    @pytest.mark.parametrize("code", list(LAYER1_TRANSIENT_CODES.keys()))
    def test_layer1_all_retryable(self, code: int) -> None:
        """All Layer 1 codes must have is_retryable=True."""
        _, _, is_retryable = classify_ibkr_error(code)
        assert is_retryable is True, (
            f"Code {code}: Layer 1 (TRANSIENT) codes must be retryable"
        )

    def test_layer1_code_504_not_connected(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(504)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert "Not connected" in desc
        assert is_retryable is True

    def test_layer1_code_1100_connectivity_lost(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(1100)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True

    def test_layer1_code_1300_socket_port_reset(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(1300)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True

    def test_layer1_code_162_pacing_violation(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(162)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert "Pacing" in desc or "pacing" in desc.lower()
        assert is_retryable is True

    def test_layer1_code_2110_connectivity_lost(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(2110)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True

    def test_layer1_code_1102_connectivity_restored_data_lost(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(1102)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True
        # 1102 indicates data was lost -- still retryable (re-subscribe)
        assert "data lost" in desc.lower() or "data" in desc.lower()

    def test_layer1_code_2104_market_data_farm(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(2104)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True

    def test_layer1_code_2106_hmds_data_farm(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(2106)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True

    def test_layer1_code_2158_sec_def_farm(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(2158)
        assert layer is IBKRErrorLayer.TRANSIENT
        assert is_retryable is True


# ---------------------------------------------------------------------------
# Layer 2: DATA codes
# ---------------------------------------------------------------------------


class TestLayer2DataCodes:
    """All Layer 2 codes must NOT be retryable and return DATA layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER2_DATA_CODES.items()))
    def test_layer2_code_classification(self, code: int, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_ibkr_error(code)
        assert layer is IBKRErrorLayer.DATA, (
            f"Code {code}: expected DATA, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is False, (
            f"Code {code}: Layer 2 must have is_retryable=False"
        )

    @pytest.mark.parametrize("code", list(LAYER2_DATA_CODES.keys()))
    def test_layer2_all_not_retryable(self, code: int) -> None:
        """All Layer 2 codes must have is_retryable=False."""
        _, _, is_retryable = classify_ibkr_error(code)
        assert is_retryable is False, (
            f"Code {code}: Layer 2 (DATA) codes must NOT be retryable"
        )

    def test_layer2_code_200_no_security_definition(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(200)
        assert layer is IBKRErrorLayer.DATA
        assert "No security definition" in desc or "security" in desc.lower()
        assert is_retryable is False

    def test_layer2_code_201_order_rejected(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(201)
        assert layer is IBKRErrorLayer.DATA
        assert "Order rejected" in desc or "rejected" in desc.lower()
        assert is_retryable is False

    def test_layer2_code_202_order_cancelled(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(202)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_203_security_not_available(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(203)
        assert layer is IBKRErrorLayer.DATA
        assert "Security not available" in desc
        assert is_retryable is False

    def test_layer2_code_110_min_tick(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(110)
        assert layer is IBKRErrorLayer.DATA
        assert "tick" in desc.lower() or "Price" in desc
        assert is_retryable is False

    def test_layer2_code_135_cannot_find_order(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(135)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_399_order_message_threshold(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(399)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_10147_order_id_in_use(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(10147)
        assert layer is IBKRErrorLayer.DATA
        assert "OrderId" in desc or "order" in desc.lower()
        assert is_retryable is False

    def test_layer2_code_10148_order_terminal_state(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(10148)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_105_order_size_too_small(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(105)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_103_duplicate_order_id(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(103)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_layer2_code_161_cancel_not_cancellable(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(161)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Layer 3: INFRASTRUCTURE codes
# ---------------------------------------------------------------------------


class TestLayer3InfrastructureCodes:
    """All Layer 3 codes must NOT be retryable and return INFRASTRUCTURE layer."""

    @pytest.mark.parametrize("code,expected_desc", list(LAYER3_INFRASTRUCTURE_CODES.items()))
    def test_layer3_code_classification(self, code: int, expected_desc: str) -> None:
        layer, desc, is_retryable = classify_ibkr_error(code)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE, (
            f"Code {code}: expected INFRASTRUCTURE, got {layer}"
        )
        assert desc == expected_desc, (
            f"Code {code}: expected description {expected_desc!r}, got {desc!r}"
        )
        assert is_retryable is False, (
            f"Code {code}: Layer 3 must have is_retryable=False"
        )

    @pytest.mark.parametrize("code", list(LAYER3_INFRASTRUCTURE_CODES.keys()))
    def test_layer3_all_not_retryable(self, code: int) -> None:
        """All Layer 3 codes must have is_retryable=False."""
        _, _, is_retryable = classify_ibkr_error(code)
        assert is_retryable is False, (
            f"Code {code}: Layer 3 (INFRASTRUCTURE) codes must NOT be retryable"
        )

    def test_layer3_code_502_couldnt_connect(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(502)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE
        assert "connect" in desc.lower() or "TWS" in desc
        assert is_retryable is False

    def test_layer3_code_503_tws_socket_error(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(503)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE
        assert is_retryable is False

    def test_layer3_code_1101_connectivity_restored(self) -> None:
        # 1101 = connectivity restored (data maintained) -- infrastructure because
        # it signals a reconnect that the connection manager must handle
        layer, _, is_retryable = classify_ibkr_error(1101)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE
        assert is_retryable is False

    def test_layer3_code_2105_hmds_disconnected(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(2105)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE
        assert is_retryable is False

    def test_layer3_code_10225_bust_event(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(10225)
        assert layer is IBKRErrorLayer.INFRASTRUCTURE
        assert "Bust" in desc or "bust" in desc.lower()
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Unknown error code behaviour
# ---------------------------------------------------------------------------


class TestUnknownErrorCodes:
    """Unknown codes must default to Layer 2 (DATA, not retryable)."""

    def test_unknown_code_defaults_to_layer2(self) -> None:
        layer, _, is_retryable = classify_ibkr_error(9999)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False

    def test_unknown_code_description_includes_code(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(9999)
        assert "9999" in desc, (
            f"Unknown code description should include the code number, got: {desc!r}"
        )

    def test_unknown_code_is_not_retryable(self) -> None:
        _, _, is_retryable = classify_ibkr_error(9999)
        assert is_retryable is False

    def test_unknown_code_not_infrastructure(self) -> None:
        # Unknown codes must not trigger HALT_TRADING (Layer 3)
        layer, _, _ = classify_ibkr_error(9999)
        assert layer is not IBKRErrorLayer.INFRASTRUCTURE

    def test_unknown_code_zero(self) -> None:
        # Code 0 is not in the map (TWS uses 0 for messages, not errors)
        layer, desc, is_retryable = classify_ibkr_error(0)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False
        assert "0" in desc

    def test_unknown_code_large(self) -> None:
        layer, desc, is_retryable = classify_ibkr_error(99999)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False
        assert "99999" in desc

    def test_unknown_code_negative(self) -> None:
        # Defensive: negative codes are also unknown
        layer, desc, is_retryable = classify_ibkr_error(-1)
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False


# ---------------------------------------------------------------------------
# Map integrity checks
# ---------------------------------------------------------------------------


class TestErrorMapIntegrity:
    """Structural invariants on IBKR_ERROR_MAP."""

    def test_no_duplicate_error_codes_in_map(self) -> None:
        """Judge fix W-3: Verify no duplicate error codes.

        Python dict literals with duplicate keys silently keep the last value.
        This test verifies the final map has exactly one entry per code.
        The expected count is the number of unique codes listed in the map
        (26 distinct codes across all layers).
        """
        expected_unique_codes = set(
            list(LAYER1_TRANSIENT_CODES.keys())
            + list(LAYER2_DATA_CODES.keys())
            + list(LAYER3_INFRASTRUCTURE_CODES.keys())
        )
        assert len(IBKR_ERROR_MAP) == len(expected_unique_codes), (
            f"Expected {len(expected_unique_codes)} unique codes, "
            f"got {len(IBKR_ERROR_MAP)}. Duplicate code in map?"
        )

    def test_all_layer1_entries_are_retryable(self) -> None:
        """Every TRANSIENT entry in the map must be retryable."""
        for code, (layer, desc, retryable) in IBKR_ERROR_MAP.items():
            if layer is IBKRErrorLayer.TRANSIENT:
                assert retryable is True, (
                    f"Code {code} ({desc!r}): TRANSIENT layer must have is_retryable=True"
                )

    def test_all_non_layer1_entries_not_retryable(self) -> None:
        """Every DATA and INFRASTRUCTURE entry must NOT be retryable."""
        for code, (layer, desc, retryable) in IBKR_ERROR_MAP.items():
            if layer in (IBKRErrorLayer.DATA, IBKRErrorLayer.INFRASTRUCTURE):
                assert retryable is False, (
                    f"Code {code} ({desc!r}): {layer.name} layer must have is_retryable=False"
                )

    def test_all_map_values_use_ibkr_error_layer(self) -> None:
        """All values must use IBKRErrorLayer, not a different enum."""
        for code, (layer, desc, retryable) in IBKR_ERROR_MAP.items():
            assert isinstance(layer, IBKRErrorLayer), (
                f"Code {code}: layer must be IBKRErrorLayer, got {type(layer)}"
            )

    def test_all_descriptions_are_nonempty_strings(self) -> None:
        for code, (layer, desc, retryable) in IBKR_ERROR_MAP.items():
            assert isinstance(desc, str) and len(desc) > 0, (
                f"Code {code}: description must be a non-empty string"
            )

    def test_all_retryable_flags_are_bool(self) -> None:
        for code, (layer, desc, retryable) in IBKR_ERROR_MAP.items():
            assert isinstance(retryable, bool), (
                f"Code {code}: is_retryable must be bool, got {type(retryable)}"
            )

    def test_layer_enum_values(self) -> None:
        """Verify the enum has the expected integer values."""
        assert IBKRErrorLayer.TRANSIENT.value == 1
        assert IBKRErrorLayer.DATA.value == 2
        assert IBKRErrorLayer.INFRASTRUCTURE.value == 3

    def test_all_layer1_codes_present(self) -> None:
        """Every expected Layer 1 code must be in the map."""
        for code in LAYER1_TRANSIENT_CODES:
            assert code in IBKR_ERROR_MAP, (
                f"Layer 1 code {code} missing from IBKR_ERROR_MAP"
            )

    def test_all_layer2_codes_present(self) -> None:
        """Every expected Layer 2 code must be in the map."""
        for code in LAYER2_DATA_CODES:
            assert code in IBKR_ERROR_MAP, (
                f"Layer 2 code {code} missing from IBKR_ERROR_MAP"
            )

    def test_all_layer3_codes_present(self) -> None:
        """Every expected Layer 3 code must be in the map."""
        for code in LAYER3_INFRASTRUCTURE_CODES:
            assert code in IBKR_ERROR_MAP, (
                f"Layer 3 code {code} missing from IBKR_ERROR_MAP"
            )

    def test_code_201_is_data_layer_not_duplicate(self) -> None:
        """Judge fix W-3: code 201 must be DATA layer (not duplicated)."""
        layer, desc, is_retryable = IBKR_ERROR_MAP[201]
        assert layer is IBKRErrorLayer.DATA
        assert is_retryable is False
        # Should be the first definition (Order rejected), not the duplicate
        assert "Order rejected" in desc or "rejected" in desc.lower()
