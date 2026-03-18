"""Tests for IBKRTranslator -- BrokerTranslator ABC implementation.

All tests mock IBKRConnectionManager and IBKROrderAdapter to avoid any
live broker connections.  Tests cover:

    - verify_compliance() returns (True, []) with zero violations
    - All 5 capabilities declared (GET_POSITIONS, FLATTEN_POSITIONS,
      ACKNOWLEDGE_KILL, PROVE_FLAT, HEALTH_CHECK)
    - Timeout declarations match spec
    - get_positions success returns List[PositionSnapshot]
    - get_positions filters by symbols when specified
    - get_positions handles RuntimeError (transient, retryable)
    - get_positions handles ConnectionError (network timeout, retryable)
    - flatten_positions success returns List[FlattenExecutionProof]
    - flatten_positions enforces reduce_only=True (PROTOCOL_VIOLATION)
    - flatten_positions enforces order_type="MARKET" (PROTOCOL_VIOLATION)
    - flatten_positions handles invalid quantity
    - flatten_positions handles position not found
    - flatten_positions handles broker rejection
    - flatten_positions handles network errors
    - flatten_positions with empty dict returns empty success
    - acknowledge_kill returns BrokerAcknowledgmentProof
    - acknowledge_kill is idempotent (same directive_id)
    - prove_flat success (position is flat)
    - prove_flat failure (position not flat)
    - prove_flat handles RuntimeError
    - health_check success (connected)
    - health_check failure (disconnected)
    - Each method returns correct OperationResult type

Requirements tested: 16.1, 16.2, 16.3, 16.4, 16.5, 16.6
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import List
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from utilities.translator.translator_interface import (
    BrokerAcknowledgmentProof,
    BrokerTranslator,
    ErrorProof,
    FlattenExecutionProof,
    HealthCheckProof,
    OperationResult,
    PositionSnapshot,
    TranslatorCapability,
    TranslatorFailureMode,
)


# ---------------------------------------------------------------------------
# Module-level ib_async mock (required for order_adapter imports)
# ---------------------------------------------------------------------------

def _ensure_ib_async_mock():
    """Inject ib_async mock into sys.modules if not already present."""
    if "ib_async" not in sys.modules:
        mock = MagicMock()
        mock.IB = MagicMock
        mock.MarketOrder = MagicMock
        mock.LimitOrder = MagicMock
        mock.StopOrder = MagicMock
        mock.Future = MagicMock
        mock.ContFuture = MagicMock
        sys.modules["ib_async"] = mock

_ensure_ib_async_mock()

from brokers.ibkr.translator import IBKRTranslator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_conn():
    """Create a mock IBKRConnectionManager."""
    conn = MagicMock()
    type(conn).is_connected = PropertyMock(return_value=True)
    conn.connection_lost = False
    conn.run_async = MagicMock()
    return conn


@pytest.fixture
def mock_adapter():
    """Create a mock IBKROrderAdapter with default position data."""
    adapter = MagicMock()
    adapter.get_positions.return_value = [
        {
            "symbol": "MESH26",
            "quantity": 2,
            "average_price": 5050.25,
            "long_short": "Long",
        },
        {
            "symbol": "MNQH26",
            "quantity": -1,
            "average_price": 21200.50,
            "long_short": "Short",
        },
    ]
    return adapter


@pytest.fixture
def translator(mock_conn, mock_adapter):
    """Create an IBKRTranslator with mocked dependencies."""
    return IBKRTranslator(
        connection_manager=mock_conn,
        order_adapter=mock_adapter,
    )


# ---------------------------------------------------------------------------
# Compliance tests
# ---------------------------------------------------------------------------

class TestCompliance:
    """Test translator compliance with BrokerTranslator interface."""

    def test_is_subclass_of_broker_translator(self, translator):
        """IBKRTranslator must subclass BrokerTranslator."""
        assert isinstance(translator, BrokerTranslator)

    def test_verify_compliance_passes(self, translator):
        """verify_compliance() must return (True, []) with zero violations."""
        is_compliant, violations = translator.verify_compliance()
        assert is_compliant is True
        assert violations == []

    def test_translator_id(self, translator):
        """Translator ID should be 'futures_ibkr'."""
        assert translator.translator_id == "futures_ibkr"

    def test_broker_name(self, translator):
        """Broker name should be 'Interactive Brokers'."""
        assert translator.broker_name == "Interactive Brokers"


# ---------------------------------------------------------------------------
# Capability declaration tests
# ---------------------------------------------------------------------------

class TestCapabilities:
    """Test capability declarations."""

    def test_all_five_capabilities_declared(self, translator):
        """All 5 required capabilities must be declared."""
        caps = translator.declare_capabilities()
        assert TranslatorCapability.GET_POSITIONS in caps
        assert TranslatorCapability.FLATTEN_POSITIONS in caps
        assert TranslatorCapability.ACKNOWLEDGE_KILL in caps
        assert TranslatorCapability.PROVE_FLAT in caps
        assert TranslatorCapability.HEALTH_CHECK in caps

    def test_exactly_five_capabilities(self, translator):
        """Exactly 5 capabilities, no extras."""
        caps = translator.declare_capabilities()
        assert len(caps) == 5

    def test_capabilities_type(self, translator):
        """Capabilities must be a set of TranslatorCapability."""
        caps = translator.declare_capabilities()
        assert isinstance(caps, set)
        for cap in caps:
            assert isinstance(cap, TranslatorCapability)


# ---------------------------------------------------------------------------
# Timeout declaration tests
# ---------------------------------------------------------------------------

class TestTimeouts:
    """Test timeout declarations."""

    def test_timeout_values_match_spec(self, translator):
        """Timeout values must match the BrokerTranslator spec."""
        timeouts = translator.declare_timeout_seconds()
        assert timeouts["get_positions"] == 5.0
        assert timeouts["flatten_positions"] == 10.0
        assert timeouts["acknowledge_kill"] == 2.0
        assert timeouts["prove_flat"] == 3.0
        assert timeouts["health_check"] == 1.0

    def test_all_five_operations_have_timeouts(self, translator):
        """All 5 operations must have timeout declarations."""
        timeouts = translator.declare_timeout_seconds()
        required = {
            "get_positions",
            "flatten_positions",
            "acknowledge_kill",
            "prove_flat",
            "health_check",
        }
        assert required.issubset(timeouts.keys())

    def test_timeouts_are_positive(self, translator):
        """All timeouts must be positive."""
        timeouts = translator.declare_timeout_seconds()
        for op, value in timeouts.items():
            assert value > 0, f"Timeout for {op} must be positive"

    def test_timeouts_within_bounds(self, translator):
        """All timeouts must be <= 120s (BrokerTranslator compliance)."""
        timeouts = translator.declare_timeout_seconds()
        for op, value in timeouts.items():
            assert value <= 120, f"Timeout for {op} exceeds 120s"


# ---------------------------------------------------------------------------
# get_positions tests
# ---------------------------------------------------------------------------

class TestGetPositions:
    """Test get_positions() method."""

    def test_success_returns_operation_result(self, translator):
        """get_positions must return an OperationResult."""
        result = translator.get_positions()
        assert isinstance(result, OperationResult)

    def test_success_returns_position_snapshots(self, translator):
        """Successful get_positions returns List[PositionSnapshot]."""
        result = translator.get_positions()
        assert result.is_success()
        assert isinstance(result.success_proof, list)
        assert len(result.success_proof) == 2
        for snap in result.success_proof:
            assert isinstance(snap, PositionSnapshot)

    def test_position_snapshot_fields(self, translator):
        """PositionSnapshot fields must match adapter data."""
        result = translator.get_positions()
        snap = result.success_proof[0]
        assert snap.symbol == "MESH26"
        assert snap.quantity == 2.0
        assert snap.average_entry_price == 5050.25

    def test_filter_by_symbols(self, translator):
        """get_positions should filter by symbols when specified."""
        result = translator.get_positions(symbols=["MESH26"])
        assert result.is_success()
        assert len(result.success_proof) == 1
        assert result.success_proof[0].symbol == "MESH26"

    def test_filter_no_match(self, translator):
        """get_positions with non-matching symbol returns empty list."""
        result = translator.get_positions(symbols=["UNKNOWN"])
        assert result.is_success()
        assert len(result.success_proof) == 0

    def test_runtime_error_is_transient(self, translator, mock_adapter):
        """RuntimeError from adapter should be classified as TRANSIENT_ERROR."""
        mock_adapter.get_positions.side_effect = RuntimeError(
            "IBKR connection not active"
        )
        result = translator.get_positions()
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.TRANSIENT_ERROR
        assert result.error_proof.is_retryable is True
        assert result.error_proof.operation_type == "GET_POSITIONS"

    def test_connection_error_is_network_timeout(self, translator, mock_adapter):
        """ConnectionError should be classified as NETWORK_TIMEOUT."""
        mock_adapter.get_positions.side_effect = ConnectionError("Connection reset")
        result = translator.get_positions()
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.NETWORK_TIMEOUT
        assert result.error_proof.is_retryable is True

    def test_timeout_error_is_network_timeout(self, translator, mock_adapter):
        """TimeoutError should be classified as NETWORK_TIMEOUT."""
        mock_adapter.get_positions.side_effect = TimeoutError("Timed out")
        result = translator.get_positions()
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.NETWORK_TIMEOUT
        assert result.error_proof.is_retryable is True

    def test_operation_id_is_uuid(self, translator):
        """Operation ID must be a valid UUID string."""
        result = translator.get_positions()
        assert len(result.operation_id) == 36  # UUID format
        assert "-" in result.operation_id

    def test_timestamps_populated(self, translator):
        """Timestamps must be populated on the result."""
        result = translator.get_positions()
        assert result.timestamp_requested_utc is not None
        assert result.timestamp_completed_utc is not None


# ---------------------------------------------------------------------------
# flatten_positions tests
# ---------------------------------------------------------------------------

class TestFlattenPositions:
    """Test flatten_positions() method."""

    def test_reduce_only_false_is_protocol_violation(self, translator):
        """reduce_only=False must return PROTOCOL_VIOLATION."""
        result = translator.flatten_positions(
            {"MESH26": 2.0}, reduce_only=False
        )
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.PROTOCOL_VIOLATION
        assert result.error_proof.is_retryable is False
        assert "reduce_only" in result.error_proof.error_message

    def test_non_market_order_is_protocol_violation(self, translator):
        """order_type != 'MARKET' must return PROTOCOL_VIOLATION."""
        result = translator.flatten_positions(
            {"MESH26": 2.0}, order_type="LIMIT"
        )
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.PROTOCOL_VIOLATION
        assert result.error_proof.is_retryable is False
        assert "MARKET" in result.error_proof.error_message

    def test_invalid_quantity_returns_error(self, translator, mock_adapter):
        """Quantity <= 0 must be rejected with INVALID_QUANTITY."""
        result = translator.flatten_positions({"MESH26": -1.0})
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.INVALID_QUANTITY
        assert result.error_proof.is_retryable is False

    def test_position_not_found_returns_error(self, translator, mock_adapter):
        """Flattening a symbol with no open position returns POSITION_NOT_FOUND."""
        mock_adapter.get_positions.return_value = []
        result = translator.flatten_positions({"UNKNOWN": 1.0})
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.POSITION_NOT_FOUND

    def test_successful_flatten_returns_proofs(self, translator, mock_adapter):
        """Successful flatten returns List[FlattenExecutionProof]."""
        # Mock submit_order to return a FILLED result
        fill_result = MagicMock()
        fill_result.status.value = "FILLED"
        fill_result.order_id = "12345"
        fill_result.average_fill_price = 5055.00
        fill_result.filled_contracts = 2.0
        fill_result.failure_detail = None
        mock_adapter.submit_order.return_value = fill_result

        result = translator.flatten_positions({"MESH26": 2.0})
        assert result.is_success()
        assert isinstance(result.success_proof, list)
        assert len(result.success_proof) == 1

        proof = result.success_proof[0]
        assert isinstance(proof, FlattenExecutionProof)
        assert proof.symbol == "MESH26"
        assert proof.quantity == 2.0
        assert proof.side == "SELL"  # Closing a long -> SELL
        assert proof.status == "FILLED"

    def test_flatten_short_position_uses_buy(self, translator, mock_adapter):
        """Flattening a short position should use BUY side."""
        # Return only the short position
        mock_adapter.get_positions.return_value = [
            {
                "symbol": "MNQH26",
                "quantity": -1,
                "average_price": 21200.50,
                "long_short": "Short",
            }
        ]
        fill_result = MagicMock()
        fill_result.status.value = "FILLED"
        fill_result.order_id = "67890"
        fill_result.average_fill_price = 21180.00
        fill_result.filled_contracts = 1.0
        fill_result.failure_detail = None
        mock_adapter.submit_order.return_value = fill_result

        result = translator.flatten_positions({"MNQH26": 1.0})
        assert result.is_success()
        assert result.success_proof[0].side == "BUY"

    def test_broker_rejection_returns_error(self, translator, mock_adapter):
        """Broker rejection during flatten returns BROKER_REJECTED."""
        reject_result = MagicMock()
        reject_result.status.value = "REJECTED"
        reject_result.failure_detail = "Insufficient margin"
        mock_adapter.submit_order.return_value = reject_result

        result = translator.flatten_positions({"MESH26": 2.0})
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.BROKER_REJECTED

    def test_network_error_during_flatten(self, translator, mock_adapter):
        """Network error during flatten is retryable."""
        mock_adapter.get_positions.side_effect = ConnectionError("Network down")
        result = translator.flatten_positions({"MESH26": 2.0})
        assert result.is_failure()
        # The get_positions call inside flatten raises ConnectionError
        # which is caught by the get_positions method and returned as error
        assert result.error_proof.is_retryable is True

    def test_empty_dict_returns_empty_success(self, translator):
        """Flattening with empty dict returns empty success proof."""
        result = translator.flatten_positions({})
        assert result.is_success()
        assert result.success_proof == []

    def test_returns_operation_result(self, translator):
        """flatten_positions must return OperationResult type."""
        result = translator.flatten_positions({})
        assert isinstance(result, OperationResult)


# ---------------------------------------------------------------------------
# acknowledge_kill tests
# ---------------------------------------------------------------------------

class TestAcknowledgeKill:
    """Test acknowledge_kill() method."""

    def test_returns_operation_result(self, translator):
        """acknowledge_kill must return OperationResult."""
        result = translator.acknowledge_kill("kill-001")
        assert isinstance(result, OperationResult)

    def test_success_returns_acknowledgment_proof(self, translator):
        """Successful acknowledge returns BrokerAcknowledgmentProof."""
        result = translator.acknowledge_kill("kill-001")
        assert result.is_success()
        proof = result.success_proof
        assert isinstance(proof, BrokerAcknowledgmentProof)

    def test_proof_fields(self, translator):
        """Acknowledgment proof must have correct fields."""
        result = translator.acknowledge_kill("kill-001")
        proof = result.success_proof
        assert proof.request_type == "KILL_ACK"
        assert proof.request_id == "kill-001"
        assert proof.broker_acknowledged_at_utc is not None
        assert proof.broker_reference_id is not None

    def test_idempotent_same_directive(self, translator):
        """Calling acknowledge_kill twice with same ID should succeed both times."""
        result1 = translator.acknowledge_kill("kill-001")
        result2 = translator.acknowledge_kill("kill-001")
        assert result1.is_success()
        assert result2.is_success()
        # Both should have KILL_ACK type
        assert result1.success_proof.request_id == "kill-001"
        assert result2.success_proof.request_id == "kill-001"

    def test_tracks_acknowledged_directives(self, translator):
        """Acknowledged directives should be tracked internally."""
        translator.acknowledge_kill("kill-001")
        translator.acknowledge_kill("kill-002")
        assert "kill-001" in translator._acknowledged_kills
        assert "kill-002" in translator._acknowledged_kills

    def test_no_position_modification(self, translator, mock_adapter):
        """acknowledge_kill must NOT modify any positions."""
        translator.acknowledge_kill("kill-001")
        # Adapter submit_order should never be called
        mock_adapter.submit_order.assert_not_called()
        # Adapter get_positions should not be called either
        mock_adapter.get_positions.assert_not_called()


# ---------------------------------------------------------------------------
# prove_flat tests
# ---------------------------------------------------------------------------

class TestProveFlat:
    """Test prove_flat() method."""

    def test_returns_operation_result(self, translator):
        """prove_flat must return OperationResult."""
        result = translator.prove_flat("MESH26", 0.0)
        assert isinstance(result, OperationResult)

    def test_flat_position_returns_success(self, translator, mock_adapter):
        """Position with quantity=0 should return success."""
        mock_adapter.get_positions.return_value = [
            {"symbol": "MESH26", "quantity": 0, "average_price": 0.0},
        ]
        result = translator.prove_flat("MESH26", 0.0)
        assert result.is_success()
        snap = result.success_proof
        assert isinstance(snap, PositionSnapshot)
        assert snap.symbol == "MESH26"
        assert snap.quantity == 0.0

    def test_no_position_is_flat(self, translator, mock_adapter):
        """Symbol not found in positions means quantity=0 (flat)."""
        mock_adapter.get_positions.return_value = []
        result = translator.prove_flat("MESH26", 0.0)
        assert result.is_success()
        assert result.success_proof.quantity == 0.0

    def test_nonzero_position_returns_error(self, translator, mock_adapter):
        """Position with quantity > tolerance should return error."""
        mock_adapter.get_positions.return_value = [
            {"symbol": "MESH26", "quantity": 2, "average_price": 5050.25},
        ]
        result = translator.prove_flat("MESH26", 0.0)
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.POSITION_NOT_FOUND
        assert result.error_proof.is_retryable is False
        assert "not flat" in result.error_proof.error_message

    def test_runtime_error_is_transient(self, translator, mock_adapter):
        """RuntimeError from adapter should be transient and retryable."""
        mock_adapter.get_positions.side_effect = RuntimeError("Connection lost")
        result = translator.prove_flat("MESH26", 0.0)
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.TRANSIENT_ERROR
        assert result.error_proof.is_retryable is True

    def test_timeout_error_is_network_timeout(self, translator, mock_adapter):
        """TimeoutError should be classified as NETWORK_TIMEOUT."""
        mock_adapter.get_positions.side_effect = TimeoutError("Timed out")
        result = translator.prove_flat("MESH26", 0.0)
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.NETWORK_TIMEOUT
        assert result.error_proof.is_retryable is True


# ---------------------------------------------------------------------------
# health_check tests
# ---------------------------------------------------------------------------

class TestHealthCheck:
    """Test health_check() method."""

    def test_returns_operation_result(self, translator):
        """health_check must return OperationResult."""
        result = translator.health_check()
        assert isinstance(result, OperationResult)

    def test_connected_returns_success(self, translator):
        """When connected, health_check returns HealthCheckProof."""
        result = translator.health_check()
        assert result.is_success()
        proof = result.success_proof
        assert isinstance(proof, HealthCheckProof)

    def test_health_proof_fields(self, translator):
        """HealthCheckProof fields must be populated correctly."""
        result = translator.health_check()
        proof = result.success_proof
        assert proof.translator_name == "futures_ibkr"
        assert proof.broker_connected is True
        assert proof.latency_ms >= 0.0
        assert proof.timestamp_check_utc is not None
        assert proof.last_broker_message_utc is not None

    def test_disconnected_returns_error(self, mock_adapter):
        """When disconnected, health_check returns ErrorProof."""
        conn = MagicMock()
        type(conn).is_connected = PropertyMock(return_value=False)
        translator = IBKRTranslator(conn, mock_adapter)

        result = translator.health_check()
        assert result.is_failure()
        assert result.error_proof.failure_mode == TranslatorFailureMode.NETWORK_TIMEOUT
        assert result.error_proof.is_retryable is True
        assert result.error_proof.operation_type == "HEALTH_CHECK"
        assert "not active" in result.error_proof.error_message

    def test_health_check_updates_last_health_check(self, translator):
        """Successful health check should update last_health_check_utc."""
        translator.last_health_check_utc = None
        translator.health_check()
        assert translator.last_health_check_utc is not None


# ---------------------------------------------------------------------------
# Error classification tests
# ---------------------------------------------------------------------------

class TestErrorClassification:
    """Test that failures are classified with correct TranslatorFailureMode."""

    def test_transient_errors_are_retryable(self, translator, mock_adapter):
        """Transient errors (RuntimeError) must be retryable."""
        mock_adapter.get_positions.side_effect = RuntimeError("Temporary issue")
        result = translator.get_positions()
        assert result.error_proof.is_retryable is True

    def test_network_errors_are_retryable(self, translator, mock_adapter):
        """Network errors must be retryable."""
        mock_adapter.get_positions.side_effect = ConnectionError("Reset")
        result = translator.get_positions()
        assert result.error_proof.is_retryable is True

    def test_protocol_violations_not_retryable(self, translator):
        """Protocol violations must NOT be retryable."""
        result = translator.flatten_positions(
            {"MESH26": 1.0}, reduce_only=False
        )
        assert result.error_proof.is_retryable is False

    def test_invalid_quantity_not_retryable(self, translator):
        """Invalid quantity must NOT be retryable."""
        result = translator.flatten_positions({"MESH26": -1.0})
        assert result.error_proof.is_retryable is False

    def test_position_not_found_not_retryable(self, translator, mock_adapter):
        """Position not found must NOT be retryable."""
        mock_adapter.get_positions.return_value = [
            {"symbol": "MESH26", "quantity": 2, "average_price": 5050.25},
        ]
        result = translator.prove_flat("MESH26", 0.0)
        assert result.error_proof.is_retryable is False


# ---------------------------------------------------------------------------
# Proof immutability tests
# ---------------------------------------------------------------------------

class TestProofImmutability:
    """Test that proof objects are immutable (frozen dataclasses)."""

    def test_position_snapshot_is_frozen(self, translator):
        """PositionSnapshot should be immutable."""
        result = translator.get_positions()
        snap = result.success_proof[0]
        with pytest.raises(AttributeError):
            snap.symbol = "CHANGED"

    def test_health_check_proof_is_frozen(self, translator):
        """HealthCheckProof should be immutable."""
        result = translator.health_check()
        proof = result.success_proof
        with pytest.raises(AttributeError):
            proof.broker_connected = False

    def test_acknowledgment_proof_is_frozen(self, translator):
        """BrokerAcknowledgmentProof should be immutable."""
        result = translator.acknowledge_kill("kill-001")
        proof = result.success_proof
        with pytest.raises(AttributeError):
            proof.request_type = "CHANGED"

    def test_error_proof_is_frozen(self, translator, mock_adapter):
        """ErrorProof should be immutable."""
        mock_adapter.get_positions.side_effect = RuntimeError("fail")
        result = translator.get_positions()
        proof = result.error_proof
        with pytest.raises(AttributeError):
            proof.error_message = "CHANGED"


# ---------------------------------------------------------------------------
# Proof ID tests (SHA256 hash)
# ---------------------------------------------------------------------------

class TestProofIds:
    """Test that proof objects have non-empty proof_id hashes."""

    def test_position_snapshot_has_proof_id(self, translator):
        """PositionSnapshot must have a non-empty proof_id."""
        result = translator.get_positions()
        for snap in result.success_proof:
            assert snap.proof_id != ""
            assert len(snap.proof_id) == 16  # SHA256 truncated to 16 chars

    def test_health_check_proof_has_proof_id(self, translator):
        """HealthCheckProof must have a non-empty proof_id."""
        result = translator.health_check()
        assert result.success_proof.proof_id != ""
        assert len(result.success_proof.proof_id) == 16

    def test_acknowledgment_proof_has_proof_id(self, translator):
        """BrokerAcknowledgmentProof must have a non-empty proof_id."""
        result = translator.acknowledge_kill("kill-001")
        assert result.success_proof.proof_id != ""
        assert len(result.success_proof.proof_id) == 16

    def test_error_proof_has_proof_id(self, translator, mock_adapter):
        """ErrorProof must have a non-empty proof_id."""
        mock_adapter.get_positions.side_effect = RuntimeError("fail")
        result = translator.get_positions()
        assert result.error_proof.proof_id != ""
        assert len(result.error_proof.proof_id) == 16
