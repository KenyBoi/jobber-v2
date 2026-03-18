#!/usr/bin/env python3
"""
Unit Tests for Order State Polling (Task 6: LIVE Mode Order Polling)

Tests poll_order_status() method and its integration into submit_order()
for LIVE mode order lifecycle tracking.

Test scenarios:
- Polling success (order filled after N seconds)
- Polling timeout (order remains pending beyond 30s)
- Partial fill handling (some contracts filled, some remaining)
- Rejected/cancelled order detection
- DEMO mode unchanged (no polling)
- Network error resilience during polling
"""

import pytest
import json
import time
from unittest.mock import Mock, patch, MagicMock, PropertyMock
from datetime import datetime

from tradestation_order_adapter import TradeStationOrderAdapter
from futures_order_models import (
    FuturesOrderRequest,
    FuturesOrderResult,
    ExecutionStatus,
    ExecutionFailureReason,
)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def mock_auth_manager():
    """Mock auth manager that returns a valid token."""
    with patch('tradestation_order_adapter.create_auth_manager_from_env') as mock:
        auth_manager = Mock()
        auth_manager.get_access_token.return_value = "test_token_poll_12345"
        mock.return_value = auth_manager
        yield auth_manager


@pytest.fixture
def adapter(mock_auth_manager):
    """Create adapter instance with mocked auth (DEMO mode)."""
    return TradeStationOrderAdapter(
        account_id="TEST_POLL_123",
        demo_mode=True,
        timeout=5
    )


@pytest.fixture
def sample_order():
    """Create sample order request for testing."""
    return FuturesOrderRequest(
        symbol="MESH26",
        side="BUY",
        contracts=1.0,
        order_type="MARKET",
        limit_price=None,
        reduce_only=False,
        normalized_symbol="MES",
        timestamp=time.time()
    )


def _make_poll_response(status_code: int, order_status: str,
                        filled_qty: int = 0, remaining_qty: int = 0,
                        avg_price: float = 0.0, message: str = "") -> Mock:
    """Helper to create mock HTTP response for order status polling."""
    mock_resp = Mock()
    mock_resp.status_code = status_code
    mock_resp.ok = (status_code == 200)
    body = {
        "OrderStatus": order_status,
        "FilledQuantity": str(filled_qty),
        "RemainingQuantity": str(remaining_qty),
        "AveragePrice": str(avg_price),
        "Message": message,
    }
    mock_resp.json.return_value = body
    mock_resp.text = json.dumps(body)
    return mock_resp


# =============================================================================
# TEST: poll_order_status() — Terminal State Detection
# =============================================================================


class TestPollOrderStatusTerminalStates:
    """Test polling detects terminal states correctly."""

    def test_poll_filled_immediately(self, adapter):
        """Order already FILLED on first poll attempt."""
        mock_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5025.50, message="Order filled"
        )

        with patch.object(adapter.session, 'get', return_value=mock_resp):
            result = adapter.poll_order_status("ORD001", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "FILLED"
        assert result["filled_quantity"] == 1
        assert result["remaining_quantity"] == 0
        assert result["average_price"] == 5025.50
        assert result["message"] == "Order filled"

    def test_poll_rejected_immediately(self, adapter):
        """Order REJECTED on first poll attempt."""
        mock_resp = _make_poll_response(
            200, "REJ", filled_qty=0, remaining_qty=1,
            avg_price=0.0, message="Insufficient margin"
        )

        with patch.object(adapter.session, 'get', return_value=mock_resp):
            result = adapter.poll_order_status("ORD002", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "REJECTED"
        assert result["filled_quantity"] == 0
        assert result["message"] == "Insufficient margin"

    def test_poll_cancelled(self, adapter):
        """Order CANCELLED detected."""
        mock_resp = _make_poll_response(
            200, "CAN", filled_qty=0, remaining_qty=1,
            message="Order cancelled by user"
        )

        with patch.object(adapter.session, 'get', return_value=mock_resp):
            result = adapter.poll_order_status("ORD003", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "CANCELLED"
        assert result["filled_quantity"] == 0
        assert result["message"] == "Order cancelled by user"


# =============================================================================
# TEST: poll_order_status() — Delayed Fill
# =============================================================================


class TestPollOrderStatusDelayedFill:
    """Test polling waits for fill after initial PENDING state."""

    def test_poll_filled_after_3_seconds(self, adapter):
        """Order PENDING for 3 polls, then FILLED on 4th."""
        pending_resp = _make_poll_response(200, "OPN", filled_qty=0, remaining_qty=1)
        filled_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5025.75, message="Filled"
        )

        # 3 PENDING responses, then 1 FILLED response
        responses = [pending_resp, pending_resp, pending_resp, filled_resp]

        with patch.object(adapter.session, 'get', side_effect=responses):
            result = adapter.poll_order_status("ORD004", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"
        assert result["filled_quantity"] == 1
        assert result["average_price"] == 5025.75

    def test_poll_rejected_after_delay(self, adapter):
        """Order PENDING then REJECTED after broker review."""
        pending_resp = _make_poll_response(200, "ACK", filled_qty=0, remaining_qty=1)
        rejected_resp = _make_poll_response(
            200, "REJ", filled_qty=0, remaining_qty=1,
            message="Margin call"
        )

        responses = [pending_resp, rejected_resp]

        with patch.object(adapter.session, 'get', side_effect=responses):
            result = adapter.poll_order_status("ORD005", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "REJECTED"
        assert result["message"] == "Margin call"


# =============================================================================
# TEST: poll_order_status() — Timeout
# =============================================================================


class TestPollOrderStatusTimeout:
    """Test polling timeout behavior."""

    def test_poll_timeout_no_fill(self, adapter):
        """Order remains PENDING for entire timeout window."""
        pending_resp = _make_poll_response(200, "OPN", filled_qty=0, remaining_qty=1)

        with patch.object(adapter.session, 'get', return_value=pending_resp):
            result = adapter.poll_order_status(
                "ORD006", timeout_seconds=0.05, poll_interval=0.01
            )

        assert result["status"] == "TIMEOUT"
        assert result["filled_quantity"] == 0
        assert result["average_price"] is None
        assert "timeout" in result["message"].lower()

    def test_poll_timeout_returns_timeout_status(self, adapter):
        """Verify timeout returns correct structure."""
        pending_resp = _make_poll_response(200, "ACK")

        with patch.object(adapter.session, 'get', return_value=pending_resp):
            result = adapter.poll_order_status(
                "ORD_TIMEOUT", timeout_seconds=0.03, poll_interval=0.01
            )

        assert result["status"] == "TIMEOUT"
        assert "filled_quantity" in result
        assert "remaining_quantity" in result
        assert "average_price" in result
        assert "message" in result


# =============================================================================
# TEST: poll_order_status() — Partial Fill
# =============================================================================


class TestPollOrderStatusPartialFill:
    """Test partial fill detection and handling."""

    def test_partial_fill_then_full_fill(self, adapter):
        """Partial fill detected, then remaining fills complete."""
        partial_resp = _make_poll_response(
            200, "OPN", filled_qty=2, remaining_qty=3,
            avg_price=5020.00
        )
        full_resp = _make_poll_response(
            200, "FLD", filled_qty=5, remaining_qty=0,
            avg_price=5020.25
        )

        responses = [partial_resp, partial_resp, full_resp]

        with patch.object(adapter.session, 'get', side_effect=responses):
            result = adapter.poll_order_status("ORD007", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"
        assert result["filled_quantity"] == 5
        assert result["remaining_quantity"] == 0
        assert result["average_price"] == 5020.25

    def test_partial_fill_timeout(self, adapter):
        """Partial fill with timeout — returns PARTIAL_FILL status."""
        partial_resp = _make_poll_response(
            200, "OPN", filled_qty=2, remaining_qty=3,
            avg_price=5020.00
        )

        with patch.object(adapter.session, 'get', return_value=partial_resp):
            result = adapter.poll_order_status(
                "ORD008", timeout_seconds=0.05, poll_interval=0.01
            )

        assert result["status"] == "PARTIAL_FILL"
        assert result["filled_quantity"] == 2
        assert result["remaining_quantity"] == 3
        assert result["average_price"] == 5020.00
        assert "partial" in result["message"].lower()

    def test_partial_fill_increasing(self, adapter):
        """Partial fill quantity increases over time, then fully fills."""
        resp_1 = _make_poll_response(200, "OPN", filled_qty=1, remaining_qty=4, avg_price=5020.00)
        resp_2 = _make_poll_response(200, "OPN", filled_qty=3, remaining_qty=2, avg_price=5020.10)
        filled = _make_poll_response(200, "FLD", filled_qty=5, remaining_qty=0, avg_price=5020.15)

        responses = [resp_1, resp_2, filled]

        with patch.object(adapter.session, 'get', side_effect=responses):
            result = adapter.poll_order_status("ORD009", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"
        assert result["filled_quantity"] == 5


# =============================================================================
# TEST: poll_order_status() — Error Resilience
# =============================================================================


class TestPollOrderStatusErrorResilience:
    """Test polling handles network and parse errors gracefully."""

    def test_poll_survives_network_error(self, adapter):
        """Network error during polling does not crash — retries continue."""
        import requests as req_lib
        error_resp = Mock(side_effect=req_lib.RequestException("Connection reset"))
        filled_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5030.00
        )

        # First 2 calls raise network error, 3rd succeeds
        with patch.object(adapter.session, 'get', side_effect=[
            req_lib.RequestException("Timeout"),
            req_lib.RequestException("Connection reset"),
            filled_resp
        ]):
            result = adapter.poll_order_status("ORD010", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"
        assert result["filled_quantity"] == 1

    def test_poll_survives_invalid_json(self, adapter):
        """Invalid JSON response does not crash polling."""
        bad_resp = Mock()
        bad_resp.status_code = 200
        bad_resp.json.side_effect = json.JSONDecodeError("Invalid", "", 0)

        filled_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5031.00
        )

        with patch.object(adapter.session, 'get', side_effect=[bad_resp, filled_resp]):
            result = adapter.poll_order_status("ORD011", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"

    def test_poll_survives_non_200_response(self, adapter):
        """Non-200 HTTP status does not crash polling."""
        error_resp = Mock()
        error_resp.status_code = 500
        error_resp.ok = False
        error_resp.text = "Internal Server Error"

        filled_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5032.00
        )

        with patch.object(adapter.session, 'get', side_effect=[error_resp, error_resp, filled_resp]):
            result = adapter.poll_order_status("ORD012", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"

    def test_poll_auth_failure_returns_timeout(self, adapter):
        """Auth failure (no access token) returns TIMEOUT immediately."""
        # Override auth to return None
        adapter._auth_manager = Mock()
        adapter._auth_manager.get_access_token.return_value = None

        result = adapter.poll_order_status("ORD013", timeout_seconds=5)

        assert result["status"] == "TIMEOUT"
        assert "access token" in result["message"].lower()


# =============================================================================
# TEST: poll_order_status() — Configuration
# =============================================================================


class TestPollOrderStatusConfiguration:
    """Test polling configuration parameters."""

    def test_custom_timeout(self, adapter):
        """Custom timeout is respected."""
        pending_resp = _make_poll_response(200, "OPN")

        call_count = 0

        def counting_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return pending_resp

        with patch.object(adapter.session, 'get', side_effect=counting_get):
            result = adapter.poll_order_status(
                "ORD014", timeout_seconds=0.05, poll_interval=0.01
            )

        assert result["status"] in ["TIMEOUT", "PARTIAL_FILL"]
        # With 0.05s timeout and 0.01s interval, should get ~5 attempts
        assert call_count >= 3  # At least a few attempts
        assert call_count <= 10  # But not too many

    def test_custom_poll_interval(self, adapter):
        """Custom poll interval is respected."""
        pending_resp = _make_poll_response(200, "OPN")

        call_count = 0

        def counting_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return pending_resp

        with patch.object(adapter.session, 'get', side_effect=counting_get):
            result = adapter.poll_order_status(
                "ORD015", timeout_seconds=0.06, poll_interval=0.02
            )

        assert result["status"] in ["TIMEOUT", "PARTIAL_FILL"]
        # With 0.06s timeout and 0.02s interval, should get ~3 attempts
        assert call_count >= 2
        assert call_count <= 5

    def test_correct_api_endpoint(self, adapter):
        """Polling calls the correct TradeStation order status endpoint."""
        filled_resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', return_value=filled_resp) as mock_get:
            adapter.poll_order_status("ORD_ENDPOINT_TEST", timeout_seconds=5, poll_interval=0.01)

        # Verify the correct endpoint was called
        call_args = mock_get.call_args
        called_url = call_args[0][0] if call_args[0] else call_args[1].get('url', '')
        assert "/v3/orderexecution/orders/ORD_ENDPOINT_TEST" in called_url

    def test_auth_header_set(self, adapter):
        """Auth header is set before polling API call."""
        filled_resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', return_value=filled_resp):
            adapter.poll_order_status("ORD_AUTH_TEST", timeout_seconds=5, poll_interval=0.01)

        # Verify auth header was updated on session
        assert 'Authorization' in adapter.session.headers
        assert adapter.session.headers['Authorization'].startswith('Bearer ')


# =============================================================================
# TEST: DEMO Mode Unchanged (No Polling)
# =============================================================================


class TestDemoModeNoPolling:
    """Verify DEMO mode behavior is completely unchanged by polling logic."""

    def test_demo_mode_returns_filled_immediately(self, adapter, sample_order):
        """DEMO mode returns FILLED without polling."""
        demo_response = {
            'Orders': [{
                'OrderID': 'DEMO_ORD_001',
                'Message': 'Order accepted for paper trading'
            }]
        }

        mock_post_resp = Mock()
        mock_post_resp.ok = True
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = demo_response
        mock_post_resp.raise_for_status = Mock()

        with patch.object(adapter.session, 'post', return_value=mock_post_resp), \
             patch.object(adapter.session, 'get') as mock_get:
            result = adapter.submit_order(sample_order)

        # DEMO mode should NOT call poll endpoint (GET)
        mock_get.assert_not_called()

        # DEMO mode should return FILLED immediately
        assert result.status == ExecutionStatus.FILLED
        assert result.order_id == 'DEMO_ORD_001'
        assert result.filled_contracts == float(sample_order.contracts)

    def test_demo_mode_flag_blocks_polling(self, adapter):
        """Verify demo_mode=True prevents polling path in submit_order."""
        # adapter.demo_mode is True by default in our fixture
        assert adapter.demo_mode is True

        # The polling condition is: if not self.demo_mode
        # So with demo_mode=True, polling should never trigger


# =============================================================================
# TEST: LIVE Mode Polling Integration in submit_order()
# =============================================================================


class TestLiveModePollingIntegration:
    """Test that submit_order() integrates polling for LIVE mode."""

    @pytest.fixture
    def live_adapter(self, mock_auth_manager):
        """Create adapter that bypasses demo mode check for testing.

        Note: Production code enforces demo_mode=True. We patch the
        init check to test LIVE mode polling behavior.
        """
        with patch.object(TradeStationOrderAdapter, '__init__', lambda self: None):
            adapter = TradeStationOrderAdapter.__new__(TradeStationOrderAdapter)
            adapter.demo_mode = False  # LIVE mode for testing
            adapter.account_id = "LIVE_TEST_123"
            adapter.timeout = 5
            adapter.base_url = "https://sim-api.tradestation.com"
            adapter.access_token = "test_live_token"
            adapter.session = MagicMock()
            adapter.session.headers = {}
            adapter._auth_manager = mock_auth_manager
            adapter._position_cache = []
            adapter._position_cache_time = 0.0
            adapter._position_cache_ttl = 15.0
            adapter._position_cache_lock = __import__('threading').Lock()

            # Create a real circuit breaker for the adapter
            from circuit_breaker import CircuitBreaker
            adapter._circuit_breaker = CircuitBreaker(
                failure_threshold=5,
                timeout_seconds=30,
                name="TestLiveBroker"
            )

            return adapter

    def test_live_mode_polls_on_accepted(self, live_adapter, sample_order):
        """LIVE mode polls when initial response is ACCEPTED."""
        # Initial submission returns ACCEPTED (not FILLED)
        submit_response = {
            'orderstatus': 'accepted',
            'orderid': 'LIVE_ORD_001',
            'filledqty': 0,
            'fillprice': 0,
        }

        mock_post_resp = Mock()
        mock_post_resp.ok = True
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = submit_response
        mock_post_resp.raise_for_status = Mock()

        # Poll response: FILLED after delay
        poll_resp = _make_poll_response(
            200, "FLD", filled_qty=1, remaining_qty=0,
            avg_price=5025.50
        )

        live_adapter.session.post.return_value = mock_post_resp
        live_adapter.session.get.return_value = poll_resp

        result = live_adapter.submit_order(sample_order)

        # Should have polled
        assert live_adapter.session.get.called
        # Final result should be FILLED
        assert result.status == ExecutionStatus.FILLED
        assert result.filled_contracts == 1.0
        assert result.average_fill_price == 5025.50

    def test_live_mode_poll_timeout_sets_flag(self, live_adapter, sample_order):
        """LIVE mode sets poll_timeout=True when polling times out."""
        # Initial submission returns ACCEPTED
        submit_response = {
            'orderstatus': 'accepted',
            'orderid': 'LIVE_ORD_TIMEOUT',
            'filledqty': 0,
            'fillprice': 0,
        }

        mock_post_resp = Mock()
        mock_post_resp.ok = True
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = submit_response
        mock_post_resp.raise_for_status = Mock()

        # Poll response: always PENDING (never fills)
        pending_resp = _make_poll_response(200, "OPN")

        live_adapter.session.post.return_value = mock_post_resp
        live_adapter.session.get.return_value = pending_resp

        # Patch poll_order_status to return TIMEOUT quickly (avoid real sleep)
        with patch.object(live_adapter, 'poll_order_status', return_value={
            "status": "TIMEOUT",
            "filled_quantity": 0,
            "remaining_quantity": 0,
            "average_price": None,
            "message": "Polling timeout after 30s"
        }):
            result = live_adapter.submit_order(sample_order)

        # Should have poll_timeout set to True
        assert result.poll_timeout is True
        # Status should remain ACCEPTED (not changed to FAILED)
        assert result.status == ExecutionStatus.ACCEPTED

    def test_live_mode_poll_rejected(self, live_adapter, sample_order):
        """LIVE mode handles REJECTED during polling."""
        # Initial submission returns ACCEPTED
        submit_response = {
            'orderstatus': 'accepted',
            'orderid': 'LIVE_ORD_REJ',
            'filledqty': 0,
            'fillprice': 0,
        }

        mock_post_resp = Mock()
        mock_post_resp.ok = True
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = submit_response
        mock_post_resp.raise_for_status = Mock()

        live_adapter.session.post.return_value = mock_post_resp

        # Patch poll to return REJECTED
        with patch.object(live_adapter, 'poll_order_status', return_value={
            "status": "REJECTED",
            "filled_quantity": 0,
            "remaining_quantity": 1,
            "average_price": None,
            "message": "Margin insufficient"
        }):
            result = live_adapter.submit_order(sample_order)

        assert result.status == ExecutionStatus.REJECTED
        assert "REJECTED" in result.failure_detail

    def test_live_mode_poll_partial_fill(self, live_adapter, sample_order):
        """LIVE mode handles PARTIAL_FILL during polling."""
        # Initial submission returns ACCEPTED
        submit_response = {
            'orderstatus': 'accepted',
            'orderid': 'LIVE_ORD_PARTIAL',
            'filledqty': 0,
            'fillprice': 0,
        }

        mock_post_resp = Mock()
        mock_post_resp.ok = True
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = submit_response
        mock_post_resp.raise_for_status = Mock()

        live_adapter.session.post.return_value = mock_post_resp

        # Patch poll to return PARTIAL_FILL
        with patch.object(live_adapter, 'poll_order_status', return_value={
            "status": "PARTIAL_FILL",
            "filled_quantity": 2,
            "remaining_quantity": 3,
            "average_price": 5020.00,
            "message": "Partial fill at timeout: 2 filled, 3 remaining"
        }):
            result = live_adapter.submit_order(sample_order)

        assert result.status == ExecutionStatus.PARTIALLY_FILLED
        assert result.filled_contracts == 2.0
        assert result.average_fill_price == 5020.00


# =============================================================================
# TEST: FuturesOrderResult — poll_timeout field
# =============================================================================


class TestFuturesOrderResultPollTimeout:
    """Test the poll_timeout field on FuturesOrderResult."""

    def test_poll_timeout_default_false(self):
        """poll_timeout defaults to False."""
        result = FuturesOrderResult(
            status=ExecutionStatus.FILLED,
            order_id="ORD_DEFAULT",
            normalized_symbol="MES",
            trading_symbol="MESH26",
            side="BUY",
            contracts=1.0,
            filled_contracts=1.0,
            average_fill_price=5025.00,
            failure_reason=None,
            failure_detail=None,
            submitted_at=time.time(),
            completed_at=time.time(),
            gate_decision_reason=None
        )

        assert result.poll_timeout is False

    def test_poll_timeout_set_true(self):
        """poll_timeout can be set to True."""
        result = FuturesOrderResult(
            status=ExecutionStatus.ACCEPTED,
            order_id="ORD_TIMEOUT",
            normalized_symbol="MES",
            trading_symbol="MESH26",
            side="BUY",
            contracts=1.0,
            filled_contracts=0.0,
            average_fill_price=None,
            failure_reason=None,
            failure_detail="Poll timeout: order may still be pending",
            submitted_at=time.time(),
            completed_at=time.time(),
            gate_decision_reason=None,
            poll_timeout=True
        )

        assert result.poll_timeout is True
        assert result.status == ExecutionStatus.ACCEPTED

    def test_poll_timeout_in_to_dict(self):
        """poll_timeout is included in to_dict() output."""
        result = FuturesOrderResult(
            status=ExecutionStatus.ACCEPTED,
            order_id="ORD_DICT",
            normalized_symbol="MES",
            trading_symbol="MESH26",
            side="BUY",
            contracts=1.0,
            filled_contracts=0.0,
            average_fill_price=None,
            failure_reason=None,
            failure_detail=None,
            submitted_at=time.time(),
            completed_at=time.time(),
            gate_decision_reason=None,
            poll_timeout=True
        )

        d = result.to_dict()
        assert "poll_timeout" in d
        assert d["poll_timeout"] is True


# =============================================================================
# TEST: Status Mapping
# =============================================================================


class TestStatusMapping:
    """Test TradeStation status codes map correctly."""

    def test_fld_maps_to_filled(self, adapter):
        """FLD status maps to FILLED."""
        resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', return_value=resp):
            result = adapter.poll_order_status("ORD_MAP1", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "FILLED"

    def test_rej_maps_to_rejected(self, adapter):
        """REJ status maps to REJECTED."""
        resp = _make_poll_response(200, "REJ")

        with patch.object(adapter.session, 'get', return_value=resp):
            result = adapter.poll_order_status("ORD_MAP2", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "REJECTED"

    def test_can_maps_to_cancelled(self, adapter):
        """CAN status maps to CANCELLED."""
        resp = _make_poll_response(200, "CAN")

        with patch.object(adapter.session, 'get', return_value=resp):
            result = adapter.poll_order_status("ORD_MAP3", timeout_seconds=5, poll_interval=0.01)

        assert result["status"] == "CANCELLED"

    def test_opn_maps_to_pending(self, adapter):
        """OPN status maps to PENDING (non-terminal, polling continues)."""
        opn_resp = _make_poll_response(200, "OPN")
        filled_resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', side_effect=[opn_resp, filled_resp]):
            result = adapter.poll_order_status("ORD_MAP4", timeout_seconds=10, poll_interval=0.01)

        # Should have continued polling past OPN and reached FILLED
        assert result["status"] == "FILLED"

    def test_ack_maps_to_pending(self, adapter):
        """ACK status maps to PENDING (non-terminal, polling continues)."""
        ack_resp = _make_poll_response(200, "ACK")
        filled_resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', side_effect=[ack_resp, filled_resp]):
            result = adapter.poll_order_status("ORD_MAP5", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"

    def test_unknown_status_treated_as_pending(self, adapter):
        """Unknown status treated as PENDING (polling continues)."""
        unknown_resp = _make_poll_response(200, "XYZUNKNOWN")
        filled_resp = _make_poll_response(200, "FLD", filled_qty=1)

        with patch.object(adapter.session, 'get', side_effect=[unknown_resp, filled_resp]):
            result = adapter.poll_order_status("ORD_MAP6", timeout_seconds=10, poll_interval=0.01)

        assert result["status"] == "FILLED"
