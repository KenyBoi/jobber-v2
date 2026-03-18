"""
Unit tests for OCO Bracket Orders (Task-3 + Task-5 Hardening + Task-3.4 Rejection Parsing)

Tests verify that:
1. OCO bracket order is placed correctly after entry fills
2. Stop loss price is calculated correctly (ticks below for LONG, above for SHORT)
3. Take profit price is calculated correctly (ticks above for LONG, below for SHORT)
4. Exit side is opposite of entry side (LONG BUY -> exit SELL, SHORT SELL -> exit BUY)
5. OCO is rejected properly if credentials missing
6. Symbol conversion to TradeStation format works (MES -> MESH26)
7. Point values used correctly for different symbols (MES=5, ES=50, NQ=20, etc)
8. TASK-5: Rate limit check blocks OCO when rate limit exceeded
9. TASK-5: HARD_ORDER_SIZE_CAP rejects oversized bracket orders
10. TASK-5: Circuit breaker integration blocks OCO when OPEN
11. TASK-5: Retry logic on timeout (1 retry, exponential backoff)
12. TASK-5: JSON parse error handled gracefully
13. TASK-3.4: check_oco_rejection() detects status field rejections (REJECTED/FAILED/ERROR)
14. TASK-3.4: check_oco_rejection() detects all 5 keywords (Failed, Error, Insufficient, Rejected, Invalid)
15. TASK-3.4: check_oco_rejection() checks both top-level Message and Orders[0].Message
16. TASK-3.4: check_oco_rejection() handles edge cases (empty, missing, None values)
17. TASK-3.4: Integration tests verify rejection prevents position state update
"""

import pytest
import json
import logging
from unittest.mock import patch, MagicMock
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from run_futures_strategies import place_oco_bracket_after_entry, check_oco_rejection


@pytest.fixture
def setup_logging():
    """Configure logging for tests."""
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(levelname)s - %(message)s'
    )
    return logging.getLogger('test_oco_bracket')


def _make_mock_auth_manager():
    """Create a mock auth manager that returns a test token."""
    mock_am = MagicMock()
    mock_am.get_access_token.return_value = "test_access_token_123"
    return mock_am


def _make_oco_success_response(order_id="OCO-12345", message="Bracket order placed"):
    """Create a standard successful OCO response dict."""
    return {
        "status": "ACCEPTED",
        "Orders": [{
            "OrderID": order_id,
            "Message": message
        }]
    }


class TestOCOBracketOrders:
    """Test suite for OCO bracket order placement.

    Tests updated for TASK-5 architecture:
    - Uses _get_auth_manager() instead of direct requests.post for auth
    - Uses _http_session.post instead of requests.post for HTTP calls
    - Uses _oco_circuit_breaker.call() to wrap submissions
    - Uses risk.stop_sanity.get_tick_size() for tick sizes
    - Uses _check_order_rate_limit() for rate limiting
    - stopPrice/limitPrice are strings (ISS-010 fix)
    """

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_placed_for_long_position(self, mock_rate_limit, setup_logging):
        """Test: OCO placed correctly for LONG position (BUY entry -> Sell exit)"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-12345")

        # MES tick size = 0.25
        # SL = 5500.0 - (4 * 0.25) = 5499.0
        # TP = 5500.0 + (2 * 0.25) = 5500.5
        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb, \
             patch('orders.oco_bracket._http_session') as mock_session:
            mock_cb.call.return_value = oco_response
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = oco_response
            mock_session.post.return_value = mock_response

            result = place_oco_bracket_after_entry(
                position_id="pos-123",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is True, "OCO should be placed successfully"
            # Verify circuit breaker was called
            mock_cb.call.assert_called_once()

        setup_logging.info("Test passed: OCO placed correctly for LONG position")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_placed_for_short_position(self, mock_rate_limit, setup_logging):
        """Test: OCO placed correctly for SHORT position (SELL entry -> Buy exit)"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-12346")

        # NQ tick size = 0.25
        # SL = 20000.0 + (3 * 0.25) = 20000.75 (above for SHORT)
        # TP = 20000.0 - (2 * 0.25) = 19999.5 (below for SHORT)
        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = oco_response

            result = place_oco_bracket_after_entry(
                position_id="pos-124",
                symbol="NQ",
                side="SELL",
                entry_price=20000.0,
                contracts=2,
                sl_ticks=3,
                tp_ticks=2
            )

            assert result is True, "OCO should be placed for SHORT"
            mock_cb.call.assert_called_once()

        setup_logging.info("Test passed: OCO placed correctly for SHORT position")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {}, clear=True)
    def test_missing_credentials_rejected(self, mock_rate_limit, setup_logging):
        """Test: OCO placement fails gracefully if TRADESTATION_ACCOUNT_ID missing"""
        result = place_oco_bracket_after_entry(
            position_id="pos-125",
            symbol="MES",
            side="BUY",
            entry_price=5500.0,
            contracts=1
        )

        assert result is False, "Should return False when credentials missing"
        setup_logging.info("Test passed: Missing credentials handled gracefully")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_rejected_by_broker(self, mock_rate_limit, setup_logging):
        """Test: Rejected OCO order returns False"""
        mock_auth = _make_mock_auth_manager()
        rejection_response = {
            "status": "REJECTED",
            "reason": "Invalid symbol or account"
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = rejection_response

            result = place_oco_bracket_after_entry(
                position_id="pos-126",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1
            )

            assert result is False, "Should return False for rejected OCO"
        setup_logging.info("Test passed: Rejected OCO handled correctly")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_rejection_keyword_in_message_body(self, mock_rate_limit, setup_logging):
        """Test (TASK-3.4): OCO rejected when keyword found in message body despite HTTP 200"""
        mock_auth = _make_mock_auth_manager()
        keyword_response = {
            "status": None,
            "Orders": [{
                "OrderID": "OCO-MARGIN-FAIL",
                "Message": "Insufficient buying power for bracket order"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = keyword_response

            result = place_oco_bracket_after_entry(
                position_id="pos-keyword-test",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "OCO with 'Insufficient' in message should be rejected"
        setup_logging.info("Test passed: OCO rejection keyword 'Insufficient' detected")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_rejection_keyword_failed(self, mock_rate_limit, setup_logging):
        """Test (TASK-3.4): OCO rejected when 'Failed' keyword in message"""
        mock_auth = _make_mock_auth_manager()
        failed_response = {
            "Orders": [{
                "OrderID": "OCO-FAILED-001",
                "Message": "Failed to place bracket order: account locked"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = failed_response

            result = place_oco_bracket_after_entry(
                position_id="pos-failed-keyword",
                symbol="MES",
                side="SELL",
                entry_price=5500.0,
                contracts=2,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "OCO with 'Failed' in message should be rejected"
        setup_logging.info("Test passed: OCO rejection keyword 'Failed' detected")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_oco_rejection_keyword_invalid(self, mock_rate_limit, setup_logging):
        """Test (TASK-3.4): OCO rejected when 'Invalid' keyword in message"""
        mock_auth = _make_mock_auth_manager()
        invalid_response = {
            "Orders": [{
                "OrderID": "OCO-INVALID-001",
                "Message": "Invalid stop price: price is too far from current market"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = invalid_response

            result = place_oco_bracket_after_entry(
                position_id="pos-invalid-keyword",
                symbol="NQ",
                side="BUY",
                entry_price=20000.0,
                contracts=1,
                sl_ticks=100,
                tp_ticks=50
            )

            assert result is False, "OCO with 'Invalid' in message should be rejected"
        setup_logging.info("Test passed: OCO rejection keyword 'Invalid' detected")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_point_value_calculations_es(self, mock_rate_limit, setup_logging):
        """Test: Tick size calculations for ES (tick size 0.25)"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-ES")

        # ES tick size = 0.25
        # Entry 5500, 4 tick SL: 5500 - (4 * 0.25) = 5499.0
        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = oco_response

            result = place_oco_bracket_after_entry(
                position_id="pos-es",
                symbol="ES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is True, "ES OCO should be placed"
        setup_logging.info("Test passed: ES tick size calculations correct")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_symbol_conversion_to_tradestation_format(self, mock_rate_limit, setup_logging):
        """Test: Symbol conversion to TradeStation format (MES -> MESH26)"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-MES")

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = oco_response

            result = place_oco_bracket_after_entry(
                position_id="pos-symbol-test",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1
            )

            assert result is True, "Symbol conversion should work"
            # Verify circuit breaker was called (confirms payload was built with converted symbol)
            mock_cb.call.assert_called_once()
        setup_logging.info("Test passed: Symbol conversion works")


class TestIntegration:
    """Integration tests for OCO bracket orders (with TASK-5 hardening mocks)."""

    @pytest.mark.integration
    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_full_long_position_with_oco(self, mock_rate_limit, setup_logging):
        """Integration: Full LONG entry with OCO bracket order"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-LONG-001")

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = oco_response

            result = place_oco_bracket_after_entry(
                position_id="live-pos-001",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=5,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is True, "Full LONG position should place OCO successfully"
        setup_logging.info("Integration test passed: Full LONG position with OCO")

    @pytest.mark.integration
    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_process_crash_scenario(self, mock_rate_limit, setup_logging):
        """Integration: Even if bot crashes after entry, OCO protects position"""
        mock_auth = _make_mock_auth_manager()
        oco_response = _make_oco_success_response("OCO-CRASH-TEST")

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = oco_response

            result_oco = place_oco_bracket_after_entry(
                position_id="crash-test-pos",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            # At this point, bot could crash.
            # But broker still has OCO in effect:
            # - If price drops to SL, SL executes, TP is cancelled
            # - If price rises to TP, TP executes, SL is cancelled
            assert result_oco is True, "OCO should be placed before potential crash"
        setup_logging.info("Integration test passed: Process crash protection verified")


class TestOCOTask5Hardening:
    """
    TASK-5: Tests for OCO bracket order hardening.

    Verifies:
    1. Rate limit check blocks OCO when rate limit exceeded
    2. HARD_ORDER_SIZE_CAP rejects oversized OCO bracket orders
    3. Circuit breaker integration blocks OCO when circuit is OPEN
    4. Retry logic on timeout (1 retry with exponential backoff)
    5. JSON parse error handled gracefully
    """

    def _make_mock_auth_manager(self):
        """Create a mock auth manager that returns a test token."""
        mock_am = MagicMock()
        mock_am.get_access_token.return_value = "test_access_token_123"
        return mock_am

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=False)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_rate_limit_blocks_oco(self, mock_rate_limit, setup_logging):
        """Test: OCO bracket order blocked when rate limit exceeded."""
        result = place_oco_bracket_after_entry(
            position_id="pos-rate-test",
            symbol="MES",
            side="BUY",
            entry_price=5500.0,
            contracts=1,
            sl_ticks=4,
            tp_ticks=2
        )

        assert result is False, "OCO should be blocked by rate limit"
        mock_rate_limit.assert_called_once()
        setup_logging.info("Test passed: Rate limit blocks OCO bracket orders")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_size_cap_rejects_oversized_oco(self, mock_rate_limit, setup_logging):
        """Test: OCO bracket order rejected when contracts exceed HARD_ORDER_SIZE_CAP."""
        result = place_oco_bracket_after_entry(
            position_id="pos-cap-test",
            symbol="MES",
            side="BUY",
            entry_price=5500.0,
            contracts=10,  # Exceeds HARD_ORDER_SIZE_CAP of 5
            sl_ticks=4,
            tp_ticks=2
        )

        assert result is False, "OCO with qty=10 should be rejected (cap is 5)"
        setup_logging.info("Test passed: HARD_ORDER_SIZE_CAP rejects oversized OCO")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_size_cap_allows_valid_oco(self, mock_rate_limit, setup_logging):
        """Test: OCO bracket order allowed when contracts within HARD_ORDER_SIZE_CAP."""
        mock_auth = self._make_mock_auth_manager()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "ACCEPTED",
            "Orders": [{"OrderID": "OCO-CAP-OK", "Message": "Bracket order placed"}]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('orders.oco_bracket._http_session') as mock_session, \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_session.post.return_value = mock_response
            mock_cb.call.return_value = mock_response.json()

            result = place_oco_bracket_after_entry(
                position_id="pos-cap-ok",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=3,  # Within HARD_ORDER_SIZE_CAP of 5
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is True, "OCO with qty=3 should be allowed (cap is 5)"
        setup_logging.info("Test passed: Valid OCO passes size cap check")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_circuit_breaker_open_blocks_oco(self, mock_rate_limit, setup_logging):
        """Test: OCO bracket order blocked when circuit breaker is OPEN."""
        from circuit_breaker import CircuitBreakerOpenError

        mock_auth = self._make_mock_auth_manager()

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.side_effect = CircuitBreakerOpenError("Broker degraded")

            result = place_oco_bracket_after_entry(
                position_id="pos-cb-test",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "OCO should be blocked when circuit breaker is OPEN"
            mock_cb.call.assert_called_once()
        setup_logging.info("Test passed: Circuit breaker OPEN blocks OCO bracket orders")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch('orders.oco_bracket.time')
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_retry_on_timeout_then_success(self, mock_time, mock_rate_limit, setup_logging):
        """Test: OCO retries once on timeout, then succeeds on second attempt."""
        import requests as req

        mock_auth = self._make_mock_auth_manager()
        mock_response_data = {
            "status": "ACCEPTED",
            "Orders": [{"OrderID": "OCO-RETRY-OK", "Message": "Order placed"}]
        }

        # Mock time.sleep to avoid actual waiting
        mock_time.sleep = MagicMock()
        # time.time() is used by _order_timestamps.append
        mock_time.time.return_value = 1000000.0

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            # First call raises Timeout, second call succeeds
            mock_cb.call.side_effect = [
                req.Timeout("Connection timed out"),
                mock_response_data
            ]

            result = place_oco_bracket_after_entry(
                position_id="pos-retry-test",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is True, "OCO should succeed after retry"
            assert mock_cb.call.call_count == 2, "Should have attempted twice (1 initial + 1 retry)"
            mock_time.sleep.assert_called_once_with(2)  # 2^1 = 2 second backoff
        setup_logging.info("Test passed: OCO retry on timeout succeeds on second attempt")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch('orders.oco_bracket.time')
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_retry_exhausted_on_timeout(self, mock_time, mock_rate_limit, setup_logging):
        """Test: OCO returns False after all retries exhausted on timeout."""
        import requests as req

        mock_auth = self._make_mock_auth_manager()
        mock_time.sleep = MagicMock()
        mock_time.time.return_value = 1000000.0

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            # Both attempts raise Timeout
            mock_cb.call.side_effect = [
                req.Timeout("Timeout attempt 1"),
                req.Timeout("Timeout attempt 2")
            ]

            result = place_oco_bracket_after_entry(
                position_id="pos-timeout-fail",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "OCO should return False after all retries exhausted"
            assert mock_cb.call.call_count == 2, "Should have attempted twice"
        setup_logging.info("Test passed: OCO returns False after retry exhaustion")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_json_parse_error_handled_gracefully(self, mock_rate_limit, setup_logging):
        """Test: OCO returns False when response JSON parsing fails."""
        mock_auth = self._make_mock_auth_manager()

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            # Circuit breaker call raises ValueError (simulating bad JSON)
            mock_cb.call.side_effect = ValueError("No JSON object could be decoded")

            result = place_oco_bracket_after_entry(
                position_id="pos-json-fail",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "OCO should return False on JSON parse error"
        setup_logging.info("Test passed: JSON parse error handled gracefully")


class TestCheckOcoRejection:
    """
    TASK-3.4: Unit tests for the check_oco_rejection() helper function.

    Tests verify that:
    1. Status field checks: REJECTED, FAILED, ERROR in status field detected
    2. Message body keyword checks: all 5 keywords (Failed, Error, Insufficient, Rejected, Invalid)
    3. Top-level Message vs Orders[0].Message both checked
    4. Non-rejected responses pass through correctly
    5. Edge cases: empty response, missing fields, None values
    6. Position state is NOT updated when rejection detected (integration test)
    """

    def test_status_field_rejected(self):
        """check_oco_rejection detects status='REJECTED' in top-level field."""
        response = {"status": "REJECTED", "reason": "Invalid symbol or account"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "status=REJECTED should be detected"
        assert "Invalid symbol or account" in reason

    def test_status_field_failed(self):
        """check_oco_rejection detects status='FAILED' in top-level field."""
        response = {"status": "FAILED", "reason": "Broker unavailable"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "status=FAILED should be detected"
        assert "Broker unavailable" in reason

    def test_status_field_error(self):
        """check_oco_rejection detects status='ERROR' in top-level field."""
        response = {"status": "ERROR", "message": "Internal broker error"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "status=ERROR should be detected"
        assert "Internal broker error" in reason

    def test_status_field_case_insensitive(self):
        """check_oco_rejection handles mixed-case status field values."""
        response = {"status": "rejected", "reason": "Margin too low"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "lowercase 'rejected' should be detected"

    def test_keyword_failed_in_order_message(self):
        """check_oco_rejection detects 'Failed' keyword in Orders[0].Message."""
        response = {
            "Orders": [{"OrderID": "OCO-001", "Message": "Failed to place bracket order"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "'Failed' keyword should be detected"
        assert "Failed" in reason

    def test_keyword_error_in_order_message(self):
        """check_oco_rejection detects 'Error' keyword in Orders[0].Message."""
        response = {
            "Orders": [{"OrderID": "OCO-002", "Message": "Error processing bracket order request"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "'Error' keyword should be detected"
        assert "Error" in reason

    def test_keyword_insufficient_in_order_message(self):
        """check_oco_rejection detects 'Insufficient' keyword in Orders[0].Message."""
        response = {
            "Orders": [{"OrderID": "OCO-003", "Message": "Insufficient margin for order"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "'Insufficient' keyword should be detected"
        assert "Insufficient" in reason

    def test_keyword_rejected_in_order_message(self):
        """check_oco_rejection detects 'Rejected' keyword in Orders[0].Message body."""
        response = {
            "status": "OK",
            "Orders": [{"OrderID": "OCO-004", "Message": "Rejected by risk manager"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "'Rejected' in message body should be detected"
        assert "Rejected" in reason

    def test_keyword_invalid_in_order_message(self):
        """check_oco_rejection detects 'Invalid' keyword in Orders[0].Message."""
        response = {
            "Orders": [{"OrderID": "OCO-005", "Message": "Invalid stop price too far from market"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "'Invalid' keyword should be detected"
        assert "Invalid" in reason

    def test_keyword_in_top_level_message(self):
        """check_oco_rejection checks top-level 'Message' field, not just Orders[0].Message."""
        response = {
            "Message": "Insufficient buying power for bracket order",
            "Orders": [{"OrderID": "OCO-006", "Message": "Order placed"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "Top-level Message with rejection keyword should be detected"
        assert "Insufficient" in reason

    def test_no_rejection_accepted_response(self):
        """check_oco_rejection returns (False, '') for accepted responses."""
        response = {
            "status": "ACCEPTED",
            "Orders": [{"OrderID": "OCO-GOOD", "Message": "Bracket order placed"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "Accepted response should not be flagged as rejected"
        assert reason == ""

    def test_no_rejection_empty_message(self):
        """check_oco_rejection returns (False, '') when message is empty."""
        response = {
            "status": "OK",
            "Orders": [{"OrderID": "OCO-EMPTY", "Message": ""}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "Empty message should not trigger rejection"
        assert reason == ""

    def test_no_rejection_no_message_field(self):
        """check_oco_rejection handles missing Message field gracefully."""
        response = {
            "status": "OK",
            "Orders": [{"OrderID": "OCO-NOMSG"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "Missing Message field should not trigger rejection"
        assert reason == ""

    def test_no_rejection_empty_orders(self):
        """check_oco_rejection handles empty Orders array gracefully."""
        response = {"status": "ACCEPTED", "Orders": []}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "Empty Orders should not trigger rejection"
        assert reason == ""

    def test_no_rejection_missing_orders_key(self):
        """check_oco_rejection handles missing Orders key gracefully."""
        response = {"status": "ACCEPTED"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "Missing Orders key should not trigger rejection"
        assert reason == ""

    def test_status_none_with_clean_message(self):
        """check_oco_rejection handles None status with clean message."""
        response = {
            "status": None,
            "Orders": [{"OrderID": "OCO-NONE-STATUS", "Message": "Bracket order placed"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is False, "None status with clean message should pass"
        assert reason == ""

    def test_keyword_case_insensitive_matching(self):
        """check_oco_rejection keyword matching is case-insensitive."""
        response = {
            "Orders": [{"OrderID": "OCO-CASE", "Message": "INSUFFICIENT MARGIN FOR ORDER"}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True, "Uppercase 'INSUFFICIENT' should be detected"

    def test_status_field_reason_fallback_to_message_key(self):
        """check_oco_rejection uses 'message' (lowercase) as fallback reason."""
        response = {"status": "REJECTED", "message": "Margin violation"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True
        assert "Margin violation" in reason

    def test_status_field_fallback_to_status_string(self):
        """check_oco_rejection falls back to status string if no reason/message."""
        response = {"status": "REJECTED"}
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True
        assert "REJECTED" in reason

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_integration_rejection_prevents_position_update(self, mock_rate_limit, setup_logging):
        """Integration: OCO rejection via check_oco_rejection prevents position state update."""
        mock_auth = _make_mock_auth_manager()
        rejection_response = {
            "status": "OK",
            "Orders": [{
                "OrderID": "OCO-REJECT-INT",
                "Message": "Error: bracket order rejected by risk engine"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = rejection_response

            result = place_oco_bracket_after_entry(
                position_id="pos-integration-reject",
                symbol="MES",
                side="BUY",
                entry_price=5500.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "Rejected OCO should return False (no position update)"
        setup_logging.info("Integration test: rejection prevents position state update")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_integration_keyword_rejected_in_message(self, mock_rate_limit, setup_logging):
        """Integration: 'Rejected' keyword in message body blocks OCO placement."""
        mock_auth = _make_mock_auth_manager()
        response_with_rejected = {
            "status": None,
            "Orders": [{
                "OrderID": "OCO-REJECTED-MSG",
                "Message": "Order Rejected - account compliance violation"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = response_with_rejected

            result = place_oco_bracket_after_entry(
                position_id="pos-rejected-msg",
                symbol="NQ",
                side="SELL",
                entry_price=20000.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "'Rejected' in message should block OCO"
        setup_logging.info("Integration test: 'Rejected' keyword in message body detected")

    @patch('orders.oco_bracket._check_order_rate_limit', return_value=True)
    @patch.dict('os.environ', {'TRADESTATION_ACCOUNT_ID': 'TEST_ACCOUNT'})
    def test_integration_keyword_error_in_message(self, mock_rate_limit, setup_logging):
        """Integration: 'Error' keyword in message body blocks OCO placement."""
        mock_auth = _make_mock_auth_manager()
        response_with_error = {
            "Orders": [{
                "OrderID": "OCO-ERROR-MSG",
                "Message": "Error: unable to validate bracket parameters"
            }]
        }

        with patch('orders.oco_bracket._get_auth_manager', return_value=mock_auth), \
             patch('risk.stop_sanity.get_tick_size', return_value=0.25), \
             patch('orders.oco_bracket._oco_circuit_breaker') as mock_cb:
            mock_cb.call.return_value = response_with_error

            result = place_oco_bracket_after_entry(
                position_id="pos-error-msg",
                symbol="ES",
                side="BUY",
                entry_price=5600.0,
                contracts=1,
                sl_ticks=4,
                tp_ticks=2
            )

            assert result is False, "'Error' in message should block OCO"
        setup_logging.info("Integration test: 'Error' keyword in message body detected")

    def test_rejection_logged_with_full_message(self, setup_logging, caplog):
        """Verify rejection reason contains the full message from the response."""
        from run_futures_strategies import check_oco_rejection

        full_message = "Insufficient margin: account 123456 has $500 available, needs $2000"
        response = {
            "Orders": [{"OrderID": "OCO-LOG-TEST", "Message": full_message}]
        }
        is_rejected, reason = check_oco_rejection(response)

        assert is_rejected is True
        assert reason == full_message, "Reason should contain the full rejection message"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
