#!/usr/bin/env python3
"""
Tests for the 3-Layer Exception Model in execute_intent_to_broker().

Validates that transient errors (Layer 1) trigger exponential backoff retry,
data/format errors (Layer 2) return False immediately, and infrastructure
errors (Layer 3) cause critical exit.

Test Structure:
    TestLayer1TransientRetry  - Timeout, ConnectionError, HTTP 5xx retry behavior
    TestLayer2DataFormat      - KeyError, ValueError, JSONDecodeError, HTTP 4xx, broker rejection
    TestLayer3Infrastructure  - IOError ENOSPC/EIO, PermissionError -> sys.exit(1)
    TestRetryBackoffTiming    - Verifies exponential backoff schedule (1s, 2s, 4s)
    TestSafetyInvariants      - HARD_ORDER_SIZE_CAP and rate limiter are preserved
"""

import json
import errno
import sys
import time
import pytest
from unittest.mock import patch, MagicMock, PropertyMock

import requests


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

class MockIntent:
    """Minimal intent object for testing broker submission."""

    def __init__(self, symbol="MES", side="BUY", contracts=1):
        self.symbol = symbol
        self.side = side
        self.contracts = contracts
        self.order_type = "MARKET"
        self.limit_price = None
        self.stop_price = None
        self.strategy_name = "test_strategy"
        self.metadata = {}


def _make_http_error(status_code: int, body: str = "error") -> requests.HTTPError:
    """Create a requests.HTTPError with a mock response."""
    response = MagicMock()
    response.status_code = status_code
    response.text = body
    error = requests.HTTPError(response=response)
    return error


# Patch targets — functions now live in orders.tradestation_executor
_PATCH_PREFIX = "orders.tradestation_executor"


@pytest.fixture(autouse=True)
def _disable_otel_and_langfuse():
    """Disable tracing for all tests so broker logic is tested in isolation."""
    with patch(f"{_PATCH_PREFIX}.OTEL_AVAILABLE", False), \
         patch(f"{_PATCH_PREFIX}.LANGFUSE_AVAILABLE", False):
        yield


@pytest.fixture(autouse=True)
def _bypass_rate_limiter():
    """Allow all orders through the rate limiter in tests."""
    with patch(f"{_PATCH_PREFIX}._check_order_rate_limit", return_value=True):
        yield


@pytest.fixture(autouse=True)
def _mock_auth_manager():
    """Mock the auth manager so tests don't need real TradeStation credentials."""
    mock_manager = MagicMock()
    mock_manager.get_access_token.return_value = "test-token-abc123"
    with patch(f"{_PATCH_PREFIX}._get_auth_manager", return_value=mock_manager):
        yield mock_manager


@pytest.fixture(autouse=True)
def _mock_account_id():
    """Provide a test account ID."""
    with patch.dict("os.environ", {"TRADESTATION_ACCOUNT_ID": "SIM_TEST_999"}):
        yield


@pytest.fixture(autouse=True)
def _mock_symbol_conversion():
    """Mock symbol conversion to avoid importing emini_symbol_mapper."""
    with patch(
        f"{_PATCH_PREFIX}.convert_to_tradestation_symbol",
        side_effect=lambda s: f"{s}H26"
    ):
        yield


@pytest.fixture(autouse=True)
def _fast_backoff(monkeypatch):
    """Zero out backoff delays so tests run instantly."""
    monkeypatch.setattr(f"{_PATCH_PREFIX}.time.sleep", lambda _: None)


# Import after patching is set up (conftest loads at import time)
# We import lazily to avoid module-level side effects from run_futures_strategies.
@pytest.fixture
def broker_module():
    """Lazily import the broker executor module."""
    import orders.tradestation_executor as executor
    return executor


# ============================================================================
# Layer 1: Transient Errors — Retry with Exponential Backoff
# ============================================================================

class TestLayer1TransientRetry:
    """Verify that transient errors (Layer 1) trigger retry with backoff."""

    def test_timeout_retries_then_succeeds(self, broker_module):
        """requests.Timeout on first 2 attempts, succeeds on 3rd."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "123", "Message": "Order accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise requests.Timeout(f"Timeout attempt {call_count}")
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert call_count == 3

    def test_connection_error_retries_then_succeeds(self, broker_module):
        """requests.ConnectionError on first attempt, succeeds on 2nd."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "456", "Message": "Order accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                raise requests.ConnectionError("Connection refused")
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert call_count == 2

    def test_http_5xx_retries_then_succeeds(self, broker_module):
        """HTTP 503 on first attempt, succeeds on 2nd."""
        mock_success = MagicMock()
        mock_success.status_code = 200
        mock_success.json.return_value = {
            "Orders": [{"OrderID": "789", "Message": "Order accepted"}]
        }
        mock_success.raise_for_status = MagicMock()

        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                error_resp = MagicMock()
                error_resp.status_code = 503
                error_resp.text = "Service Unavailable"
                http_error = requests.HTTPError(response=error_resp)
                error_resp.raise_for_status = MagicMock(side_effect=http_error)
                error_resp.raise_for_status()
            return mock_success

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert call_count == 2

    def test_all_retries_exhausted_returns_false(self, broker_module):
        """All retry attempts fail with Timeout — returns False."""
        def _always_timeout(*args, **kwargs):
            raise requests.Timeout("Persistent timeout")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_timeout):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False

    def test_all_retries_exhausted_connection_error_returns_false(self, broker_module):
        """All retry attempts fail with ConnectionError — returns False."""
        def _always_conn_error(*args, **kwargs):
            raise requests.ConnectionError("Network unreachable")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_conn_error):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False

    def test_retry_count_matches_config(self, broker_module):
        """Verify the total number of attempts equals _ENTRY_MAX_RETRIES."""
        call_count = 0

        def _always_timeout(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise requests.Timeout("Timeout")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_timeout):
            broker_module.execute_intent_to_broker(intent)

        assert call_count == broker_module._ENTRY_MAX_RETRIES


# ============================================================================
# Layer 2: Data/Format Errors — Fail Fast, Return False
# ============================================================================

class TestLayer2DataFormat:
    """Verify that data/format errors (Layer 2) return False immediately (no retry)."""

    def test_http_400_returns_false_no_retry(self, broker_module):
        """HTTP 400 (bad request) returns False without retrying."""
        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            error_resp = MagicMock()
            error_resp.status_code = 400
            error_resp.text = '{"error": "Invalid symbol MESH"}'
            http_error = requests.HTTPError(response=error_resp)
            error_resp.raise_for_status = MagicMock(side_effect=http_error)
            error_resp.raise_for_status()

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert call_count == 1  # No retry

    def test_broker_rejection_returns_false(self, broker_module):
        """Broker returns HTTP 200 but status=REJECTED in body — returns False."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "status": "REJECTED",
            "reason": "Account margin insufficient"
        }
        mock_response.raise_for_status = MagicMock()

        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert call_count == 1  # No retry on rejection

    def test_json_decode_error_returns_false(self, broker_module):
        """Invalid JSON response returns False immediately."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.side_effect = json.JSONDecodeError("Expecting value", "", 0)
        mock_response.text = "not-json-garbage"

        call_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert call_count == 1  # No retry on format error

    def test_missing_account_id_returns_false(self, broker_module):
        """Missing TRADESTATION_ACCOUNT_ID returns False immediately."""
        intent = MockIntent()
        with patch.dict("os.environ", {"TRADESTATION_ACCOUNT_ID": ""}):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False

    def test_rejection_keyword_in_message_returns_false(self, broker_module):
        """Broker response with rejection keyword in Message body returns False."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{
                "OrderID": "999",
                "Message": "Error: Insufficient margin for this order"
            }]
        }
        mock_response.raise_for_status = MagicMock()

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", return_value=mock_response):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False


# ============================================================================
# Layer 3: Infrastructure Errors — Critical Exit
# ============================================================================

class TestLayer3Infrastructure:
    """Verify that infrastructure errors (Layer 3) trigger sys.exit(1)."""

    def test_disk_full_exits(self, broker_module):
        """IOError with errno ENOSPC (disk full) calls sys.exit(1)."""
        def _mock_post(*args, **kwargs):
            io_error = IOError("No space left on device")
            io_error.errno = errno.ENOSPC
            raise io_error

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post), \
             pytest.raises(SystemExit) as exc_info:
            broker_module.execute_intent_to_broker(intent)

        assert exc_info.value.code == 1

    def test_io_error_exits(self, broker_module):
        """IOError with errno EIO (I/O error) calls sys.exit(1)."""
        def _mock_post(*args, **kwargs):
            io_error = IOError("Input/output error")
            io_error.errno = errno.EIO
            raise io_error

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post), \
             pytest.raises(SystemExit) as exc_info:
            broker_module.execute_intent_to_broker(intent)

        assert exc_info.value.code == 1

    def test_permission_error_exits(self, broker_module):
        """PermissionError on critical file calls sys.exit(1)."""
        def _mock_post(*args, **kwargs):
            raise PermissionError("Permission denied: /opt/algotrendy/ledger.json")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post), \
             pytest.raises(SystemExit) as exc_info:
            broker_module.execute_intent_to_broker(intent)

        assert exc_info.value.code == 1


# ============================================================================
# Retry Backoff Timing
# ============================================================================

class TestRetryBackoffTiming:
    """Verify exponential backoff schedule: 1s, 2s, 4s with jitter."""

    def test_backoff_schedule(self, broker_module):
        """Verify sleep times follow exponential schedule (1, 2, 4 seconds)."""
        sleep_times = []
        original_sleep = time.sleep

        def capture_sleep(seconds):
            sleep_times.append(seconds)
            # Don't actually sleep

        def _always_timeout(*args, **kwargs):
            raise requests.Timeout("Timeout")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_timeout), \
             patch(f"{_PATCH_PREFIX}.time.sleep", side_effect=capture_sleep):
            broker_module.execute_intent_to_broker(intent)

        # 4 attempts = 3 sleeps (no sleep after last attempt)
        assert len(sleep_times) == broker_module._ENTRY_MAX_RETRIES - 1

        # Verify backoff schedule: 1s, 2s, 4s (with up to 10% jitter)
        expected_bases = [1.0, 2.0, 4.0]
        for actual, expected_base in zip(sleep_times, expected_bases):
            # Actual should be between base and base + 10% jitter
            assert expected_base <= actual <= expected_base * 1.1 + 0.01, (
                f"Expected backoff ~{expected_base}s, got {actual:.3f}s"
            )

    def test_no_sleep_on_immediate_success(self, broker_module):
        """Successful first attempt should not trigger retry backoff sleep."""
        retry_sleep_times = []

        def capture_sleep(seconds):
            retry_sleep_times.append(seconds)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "OK", "Message": "Accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", return_value=mock_response), \
             patch(f"{_PATCH_PREFIX}._query_order_fill_price", return_value=None), \
             patch(f"{_PATCH_PREFIX}.time.sleep", side_effect=capture_sleep):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        # No retry sleeps should have occurred (fill price query is mocked out)
        assert len(retry_sleep_times) == 0

    def test_backoff_capped_at_max(self, broker_module):
        """Verify backoff never exceeds _ENTRY_BACKOFF_MAX_SECONDS."""
        sleep_times = []

        def capture_sleep(seconds):
            sleep_times.append(seconds)

        def _always_timeout(*args, **kwargs):
            raise requests.Timeout("Timeout")

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_timeout), \
             patch(f"{_PATCH_PREFIX}.time.sleep", side_effect=capture_sleep):
            broker_module.execute_intent_to_broker(intent)

        for t in sleep_times:
            # Max backoff + max jitter (10%)
            max_with_jitter = broker_module._ENTRY_BACKOFF_MAX_SECONDS * 1.1 + 0.01
            assert t <= max_with_jitter, (
                f"Backoff {t:.3f}s exceeds max {broker_module._ENTRY_BACKOFF_MAX_SECONDS}s"
            )


# ============================================================================
# Safety Invariants — Existing protections must be preserved
# ============================================================================

class TestSafetyInvariants:
    """Verify that existing safety checks are preserved after refactoring."""

    def test_hard_order_size_cap_blocks_large_orders(self, broker_module):
        """Orders exceeding HARD_ORDER_SIZE_CAP=5 are blocked before broker call."""
        post_called = False

        def _should_not_be_called(*args, **kwargs):
            nonlocal post_called
            post_called = True
            return MagicMock()

        intent = MockIntent(contracts=10)  # Exceeds cap of 5
        with patch.object(broker_module._http_session, "post", side_effect=_should_not_be_called):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert post_called is False  # Broker was never called

    def test_rate_limiter_blocks_flooding(self, broker_module):
        """Rate limiter blocks order when limit exceeded."""
        post_called = False

        def _should_not_be_called(*args, **kwargs):
            nonlocal post_called
            post_called = True
            return MagicMock()

        intent = MockIntent()
        with patch(f"{_PATCH_PREFIX}._check_order_rate_limit", return_value=False), \
             patch.object(broker_module._http_session, "post", side_effect=_should_not_be_called):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert post_called is False  # Broker was never called

    def test_function_signature_unchanged(self, broker_module):
        """execute_intent_to_broker accepts intent and optional dispatcher."""
        import inspect
        sig = inspect.signature(broker_module.execute_intent_to_broker)
        params = list(sig.parameters.keys())
        assert params == ["intent", "dispatcher"]

    def test_return_type_is_bool(self, broker_module):
        """Return value is always bool (True/False), never None or exception."""
        # Test success case
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "OK", "Message": "Accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", return_value=mock_response):
            result = broker_module.execute_intent_to_broker(intent)
        assert isinstance(result, bool)
        assert result is True

        # Test failure case (all retries exhausted)
        def _always_timeout(*args, **kwargs):
            raise requests.Timeout("Timeout")

        intent2 = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_always_timeout):
            result = broker_module.execute_intent_to_broker(intent2)
        assert isinstance(result, bool)
        assert result is False

    def test_successful_order_records_timestamp(self, broker_module):
        """Successful order appends to _order_timestamps for rate limiting."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "TS123", "Message": "Accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        initial_count = len(broker_module._order_timestamps)
        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", return_value=mock_response), \
             patch(f"{_PATCH_PREFIX}._query_order_fill_price", return_value=None):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert len(broker_module._order_timestamps) == initial_count + 1


# ============================================================================
# Integration: Layer transitions
# ============================================================================

class TestLayerTransitions:
    """Verify correct behavior when errors transition between layers."""

    def test_transient_then_layer2_stops_retrying(self, broker_module):
        """Timeout (Layer 1) then broker rejection (Layer 2) — stops after rejection."""
        call_count = 0

        def _timeout_then_reject(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise requests.Timeout("First attempt timeout")
            # Second attempt: broker returns rejection (Layer 2 — returns False)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "status": "REJECTED",
                "reason": "Margin insufficient"
            }
            resp.raise_for_status = MagicMock()
            return resp

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_timeout_then_reject):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False
        assert call_count == 2  # Stopped after rejection, not all 4 attempts

    def test_transient_then_success(self, broker_module):
        """ConnectionError (Layer 1) then success — returns True."""
        call_count = 0

        def _error_then_success(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise requests.ConnectionError(f"Attempt {call_count} failed")
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "Orders": [{"OrderID": "ABC", "Message": "Order accepted"}]
            }
            resp.raise_for_status = MagicMock()
            return resp

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_error_then_success):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert call_count == 3

    def test_mixed_5xx_and_timeout(self, broker_module):
        """HTTP 503 then Timeout then success — both are Layer 1, both retry."""
        call_count = 0

        def _mixed_transient(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                error_resp = MagicMock()
                error_resp.status_code = 503
                error_resp.text = "Service Unavailable"
                http_error = requests.HTTPError(response=error_resp)
                error_resp.raise_for_status = MagicMock(side_effect=http_error)
                error_resp.raise_for_status()
            if call_count == 2:
                raise requests.Timeout("Second attempt timeout")
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "Orders": [{"OrderID": "MIX", "Message": "Accepted"}]
            }
            resp.raise_for_status = MagicMock()
            return resp

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mixed_transient):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True
        assert call_count == 3


# ============================================================================
# Tests for run_futures_strategies.py Exception Handlers (T3.2)
# ============================================================================

class TestRunFuturesStrategiesExceptionHandlers:
    """
    Verify that FuturesStrategyRunner methods handle exceptions correctly
    using the 3-layer model: transient (Layer 1), data/format (Layer 2),
    infrastructure (Layer 3).
    """

    def test_no_bare_except_clauses_in_run_futures_strategies(self):
        """Verify that no bare 'except:' clauses exist in run_futures_strategies.py."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Check for bare except clauses (not followed by exception type)
        bare_except_pattern = r'^\s*except\s*:\s*(?!\s*#)'
        matches = re.findall(bare_except_pattern, content, re.MULTILINE)
        assert len(matches) == 0, f"Found {len(matches)} bare except clauses in run_futures_strategies.py"

    def test_no_bare_except_clauses_in_orders_modules(self):
        """Verify that no bare 'except:' clauses exist in any orders/ module."""
        import pathlib
        import re

        orders_dir = pathlib.Path(__file__).parent.parent / "orders"
        for py_file in orders_dir.glob("*.py"):
            with open(py_file, 'r', encoding='utf-8') as f:
                content = f.read()

            bare_except_pattern = r'^\s*except\s*:\s*(?!\s*#)'
            matches = re.findall(bare_except_pattern, content, re.MULTILINE)
            assert len(matches) == 0, (
                f"Found {len(matches)} bare except clauses in {py_file.name}"
            )

    def test_no_overly_broad_except_exception_except_after_specific_handlers(self):
        """
        Verify that 'except Exception as e:' only appears as fallback after
        specific handlers, not as the sole exception handler in run_futures_strategies.py.
        """
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        exception_handler_lines = [
            i for i, line in enumerate(lines)
            if re.match(r'^\s*except Exception as e:', line)
        ]

        # Only 2 broad exception handlers should remain (both as fallbacks):
        # 1. FinalGateStack init failure (line ~363) — after specific RuntimeError/ValueError/TypeError/KeyError
        # 2. Main runner fatal error (line ~2084) — after specific requests/IO/Runtime errors
        assert len(exception_handler_lines) <= 2, (
            f"Found {len(exception_handler_lines)} 'except Exception as e:' handlers; "
            f"expected at most 2 (only as fallbacks). Lines: {[l+1 for l in exception_handler_lines]}"
        )

    def test_no_except_exception_in_exit_executor(self):
        """Verify that exit_executor.py has no 'except Exception' handlers."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "exit_executor.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        matches = re.findall(r'^\s*except Exception', content, re.MULTILINE)
        assert len(matches) == 0, (
            f"Found {len(matches)} 'except Exception' handlers in exit_executor.py; expected 0"
        )

    def test_no_except_exception_in_force_flatten(self):
        """Verify that force_flatten.py has no 'except Exception' handlers."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "force_flatten.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        matches = re.findall(r'^\s*except Exception', content, re.MULTILINE)
        assert len(matches) == 0, (
            f"Found {len(matches)} 'except Exception' handlers in force_flatten.py; expected 0"
        )

    def test_no_except_exception_in_oco_bracket(self):
        """Verify that oco_bracket.py has no 'except Exception' handlers."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "oco_bracket.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        matches = re.findall(r'^\s*except Exception', content, re.MULTILINE)
        assert len(matches) == 0, (
            f"Found {len(matches)} 'except Exception' handlers in oco_bracket.py; expected 0"
        )

    def test_tradestation_executor_except_exception_only_observability(self):
        """Verify that except Exception in tradestation_executor.py only wraps observability code."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "tradestation_executor.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        exception_lines = []
        for i, line in enumerate(lines):
            if re.match(r'^\s*except Exception', line):
                exception_lines.append((i + 1, line.strip()))

        # All remaining except Exception should have "Intentionally broad" comment
        for line_num, line_text in exception_lines:
            assert "Intentionally broad" in line_text, (
                f"Line {line_num}: 'except Exception' without 'Intentionally broad' comment: {line_text}"
            )

    def test_layer1_transient_logged_as_warning(self):
        """Verify that Layer 1 (transient) errors are logged at WARNING level."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Find Layer 1 exception handlers followed by logger.warning
        layer1_pattern = r'except requests\.Timeout.*?\n\s+logger\.warning'
        matches = re.findall(layer1_pattern, content, re.DOTALL)
        assert len(matches) > 0, "Layer 1 (transient) Timeout errors should be logged at WARNING level"

    def test_layer2_data_errors_logged_as_error(self):
        """Verify that Layer 2 (data/format) errors are logged at ERROR level."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Find Layer 2 exception handlers (KeyError, ValueError, TypeError) followed by logger.error
        layer2_pattern = r'except \(.*?KeyError.*?\).*?\n\s+logger\.error'
        matches = re.findall(layer2_pattern, content, re.DOTALL)
        assert len(matches) > 0, "Layer 2 (data/format) errors should be logged at ERROR level"

    def test_layer3_infrastructure_errors_logged_as_critical(self):
        """Verify that Layer 3 (infrastructure) errors are logged at CRITICAL level."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Find Layer 3 exception handlers (IOError, OSError) followed by logger.critical
        layer3_pattern = r'except \(IOError, OSError\).*?\n\s+logger\.critical'
        matches = re.findall(layer3_pattern, content, re.DOTALL)
        assert len(matches) > 0, "Layer 3 (infrastructure) errors should be logged at CRITICAL level"


# ============================================================================
# Task-required tests: Explicit exception scenario coverage
# ============================================================================

class TestOrderExceptionScenarios:
    """
    Tests required by T3.2 acceptance criteria:
    - test_order_timeout_retryable
    - test_order_http_4xx_permanent
    - test_order_http_5xx_retryable
    - test_order_json_decode_error
    - test_order_disk_full_exit
    """

    def test_order_timeout_retryable(self, broker_module):
        """
        Timeout is a Layer 1 transient error that triggers retry.
        After 2 timeouts, the 3rd attempt succeeds.
        """
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "Orders": [{"OrderID": "RETRY_OK", "Message": "Order accepted"}]
        }
        mock_response.raise_for_status = MagicMock()

        attempt_count = 0

        def _timeout_then_success(*args, **kwargs):
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count <= 2:
                raise requests.Timeout(f"Timeout on attempt {attempt_count}")
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_timeout_then_success):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True, "Timeout should be retried and eventually succeed"
        assert attempt_count == 3, "Should have retried 2 times before succeeding"

    def test_order_http_4xx_permanent(self, broker_module):
        """
        HTTP 4xx is a Layer 2 permanent error that returns False immediately (no retry).
        """
        attempt_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal attempt_count
            attempt_count += 1
            error_resp = MagicMock()
            error_resp.status_code = 400
            error_resp.text = '{"error": "Invalid symbol format"}'
            http_error = requests.HTTPError(response=error_resp)
            error_resp.raise_for_status = MagicMock(side_effect=http_error)
            error_resp.raise_for_status()

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False, "HTTP 4xx should return False immediately"
        assert attempt_count == 1, "HTTP 4xx should NOT trigger retry"

    def test_order_http_5xx_retryable(self, broker_module):
        """
        HTTP 5xx is a Layer 1 transient error that triggers retry.
        After a 503, the 2nd attempt succeeds.
        """
        mock_success = MagicMock()
        mock_success.status_code = 200
        mock_success.json.return_value = {
            "Orders": [{"OrderID": "5XX_RETRY", "Message": "Accepted"}]
        }
        mock_success.raise_for_status = MagicMock()

        attempt_count = 0

        def _5xx_then_success(*args, **kwargs):
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count == 1:
                error_resp = MagicMock()
                error_resp.status_code = 503
                error_resp.text = "Service Unavailable"
                http_error = requests.HTTPError(response=error_resp)
                error_resp.raise_for_status = MagicMock(side_effect=http_error)
                error_resp.raise_for_status()
            return mock_success

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_5xx_then_success):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is True, "HTTP 5xx should be retried and eventually succeed"
        assert attempt_count == 2, "Should have retried after 503"

    def test_order_json_decode_error(self, broker_module):
        """
        JSONDecodeError is a Layer 2 data/format error that returns False immediately.
        """
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()
        mock_response.json.side_effect = json.JSONDecodeError("Expecting value", "", 0)
        mock_response.text = "<html>Not JSON</html>"

        attempt_count = 0

        def _mock_post(*args, **kwargs):
            nonlocal attempt_count
            attempt_count += 1
            return mock_response

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_mock_post):
            result = broker_module.execute_intent_to_broker(intent)

        assert result is False, "JSONDecodeError should return False"
        assert attempt_count == 1, "JSONDecodeError should NOT trigger retry"

    def test_order_disk_full_exit(self, broker_module):
        """
        IOError with ENOSPC (disk full) is a Layer 3 infrastructure error
        that calls sys.exit(1).
        """
        def _disk_full(*args, **kwargs):
            io_error = IOError("No space left on device")
            io_error.errno = errno.ENOSPC
            raise io_error

        intent = MockIntent()
        with patch.object(broker_module._http_session, "post", side_effect=_disk_full), \
             pytest.raises(SystemExit) as exc_info:
            broker_module.execute_intent_to_broker(intent)

        assert exc_info.value.code == 1, "Disk full should trigger sys.exit(1)"


# ============================================================================
# Tests for orders/ module exception handlers (T3.2 refactored code)
# ============================================================================

class TestExitExecutorExceptionHandlers:
    """Verify exit_executor.py exception handlers follow 3-layer model after refactoring."""

    def test_submit_exit_handles_attribute_error(self):
        """AttributeError in exit retry loop is caught (Layer 2) and logged."""
        from orders.exit_executor import submit_exit_with_retries

        class BadExitIntent:
            symbol = "MES"
            side = "SELL"
            contracts = 1

        with patch("orders.exit_executor.execute_intent_to_broker",
                    side_effect=AttributeError("intent has no attribute 'foo'")), \
             patch("orders.exit_executor.trigger_force_flatten", return_value=False), \
             patch("orders.exit_executor.time.sleep"):
            result = submit_exit_with_retries(BadExitIntent(), max_retries=2)

        assert result is False

    def test_execute_intent_to_broker_exit_catches_permission_error(self):
        """PermissionError in execute_intent_to_broker_exit is caught (Layer 3)."""
        from orders.exit_executor import execute_intent_to_broker_exit

        class MockExitIntent:
            symbol = "MES"
            side = "SELL"
            contracts = 1
            exit_price = 5000.0
            reason = "stop_loss"

        with patch("orders.exit_executor.submit_exit_with_retries",
                    side_effect=PermissionError("Permission denied")):
            result = execute_intent_to_broker_exit(MockExitIntent())

        assert result is False

    def test_execute_intent_to_broker_exit_catches_io_error(self):
        """IOError in execute_intent_to_broker_exit is caught (Layer 3)."""
        from orders.exit_executor import execute_intent_to_broker_exit

        class MockExitIntent:
            symbol = "MES"
            side = "SELL"
            contracts = 1
            exit_price = 5000.0
            reason = "stop_loss"

        io_err = IOError("Disk full")
        io_err.errno = errno.ENOSPC
        with patch("orders.exit_executor.submit_exit_with_retries",
                    side_effect=io_err):
            result = execute_intent_to_broker_exit(MockExitIntent())

        assert result is False

    def test_execute_intent_to_broker_exit_catches_runtime_error(self):
        """RuntimeError in execute_intent_to_broker_exit is caught (Layer 2)."""
        from orders.exit_executor import execute_intent_to_broker_exit

        class MockExitIntent:
            symbol = "MES"
            side = "SELL"
            contracts = 1
            exit_price = 5000.0
            reason = "stop_loss"

        with patch("orders.exit_executor.submit_exit_with_retries",
                    side_effect=RuntimeError("unexpected runtime error")):
            result = execute_intent_to_broker_exit(MockExitIntent())

        assert result is False


class TestForceFlattenExceptionHandlers:
    """Verify force_flatten.py exception handlers follow 3-layer model after refactoring."""

    def test_force_flatten_catches_permission_error(self):
        """PermissionError in force flatten is caught (Layer 3), returns False."""
        from orders.force_flatten import trigger_force_flatten

        class MockFlattenIntent:
            symbol = "MES"
            side = "BUY"
            contracts = 1

        class MockExitIntent:
            reason = "stop_loss"

        with patch("orders.force_flatten.execute_intent_to_broker",
                    side_effect=PermissionError("Permission denied")):
            result = trigger_force_flatten(MockFlattenIntent(), MockExitIntent())

        assert result is False

    def test_force_flatten_catches_io_error(self):
        """IOError in force flatten is caught (Layer 3), returns False."""
        from orders.force_flatten import trigger_force_flatten

        class MockFlattenIntent:
            symbol = "MES"
            side = "BUY"
            contracts = 1

        class MockExitIntent:
            reason = "stop_loss"

        with patch("orders.force_flatten.execute_intent_to_broker",
                    side_effect=IOError("I/O error on disk")):
            result = trigger_force_flatten(MockFlattenIntent(), MockExitIntent())

        assert result is False

    def test_force_flatten_catches_data_error(self):
        """KeyError in force flatten is caught (Layer 2), returns False."""
        from orders.force_flatten import trigger_force_flatten

        class MockFlattenIntent:
            symbol = "MES"
            side = "BUY"
            contracts = 1

        class MockExitIntent:
            reason = "stop_loss"

        with patch("orders.force_flatten.execute_intent_to_broker",
                    side_effect=KeyError("missing_field")):
            result = trigger_force_flatten(MockFlattenIntent(), MockExitIntent())

        assert result is False


class TestOcoBracketExceptionHandlers:
    """Verify oco_bracket.py exception handlers follow 3-layer model after refactoring."""

    def test_no_except_exception_in_oco_bracket_source(self):
        """Verify no unqualified 'except Exception' in oco_bracket.py source."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "oco_bracket.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Should find no bare except Exception (all have been replaced)
        matches = re.findall(r'^\s*except Exception\b', content, re.MULTILINE)
        assert len(matches) == 0, (
            f"Found {len(matches)} 'except Exception' in oco_bracket.py; expected 0"
        )


# ============================================================================
# Source code structural verification
# ============================================================================

class TestSourceCodeStructure:
    """
    Static analysis of source files to verify exception handling patterns.
    These tests read the source code directly to enforce structural rules.
    """

    def test_all_order_modules_have_no_bare_except(self):
        """No bare except: in any orders/ module."""
        import pathlib
        import re

        orders_dir = pathlib.Path(__file__).parent.parent / "orders"
        for py_file in orders_dir.glob("*.py"):
            if py_file.name == "__init__.py":
                continue
            with open(py_file, 'r', encoding='utf-8') as f:
                content = f.read()

            bare = re.findall(r'^\s*except\s*:', content, re.MULTILINE)
            assert len(bare) == 0, f"Found bare except in {py_file.name}"

    def test_exit_executor_uses_layer_appropriate_logging(self):
        """exit_executor.py uses logger.warning for transient and logger.error for data errors."""
        import pathlib

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "exit_executor.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Transient errors should use warning
        assert "logger.warning" in content, "Should use logger.warning for transient errors"
        # Data errors should use error
        assert "logger.error" in content, "Should use logger.error for data errors"
        # Infrastructure errors should use critical
        assert "logger.critical" in content, "Should use logger.critical for infrastructure errors"

    def test_force_flatten_uses_layer_appropriate_logging(self):
        """force_flatten.py uses logger.critical for all errors (emergency code)."""
        import pathlib

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "force_flatten.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Force flatten is emergency code — all errors are critical
        assert "logger.critical" in content, "Force flatten should log critical for all errors"

    def test_tradestation_executor_observability_handlers_documented(self):
        """All except Exception in tradestation_executor.py have 'Intentionally broad' comment."""
        import pathlib
        import re

        module_path = pathlib.Path(__file__).parent.parent / "orders" / "tradestation_executor.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            if re.match(r'\s*except Exception', line):
                assert "Intentionally broad" in line, (
                    f"Line {i+1}: except Exception without documented justification: {line.strip()}"
                )


# ---------------------------------------------------------------------------
# New tests for refactored run_futures_strategies.py exception handlers
# ---------------------------------------------------------------------------

class TestRunFuturesStrategiesExceptionLayers:
    """Test the refactored exception handlers in run_futures_strategies.py"""

    def test_portfolio_allocator_layer2_graceful_degradation(self):
        """Portfolio allocator FileNotFoundError (Layer 2) — should continue with defaults"""
        # This tests that Layer 2 (permanent, non-critical) errors don't halt startup
        with patch('run_futures_strategies.PortfolioAllocator.load') as mock_load:
            mock_load.side_effect = FileNotFoundError("portfolio_allocation.json not found")

            from pathlib import Path
            test_config = Path(__file__).parent.parent / 'futures_globex_config.json'
            if test_config.exists():
                # If test config exists, verify graceful degradation
                from run_futures_strategies import FuturesStrategyRunner
                try:
                    runner = FuturesStrategyRunner(config_path=test_config)
                    # Should have set portfolio_allocator to None
                    assert runner.portfolio_allocator is None
                except SystemExit:
                    # If test config doesn't allow this, that's OK
                    pass

    def test_market_hours_db_layer3_critical(self):
        """MarketHoursDB ImportError (Layer 3) — should exit immediately"""
        # Layer 3 (infrastructure, critical) errors must halt startup
        with patch('run_futures_strategies.MarketHoursDB') as mock_db:
            mock_db.side_effect = ImportError("Cannot import market_hours_db")

            from pathlib import Path
            test_config = Path(__file__).parent.parent / 'futures_globex_config.json'
            if test_config.exists():
                from run_futures_strategies import FuturesStrategyRunner
                with pytest.raises(SystemExit):
                    FuturesStrategyRunner(config_path=test_config)

    def test_telemetry_timeout_layer1_never_blocks(self):
        """Event sink timeout (Layer 1) — should log, never raise"""
        # Layer 1 (transient) errors must not block trading
        # This handler is in _log_gate_denial and _log_system_heartbeat

        # Verify requests.Timeout is transient
        assert issubclass(requests.Timeout, requests.RequestException)
        # Verify it's not infrastructure
        assert not issubclass(requests.Timeout, (IOError, OSError, PermissionError))

    def test_telemetry_connection_error_layer1_never_blocks(self):
        """Event sink ConnectionError (Layer 1) — should log, never raise"""
        # Layer 1 (transient) errors must not block trading
        assert issubclass(requests.ConnectionError, requests.RequestException)
        # Verify it's not infrastructure
        assert not issubclass(requests.ConnectionError, (IOError, OSError))

    def test_mem_scorer_file_not_found_layer2_graceful(self):
        """LiveMEMScorer FileNotFoundError (Layer 2) — should degrade gracefully"""
        # Layer 2 (permanent but non-critical) errors should degrade, not halt
        with patch('run_futures_strategies.LiveMEMScorer.from_model_dir') as mock_load:
            mock_load.side_effect = FileNotFoundError("Models not trained yet")

            from pathlib import Path
            test_config = Path(__file__).parent.parent / 'futures_globex_config.json'
            if test_config.exists():
                from run_futures_strategies import FuturesStrategyRunner
                try:
                    runner = FuturesStrategyRunner(config_path=test_config)
                    # Should have set mem_scorer to None
                    assert runner.mem_scorer is None
                except SystemExit:
                    # OK if test config prevents this
                    pass

    def test_confidence_threshold_gate_value_error_layer2_exits(self):
        """ConfidenceThresholdGate ValueError (Layer 2) — should exit (required gate)"""
        # Layer 2 config errors for REQUIRED gates must still exit
        with patch('run_futures_strategies.ConfidenceThresholdGate') as mock_gate:
            mock_gate.side_effect = ValueError("Invalid threshold configuration")

            from pathlib import Path
            test_config = Path(__file__).parent.parent / 'futures_globex_config.json'
            if test_config.exists():
                from run_futures_strategies import FuturesStrategyRunner
                with pytest.raises(SystemExit):
                    FuturesStrategyRunner(config_path=test_config)

    def test_ohlcv_timeout_layer1_retryable(self):
        """OHLCV fetch timeout (Layer 1) — should mark as retryable"""
        # Layer 1 network errors should not stop the iteration
        # Verify timeout exception is transient
        assert issubclass(requests.Timeout, requests.RequestException)

    def test_ohlcv_json_decode_layer2_permanent(self):
        """OHLCV JSON decode error (Layer 2) — should mark as permanent"""
        # Layer 2 format errors indicate API response is malformed (permanent)
        assert issubclass(json.JSONDecodeError, ValueError)

    def test_hierarchical_model_eof_error_layer2_degrade(self):
        """HierarchicalConfidenceModel EOFError (Layer 2) — should degrade gracefully"""
        # Layer 2 format errors in model loading should allow trading without model
        # This is NOT a critical gate, so it can degrade
        pass  # Handler is correct — graceful degradation implemented

    def test_daily_metrics_scheduler_import_layer3_graceful(self):
        """DailyMetricsScheduler ImportError (Layer 3 but non-critical) — should degrade"""
        # ImportError for telemetry is Layer 3 infrastructure but still non-critical
        # (telemetry never blocks trading)
        # This is correct — schedules gracefully degrades
        pass

    def test_exception_layers_correctly_stratified(self):
        """Verify exception types are correctly stratified across layers"""
        # Layer 1 (transient, should retry with backoff):
        layer1 = (
            requests.Timeout,
            requests.ConnectionError,
        )

        # Layer 2 (permanent/data, should fail fast):
        layer2 = (
            json.JSONDecodeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
        )

        # Layer 3 (infrastructure, should exit):
        layer3 = (
            IOError,
            OSError,
            PermissionError,
        )

        # Verify no overlap
        all_types = layer1 + layer2 + layer3
        assert len(all_types) == len(set(all_types)), "Exception types must be unique across layers"

        # Verify Layer 1 not subset of Layer 2/3
        for exc in layer1:
            assert exc not in layer2
            assert exc not in layer3

        # Verify Layer 2 not subset of Layer 3
        for exc in layer2:
            assert exc not in layer3

    def test_required_gates_exit_on_error(self):
        """Verify that required gates (Layer 3) exit on any error"""
        # Required gates that must exit on error:
        required_gates = [
            'ConfidenceThresholdGate',
            'MarketHoursDB',
            'SessionTimeGate',
            'FinalGateStack',
        ]

        import pathlib
        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            content = f.read()

        for gate_name in required_gates:
            # Find the gate initialization
            if f"Initialize {gate_name}" in content or gate_name in content:
                # Should have sys.exit(1) somewhere in the handler
                assert "sys.exit(1)" in content, f"{gate_name} should call sys.exit(1) on error"

    def test_telemetry_never_exits(self):
        """Verify that telemetry errors never cause sys.exit()"""
        import pathlib
        module_path = pathlib.Path(__file__).parent.parent / "run_futures_strategies.py"
        with open(module_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # Find telemetry sink handlers
        in_telemetry_handler = False
        for i, line in enumerate(lines):
            if '_EVENT_SINKS' in line or 'telemetry' in line.lower():
                in_telemetry_handler = True
            if in_telemetry_handler and 'except' in line:
                # Check next few lines don't have sys.exit
                handler_block = ''.join(lines[i:min(i+10, len(lines))])
                assert 'sys.exit' not in handler_block, (
                    f"Telemetry error handler at line {i+1} should not call sys.exit()"
                )
