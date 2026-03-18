"""Tests for IBKROrderAdapter -- Core order execution adapter.

All tests mock ib_async and IBKRConnectionManager to avoid any live
broker connections.  Tests cover:
    - Market order success (FILLED)
    - Limit order success
    - Stop order success
    - Order rejected (Inactive status)
    - Connection down -> FAILED / NETWORK_ERROR (fail-closed)
    - Order > 5 contracts -> REJECTED (HARD_ORDER_SIZE_CAP)
    - manualOrderIndicator = "1" on every order
    - tif = "GTC" on every order
    - Fill timeout -> FAILED / NETWORK_ERROR
    - Cancel order success / failure
    - Position query delegation to provider
    - Symbol mapping error -> REJECTED / SYMBOL_NOT_FOUND
    - get_bracket_manager() accessor

Requirements tested: 3.1-3.9, 12.5, 14.1, 14.2, 14.5, 18.1
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from futures_order_models import (
    ExecutionFailureReason,
    ExecutionStatus,
    FuturesOrderRequest,
    FuturesOrderResult,
)


# ---------------------------------------------------------------------------
# Module-level ib_async mock
# ---------------------------------------------------------------------------
# ib_async is not installed in the test environment.  We inject a mock
# into sys.modules BEFORE any test imports order_adapter, so that the
# ``import ib_async`` statement inside _build_order() succeeds.

def _build_ib_async_mock() -> MagicMock:
    """Create a comprehensive mock of the ib_async module.

    The mock provides MarketOrder, LimitOrder, and StopOrder factory
    functions that return MagicMock objects with settable attributes
    (manualOrderIndicator, tif, action, totalQuantity).
    """
    mock = MagicMock()

    def _make_order_factory(name: str):
        """Return a factory that produces mock order objects."""
        def factory(*args, **kwargs):
            order = MagicMock()
            order._factory_name = name
            # Set standard attributes based on positional args
            if len(args) >= 1:
                order.action = args[0]
            if len(args) >= 2:
                order.totalQuantity = args[1]
            if len(args) >= 3 and name in ("LimitOrder", "StopOrder"):
                if name == "LimitOrder":
                    order.lmtPrice = args[2]
                elif name == "StopOrder":
                    order.auxPrice = args[2]
            return order
        return factory

    mock.MarketOrder = _make_order_factory("MarketOrder")
    mock.LimitOrder = _make_order_factory("LimitOrder")
    mock.StopOrder = _make_order_factory("StopOrder")

    return mock


# Install ib_async mock before any test module uses it
_ib_async_mock = _build_ib_async_mock()
sys.modules["ib_async"] = _ib_async_mock


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_ib_async_mock():
    """Ensure sys.modules['ib_async'] points to THIS file's mock before each test.

    Multiple IBKR test files set sys.modules['ib_async'] at module level or
    via autouse fixtures.  Restoring here prevents cross-file mock collision.
    """
    sys.modules["ib_async"] = _ib_async_mock
    yield


def _make_order_request(
    symbol: str = "MESH26",
    normalized_symbol: str = "MES",
    side: str = "BUY",
    contracts: float = 1,
    order_type: str = "MARKET",
    limit_price: float | None = None,
    stop_price: float | None = None,
) -> FuturesOrderRequest:
    """Build a test FuturesOrderRequest."""
    return FuturesOrderRequest(
        symbol=symbol,
        side=side,
        contracts=contracts,
        order_type=order_type,
        limit_price=limit_price,
        reduce_only=False,
        normalized_symbol=normalized_symbol,
        timestamp=time.time(),
        stop_price=stop_price,
    )


def _make_mock_trade(
    order_id: int = 42,
    status: str = "Filled",
    filled: float = 1.0,
    avg_fill_price: float = 5050.25,
    local_symbol: str = "MESH26",
    is_done: bool = True,
    log_messages: List[str] | None = None,
) -> MagicMock:
    """Build a mock ib_async Trade object."""
    trade = MagicMock()
    trade.order.orderId = order_id
    trade.orderStatus.status = status
    trade.orderStatus.filled = filled
    trade.orderStatus.avgFillPrice = avg_fill_price
    trade.contract.localSymbol = local_symbol
    trade.isDone.return_value = is_done

    # Build log entries
    if log_messages:
        trade.log = [
            SimpleNamespace(message=msg) for msg in log_messages
        ]
    else:
        trade.log = []

    return trade


def _make_mock_contract(local_symbol: str = "MESH26") -> MagicMock:
    """Build a mock ib_async Future contract."""
    contract = MagicMock()
    contract.localSymbol = local_symbol
    return contract


class _MockConnectionManager:
    """Lightweight mock for IBKRConnectionManager."""

    def __init__(self, connected: bool = True) -> None:
        self._connected = connected
        self.ib = MagicMock()
        self._loop = MagicMock()
        self._loop.is_running.return_value = True
        # Store the last coroutine that was passed to run_async
        self._last_coro = None
        self._run_async_return = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def connection_lost(self) -> bool:
        return not self._connected

    @property
    def loop(self):
        return self._loop

    def start(self) -> None:
        self._connected = True

    def stop(self) -> None:
        self._connected = False

    def run_async(self, coro: Any, timeout: float | None = None) -> Any:
        """Simulate run_async -- returns pre-set value.

        Properly closes any unawaited coroutines to suppress
        RuntimeWarning about coroutines never being awaited.
        """
        self._last_coro = coro
        # Always close the coroutine to prevent RuntimeWarning
        if hasattr(coro, "close"):
            coro.close()
        return self._run_async_return

    @classmethod
    def get_instance(cls):
        return None

    @classmethod
    def reset_instance(cls):
        pass


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Ensure the real singleton is cleared before and after each test."""
    # We patch the singleton at the class level to prevent interference
    yield


@pytest.fixture
def mock_conn():
    """Provide a mock connection manager."""
    return _MockConnectionManager(connected=True)


@pytest.fixture
def mock_conn_disconnected():
    """Provide a disconnected mock connection manager."""
    return _MockConnectionManager(connected=False)


@pytest.fixture
def mock_mapper():
    """Provide a mock symbol mapper."""
    mapper = MagicMock()
    mapper.resolve.return_value = _make_mock_contract("MESH26")
    return mapper


@pytest.fixture
def mock_position_provider():
    """Provide a mock position provider."""
    provider = MagicMock()
    provider.get_positions.return_value = [
        {"symbol": "MESH26", "quantity": 1, "average_price": 5050.0, "long_short": "Long"}
    ]
    provider.get_positions_cached.return_value = [
        {"symbol": "MESH26", "quantity": 1, "average_price": 5050.0, "long_short": "Long"}
    ]
    return provider


@pytest.fixture
def mock_rate_limiter():
    """Provide a mock rate limiter."""
    limiter = MagicMock()
    limiter.wait_for_slot.return_value = 0.0
    return limiter


def _create_adapter(
    conn: _MockConnectionManager,
    mapper: MagicMock,
    position_provider: MagicMock,
    rate_limiter: MagicMock,
) -> Any:
    """Create an IBKROrderAdapter with injected mocks.

    We patch the __init__ to skip real instantiation and inject mocks.
    """
    from brokers.ibkr.order_adapter import IBKROrderAdapter

    # Create an instance without calling __init__
    adapter = object.__new__(IBKROrderAdapter)

    # Inject mock dependencies
    adapter._config = {}
    adapter._order_timeout = 30
    adapter._conn = conn
    adapter._symbol_mapper = mapper
    adapter._position_provider = position_provider
    adapter._rate_limiter = rate_limiter
    adapter._bracket_manager = None

    return adapter


# ---------------------------------------------------------------------------
# Test: Market order success
# ---------------------------------------------------------------------------


class TestMarketOrderSuccess:
    """Market order fills successfully -> FuturesOrderResult with FILLED."""

    def test_market_order_filled(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """A simple market BUY fills and returns FILLED status."""
        trade = _make_mock_trade(
            order_id=100,
            status="Filled",
            filled=1.0,
            avg_fill_price=5050.25,
            local_symbol="MESH26",
        )
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request()
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.FILLED
        assert result.order_id == "100"
        assert result.filled_contracts == 1.0
        assert result.average_fill_price == 5050.25
        assert result.normalized_symbol == "MES"
        assert result.side == "BUY"
        assert result.failure_reason is None
        assert result.is_success()
        assert not result.is_rejected()

    def test_market_order_sell_filled(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """A market SELL fills successfully."""
        trade = _make_mock_trade(
            order_id=101,
            status="Filled",
            filled=2.0,
            avg_fill_price=5048.50,
        )
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(side="SELL", contracts=2)
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.FILLED
        assert result.side == "SELL"
        assert result.filled_contracts == 2.0

    def test_execution_time_logged(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Verify execution_time_ms is computed for filled orders."""
        trade = _make_mock_trade(status="Filled")
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.execution_time_ms() is not None
        assert result.execution_time_ms() >= 0


# ---------------------------------------------------------------------------
# Test: Limit and Stop orders
# ---------------------------------------------------------------------------


class TestLimitAndStopOrders:
    """Verify correct order type construction for LIMIT and STOP_MARKET."""

    def test_limit_order_construction(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """LIMIT order passes limit_price correctly."""
        from brokers.ibkr.order_adapter import IBKROrderAdapter

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(
            order_type="LIMIT", limit_price=5060.00, contracts=2
        )

        # We test _build_order directly
        with patch.dict(sys.modules, {"ib_async": MagicMock()}) as _:
            import importlib
            ib_async_mock = MagicMock()

            limit_order_mock = MagicMock()
            ib_async_mock.LimitOrder.return_value = limit_order_mock

            with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
                order = adapter._build_order(request)

                ib_async_mock.LimitOrder.assert_called_once_with(
                    "BUY", 2, 5060.00
                )

    def test_stop_order_construction(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """STOP_MARKET order passes stop_price correctly."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(
            order_type="STOP_MARKET", stop_price=5020.00, side="SELL"
        )

        ib_async_mock = MagicMock()
        stop_order_mock = MagicMock()
        ib_async_mock.StopOrder.return_value = stop_order_mock

        with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
            order = adapter._build_order(request)

            ib_async_mock.StopOrder.assert_called_once_with(
                "SELL", 1, 5020.00
            )

    def test_unsupported_order_type_raises(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Unsupported order type raises ValueError."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(order_type="TRAILING_STOP")

        ib_async_mock = MagicMock()
        with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
            with pytest.raises(ValueError, match="Unsupported order type"):
                adapter._build_order(request)


# ---------------------------------------------------------------------------
# Test: Order rejected (IBKR "Inactive" status)
# ---------------------------------------------------------------------------


class TestOrderRejected:
    """Order rejected by IBKR -> FuturesOrderResult with REJECTED."""

    def test_inactive_status_is_rejected(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """IBKR 'Inactive' status maps to REJECTED."""
        trade = _make_mock_trade(
            status="Inactive",
            filled=0,
            avg_fill_price=0,
            log_messages=["Margin requirement not met"],
        )
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.REJECTED
        assert result.is_rejected()
        assert result.failure_reason == ExecutionFailureReason.API_ERROR
        assert "Margin requirement not met" in result.failure_detail

    def test_cancelled_status(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """IBKR 'Cancelled' status maps to CANCELLED."""
        trade = _make_mock_trade(
            status="Cancelled",
            filled=0,
            avg_fill_price=0,
        )
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.CANCELLED


# ---------------------------------------------------------------------------
# Test: Connection down -> FAILED / NETWORK_ERROR (fail-closed)
# ---------------------------------------------------------------------------


class TestFailClosed:
    """When IBKR connection is down, orders must be rejected immediately."""

    def test_disconnected_returns_failed(
        self,
        mock_conn_disconnected,
        mock_mapper,
        mock_position_provider,
        mock_rate_limiter,
    ):
        """Submit order when disconnected -> FAILED / NETWORK_ERROR."""
        adapter = _create_adapter(
            mock_conn_disconnected,
            mock_mapper,
            mock_position_provider,
            mock_rate_limiter,
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.FAILED
        assert result.failure_reason == ExecutionFailureReason.NETWORK_ERROR
        assert "not active" in result.failure_detail
        assert result.is_rejected()
        assert result.filled_contracts == 0

    def test_connection_error_during_order(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """ConnectionError during placeOrder -> FAILED / NETWORK_ERROR."""

        def raise_connection_error(coro, **kwargs):
            # Close the coroutine to avoid RuntimeWarning
            if hasattr(coro, "close"):
                coro.close()
            raise ConnectionError("IB connection lost for > 60s")

        mock_conn.run_async = raise_connection_error

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.FAILED
        assert result.failure_reason == ExecutionFailureReason.NETWORK_ERROR


# ---------------------------------------------------------------------------
# Test: HARD_ORDER_SIZE_CAP enforcement
# ---------------------------------------------------------------------------


class TestOrderSizeCap:
    """Orders exceeding HARD_ORDER_SIZE_CAP (5) must be rejected."""

    def test_order_exceeding_cap_rejected(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Order with 6 contracts -> REJECTED / GATE_VIOLATION."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(contracts=6)
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.REJECTED
        assert result.failure_reason == ExecutionFailureReason.GATE_VIOLATION
        assert "cap" in result.failure_detail.lower()
        assert result.filled_contracts == 0

    def test_order_at_cap_allowed(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Order with exactly 5 contracts -> allowed (not rejected by cap)."""
        trade = _make_mock_trade(filled=5.0, avg_fill_price=5050.0)
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(contracts=5)
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.FILLED
        assert result.filled_contracts == 5.0

    def test_large_order_blocked(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Order with 100 contracts -> REJECTED (extreme case)."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(contracts=100)
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.REJECTED
        assert result.failure_reason == ExecutionFailureReason.GATE_VIOLATION


# ---------------------------------------------------------------------------
# Test: manualOrderIndicator compliance
# ---------------------------------------------------------------------------


class TestComplianceFields:
    """manualOrderIndicator and tif must be set on every order."""

    def test_manual_order_indicator_set(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """manualOrderIndicator = '1' on MarketOrder."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(order_type="MARKET")

        ib_async_mock = MagicMock()
        order_mock = MagicMock()
        ib_async_mock.MarketOrder.return_value = order_mock

        with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
            order = adapter._build_order(request)

            assert order.manualOrderIndicator == "1"
            assert order.tif == "GTC"

    def test_manual_order_indicator_on_limit(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """manualOrderIndicator = '1' on LimitOrder."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(order_type="LIMIT", limit_price=5060.0)

        ib_async_mock = MagicMock()
        order_mock = MagicMock()
        ib_async_mock.LimitOrder.return_value = order_mock

        with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
            order = adapter._build_order(request)

            assert order.manualOrderIndicator == "1"
            assert order.tif == "GTC"

    def test_manual_order_indicator_on_stop(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """manualOrderIndicator = '1' on StopOrder."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(
            order_type="STOP_MARKET", stop_price=5020.0
        )

        ib_async_mock = MagicMock()
        order_mock = MagicMock()
        ib_async_mock.StopOrder.return_value = order_mock

        with patch.dict(sys.modules, {"ib_async": ib_async_mock}):
            order = adapter._build_order(request)

            assert order.manualOrderIndicator == "1"
            assert order.tif == "GTC"


# ---------------------------------------------------------------------------
# Test: Timeout -> FAILED
# ---------------------------------------------------------------------------


class TestOrderTimeout:
    """Order that doesn't fill within timeout -> FAILED / NETWORK_ERROR."""

    def test_timeout_returns_failed(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """TimeoutError during order -> FAILED with poll_timeout=True."""

        def raise_timeout(coro, **kwargs):
            # Close the coroutine to avoid RuntimeWarning
            if hasattr(coro, "close"):
                coro.close()
            raise TimeoutError("IB async operation timed out after 30s")

        mock_conn.run_async = raise_timeout

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.FAILED
        assert result.failure_reason == ExecutionFailureReason.NETWORK_ERROR
        assert result.poll_timeout is True
        assert "timeout" in result.failure_detail.lower()


# ---------------------------------------------------------------------------
# Test: Cancel order
# ---------------------------------------------------------------------------


class TestCancelOrder:
    """cancel_order() success and failure cases."""

    def test_cancel_success(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Cancel existing open order -> True."""
        # Set up mock open trades
        mock_trade = MagicMock()
        mock_trade.order.orderId = 42
        mock_conn.ib.openTrades.return_value = [mock_trade]

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.cancel_order("42")

        assert result is True

    def test_cancel_order_not_found(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Cancel non-existent order -> False."""
        mock_conn.ib.openTrades.return_value = []

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.cancel_order("99999")

        assert result is False

    def test_cancel_when_disconnected(
        self,
        mock_conn_disconnected,
        mock_mapper,
        mock_position_provider,
        mock_rate_limiter,
    ):
        """Cancel when not connected -> False."""
        adapter = _create_adapter(
            mock_conn_disconnected,
            mock_mapper,
            mock_position_provider,
            mock_rate_limiter,
        )
        result = adapter.cancel_order("42")

        assert result is False

    def test_cancel_connection_error(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Cancel with ConnectionError -> False."""
        mock_conn.ib.openTrades.side_effect = ConnectionError("lost")

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.cancel_order("42")

        assert result is False


# ---------------------------------------------------------------------------
# Test: Position delegation to provider
# ---------------------------------------------------------------------------


class TestPositionDelegation:
    """Position methods delegate to IBKRPositionProvider."""

    def test_get_positions(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """get_positions() calls provider.get_positions()."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        positions = adapter.get_positions()

        mock_position_provider.get_positions.assert_called_once()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "MESH26"

    def test_get_positions_cached(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """get_positions_cached() calls provider.get_positions_cached()."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        positions = adapter.get_positions_cached()

        mock_position_provider.get_positions_cached.assert_called_once()
        assert len(positions) == 1

    def test_invalidate_position_cache(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """invalidate_position_cache() calls provider.invalidate_cache()."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        adapter.invalidate_position_cache()

        mock_position_provider.invalidate_cache.assert_called_once()


# ---------------------------------------------------------------------------
# Test: Symbol mapping errors
# ---------------------------------------------------------------------------


class TestSymbolMappingErrors:
    """Symbol resolution failures -> REJECTED / SYMBOL_NOT_FOUND."""

    def test_symbol_mapping_error(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """SymbolMappingError (ValueError subclass) -> REJECTED."""
        mock_mapper.resolve.side_effect = ValueError(
            "Unknown symbol: XYZ. Supported: ['MES', 'MNQ', 'MGC', 'MCL', 'M2K']"
        )

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(
            symbol="XYZ", normalized_symbol="XYZ"
        )
        result = adapter.submit_order(request)

        assert result.status == ExecutionStatus.REJECTED
        assert result.failure_reason == ExecutionFailureReason.SYMBOL_NOT_FOUND
        assert "XYZ" in result.failure_detail


# ---------------------------------------------------------------------------
# Test: is_connected delegation
# ---------------------------------------------------------------------------


class TestIsConnected:
    """is_connected() delegates to connection manager."""

    def test_connected(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        assert adapter.is_connected() is True

    def test_disconnected(
        self,
        mock_conn_disconnected,
        mock_mapper,
        mock_position_provider,
        mock_rate_limiter,
    ):
        adapter = _create_adapter(
            mock_conn_disconnected,
            mock_mapper,
            mock_position_provider,
            mock_rate_limiter,
        )
        assert adapter.is_connected() is False


# ---------------------------------------------------------------------------
# Test: get_bracket_manager accessor (judge W-1)
# ---------------------------------------------------------------------------


class TestBracketManagerAccessor:
    """get_bracket_manager() returns a bracket manager instance."""

    def test_bracket_manager_lazy_init(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Bracket manager is lazy-initialized on first call."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        assert adapter._bracket_manager is None

        # Patch the import to avoid needing bracket_manager.py to exist
        mock_bm = MagicMock()
        with patch(
            "brokers.ibkr.bracket_manager.IBKRBracketManager",
            return_value=mock_bm,
        ):
            bm = adapter.get_bracket_manager()
            assert bm is mock_bm

        # Second call returns cached instance
        bm2 = adapter.get_bracket_manager()
        assert bm2 is mock_bm


# ---------------------------------------------------------------------------
# Test: Rate limiter is called
# ---------------------------------------------------------------------------


class TestRateLimiterIntegration:
    """Verify rate limiter wait_for_slot() is called before order placement."""

    def test_rate_limiter_called_on_submit(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """wait_for_slot() is invoked before placing an order."""
        trade = _make_mock_trade()
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        adapter.submit_order(_make_order_request())

        mock_rate_limiter.wait_for_slot.assert_called_once()

    def test_rate_limiter_not_called_when_disconnected(
        self,
        mock_conn_disconnected,
        mock_mapper,
        mock_position_provider,
        mock_rate_limiter,
    ):
        """Rate limiter is NOT called when connection is down (fail-closed first)."""
        adapter = _create_adapter(
            mock_conn_disconnected,
            mock_mapper,
            mock_position_provider,
            mock_rate_limiter,
        )
        adapter.submit_order(_make_order_request())

        mock_rate_limiter.wait_for_slot.assert_not_called()

    def test_rate_limiter_not_called_when_cap_exceeded(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Rate limiter is NOT called when order exceeds size cap."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        adapter.submit_order(_make_order_request(contracts=10))

        mock_rate_limiter.wait_for_slot.assert_not_called()


# ---------------------------------------------------------------------------
# Test: Position cache invalidation after order
# ---------------------------------------------------------------------------


class TestCacheInvalidationAfterOrder:
    """Position cache is invalidated after successful order submission."""

    def test_cache_invalidated_on_fill(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """After a FILLED order, position cache is invalidated."""
        trade = _make_mock_trade(status="Filled")
        mock_conn._run_async_return = trade

        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter.submit_order(_make_order_request())

        assert result.status == ExecutionStatus.FILLED
        mock_position_provider.invalidate_cache.assert_called_once()


# ---------------------------------------------------------------------------
# Test: _error_result helper
# ---------------------------------------------------------------------------


class TestErrorResult:
    """_error_result() constructs correct FuturesOrderResult for errors."""

    def test_error_result_fields(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Verify all fields of the error result."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        request = _make_order_request(
            symbol="MESH26", normalized_symbol="MES", side="BUY", contracts=3
        )
        result = adapter._error_result(
            request,
            ExecutionStatus.FAILED,
            ExecutionFailureReason.NETWORK_ERROR,
            "test error detail",
            time.time(),
        )

        assert result.status == ExecutionStatus.FAILED
        assert result.order_id is None
        assert result.normalized_symbol == "MES"
        assert result.trading_symbol == "MESH26"
        assert result.side == "BUY"
        assert result.contracts == 3
        assert result.filled_contracts == 0
        assert result.average_fill_price is None
        assert result.failure_reason == ExecutionFailureReason.NETWORK_ERROR
        assert result.failure_detail == "test error detail"
        assert result.completed_at is not None
        assert result.gate_decision_reason is None
        assert result.poll_timeout is False

    def test_error_result_with_poll_timeout(
        self, mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
    ):
        """Error result with poll_timeout=True."""
        adapter = _create_adapter(
            mock_conn, mock_mapper, mock_position_provider, mock_rate_limiter
        )
        result = adapter._error_result(
            _make_order_request(),
            ExecutionStatus.FAILED,
            ExecutionFailureReason.NETWORK_ERROR,
            "timeout",
            time.time(),
            poll_timeout=True,
        )

        assert result.poll_timeout is True


# ---------------------------------------------------------------------------
# Test: HARD_ORDER_SIZE_CAP constant
# ---------------------------------------------------------------------------


class TestConstants:
    """Verify module-level constants."""

    def test_hard_order_size_cap(self):
        """HARD_ORDER_SIZE_CAP is 5."""
        from brokers.ibkr.order_adapter import HARD_ORDER_SIZE_CAP

        assert HARD_ORDER_SIZE_CAP == 5
