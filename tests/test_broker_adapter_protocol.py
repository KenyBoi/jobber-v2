"""
tests/test_broker_adapter_protocol.py — Unit tests for brokers/adapter_protocol.py.

Tests cover:
  1. A fully conforming mock satisfies isinstance(obj, BrokerAdapterProtocol)
  2. An object missing one method does NOT satisfy the protocol
  3. @runtime_checkable enables isinstance() checks without class inheritance
  4. Each method signature is part of the structural contract
  5. Protocol is importable from the brokers package (lazy import path)

Requirements covered: IBKR-001 (BrokerAdapterProtocol definition)
"""

from __future__ import annotations

import time
from typing import Optional

import pytest

from brokers.adapter_protocol import BrokerAdapterProtocol
from futures_order_models import (
    ExecutionFailureReason,
    ExecutionStatus,
    FuturesOrderRequest,
    FuturesOrderResult,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_order_request() -> FuturesOrderRequest:
    """Create a minimal valid FuturesOrderRequest for testing."""
    return FuturesOrderRequest(
        symbol="MESH26",
        side="BUY",
        contracts=1.0,
        order_type="MARKET",
        limit_price=None,
        reduce_only=False,
        normalized_symbol="MES",
        timestamp=time.time(),
    )


def _make_order_result(status: ExecutionStatus = ExecutionStatus.FILLED) -> FuturesOrderResult:
    """Create a minimal valid FuturesOrderResult for testing."""
    now = time.time()
    return FuturesOrderResult(
        status=status,
        order_id="TEST-001",
        normalized_symbol="MES",
        trading_symbol="MESH26",
        side="BUY",
        contracts=1.0,
        filled_contracts=1.0,
        average_fill_price=18500.0,
        failure_reason=None,
        failure_detail=None,
        submitted_at=now,
        completed_at=now + 0.1,
        gate_decision_reason=None,
    )


# ---------------------------------------------------------------------------
# Conforming implementation — satisfies all 6 methods of the protocol
# ---------------------------------------------------------------------------

class ConformingAdapter:
    """
    Test double that fully satisfies BrokerAdapterProtocol.

    Implements all required methods with correct signatures.
    Does NOT inherit from BrokerAdapterProtocol — structural subtyping only.
    """

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return [{"symbol": "MESH26", "quantity": 1, "average_price": 18500.0, "long_short": "Long"}]

    def get_positions_cached(self) -> list[dict]:
        return self.get_positions()

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return True

    def is_connected(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Non-conforming implementations — each missing one required method
# ---------------------------------------------------------------------------

class MissingSubmitOrder:
    """Missing submit_order — should NOT satisfy the protocol."""

    def get_positions(self) -> list[dict]:
        return []

    def get_positions_cached(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return False

    def is_connected(self) -> bool:
        return True


class MissingGetPositions:
    """Missing get_positions — should NOT satisfy the protocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions_cached(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return False

    def is_connected(self) -> bool:
        return True


class MissingGetPositionsCached:
    """Missing get_positions_cached — should NOT satisfy the protocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return False

    def is_connected(self) -> bool:
        return True


class MissingInvalidatePositionCache:
    """Missing invalidate_position_cache — should NOT satisfy the protocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return []

    def get_positions_cached(self) -> list[dict]:
        return []

    def cancel_order(self, order_id: str) -> bool:
        return False

    def is_connected(self) -> bool:
        return True


class MissingCancelOrder:
    """Missing cancel_order — should NOT satisfy the protocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return []

    def get_positions_cached(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        pass

    def is_connected(self) -> bool:
        return True


class MissingIsConnected:
    """Missing is_connected — should NOT satisfy the protocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return []

    def get_positions_cached(self) -> list[dict]:
        return []

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return False


class EmptyClass:
    """No methods at all — should NOT satisfy the protocol."""
    pass


# ---------------------------------------------------------------------------
# Tests: runtime_checkable — isinstance() checks
# ---------------------------------------------------------------------------

class TestRuntimeCheckable:
    """Verify @runtime_checkable enables isinstance() checks."""

    def test_isinstance_check_is_possible(self):
        """Protocol is runtime_checkable — isinstance() does not raise TypeError."""
        adapter = ConformingAdapter()
        # This would raise TypeError if @runtime_checkable were missing
        result = isinstance(adapter, BrokerAdapterProtocol)
        assert isinstance(result, bool)

    def test_conforming_adapter_satisfies_protocol(self):
        """A fully conforming adapter passes isinstance() check."""
        adapter = ConformingAdapter()
        assert isinstance(adapter, BrokerAdapterProtocol), (
            "ConformingAdapter implements all 6 protocol methods but "
            "isinstance() returned False — check method signatures match exactly."
        )

    def test_empty_class_does_not_satisfy_protocol(self):
        """An object with no methods fails the isinstance() check."""
        obj = EmptyClass()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_plain_object_does_not_satisfy_protocol(self):
        """A plain object (no custom methods) fails the isinstance() check."""
        obj = object()
        assert not isinstance(obj, BrokerAdapterProtocol)


# ---------------------------------------------------------------------------
# Tests: structural completeness — each missing method breaks conformance
# ---------------------------------------------------------------------------

class TestMissingMethodsBreakConformance:
    """Each missing method causes isinstance() to return False."""

    def test_missing_submit_order_fails_protocol(self):
        """Object without submit_order does not satisfy protocol."""
        obj = MissingSubmitOrder()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_missing_get_positions_fails_protocol(self):
        """Object without get_positions does not satisfy protocol."""
        obj = MissingGetPositions()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_missing_get_positions_cached_fails_protocol(self):
        """Object without get_positions_cached does not satisfy protocol."""
        obj = MissingGetPositionsCached()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_missing_invalidate_position_cache_fails_protocol(self):
        """Object without invalidate_position_cache does not satisfy protocol."""
        obj = MissingInvalidatePositionCache()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_missing_cancel_order_fails_protocol(self):
        """Object without cancel_order does not satisfy protocol."""
        obj = MissingCancelOrder()
        assert not isinstance(obj, BrokerAdapterProtocol)

    def test_missing_is_connected_fails_protocol(self):
        """Object without is_connected does not satisfy protocol."""
        obj = MissingIsConnected()
        assert not isinstance(obj, BrokerAdapterProtocol)


# ---------------------------------------------------------------------------
# Tests: no inheritance required (structural subtyping)
# ---------------------------------------------------------------------------

class TestNoInheritanceRequired:
    """Protocol is satisfied structurally — no explicit inheritance needed."""

    def test_conforming_adapter_has_no_protocol_in_mro(self):
        """ConformingAdapter does not inherit from BrokerAdapterProtocol."""
        assert BrokerAdapterProtocol not in ConformingAdapter.__mro__

    def test_protocol_satisfied_without_inheritance(self):
        """isinstance() returns True without any inheritance relationship."""
        adapter = ConformingAdapter()
        # Confirm no inheritance
        assert BrokerAdapterProtocol not in type(adapter).__mro__
        # Confirm protocol is still satisfied
        assert isinstance(adapter, BrokerAdapterProtocol)


# ---------------------------------------------------------------------------
# Tests: lazy import via brokers package
# ---------------------------------------------------------------------------

class TestPackageImport:
    """BrokerAdapterProtocol is importable from the brokers package."""

    def test_import_from_brokers_package(self):
        """brokers.BrokerAdapterProtocol resolves via lazy import."""
        from brokers import BrokerAdapterProtocol as PackageProtocol
        assert PackageProtocol is BrokerAdapterProtocol

    def test_direct_import_from_adapter_protocol_module(self):
        """Direct import from brokers.adapter_protocol works."""
        from brokers.adapter_protocol import BrokerAdapterProtocol as DirectProtocol
        assert DirectProtocol is BrokerAdapterProtocol


# ---------------------------------------------------------------------------
# Tests: conforming adapter method behavior
# ---------------------------------------------------------------------------

class TestConformingAdapterBehavior:
    """Verify the conforming test double behaves as documented."""

    def setup_method(self):
        self.adapter = ConformingAdapter()

    def test_submit_order_returns_futures_order_result(self):
        """submit_order returns a FuturesOrderResult instance."""
        request = _make_order_request()
        result = self.adapter.submit_order(request)
        assert isinstance(result, FuturesOrderResult)
        assert result.is_success()

    def test_get_positions_returns_list_of_dicts(self):
        """get_positions returns a non-empty list of position dicts including long_short."""
        positions = self.adapter.get_positions()
        assert isinstance(positions, list)
        assert len(positions) == 1
        pos = positions[0]
        assert "symbol" in pos
        assert "quantity" in pos
        assert "average_price" in pos
        assert "long_short" in pos, (
            "W-2: get_positions() must include 'long_short' as a standard field"
        )

    def test_get_positions_cached_returns_same_as_get_positions(self):
        """get_positions_cached returns same data as get_positions."""
        live = self.adapter.get_positions()
        cached = self.adapter.get_positions_cached()
        assert live == cached

    def test_invalidate_position_cache_does_not_raise(self):
        """invalidate_position_cache is callable without error."""
        self.adapter.invalidate_position_cache()  # Must not raise

    def test_cancel_order_returns_bool(self):
        """cancel_order returns a bool."""
        result = self.adapter.cancel_order("ORD-TEST-001")
        assert isinstance(result, bool)
        assert result is True

    def test_is_connected_returns_bool(self):
        """is_connected returns a bool."""
        result = self.adapter.is_connected()
        assert isinstance(result, bool)
        assert result is True


# ---------------------------------------------------------------------------
# Tests: mock TradeStation adapter satisfies protocol
# ---------------------------------------------------------------------------

class MockTradeStationAdapter:
    """Mock that mirrors TradeStationOrderAdapter with is_connected() added.

    The real TradeStationOrderAdapter (tradestation_order_adapter.py) implements
    submit_order, get_positions, get_positions_cached, invalidate_position_cache,
    and cancel_order.  The real class does NOT have is_connected() because it is
    REST-based (stateless HTTP).  This mock adds is_connected() to complete the
    protocol contract, simulating a thin wrapper pattern that production code
    would use to adapt the existing TS adapter.

    Python 3.12+ runtime_checkable Protocols use inspect.getattr_static (not
    hasattr) to verify method existence, so unittest.mock.MagicMock will NOT
    satisfy isinstance() checks.  A concrete class is required.
    """

    def __init__(self) -> None:
        self._connected = True
        self._cache_valid = True

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    def get_positions(self) -> list[dict]:
        return [
            {
                "symbol": "MESH26",
                "quantity": 2,
                "average_price": 5050.25,
                "long_short": "Long",
            }
        ]

    def get_positions_cached(self) -> list[dict]:
        return self.get_positions()

    def invalidate_position_cache(self) -> None:
        self._cache_valid = False

    def cancel_order(self, order_id: str) -> bool:
        return True

    def is_connected(self) -> bool:
        return self._connected


class TestMockTradeStationAdapter:
    """Verify a mock modeled after TradeStationOrderAdapter satisfies the protocol.

    This test validates the acceptance criterion:
        isinstance(mock_ts_adapter, BrokerAdapterProtocol) returns True
    """

    def setup_method(self):
        self.mock_ts_adapter = MockTradeStationAdapter()

    def test_mock_ts_adapter_satisfies_protocol(self):
        """isinstance(mock_ts_adapter, BrokerAdapterProtocol) returns True.

        Acceptance criterion: A concrete mock with all 6 protocol methods
        passes the runtime_checkable isinstance() check.
        """
        assert isinstance(self.mock_ts_adapter, BrokerAdapterProtocol), (
            "Mock TS adapter with all 6 methods should satisfy "
            "BrokerAdapterProtocol via structural subtyping"
        )

    def test_mock_ts_adapter_no_inheritance(self):
        """Mock TS adapter satisfies protocol without inheriting from it."""
        assert BrokerAdapterProtocol not in type(self.mock_ts_adapter).__mro__
        assert isinstance(self.mock_ts_adapter, BrokerAdapterProtocol)

    def test_mock_ts_adapter_submit_order_returns_result(self):
        """Mock submit_order returns FuturesOrderResult."""
        request = _make_order_request()
        result = self.mock_ts_adapter.submit_order(request)
        assert isinstance(result, FuturesOrderResult)
        assert result.is_success()

    def test_mock_ts_adapter_get_positions_includes_long_short(self):
        """Mock get_positions returns dicts with long_short field (W-2)."""
        positions = self.mock_ts_adapter.get_positions()
        assert len(positions) == 1
        assert "long_short" in positions[0]
        assert positions[0]["long_short"] in ("Long", "Short")

    def test_mock_ts_adapter_cancel_order_callable(self):
        """Mock cancel_order returns bool."""
        result = self.mock_ts_adapter.cancel_order("ORD-12345")
        assert result is True

    def test_mock_ts_adapter_is_connected_callable(self):
        """Mock is_connected returns bool."""
        assert self.mock_ts_adapter.is_connected() is True

    def test_mock_ts_adapter_invalidate_cache_callable(self):
        """Mock invalidate_position_cache returns None."""
        result = self.mock_ts_adapter.invalidate_position_cache()
        assert result is None

    def test_mock_ts_adapter_disconnected_state(self):
        """Mock is_connected returns False when disconnected."""
        self.mock_ts_adapter._connected = False
        assert self.mock_ts_adapter.is_connected() is False
