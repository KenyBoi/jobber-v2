"""Backward compatibility regression tests for the IBKR integration.

Proves that adding IBKR support does NOT break existing TradeStation functionality.

Tests covered:
    1. test_ts_path_unchanged            -- TS config routes to TS adapter (pre-IBKR behavior)
    2. test_no_ib_async_import_in_ts_mode -- ib_async NEVER imported in TS-only mode
    3. test_dispatcher_default_ts        -- Config without active_broker defaults to tradestation
    4. test_no_import_errors_without_ib_async -- TS path works without ib_async installed
    5. test_futures_order_models_unchanged -- FuturesOrderRequest/Result fields unchanged
    6. test_import_brokers_package       -- import brokers succeeds without ib_async

Requirements: Backward-compatible integration (IBKR must not break TS path).
Task: IBKR-021
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from brokers.adapter_protocol import BrokerAdapterProtocol
from futures_order_models import (
    ExecutionFailureReason,
    ExecutionStatus,
    FuturesOrderRequest,
    FuturesOrderResult,
)


# ---------------------------------------------------------------------------
# Shared mock adapters (reuse pattern from test_broker_dispatcher.py)
# ---------------------------------------------------------------------------


class _MockTSAdapter:
    """Minimal mock satisfying BrokerAdapterProtocol -- simulates TS adapter."""

    def __init__(self, demo_mode: bool = True) -> None:
        self.demo_mode = demo_mode
        self.submitted_orders: list[FuturesOrderRequest] = []

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        self.submitted_orders.append(order_request)
        now = time.time()
        return FuturesOrderResult(
            status=ExecutionStatus.FILLED,
            order_id="TS-001",
            normalized_symbol=order_request.normalized_symbol,
            trading_symbol=order_request.symbol,
            side=order_request.side,
            contracts=order_request.contracts,
            filled_contracts=order_request.contracts,
            average_fill_price=18500.0,
            failure_reason=None,
            failure_detail=None,
            submitted_at=now,
            completed_at=now + 0.1,
            gate_decision_reason=None,
        )

    def get_positions(self) -> list[dict]:
        return [
            {
                "symbol": "MESH26",
                "quantity": 1,
                "average_price": 18500.0,
                "long_short": "Long",
            }
        ]

    def get_positions_cached(self) -> list[dict]:
        return self.get_positions()

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return True

    def is_connected(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ts_config(tmp_path: Path) -> str:
    """Write a futures_globex_config.json with active_broker=tradestation."""
    config = {
        "active_broker": "tradestation",
        "trading_mode": "paper",
        "ibkr": {
            "host": "127.0.0.1",
            "port": 4002,
            "client_id": 1,
        },
    }
    cfg_file = tmp_path / "futures_globex_config.json"
    cfg_file.write_text(json.dumps(config), encoding="utf-8")
    return str(cfg_file)


@pytest.fixture
def no_broker_config(tmp_path: Path) -> str:
    """Write a futures_globex_config.json WITHOUT an active_broker key."""
    config = {"trading_mode": "paper"}
    cfg_file = tmp_path / "futures_globex_config.json"
    cfg_file.write_text(json.dumps(config), encoding="utf-8")
    return str(cfg_file)


@pytest.fixture
def empty_registry(tmp_path: Path) -> str:
    """Write an empty strategy_registry.json."""
    registry = {"registry_version": "2.0.0", "strategies": []}
    reg_file = tmp_path / "strategy_registry.json"
    reg_file.write_text(json.dumps(registry), encoding="utf-8")
    return str(reg_file)


def _make_order_request(
    symbol: str = "MESH26",
    normalized_symbol: str = "MES",
    side: str = "BUY",
) -> FuturesOrderRequest:
    """Build a minimal FuturesOrderRequest for test assertions."""
    return FuturesOrderRequest(
        symbol=symbol,
        side=side,
        contracts=1.0,
        order_type="MARKET",
        limit_price=None,
        reduce_only=False,
        normalized_symbol=normalized_symbol,
        timestamp=time.time(),
    )


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    """Regression suite proving IBKR integration does not break TS functionality."""

    # ------------------------------------------------------------------
    # Test 1: TS path unchanged
    # ------------------------------------------------------------------

    def test_ts_path_unchanged(self, ts_config: str, empty_registry: str) -> None:
        """With active_broker=tradestation, dispatcher routes exclusively to TS adapter.

        Verifies:
        - Dispatcher reports active_broker == "tradestation"
        - All delegate methods reach the TS adapter (not IBKR)
        - submit_order returns a valid FuturesOrderResult from the TS mock
        """
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config,
            strategy_registry_path=empty_registry,
        )
        assert dispatcher.active_broker == "tradestation", (
            "active_broker must be 'tradestation' when explicitly configured"
        )

        mock_ts = _MockTSAdapter()
        # Inject mock adapter directly to avoid real TS imports
        dispatcher._adapters["tradestation"] = mock_ts

        # submit_order must route to TS adapter
        request = _make_order_request()
        result = dispatcher.submit_order(request)

        assert isinstance(result, FuturesOrderResult), (
            "submit_order must return FuturesOrderResult"
        )
        assert result.is_success(), (
            f"Expected successful result from TS mock, got status={result.status}"
        )
        assert len(mock_ts.submitted_orders) == 1, (
            "Exactly one order must have reached the TS adapter"
        )

        # get_positions must also delegate to TS adapter
        positions = dispatcher.get_positions()
        assert len(positions) == 1, "TS adapter must return its configured position"
        assert positions[0]["symbol"] == "MESH26", (
            "Position must come from the TS adapter (symbol=MESH26)"
        )

    # ------------------------------------------------------------------
    # Test 2: ib_async must NEVER be imported in TS mode
    # ------------------------------------------------------------------

    def test_no_ib_async_import_in_ts_mode(
        self, ts_config: str, empty_registry: str
    ) -> None:
        """ib_async must NEVER be imported when active_broker=tradestation.

        Procedure:
        1. Remove ib_async from sys.modules (if present) to get a clean slate.
        2. Create a dispatcher with TS config.
        3. Inject mock adapter and exercise ALL delegate methods.
        4. Assert ib_async is still absent from sys.modules.

        This is the core backward-compatibility invariant: environments that
        do not have ib_async installed must never hit an ImportError when
        running in TS-only mode.
        """
        from brokers.dispatcher import BrokerDispatcher

        # Save and remove ib_async if it happened to be imported earlier
        ib_async_was_present = "ib_async" in sys.modules
        saved_ib_async = sys.modules.pop("ib_async", None)

        try:
            dispatcher = BrokerDispatcher(
                config_path=ts_config,
                strategy_registry_path=empty_registry,
            )

            # Inject mock to avoid real TS adapter imports
            dispatcher._adapters["tradestation"] = _MockTSAdapter()

            # Exercise every dispatcher method to confirm no lazy ib_async import
            dispatcher.submit_order(_make_order_request())
            dispatcher.get_positions()
            dispatcher.get_positions_cached()
            dispatcher.invalidate_position_cache()
            dispatcher.cancel_order("ORD-BACK-001")
            dispatcher.is_connected()
            _ = dispatcher.active_broker
            _ = dispatcher.active_adapter  # property access -- must not import ib_async

            assert "ib_async" not in sys.modules, (
                "ib_async was imported during TS-only dispatcher usage. "
                "This breaks environments without ib_async installed."
            )
        finally:
            # Restore ib_async state as it was before this test ran
            if ib_async_was_present and saved_ib_async is not None:
                sys.modules["ib_async"] = saved_ib_async

    # ------------------------------------------------------------------
    # Test 3: Default to tradestation when active_broker key is absent
    # ------------------------------------------------------------------

    def test_dispatcher_default_ts(
        self, no_broker_config: str, empty_registry: str
    ) -> None:
        """When config omits active_broker entirely, dispatcher defaults to tradestation.

        This maintains the pre-IBKR behavior where the broker was implicit.
        Any config file written before IBKR was added will still work.
        """
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=no_broker_config,
            strategy_registry_path=empty_registry,
        )

        assert dispatcher.active_broker == "tradestation", (
            "Missing active_broker key must default to 'tradestation' (fail-safe default)"
        )

        # Verify resolve_broker also returns tradestation for any strategy
        for strategy_id in (None, "SomeStrategy", "AnotherStrategy"):
            resolved = dispatcher.resolve_broker(strategy_id)
            assert resolved == "tradestation", (
                f"resolve_broker({strategy_id!r}) returned {resolved!r}, "
                "expected 'tradestation' when no active_broker configured"
            )

    # ------------------------------------------------------------------
    # Test 4: TS operations work even if ib_async is NOT installed
    # ------------------------------------------------------------------

    def test_no_import_errors_without_ib_async(
        self, ts_config: str, empty_registry: str
    ) -> None:
        """TS path works even if ib_async is completely absent from the environment.

        Simulates a deployment that has never installed ib_async:
        1. Temporarily remove ib_async from sys.modules.
        2. Create a dispatcher with TS config.
        3. Inject a mock TS adapter (avoiding real TS adapter imports for speed).
        4. Exercise full order lifecycle -- must not raise ImportError.

        This is the guarantee that TradeStation-only deployments are
        forward-compatible with the IBKR integration changes.
        """
        from brokers.dispatcher import BrokerDispatcher

        # Fully remove ib_async to simulate a clean environment
        ib_async_was_present = "ib_async" in sys.modules
        saved_ib_async = sys.modules.pop("ib_async", None)

        try:
            # Creating dispatcher must not trigger ib_async import
            dispatcher = BrokerDispatcher(
                config_path=ts_config,
                strategy_registry_path=empty_registry,
            )

            # Inject mock TS adapter for isolation
            mock_ts = _MockTSAdapter()
            dispatcher._adapters["tradestation"] = mock_ts

            # Full order lifecycle must succeed without ib_async
            request = _make_order_request(symbol="MNQH26", normalized_symbol="MNQ", side="SELL")
            result = dispatcher.submit_order(request)

            assert isinstance(result, FuturesOrderResult), (
                "FuturesOrderResult expected from submit_order, no ImportError"
            )
            assert result.is_success(), (
                f"Expected FILLED result without ib_async, got {result.status}"
            )

            # Position queries must also work
            positions = dispatcher.get_positions()
            assert isinstance(positions, list), (
                "get_positions() must return list even without ib_async"
            )

            # Connection check must work
            connected = dispatcher.is_connected()
            assert connected is True, (
                "is_connected() must return True from mock TS adapter"
            )

        except ImportError as exc:
            pytest.fail(
                f"ImportError raised in TS-only mode (ib_async absent): {exc}. "
                "ib_async must never be imported on the TS execution path."
            )
        finally:
            # Restore ib_async if it was present before this test
            if ib_async_was_present and saved_ib_async is not None:
                sys.modules["ib_async"] = saved_ib_async

    # ------------------------------------------------------------------
    # Test 5: FuturesOrderRequest and FuturesOrderResult fields unchanged
    # ------------------------------------------------------------------

    def test_futures_order_models_unchanged(self) -> None:
        """FuturesOrderRequest and FuturesOrderResult have the expected field set.

        The IBKR integration must NOT modify or remove any fields from the
        shared order models used by TradeStation (and all existing strategies).

        FuturesOrderRequest expected fields (from original design):
            symbol, side, contracts, order_type, limit_price,
            reduce_only, normalized_symbol, timestamp, stop_price

        FuturesOrderResult expected fields:
            status, order_id, normalized_symbol, trading_symbol, side,
            contracts, filled_contracts, average_fill_price, failure_reason,
            failure_detail, submitted_at, completed_at, gate_decision_reason,
            poll_timeout
        """
        # --- FuturesOrderRequest field verification ---
        now = time.time()
        request = FuturesOrderRequest(
            symbol="MESH26",
            side="BUY",
            contracts=2.0,
            order_type="MARKET",
            limit_price=None,
            reduce_only=False,
            normalized_symbol="MES",
            timestamp=now,
            stop_price=None,
        )

        # Verify all required fields exist and have expected types/values
        assert request.symbol == "MESH26", "symbol field changed"
        assert request.side == "BUY", "side field changed"
        assert request.contracts == 2.0, "contracts field changed"
        assert request.order_type == "MARKET", "order_type field changed"
        assert request.limit_price is None, "limit_price field changed"
        assert request.reduce_only is False, "reduce_only field changed"
        assert request.normalized_symbol == "MES", "normalized_symbol field changed"
        assert request.timestamp == now, "timestamp field changed"
        assert request.stop_price is None, "stop_price field changed"

        # Verify immutability (frozen=True)
        with pytest.raises((AttributeError, TypeError)):
            request.symbol = "CHANGED"  # type: ignore[misc]

        # --- FuturesOrderResult field verification ---
        result = FuturesOrderResult(
            status=ExecutionStatus.FILLED,
            order_id="TS-COMPAT-001",
            normalized_symbol="MES",
            trading_symbol="MESH26",
            side="BUY",
            contracts=2.0,
            filled_contracts=2.0,
            average_fill_price=18500.0,
            failure_reason=None,
            failure_detail=None,
            submitted_at=now,
            completed_at=now + 0.05,
            gate_decision_reason=None,
            poll_timeout=False,
        )

        assert result.status == ExecutionStatus.FILLED, "status field changed"
        assert result.order_id == "TS-COMPAT-001", "order_id field changed"
        assert result.normalized_symbol == "MES", "normalized_symbol field changed"
        assert result.trading_symbol == "MESH26", "trading_symbol field changed"
        assert result.side == "BUY", "side field changed"
        assert result.contracts == 2.0, "contracts field changed"
        assert result.filled_contracts == 2.0, "filled_contracts field changed"
        assert result.average_fill_price == 18500.0, "average_fill_price field changed"
        assert result.failure_reason is None, "failure_reason field changed"
        assert result.failure_detail is None, "failure_detail field changed"
        assert result.submitted_at == now, "submitted_at field changed"
        assert result.completed_at is not None, "completed_at field changed"
        assert result.gate_decision_reason is None, "gate_decision_reason field changed"
        assert result.poll_timeout is False, "poll_timeout field changed"

        # Verify helper methods still work
        assert result.is_success() is True, "is_success() helper changed"
        assert result.is_rejected() is False, "is_rejected() helper changed"
        assert result.execution_time_ms() is not None, "execution_time_ms() helper changed"
        assert isinstance(result.to_dict(), dict), "to_dict() helper changed"

        # --- ExecutionStatus enum values unchanged ---
        assert ExecutionStatus.SUBMITTED.value == "submitted"
        assert ExecutionStatus.FILLED.value == "filled"
        assert ExecutionStatus.REJECTED.value == "rejected"
        assert ExecutionStatus.FAILED.value == "failed"
        assert ExecutionStatus.CANCELLED.value == "cancelled"
        assert ExecutionStatus.ACCEPTED.value == "accepted"
        assert ExecutionStatus.PARTIALLY_FILLED.value == "partially_filled"

        # --- ExecutionFailureReason enum values unchanged ---
        assert ExecutionFailureReason.GATE_VIOLATION.value == "gate_violation"
        assert ExecutionFailureReason.API_ERROR.value == "api_error"
        assert ExecutionFailureReason.NETWORK_ERROR.value == "network_error"

    # ------------------------------------------------------------------
    # Test 6: import brokers succeeds without ib_async
    # ------------------------------------------------------------------

    def test_import_brokers_package(self) -> None:
        """The brokers package can be imported without ib_async present.

        The lazy import pattern in brokers/__init__.py must not trigger
        any ib_async import at package-import time.  This test verifies
        that the package-level ``import brokers`` statement is safe on
        any deployment -- including those without ib_async.
        """
        # Remove ib_async so we know with certainty it cannot be imported
        ib_async_was_present = "ib_async" in sys.modules
        saved_ib_async = sys.modules.pop("ib_async", None)

        # Force reimport of the brokers package (in case it was cached)
        brokers_to_remove = [
            key for key in sys.modules if key == "brokers" or key.startswith("brokers.")
        ]
        saved_brokers = {k: sys.modules.pop(k) for k in brokers_to_remove}

        try:
            import importlib

            # This must not raise ImportError, even without ib_async
            brokers_pkg = importlib.import_module("brokers")

            # The lazy-load __all__ must expose the two core symbols
            assert "BrokerAdapterProtocol" in brokers_pkg.__all__, (
                "BrokerAdapterProtocol must be in brokers.__all__"
            )
            assert "BrokerDispatcher" in brokers_pkg.__all__, (
                "BrokerDispatcher must be in brokers.__all__"
            )

            # Accessing BrokerAdapterProtocol triggers lazy import of adapter_protocol
            # (no ib_async dependency) -- must not raise
            protocol_cls = brokers_pkg.BrokerAdapterProtocol

            # Because we removed brokers.adapter_protocol from sys.modules before
            # re-importing the package, the freshly-loaded class object is a different
            # identity than the one imported at the top of this test file.  Verify by
            # name and module rather than by identity (is), which is the correct
            # semantic check for "it's the same class in the same file".
            assert protocol_cls.__name__ == "BrokerAdapterProtocol", (
                "brokers.BrokerAdapterProtocol must re-export BrokerAdapterProtocol"
            )
            assert "adapter_protocol" in protocol_cls.__module__, (
                f"Expected adapter_protocol module, got {protocol_cls.__module__}"
            )

            # ib_async must still be absent after all of this
            assert "ib_async" not in sys.modules, (
                "ib_async was imported just by accessing brokers.BrokerAdapterProtocol"
            )

        except ImportError as exc:
            pytest.fail(
                f"ImportError raised when importing brokers package without ib_async: {exc}"
            )
        finally:
            # Restore everything as it was before this test
            if ib_async_was_present and saved_ib_async is not None:
                sys.modules["ib_async"] = saved_ib_async
            # Restore brokers package modules
            sys.modules.update(saved_brokers)
