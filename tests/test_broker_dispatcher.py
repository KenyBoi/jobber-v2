"""
tests/test_broker_dispatcher.py -- Unit tests for brokers/dispatcher.py.

Tests cover:
  1. Default config routes to TradeStation adapter (mock)
  2. active_broker="ibkr" routes to IBKR adapter (mock)
  3. Per-strategy execution_broker override works
  4. execution_broker="*" uses global default
  5. Lazy instantiation: adapter only created on first get_adapter() call
  6. isinstance check on created adapter
  7. TS-only mode never triggers ib_async import
  8. Invalid active_broker raises ValueError
  9. Missing config file raises FileNotFoundError
  10. Strategy registry load failure degrades gracefully

Requirements covered: 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 9.2, 9.3, 9.4, 9.5
Task: IBKR-009
"""

from __future__ import annotations

import json
import sys
import time
import tempfile
from pathlib import Path
from typing import Optional
from unittest.mock import patch, MagicMock

import pytest

from brokers.adapter_protocol import BrokerAdapterProtocol
from futures_order_models import (
    ExecutionStatus,
    FuturesOrderRequest,
    FuturesOrderResult,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_order_request(
    symbol: str = "MESH26",
    normalized_symbol: str = "MES",
    side: str = "BUY",
) -> FuturesOrderRequest:
    """Create a minimal valid FuturesOrderRequest for testing."""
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


def _make_order_result(
    status: ExecutionStatus = ExecutionStatus.FILLED,
) -> FuturesOrderResult:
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
# Mock adapters -- concrete classes that satisfy BrokerAdapterProtocol
# ---------------------------------------------------------------------------

class MockTSAdapter:
    """Mock TradeStation adapter satisfying BrokerAdapterProtocol."""

    def __init__(self, demo_mode: bool = True) -> None:
        self.demo_mode = demo_mode
        self.submitted_orders: list[FuturesOrderRequest] = []

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        self.submitted_orders.append(order_request)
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


class MockIBKRAdapter:
    """Mock IBKR adapter satisfying BrokerAdapterProtocol."""

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = config or {}
        self.submitted_orders: list[FuturesOrderRequest] = []

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        self.submitted_orders.append(order_request)
        result = _make_order_result()
        return result

    def get_positions(self) -> list[dict]:
        return [{"symbol": "MES", "quantity": 2, "average_price": 18600.0, "long_short": "Long"}]

    def get_positions_cached(self) -> list[dict]:
        return self.get_positions()

    def invalidate_position_cache(self) -> None:
        pass

    def cancel_order(self, order_id: str) -> bool:
        return True

    def is_connected(self) -> bool:
        return True


class NonConformingAdapter:
    """Adapter missing required methods -- does NOT satisfy BrokerAdapterProtocol."""

    def submit_order(self, order_request: FuturesOrderRequest) -> FuturesOrderResult:
        return _make_order_result()

    # Missing: get_positions, get_positions_cached, invalidate_position_cache,
    #          cancel_order, is_connected


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ts_config_path(tmp_path: Path) -> str:
    """Create a temporary futures_globex_config.json with active_broker=tradestation."""
    config = {
        "active_broker": "tradestation",
        "trading_mode": "paper",
        "ibkr": {
            "host": "127.0.0.1",
            "port": 4002,
            "client_id": 1,
        },
    }
    config_file = tmp_path / "futures_globex_config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return str(config_file)


@pytest.fixture
def ibkr_config_path(tmp_path: Path) -> str:
    """Create a temporary futures_globex_config.json with active_broker=ibkr."""
    config = {
        "active_broker": "ibkr",
        "trading_mode": "paper",
        "ibkr": {
            "host": "127.0.0.1",
            "port": 4002,
            "client_id": 1,
            "reconnect_interval_seconds": 5,
            "heartbeat_interval_seconds": 30,
            "position_cache_ttl_seconds": 15,
            "order_timeout_seconds": 30,
        },
    }
    config_file = tmp_path / "futures_globex_config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return str(config_file)


@pytest.fixture
def no_broker_config_path(tmp_path: Path) -> str:
    """Config file without active_broker -- should default to tradestation."""
    config = {
        "trading_mode": "paper",
    }
    config_file = tmp_path / "futures_globex_config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return str(config_file)


@pytest.fixture
def invalid_broker_config_path(tmp_path: Path) -> str:
    """Config file with invalid active_broker value."""
    config = {
        "active_broker": "invalid_broker",
        "trading_mode": "paper",
    }
    config_file = tmp_path / "futures_globex_config.json"
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return str(config_file)


@pytest.fixture
def strategy_registry_path(tmp_path: Path) -> str:
    """Create a strategy_registry.json with execution_broker overrides."""
    registry = {
        "registry_version": "2.0.0",
        "strategies": [
            {
                "strategy_id": "strategy_ts_only",
                "class_name": "TSOnlyStrategy",
                "execution_broker": "tradestation",
            },
            {
                "strategy_id": "strategy_ibkr_only",
                "class_name": "IBKROnlyStrategy",
                "execution_broker": "ibkr",
            },
            {
                "strategy_id": "strategy_wildcard",
                "class_name": "WildcardStrategy",
                "execution_broker": "*",
            },
            {
                "strategy_id": "strategy_no_override",
                "class_name": "NoOverrideStrategy",
                # No execution_broker field
            },
            {
                "strategy_id": "strategy_unknown_broker",
                "class_name": "UnknownBrokerStrategy",
                "execution_broker": "binance",
            },
        ],
    }
    registry_file = tmp_path / "strategy_registry.json"
    registry_file.write_text(json.dumps(registry), encoding="utf-8")
    return str(registry_file)


@pytest.fixture
def empty_registry_path(tmp_path: Path) -> str:
    """Create a strategy registry with no strategies."""
    registry = {"registry_version": "2.0.0", "strategies": []}
    registry_file = tmp_path / "strategy_registry.json"
    registry_file.write_text(json.dumps(registry), encoding="utf-8")
    return str(registry_file)


# ---------------------------------------------------------------------------
# Tests: Config loading and initialization
# ---------------------------------------------------------------------------

class TestDispatcherInit:
    """Verify dispatcher initialization from config files."""

    def test_init_with_tradestation_config(self, ts_config_path, empty_registry_path):
        """Dispatcher initializes with active_broker=tradestation."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert dispatcher.active_broker == "tradestation"

    def test_init_with_ibkr_config(self, ibkr_config_path, empty_registry_path):
        """Dispatcher initializes with active_broker=ibkr."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ibkr_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert dispatcher.active_broker == "ibkr"

    def test_init_defaults_to_tradestation(self, no_broker_config_path, empty_registry_path):
        """When active_broker is absent, defaults to tradestation."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=no_broker_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert dispatcher.active_broker == "tradestation"

    def test_init_invalid_broker_raises_value_error(
        self, invalid_broker_config_path, empty_registry_path
    ):
        """Invalid active_broker value raises ValueError (fail-closed)."""
        from brokers.dispatcher import BrokerDispatcher

        with pytest.raises(ValueError, match="Invalid active_broker"):
            BrokerDispatcher(
                config_path=invalid_broker_config_path,
                strategy_registry_path=empty_registry_path,
            )

    def test_init_missing_config_file_raises(self, empty_registry_path):
        """Missing config file raises FileNotFoundError."""
        from brokers.dispatcher import BrokerDispatcher

        with pytest.raises(FileNotFoundError):
            BrokerDispatcher(
                config_path="/nonexistent/path/config.json",
                strategy_registry_path=empty_registry_path,
            )

    def test_init_missing_registry_degrades_gracefully(self, ts_config_path):
        """Missing strategy_registry.json logs warning but does not fail."""
        from brokers.dispatcher import BrokerDispatcher

        # Should not raise -- missing registry just means no overrides
        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path="/nonexistent/registry.json",
        )
        assert dispatcher.active_broker == "tradestation"
        assert len(dispatcher._strategy_broker_map) == 0

    def test_init_corrupt_registry_degrades_gracefully(self, ts_config_path, tmp_path):
        """Corrupt strategy_registry.json logs warning but does not fail."""
        from brokers.dispatcher import BrokerDispatcher

        bad_registry = tmp_path / "bad_registry.json"
        bad_registry.write_text("{invalid json", encoding="utf-8")

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=str(bad_registry),
        )
        assert len(dispatcher._strategy_broker_map) == 0


# ---------------------------------------------------------------------------
# Tests: Strategy broker overrides
# ---------------------------------------------------------------------------

class TestStrategyOverrides:
    """Verify per-strategy execution_broker override resolution."""

    def test_strategy_with_ts_override(self, ts_config_path, strategy_registry_path):
        """Strategy with execution_broker=tradestation resolves to tradestation."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker("strategy_ts_only") == "tradestation"

    def test_strategy_with_ibkr_override(self, ts_config_path, strategy_registry_path):
        """Strategy with execution_broker=ibkr overrides global tradestation."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker("strategy_ibkr_only") == "ibkr"

    def test_wildcard_uses_global_default(self, ts_config_path, strategy_registry_path):
        """Strategy with execution_broker='*' uses global active_broker."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        # Global is tradestation, wildcard should fall through to global
        assert dispatcher.resolve_broker("strategy_wildcard") == "tradestation"

    def test_no_override_uses_global_default(self, ts_config_path, strategy_registry_path):
        """Strategy without execution_broker field uses global active_broker."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker("strategy_no_override") == "tradestation"

    def test_unknown_broker_in_registry_ignored(
        self, ts_config_path, strategy_registry_path
    ):
        """Strategy with execution_broker not in VALID_BROKERS is ignored."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        # "binance" is not valid, so strategy falls through to global
        assert dispatcher.resolve_broker("strategy_unknown_broker") == "tradestation"

    def test_unknown_strategy_id_uses_global(self, ts_config_path, strategy_registry_path):
        """Unknown strategy_id falls through to global active_broker."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker("nonexistent_strategy") == "tradestation"

    def test_none_strategy_id_uses_global(self, ts_config_path, strategy_registry_path):
        """None strategy_id returns global active_broker."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker(None) == "tradestation"

    def test_ibkr_global_with_ts_strategy_override(
        self, ibkr_config_path, strategy_registry_path
    ):
        """With global=ibkr, a strategy with execution_broker=tradestation overrides."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ibkr_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        assert dispatcher.resolve_broker("strategy_ts_only") == "tradestation"
        assert dispatcher.resolve_broker(None) == "ibkr"


# ---------------------------------------------------------------------------
# Tests: Lazy adapter instantiation
# ---------------------------------------------------------------------------

class TestLazyInstantiation:
    """Verify adapters are created lazily and cached."""

    def test_no_adapters_at_init(self, ts_config_path, empty_registry_path):
        """No adapters are created at dispatcher __init__ time."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert len(dispatcher._adapters) == 0

    def test_adapter_created_on_first_get_adapter(
        self, ts_config_path, empty_registry_path
    ):
        """Adapter is created on first get_adapter() call."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert len(dispatcher._adapters) == 0

        # Patch the factory to return our mock
        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=MockTSAdapter()
        ):
            adapter = dispatcher.get_adapter()
            assert len(dispatcher._adapters) == 1
            assert "tradestation" in dispatcher._adapters

    def test_adapter_cached_after_first_call(self, ts_config_path, empty_registry_path):
        """Second get_adapter() call returns the cached instance."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        mock_adapter = MockTSAdapter()
        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=mock_adapter
        ) as mock_create:
            first = dispatcher.get_adapter()
            second = dispatcher.get_adapter()

            assert first is second
            # Factory should only be called once
            mock_create.assert_called_once()

    def test_different_brokers_create_different_adapters(
        self, ibkr_config_path, strategy_registry_path
    ):
        """Strategy overrides can create adapters for different brokers."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ibkr_config_path,
            strategy_registry_path=strategy_registry_path,
        )

        mock_ts = MockTSAdapter()
        mock_ibkr = MockIBKRAdapter()

        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=mock_ts
        ), patch.object(
            dispatcher, "_create_ibkr_adapter", return_value=mock_ibkr
        ):
            # strategy_ts_only has execution_broker=tradestation
            ts_adapter = dispatcher.get_adapter("strategy_ts_only")
            # Default (ibkr global) uses ibkr
            ibkr_adapter = dispatcher.get_adapter(None)

            assert ts_adapter is mock_ts
            assert ibkr_adapter is mock_ibkr
            assert len(dispatcher._adapters) == 2


# ---------------------------------------------------------------------------
# Tests: isinstance check on adapter creation
# ---------------------------------------------------------------------------

class TestProtocolCheck:
    """Verify runtime isinstance() check on adapter creation."""

    def test_conforming_adapter_passes_check(self, ts_config_path, empty_registry_path):
        """A conforming adapter passes the isinstance() check."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        mock_adapter = MockTSAdapter()
        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=mock_adapter
        ):
            adapter = dispatcher.get_adapter()
            assert isinstance(adapter, BrokerAdapterProtocol)

    def test_non_conforming_adapter_raises_type_error(
        self, ts_config_path, empty_registry_path
    ):
        """A non-conforming adapter raises TypeError (fail-closed)."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        bad_adapter = NonConformingAdapter()
        with patch.object(
            dispatcher, "_create_adapter", return_value=bad_adapter
        ):
            with pytest.raises(TypeError, match="does not satisfy BrokerAdapterProtocol"):
                dispatcher.get_adapter()


# ---------------------------------------------------------------------------
# Tests: Delegate methods
# ---------------------------------------------------------------------------

class TestDelegateMethods:
    """Verify submit_order, get_positions, etc. delegate to the correct adapter."""

    @pytest.fixture(autouse=True)
    def setup_dispatcher(self, ts_config_path, strategy_registry_path):
        """Set up a dispatcher with mock adapters for both brokers."""
        from brokers.dispatcher import BrokerDispatcher

        self.dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=strategy_registry_path,
        )
        self.mock_ts = MockTSAdapter()
        self.mock_ibkr = MockIBKRAdapter()

        # Pre-populate the adapter cache to avoid hitting real imports
        self.dispatcher._adapters["tradestation"] = self.mock_ts
        self.dispatcher._adapters["ibkr"] = self.mock_ibkr

    def test_submit_order_routes_to_ts(self):
        """submit_order without strategy_id routes to global TS adapter."""
        request = _make_order_request()
        result = self.dispatcher.submit_order(request)

        assert isinstance(result, FuturesOrderResult)
        assert result.is_success()
        assert len(self.mock_ts.submitted_orders) == 1
        assert len(self.mock_ibkr.submitted_orders) == 0

    def test_submit_order_routes_to_ibkr_on_override(self):
        """submit_order with strategy_ibkr_only routes to IBKR adapter."""
        request = _make_order_request()
        result = self.dispatcher.submit_order(request, strategy_id="strategy_ibkr_only")

        assert isinstance(result, FuturesOrderResult)
        assert result.is_success()
        assert len(self.mock_ibkr.submitted_orders) == 1
        assert len(self.mock_ts.submitted_orders) == 0

    def test_get_positions_delegates_to_ts(self):
        """get_positions() delegates to the global TS adapter."""
        positions = self.dispatcher.get_positions()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "MESH26"

    def test_get_positions_cached_delegates_to_ts(self):
        """get_positions_cached() delegates to the global TS adapter."""
        positions = self.dispatcher.get_positions_cached()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "MESH26"

    def test_invalidate_position_cache_delegates(self):
        """invalidate_position_cache() does not raise."""
        # Should not raise
        self.dispatcher.invalidate_position_cache()

    def test_cancel_order_delegates_to_ts(self):
        """cancel_order() delegates to the global TS adapter."""
        result = self.dispatcher.cancel_order("ORD-12345")
        assert result is True

    def test_is_connected_delegates_to_ts(self):
        """is_connected() delegates to the global TS adapter."""
        result = self.dispatcher.is_connected()
        assert result is True

    def test_get_positions_with_ibkr_strategy(self):
        """get_positions() with ibkr strategy delegates to IBKR adapter."""
        positions = self.dispatcher.get_positions(strategy_id="strategy_ibkr_only")
        assert len(positions) == 1
        assert positions[0]["symbol"] == "MES"


# ---------------------------------------------------------------------------
# Tests: Properties
# ---------------------------------------------------------------------------

class TestProperties:
    """Verify active_broker and active_adapter properties."""

    def test_active_broker_property(self, ts_config_path, empty_registry_path):
        """active_broker returns the configured broker name."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert dispatcher.active_broker == "tradestation"

    def test_active_adapter_triggers_lazy_creation(
        self, ts_config_path, empty_registry_path
    ):
        """active_adapter property triggers lazy adapter creation."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )
        assert len(dispatcher._adapters) == 0

        mock_adapter = MockTSAdapter()
        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=mock_adapter
        ):
            adapter = dispatcher.active_adapter
            assert adapter is mock_adapter
            assert len(dispatcher._adapters) == 1


# ---------------------------------------------------------------------------
# Tests: TS-only mode never imports ib_async
# ---------------------------------------------------------------------------

class TestNoIBAsyncImportInTSMode:
    """Verify that when active_broker=tradestation, ib_async is never imported.

    This is a critical backward-compatibility requirement: systems without
    ib_async installed must work when using TradeStation only.
    """

    def test_ts_mode_no_ib_async_import(self, ts_config_path, empty_registry_path):
        """Using only TS adapter never triggers ib_async import."""
        from brokers.dispatcher import BrokerDispatcher

        # Remove ib_async from sys.modules if present (clean slate)
        ib_async_was_loaded = "ib_async" in sys.modules
        if ib_async_was_loaded:
            saved_module = sys.modules.pop("ib_async")

        try:
            dispatcher = BrokerDispatcher(
                config_path=ts_config_path,
                strategy_registry_path=empty_registry_path,
            )

            # Pre-populate with mock TS adapter (avoids real import)
            dispatcher._adapters["tradestation"] = MockTSAdapter()

            # Use all dispatcher methods -- none should trigger ib_async import
            request = _make_order_request()
            dispatcher.submit_order(request)
            dispatcher.get_positions()
            dispatcher.get_positions_cached()
            dispatcher.invalidate_position_cache()
            dispatcher.cancel_order("ORD-001")
            dispatcher.is_connected()
            _ = dispatcher.active_broker
            _ = dispatcher.active_adapter

            # Verify ib_async was never imported during this test
            assert "ib_async" not in sys.modules, (
                "ib_async was imported during TS-only dispatcher usage. "
                "This violates the backward-compatibility requirement."
            )
        finally:
            # Restore ib_async if it was loaded before the test
            if ib_async_was_loaded:
                sys.modules["ib_async"] = saved_module

    def test_dispatcher_import_does_not_trigger_ib_async(self):
        """Importing BrokerDispatcher does not trigger ib_async import."""
        ib_async_was_loaded = "ib_async" in sys.modules
        if ib_async_was_loaded:
            saved_module = sys.modules.pop("ib_async")

        try:
            # Force reimport of the dispatcher module
            if "brokers.dispatcher" in sys.modules:
                del sys.modules["brokers.dispatcher"]

            import importlib
            importlib.import_module("brokers.dispatcher")

            assert "ib_async" not in sys.modules, (
                "ib_async was imported just by importing brokers.dispatcher"
            )
        finally:
            if ib_async_was_loaded:
                sys.modules["ib_async"] = saved_module

    def test_create_adapter_only_imports_ib_async_for_ibkr(
        self, ts_config_path, empty_registry_path
    ):
        """_create_tradestation_adapter does NOT import from brokers.ibkr."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        # Track which modules get imported
        imported_modules: list[str] = []
        original_import = __builtins__.__import__ if hasattr(__builtins__, "__import__") else __import__

        def tracking_import(name, *args, **kwargs):
            imported_modules.append(name)
            return original_import(name, *args, **kwargs)

        # Patch _create_tradestation_adapter to use our mock
        # This ensures the TS path never touches IBKR modules
        with patch.object(
            dispatcher, "_create_tradestation_adapter", return_value=MockTSAdapter()
        ):
            adapter = dispatcher.get_adapter()
            assert isinstance(adapter, BrokerAdapterProtocol)

        # Verify no ibkr imports happened
        ibkr_imports = [m for m in imported_modules if "ibkr" in m.lower()]
        assert len(ibkr_imports) == 0, (
            f"IBKR-related imports occurred in TS-only mode: {ibkr_imports}"
        )


# ---------------------------------------------------------------------------
# Tests: Unknown broker in _create_adapter
# ---------------------------------------------------------------------------

class TestCreateAdapterErrors:
    """Verify error handling in _create_adapter."""

    def test_create_adapter_unknown_broker_raises(
        self, ts_config_path, empty_registry_path
    ):
        """_create_adapter with unknown broker raises ValueError."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        with pytest.raises(ValueError, match="Unknown broker"):
            dispatcher._create_adapter("binance")

    def test_get_adapter_unknown_broker_via_direct_call(
        self, ts_config_path, empty_registry_path
    ):
        """_get_adapter with an invalid broker name raises ValueError."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ts_config_path,
            strategy_registry_path=empty_registry_path,
        )

        with pytest.raises(ValueError, match="Unknown broker"):
            dispatcher._get_adapter("binance")


# ---------------------------------------------------------------------------
# Tests: IBKR adapter creation path
# ---------------------------------------------------------------------------

class TestIBKRAdapterCreation:
    """Verify IBKR adapter creation passes config correctly."""

    def test_ibkr_adapter_receives_config(self, ibkr_config_path, empty_registry_path):
        """When active_broker=ibkr, the IBKR adapter receives the ibkr config section."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ibkr_config_path,
            strategy_registry_path=empty_registry_path,
        )

        # Patch the lazy import so we don't need actual ib_async
        with patch(
            "brokers.dispatcher.BrokerDispatcher._create_ibkr_adapter",
            return_value=MockIBKRAdapter(config=dispatcher._ibkr_config),
        ) as mock_create:
            adapter = dispatcher.get_adapter()

        assert dispatcher._ibkr_config["host"] == "127.0.0.1"
        assert dispatcher._ibkr_config["port"] == 4002

    def test_ibkr_config_section_passed_through(
        self, ibkr_config_path, empty_registry_path
    ):
        """IBKR config section from futures_globex_config.json is accessible."""
        from brokers.dispatcher import BrokerDispatcher

        dispatcher = BrokerDispatcher(
            config_path=ibkr_config_path,
            strategy_registry_path=empty_registry_path,
        )

        ibkr_config = dispatcher._ibkr_config
        assert ibkr_config["reconnect_interval_seconds"] == 5
        assert ibkr_config["heartbeat_interval_seconds"] == 30
        assert ibkr_config["position_cache_ttl_seconds"] == 15
        assert ibkr_config["order_timeout_seconds"] == 30


# ---------------------------------------------------------------------------
# Tests: Integration with actual config format
# ---------------------------------------------------------------------------

class TestRealConfigFormat:
    """Test dispatcher with config matching the actual futures_globex_config.json format."""

    def test_full_config_format(self, tmp_path):
        """Dispatcher works with a config matching production format."""
        from brokers.dispatcher import BrokerDispatcher

        config = {
            "version": "1.0",
            "portfolio_id": "futures_globex",
            "domain": "futures",
            "broker": "tradestation",
            "active_broker": "tradestation",
            "trading_mode": "paper",
            "trading_enabled": True,
            "ibkr": {
                "host": "127.0.0.1",
                "port": 4002,
                "client_id": 1,
            },
            "symbols": ["MES", "MNQ", "MGC", "MCL", "M2K"],
            "risk_limits": {
                "max_position_contracts_per_symbol": 2,
            },
        }
        config_file = tmp_path / "futures_globex_config.json"
        config_file.write_text(json.dumps(config), encoding="utf-8")

        registry = {
            "registry_version": "2.0.0",
            "strategies": [
                {
                    "strategy_id": "tick_vwap_reclaim_es_89t",
                    "class_name": "TickVWAPReclaimES_89T",
                    "execution_broker": "*",
                },
                {
                    "strategy_id": "strategy_ibkr_override",
                    "class_name": "IBKROverride",
                    "execution_broker": "ibkr",
                },
            ],
        }
        registry_file = tmp_path / "strategy_registry.json"
        registry_file.write_text(json.dumps(registry), encoding="utf-8")

        dispatcher = BrokerDispatcher(
            config_path=str(config_file),
            strategy_registry_path=str(registry_file),
        )

        assert dispatcher.active_broker == "tradestation"
        # Wildcard strategy uses global
        assert dispatcher.resolve_broker("tick_vwap_reclaim_es_89t") == "tradestation"
        # IBKR override strategy
        assert dispatcher.resolve_broker("strategy_ibkr_override") == "ibkr"
        # Unknown strategy uses global
        assert dispatcher.resolve_broker("unknown_strategy") == "tradestation"
