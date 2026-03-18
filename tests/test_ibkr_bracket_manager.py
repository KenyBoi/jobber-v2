"""Tests for IBKRBracketManager -- OCA bracket order placement.

Tests cover:
  - BUY entry: TP above fill, SL below fill
  - SELL entry: TP below fill, SL above fill
  - OCA group name uniqueness per call
  - OCA group format: AT6_OCA_{12 hex chars}
  - transmit=False on TP order, transmit=True on SL order
  - manualOrderIndicator="1" set on both orders
  - tif="GTC" set on both orders
  - ocaType=1 on both orders
  - Failure returns False with ERROR log
  - Trailing stop variant (BUY and SELL)
  - All 5 supported symbols: MES, MNQ, M2K, MGC, MCL
  - Invalid side rejection
  - Symbol resolution failure
  - Unknown tick size rejection
  - Zero tick size rejection
  - _get_tick_size fallback correctness

All tests use mocks -- no live broker connection or ib_async install required.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Mock ib_async before importing bracket_manager, since ib_async is not
# installed in the development/test environment (only on VPS).
# ---------------------------------------------------------------------------

_mock_ib_async = MagicMock()

# Track orders created through mock constructors
_created_orders: List[MagicMock] = []


def _make_order_factory(order_type: str):
    """Create a factory function for mock ib_async order constructors.

    Returns a class that stores constructor args and allows attribute assignment,
    so the bracket manager can set ocaGroup, ocaType, manualOrderIndicator, etc.
    """

    class _MockOrder:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._order_type = order_type
            self._init_args = args
            self._init_kwargs = kwargs
            _created_orders.append(self)

    return _MockOrder


_MockLimitOrder = _make_order_factory("LIMIT")
_MockStopOrder = _make_order_factory("STOP")
_MockGenericOrder = _make_order_factory("GENERIC")

_mock_ib_async.LimitOrder = _MockLimitOrder
_mock_ib_async.StopOrder = _MockStopOrder
_mock_ib_async.Order = _MockGenericOrder

sys.modules["ib_async"] = _mock_ib_async

from brokers.ibkr.bracket_manager import (
    IBKRBracketManager,
    _get_tick_size,
    _TICK_SIZES,
)


# Patchable module path for _get_tick_size
_TICK_SIZE_PATCH = "brokers.ibkr.bracket_manager._get_tick_size"
_UUID4_PATCH = "brokers.ibkr.bracket_manager.uuid4"


def _make_mock_uuid(hex_str: str = "abcdef123456789012345678") -> MagicMock:
    """Create a mock uuid4 that returns an object with a real .hex string.

    The bracket manager does ``uuid4().hex[:12]``, so .hex must be a real
    string (not a MagicMock), otherwise slicing returns a MagicMock.
    """
    uuid_instance = SimpleNamespace(hex=hex_str)
    mock_uuid = MagicMock(return_value=uuid_instance)
    return mock_uuid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clear_order_tracker():
    """Clear the global order tracker and restore the ib_async mock before each test.

    Multiple test files set sys.modules["ib_async"] at module-level collection
    time.  Since pytest collects ALL files before running ANY tests, the last
    file collected (alphabetically) wins — overwriting our custom factories.
    Re-installing here guarantees that bracket_manager's ``import ib_async``
    resolves to OUR mock with the order-tracking constructors.
    """
    _created_orders.clear()
    sys.modules["ib_async"] = _mock_ib_async
    yield
    _created_orders.clear()


@pytest.fixture
def mock_conn():
    """Create a mock IBKRConnectionManager."""
    conn = MagicMock()
    conn.is_connected = True
    conn.ib = MagicMock()
    # Default: run_async returns Trade-like objects with order.orderId
    conn.run_async.side_effect = [
        SimpleNamespace(order=SimpleNamespace(orderId=1001)),
        SimpleNamespace(order=SimpleNamespace(orderId=1002)),
    ]
    return conn


@pytest.fixture
def mock_mapper():
    """Create a mock IBKRSymbolMapper."""
    mapper = MagicMock()
    mapper.resolve.return_value = SimpleNamespace(
        localSymbol="MESH26", conId=12345, exchange="CME"
    )
    return mapper


@pytest.fixture
def manager(mock_conn, mock_mapper):
    """Create an IBKRBracketManager with mock dependencies."""
    return IBKRBracketManager(mock_conn, mock_mapper)


def _reset_run_async(mock_conn):
    """Reset run_async for a fresh pair of TP/SL calls."""
    mock_conn.run_async.reset_mock()
    mock_conn.run_async.side_effect = [
        SimpleNamespace(order=SimpleNamespace(orderId=1001)),
        SimpleNamespace(order=SimpleNamespace(orderId=1002)),
    ]


# ===========================================================================
# BUY entry: TP above fill, SL below fill
# ===========================================================================


class TestBuyEntryPriceCalculation:
    """BUY entry bracket: TP should be above fill_price, SL below."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_mes_buy_tp_above_sl_below(self, mock_uuid, mock_tick, manager, mock_conn):
        """MES BUY: TP = 5000 + 8*0.25 = 5002.0, SL = 5000 - 4*0.25 = 4999.0."""
        result = manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=2, sl_ticks=4, tp_ticks=8,
        )

        assert result is True
        assert len(_created_orders) == 2

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # LimitOrder("SELL", 2, 5002.0)
        assert tp_order._order_type == "LIMIT"
        assert tp_order._init_args == ("SELL", 2, 5002.0)

        # StopOrder("SELL", 2, 4999.0)
        assert sl_order._order_type == "STOP"
        assert sl_order._init_args == ("SELL", 2, 4999.0)


# ===========================================================================
# SELL entry: TP below fill, SL above fill
# ===========================================================================


class TestSellEntryPriceCalculation:
    """SELL entry bracket: TP should be below fill_price, SL above."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_mnq_sell_tp_below_sl_above(self, mock_uuid, mock_tick, manager, mock_conn):
        """MNQ SELL: TP = 18000 - 12*0.25 = 17997.0, SL = 18000 + 6*0.25 = 18001.5."""
        result = manager.place_bracket(
            symbol="MNQ", side="SELL", fill_price=18000.0,
            contracts=1, sl_ticks=6, tp_ticks=12,
        )

        assert result is True
        assert len(_created_orders) == 2

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # LimitOrder("BUY", 1, 17997.0) -- exit short
        assert tp_order._order_type == "LIMIT"
        assert tp_order._init_args == ("BUY", 1, 17997.0)

        # StopOrder("BUY", 1, 18001.5) -- protect above
        assert sl_order._order_type == "STOP"
        assert sl_order._init_args == ("BUY", 1, 18001.5)


# ===========================================================================
# OCA group name
# ===========================================================================


class TestOcaGroup:
    """Tests for OCA group name format and uniqueness."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_oca_group_format(self, mock_tick, manager, mock_conn):
        """OCA group = AT6_OCA_ + first 12 hex chars of uuid4."""
        fixed_uuid = SimpleNamespace(hex="112233445566aabbccdd")
        with patch(_UUID4_PATCH, return_value=fixed_uuid):
            result = manager.place_bracket(
                symbol="MES", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is True
        assert len(_created_orders) == 2
        assert _created_orders[0].ocaGroup == "AT6_OCA_112233445566"
        assert _created_orders[1].ocaGroup == "AT6_OCA_112233445566"

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_oca_group_unique_per_call(self, mock_tick, manager, mock_conn):
        """Two place_bracket() calls must produce different OCA group names."""
        result1 = manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )
        group1 = _created_orders[0].ocaGroup

        _reset_run_async(mock_conn)
        _created_orders.clear()

        result2 = manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5010.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )
        group2 = _created_orders[0].ocaGroup

        assert result1 is True
        assert result2 is True
        assert group1 != group2, "OCA groups must be unique across calls"

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_oca_group_same_within_bracket(self, mock_uuid, mock_tick, manager, mock_conn):
        """TP and SL orders within one bracket share the same OCA group."""
        manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )

        assert _created_orders[0].ocaGroup == _created_orders[1].ocaGroup


# ===========================================================================
# transmit flag ordering
# ===========================================================================


class TestTransmitFlagOrdering:
    """TP: transmit=False, SL: transmit=True for atomic submission."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_tp_transmit_false_sl_transmit_true(self, mock_uuid, mock_tick, manager, mock_conn):
        """TP order: transmit=False; SL order: transmit=True."""
        manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        assert tp_order.transmit is False
        assert sl_order.transmit is True


# ===========================================================================
# manualOrderIndicator on both orders
# ===========================================================================


class TestManualOrderIndicator:
    """Both orders must have manualOrderIndicator='1' (IBKR compliance)."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_manual_order_indicator_set_on_both(self, mock_uuid, mock_tick, manager, mock_conn):
        """manualOrderIndicator='1' on both TP and SL orders."""
        manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )

        assert len(_created_orders) == 2, "Expected 2 orders (TP + SL)"
        for order in _created_orders:
            assert order.manualOrderIndicator == "1", (
                "manualOrderIndicator must be '1' for IBKR US Futures compliance"
            )


# ===========================================================================
# tif="GTC" on both orders
# ===========================================================================


class TestTifGtc:
    """Both orders must have tif='GTC'."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_tif_gtc_on_both(self, mock_uuid, mock_tick, manager, mock_conn):
        """tif='GTC' on both TP and SL orders."""
        manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )

        assert len(_created_orders) == 2, "Expected 2 orders (TP + SL)"
        for order in _created_orders:
            assert order.tif == "GTC"


# ===========================================================================
# ocaType=1 on both orders
# ===========================================================================


class TestOcaType:
    """Both orders must have ocaType=1 (cancel all remaining on fill)."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_oca_type_one_on_both(self, mock_uuid, mock_tick, manager, mock_conn):
        """ocaType=1 on both TP and SL orders."""
        manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )

        assert len(_created_orders) == 2, "Expected 2 orders (TP + SL)"
        for order in _created_orders:
            assert order.ocaType == 1


# ===========================================================================
# Failure returns False with ERROR log
# ===========================================================================


class TestFailurePaths:
    """Error handling: all failures return False and log ERROR."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_connection_error_returns_false(self, mock_tick, manager, mock_conn, caplog):
        """ConnectionError during order placement returns False."""
        mock_conn.run_async.side_effect = ConnectionError("IB connection lost")

        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="MES", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "connection lost" in caplog.text

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_timeout_error_returns_false(self, mock_tick, manager, mock_conn, caplog):
        """TimeoutError during order placement returns False."""
        mock_conn.run_async.side_effect = TimeoutError("30s exceeded")

        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="MES", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "timed out" in caplog.text

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_runtime_error_returns_false(self, mock_tick, manager, mock_conn, caplog):
        """RuntimeError during order placement returns False."""
        mock_conn.run_async.side_effect = RuntimeError("Event loop not running")

        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="MES", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "runtime error" in caplog.text

    @patch(_TICK_SIZE_PATCH, return_value=None)
    def test_unknown_tick_size_returns_false(self, mock_tick, manager, caplog):
        """Unknown symbol (tick_size=None) returns False immediately."""
        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="UNKNOWN", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "tick size" in caplog.text.lower()

    @patch(_TICK_SIZE_PATCH, return_value=0.0)
    def test_zero_tick_size_returns_false(self, mock_tick, manager, caplog):
        """Zero tick size (fail-closed) returns False."""
        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="UNKNOWN", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_invalid_side_returns_false(self, mock_tick, manager, caplog):
        """Invalid side (not BUY/SELL) returns False."""
        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="MES", side="HOLD", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "Invalid side" in caplog.text

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_symbol_resolution_failure_returns_false(self, mock_tick, manager, mock_mapper, caplog):
        """Symbol mapper failure returns False with ERROR log."""
        mock_mapper.resolve.side_effect = ValueError("Unknown symbol")

        with caplog.at_level("ERROR", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="INVALID", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is False
        assert "resolve contract" in caplog.text.lower()


# ===========================================================================
# Trailing stop variant
# ===========================================================================


class TestTrailingStop:
    """When trailing_sl_ticks > 0, SL should be a TRAIL order."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_trailing_stop_buy_entry(self, mock_uuid, mock_tick, manager, mock_conn):
        """BUY trailing stop: TRAIL order with auxPrice = ticks * tick_size."""
        result = manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
            trailing_sl_ticks=6,  # 6 * 0.25 = 1.50
        )

        assert result is True
        assert len(_created_orders) == 2

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # TP is still a LimitOrder
        assert tp_order._order_type == "LIMIT"

        # SL is a Generic Order (TRAIL type)
        assert sl_order._order_type == "GENERIC"
        assert sl_order.orderType == "TRAIL"
        assert sl_order.auxPrice == 1.5
        assert sl_order.action == "SELL"
        assert sl_order.totalQuantity == 1
        assert sl_order.trailingPercent == 0

        # Compliance fields still set
        assert sl_order.transmit is True
        assert tp_order.transmit is False
        assert sl_order.manualOrderIndicator == "1"
        assert sl_order.tif == "GTC"
        assert sl_order.ocaType == 1
        assert tp_order.ocaGroup == sl_order.ocaGroup

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_trailing_stop_sell_entry(self, mock_uuid, mock_tick, manager, mock_conn):
        """SELL trailing stop: exit action=BUY, trail amount correct."""
        result = manager.place_bracket(
            symbol="MNQ", side="SELL", fill_price=18000.0,
            contracts=1, sl_ticks=4, tp_ticks=12,
            trailing_sl_ticks=8,  # 8 * 0.25 = 2.00
        )

        assert result is True
        sl_order = _created_orders[1]

        assert sl_order.action == "BUY"  # Exit a short with BUY
        assert sl_order.orderType == "TRAIL"
        assert sl_order.auxPrice == 2.0


# ===========================================================================
# Symbol-specific tick sizes
# ===========================================================================


class TestSymbolTickSizes:
    """Verify correct price calculation for all 5 supported symbols."""

    @patch(_TICK_SIZE_PATCH, return_value=0.10)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_mgc_tick_010(self, mock_uuid, mock_tick, manager, mock_conn):
        """MGC tick=0.10: BUY at 2000, tp=10, sl=5."""
        manager.place_bracket(
            symbol="MGC", side="BUY", fill_price=2000.0,
            contracts=1, sl_ticks=5, tp_ticks=10,
        )

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # TP = 2000 + 10*0.10 = 2001.0
        assert tp_order._init_args == ("SELL", 1, 2001.0)
        # SL = 2000 - 5*0.10 = 1999.5
        assert sl_order._init_args == ("SELL", 1, 1999.5)

    @patch(_TICK_SIZE_PATCH, return_value=0.01)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_mcl_tick_001(self, mock_uuid, mock_tick, manager, mock_conn):
        """MCL tick=0.01: SELL at 75.50, tp=20, sl=10."""
        manager.place_bracket(
            symbol="MCL", side="SELL", fill_price=75.50,
            contracts=3, sl_ticks=10, tp_ticks=20,
        )

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # TP = 75.50 - 20*0.01 = 75.30
        assert tp_order._init_args == ("BUY", 3, 75.3)
        # SL = 75.50 + 10*0.01 = 75.60
        assert sl_order._init_args == ("BUY", 3, 75.6)

    @patch(_TICK_SIZE_PATCH, return_value=0.10)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_m2k_tick_010(self, mock_uuid, mock_tick, manager, mock_conn):
        """M2K tick=0.10: BUY at 2100, tp=10, sl=8."""
        manager.place_bracket(
            symbol="M2K", side="BUY", fill_price=2100.0,
            contracts=2, sl_ticks=8, tp_ticks=10,
        )

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # TP = 2100 + 10*0.10 = 2101.0
        assert tp_order._init_args == ("SELL", 2, 2101.0)
        # SL = 2100 - 8*0.10 = 2099.2
        assert sl_order._init_args == ("SELL", 2, 2099.2)

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    @patch(_UUID4_PATCH, new_callable=lambda: lambda: _make_mock_uuid())
    def test_mnq_tick_025(self, mock_uuid, mock_tick, manager, mock_conn):
        """MNQ tick=0.25: BUY at 18500, tp=16, sl=8."""
        manager.place_bracket(
            symbol="MNQ", side="BUY", fill_price=18500.0,
            contracts=1, sl_ticks=8, tp_ticks=16,
        )

        tp_order = _created_orders[0]
        sl_order = _created_orders[1]

        # TP = 18500 + 16*0.25 = 18504.0
        assert tp_order._init_args == ("SELL", 1, 18504.0)
        # SL = 18500 - 8*0.25 = 18498.0
        assert sl_order._init_args == ("SELL", 1, 18498.0)


# ===========================================================================
# Logging on success
# ===========================================================================


class TestSuccessLogging:
    """Successful bracket placement should log INFO with key details."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_success_logs_info(self, mock_tick, manager, mock_conn, caplog):
        """INFO log contains symbol, OCA, and Bracket placed."""
        with caplog.at_level("INFO", logger="IBKRBracketManager"):
            result = manager.place_bracket(
                symbol="MES", side="BUY", fill_price=5000.0,
                contracts=1, sl_ticks=4, tp_ticks=8,
            )

        assert result is True
        assert "[OCA]" in caplog.text
        assert "Bracket placed" in caplog.text
        assert "MES" in caplog.text


# ===========================================================================
# Symbol mapper and run_async interactions
# ===========================================================================


class TestInteractions:
    """Verify correct interaction with dependencies."""

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_symbol_mapper_called_with_correct_symbol(self, mock_tick, manager, mock_mapper, mock_conn):
        """symbol_mapper.resolve() should be called with the normalized symbol."""
        manager.place_bracket(
            symbol="MNQ", side="BUY", fill_price=18000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )
        mock_mapper.resolve.assert_called_once_with("MNQ")

    @patch(_TICK_SIZE_PATCH, return_value=0.25)
    def test_run_async_called_twice(self, mock_tick, manager, mock_conn):
        """run_async should be called exactly twice: once for TP, once for SL."""
        result = manager.place_bracket(
            symbol="MES", side="BUY", fill_price=5000.0,
            contracts=1, sl_ticks=4, tp_ticks=8,
        )
        assert result is True
        assert mock_conn.run_async.call_count == 2


# ===========================================================================
# _get_tick_size fallback
# ===========================================================================


class TestGetTickSizeFallback:
    """Tests for the _get_tick_size helper function and _TICK_SIZES dict."""

    def test_fallback_tick_sizes_mes(self):
        assert _TICK_SIZES["MES"] == 0.25

    def test_fallback_tick_sizes_mnq(self):
        assert _TICK_SIZES["MNQ"] == 0.25

    def test_fallback_tick_sizes_m2k(self):
        assert _TICK_SIZES["M2K"] == 0.10

    def test_fallback_tick_sizes_mgc(self):
        assert _TICK_SIZES["MGC"] == 0.10

    def test_fallback_tick_sizes_mcl(self):
        assert _TICK_SIZES["MCL"] == 0.01

    def test_get_tick_size_returns_value_for_known_symbol(self):
        """_get_tick_size should return a positive value for known symbols."""
        result = _get_tick_size("MES")
        assert result is not None
        assert result > 0

    def test_get_tick_size_returns_none_for_unknown_symbol(self):
        """_get_tick_size should return None for unknown symbols."""
        result = _get_tick_size("TOTALLY_UNKNOWN_SYMBOL")
        assert result is None

    def test_all_five_symbols_have_tick_sizes(self):
        """All 5 supported micro-futures symbols should have tick sizes."""
        expected_symbols = ["MES", "MNQ", "M2K", "MGC", "MCL"]
        for symbol in expected_symbols:
            assert symbol in _TICK_SIZES, f"Missing tick size for {symbol}"
            assert _TICK_SIZES[symbol] > 0, f"Invalid tick size for {symbol}"
