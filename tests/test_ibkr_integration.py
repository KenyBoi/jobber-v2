"""IBKR paper trading integration test suite.

ALL tests are marked @pytest.mark.ibkr_paper and are SKIPPED by default.
They only run when explicitly requested:

    pytest -m ibkr_paper tests/test_ibkr_integration.py

Requirements:
    - IB Gateway Docker running on localhost:4002
    - Paper trading account with futures permissions
    - These tests are NEVER run in CI -- manual execution only

Tests covered:
    1. test_connection              -- connect, verify is_connected, get server time
    2. test_position_query          -- query positions, verify list[dict] format
    3. test_symbol_resolution_all_5 -- resolve MES, MNQ, M2K, MGC, MCL
    4. test_market_order_mes        -- submit 1 MES market buy, verify FILLED
    5. test_limit_order_mes         -- submit far-from-market limit, verify pending, cancel
    6. test_bracket_order           -- place bracket after fill, verify OCA group created
    7. test_cancel_order            -- place + cancel, verify cancellation
    8. test_reconciliation_format   -- verify positions match TradeStation schema
"""

from __future__ import annotations

import time
from typing import Optional

import pytest

# Import conftest_ibkr fixture -- pytest discovers it automatically because
# both files are in the same tests/ directory.
from tests.conftest_ibkr import ibkr_connection  # noqa: F401 (fixture re-export)

from futures_order_models import (
    ExecutionStatus,
    FuturesOrderRequest,
)


# ---------------------------------------------------------------------------
# Helper: build a FuturesOrderRequest for paper testing
# ---------------------------------------------------------------------------

def _make_market_request(
    symbol: str = "MES",
    side: str = "BUY",
    contracts: int = 1,
) -> FuturesOrderRequest:
    """Build a MARKET FuturesOrderRequest for the given symbol.

    Uses localSymbol format expected by the order adapter (e.g. "MESH26")
    for the ``symbol`` field and normalized form (e.g. "MES") for
    ``normalized_symbol``.  Because this is a paper test connecting to a
    real gateway, the symbol mapper will resolve the actual front-month
    contract, so both fields can carry the same normalized form -- the
    adapter resolves the trading symbol internally.

    Args:
        symbol: Normalized symbol (e.g. "MES", "MNQ").
        side: "BUY" or "SELL".
        contracts: Number of contracts (max 5 per HARD_ORDER_SIZE_CAP).

    Returns:
        Immutable FuturesOrderRequest ready for submit_order().
    """
    return FuturesOrderRequest(
        symbol=symbol,
        side=side,
        contracts=contracts,
        order_type="MARKET",
        limit_price=None,
        reduce_only=False,
        normalized_symbol=symbol,
        timestamp=time.time(),
    )


def _make_limit_request(
    symbol: str = "MES",
    side: str = "BUY",
    contracts: int = 1,
    limit_price: float = 1.00,  # Far-from-market price; will not fill
) -> FuturesOrderRequest:
    """Build a LIMIT FuturesOrderRequest far from the current market.

    The default limit_price of $1.00 ensures the order will never fill
    during paper testing, leaving it pending so we can verify pending
    state and then cancel it.

    Args:
        symbol: Normalized symbol.
        side: "BUY" or "SELL".
        contracts: Number of contracts.
        limit_price: Limit price (far from market to stay pending).

    Returns:
        Immutable FuturesOrderRequest ready for submit_order().
    """
    return FuturesOrderRequest(
        symbol=symbol,
        side=side,
        contracts=contracts,
        order_type="LIMIT",
        limit_price=limit_price,
        reduce_only=False,
        normalized_symbol=symbol,
        timestamp=time.time(),
    )


# ---------------------------------------------------------------------------
# Test 1: Connection health check
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_connection(ibkr_connection) -> None:
    """Verify that the IB Gateway paper connection is active.

    Checks:
    - is_connected property returns True
    - Server time request completes without error (non-None result)

    The ``ibkr_connection`` session fixture handles skip if gateway is down.
    """
    assert ibkr_connection.is_connected, (
        "IBKRConnectionManager.is_connected should be True after start()"
    )

    # Request current server time via the async bridge; must not raise
    # and must return a truthy timestamp value.
    server_time = ibkr_connection.run_async(
        ibkr_connection.ib.reqCurrentTimeAsync(),
        timeout=10,
    )
    assert server_time is not None, (
        "reqCurrentTimeAsync() returned None -- IB Gateway may be unhealthy"
    )


# ---------------------------------------------------------------------------
# Test 2: Position query
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_position_query(ibkr_connection) -> None:
    """Query positions and verify the list[dict] format is correct.

    Positions may be empty (no open trades on paper account) or populated.
    Either way, every returned item must conform to the BrokerAdapterProtocol
    position schema:
        {
            "symbol": str,           # e.g. "MESH26"
            "quantity": int,         # signed (positive=long, negative=short)
            "average_price": float,  # average entry price
            "long_short": str,       # "Long" or "Short"
        }
    """
    from brokers.ibkr.position_provider import IBKRPositionProvider

    provider = IBKRPositionProvider(ibkr_connection, cache_ttl=15.0)
    positions = provider.get_positions()

    assert isinstance(positions, list), (
        f"get_positions() must return list, got {type(positions).__name__}"
    )

    for pos in positions:
        assert isinstance(pos, dict), (
            f"Each position must be a dict, got {type(pos).__name__}"
        )
        # Verify required schema keys
        for key in ("symbol", "quantity", "average_price", "long_short"):
            assert key in pos, (
                f"Position dict missing required key '{key}': {pos}"
            )

        # Type checks
        assert isinstance(pos["symbol"], str) and pos["symbol"], (
            f"Position 'symbol' must be a non-empty string: {pos}"
        )
        assert isinstance(pos["quantity"], int), (
            f"Position 'quantity' must be int, got {type(pos['quantity']).__name__}"
        )
        assert pos["quantity"] != 0, (
            "Position with quantity=0 should have been filtered out by provider"
        )
        assert isinstance(pos["average_price"], float), (
            f"Position 'average_price' must be float: {pos}"
        )
        assert pos["long_short"] in ("Long", "Short"), (
            f"Position 'long_short' must be 'Long' or 'Short': {pos}"
        )


# ---------------------------------------------------------------------------
# Test 3: Symbol resolution for all 5 micro-futures
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_symbol_resolution_all_5(ibkr_connection) -> None:
    """Resolve all 5 supported micro-futures symbols to front-month contracts.

    Verifies that IBKRSymbolMapper can resolve every symbol in EXCHANGE_MAP
    to a qualified ib_async.Future with a non-zero conId.  This validates
    both market data permissions and IBKR contract availability.

    Symbols: MES (CME), MNQ (CME), M2K (CME), MGC (COMEX), MCL (NYMEX)
    """
    from brokers.ibkr.symbol_mapper import IBKRSymbolMapper

    mapper = IBKRSymbolMapper(ibkr_connection, cache_ttl=3600.0)
    symbols = ["MES", "MNQ", "M2K", "MGC", "MCL"]

    for sym in symbols:
        contract = mapper.resolve(sym)

        assert contract is not None, (
            f"resolve('{sym}') returned None -- symbol not found on IBKR"
        )

        # A qualified contract must have a non-zero conId
        con_id = getattr(contract, "conId", None)
        assert con_id is not None and con_id != 0, (
            f"Resolved contract for {sym} has invalid conId={con_id}. "
            "Contract may not be fully qualified."
        )

        # Must have a localSymbol (e.g. "MESH26")
        local_symbol = getattr(contract, "localSymbol", None)
        assert local_symbol, (
            f"Resolved contract for {sym} has empty localSymbol. "
            "Contract qualification may have failed."
        )

        # The localSymbol should start with the base symbol
        assert local_symbol.startswith(sym), (
            f"Expected localSymbol to start with '{sym}', got '{local_symbol}'"
        )


# ---------------------------------------------------------------------------
# Test 4: Market order for MES (1 contract, BUY)
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_market_order_mes(ibkr_connection) -> None:
    """Submit 1 MES market BUY and verify it reaches FILLED status.

    This is the core order-placement test.  A market order at paper prices
    should fill immediately.  We verify:
    - Result status is FILLED
    - order_id is assigned (non-None, non-empty)
    - filled_contracts == requested contracts (1)
    - average_fill_price is a positive float

    WARNING: This submits a REAL order to the paper account.
    The position will be open until manually closed or until a
    bracket/exit order is placed.
    """
    from brokers.ibkr.order_adapter import IBKROrderAdapter

    config = {
        "host": "127.0.0.1",
        "port": 4002,
        "client_id": 99,
        "order_timeout_seconds": 30,
        "position_cache_ttl_seconds": 15,
        "contract_cache_ttl_seconds": 3600,
    }
    adapter = IBKROrderAdapter(config)

    request = _make_market_request(symbol="MES", side="BUY", contracts=1)
    result = adapter.submit_order(request)

    assert result.status == ExecutionStatus.FILLED, (
        f"Expected FILLED, got {result.status.value}. "
        f"failure_reason={result.failure_reason}, "
        f"failure_detail={result.failure_detail}"
    )
    assert result.order_id is not None and result.order_id != "", (
        "FILLED result must have a non-empty order_id"
    )
    assert result.filled_contracts == 1, (
        f"Expected filled_contracts=1, got {result.filled_contracts}"
    )
    assert result.average_fill_price is not None and result.average_fill_price > 0, (
        f"Expected positive average_fill_price, got {result.average_fill_price}"
    )


# ---------------------------------------------------------------------------
# Test 5: Limit order far from market (stays pending, then cancel)
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_limit_order_mes(ibkr_connection) -> None:
    """Submit a far-from-market LIMIT order and verify it stays pending.

    Strategy: submit a BUY LIMIT at $1.00 (far below any real MES price).
    The order should be ACCEPTED (submitted to broker, not yet filled).
    We then cancel it and verify cancellation.

    Note on status: IBKR limit orders that are accepted but not yet filled
    return ExecutionStatus.ACCEPTED or SUBMITTED from the adapter's
    _parse_trade_result().  The test verifies the order is NOT immediately
    FILLED (since $1 is far from market) and NOT rejected/failed.
    """
    from brokers.ibkr.order_adapter import IBKROrderAdapter

    config = {
        "host": "127.0.0.1",
        "port": 4002,
        "client_id": 99,
        "order_timeout_seconds": 10,  # Short timeout -- order won't fill
        "position_cache_ttl_seconds": 15,
        "contract_cache_ttl_seconds": 3600,
    }
    adapter = IBKROrderAdapter(config)

    # Submit limit order at far-from-market price ($1.00)
    request = _make_limit_request(
        symbol="MES",
        side="BUY",
        contracts=1,
        limit_price=1.00,
    )
    result = adapter.submit_order(request)

    # The order should NOT have been rejected or failed at submission
    assert result.status not in (ExecutionStatus.REJECTED, ExecutionStatus.FAILED), (
        f"Limit order was unexpectedly rejected/failed: "
        f"status={result.status.value}, "
        f"reason={result.failure_reason}, "
        f"detail={result.failure_detail}"
    )

    # Order should not have filled (price is $1 -- far below market)
    assert result.status != ExecutionStatus.FILLED, (
        "Limit order at $1.00 should NOT have filled at market prices"
    )

    # If the order has an ID (was submitted), attempt cancellation
    if result.order_id:
        cancelled = adapter.cancel_order(result.order_id)
        assert cancelled, (
            f"cancel_order({result.order_id!r}) returned False -- "
            "order may have already been cancelled by gateway timeout"
        )


# ---------------------------------------------------------------------------
# Test 6: Bracket order (OCA group after entry fill)
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_bracket_order(ibkr_connection) -> None:
    """Place a bracket order after an entry fill and verify OCA group created.

    Steps:
    1. Submit a 1-contract MES market BUY (entry fill)
    2. Extract fill price from result
    3. Call IBKRBracketManager.place_bracket() with TP/SL ticks
    4. Verify place_bracket() returns True (OCA orders accepted by broker)

    The OCA group name follows the pattern "AT6_OCA_{hex}" -- we do not
    verify the specific group name, only that placement succeeded.
    """
    from brokers.ibkr.order_adapter import IBKROrderAdapter
    from brokers.ibkr.bracket_manager import IBKRBracketManager
    from brokers.ibkr.symbol_mapper import IBKRSymbolMapper

    config = {
        "host": "127.0.0.1",
        "port": 4002,
        "client_id": 99,
        "order_timeout_seconds": 30,
        "position_cache_ttl_seconds": 15,
        "contract_cache_ttl_seconds": 3600,
    }
    adapter = IBKROrderAdapter(config)

    # Step 1: Entry fill
    entry_request = _make_market_request(symbol="MES", side="BUY", contracts=1)
    entry_result = adapter.submit_order(entry_request)

    assert entry_result.status == ExecutionStatus.FILLED, (
        f"Entry order must FILL before bracket can be placed. "
        f"Got status={entry_result.status.value}, "
        f"detail={entry_result.failure_detail}"
    )

    fill_price: float = entry_result.average_fill_price  # type: ignore[assignment]
    assert fill_price is not None and fill_price > 0, (
        f"fill_price must be positive after FILLED entry, got {fill_price}"
    )

    # Step 2: Build bracket manager using shared connection
    mapper = IBKRSymbolMapper(ibkr_connection, cache_ttl=3600.0)
    bracket_mgr = IBKRBracketManager(ibkr_connection, mapper)

    # Step 3: Place bracket -- TP 4 ticks, SL 8 ticks
    # MES tick size = $0.25, so TP = fill+$1.00, SL = fill-$2.00
    success = bracket_mgr.place_bracket(
        symbol="MES",
        side="BUY",
        fill_price=fill_price,
        contracts=1,
        sl_ticks=8,
        tp_ticks=4,
    )

    assert success, (
        "IBKRBracketManager.place_bracket() returned False -- "
        "OCA orders may have been rejected by the broker. "
        "Check IB Gateway logs for rejection reason."
    )


# ---------------------------------------------------------------------------
# Test 7: Cancel order (place then cancel)
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_cancel_order(ibkr_connection) -> None:
    """Place a far-from-market limit order then cancel it.

    Verifies that:
    - The order is submitted to IBKR (order_id assigned)
    - cancel_order() returns True, confirming the cancel was accepted

    Uses a SELL LIMIT at a very high price ($99999) so it cannot fill.
    """
    from brokers.ibkr.order_adapter import IBKROrderAdapter

    config = {
        "host": "127.0.0.1",
        "port": 4002,
        "client_id": 99,
        "order_timeout_seconds": 10,
        "position_cache_ttl_seconds": 15,
        "contract_cache_ttl_seconds": 3600,
    }
    adapter = IBKROrderAdapter(config)

    # Place a SELL LIMIT at $99999 -- will never fill
    request = _make_limit_request(
        symbol="MES",
        side="SELL",
        contracts=1,
        limit_price=99999.00,
    )
    result = adapter.submit_order(request)

    # Verify the order was not immediately rejected
    assert result.status not in (ExecutionStatus.REJECTED, ExecutionStatus.FAILED), (
        f"Limit order unexpectedly rejected: "
        f"status={result.status.value}, "
        f"reason={result.failure_reason}, "
        f"detail={result.failure_detail}"
    )

    # An order that was accepted must have an order_id
    order_id: Optional[str] = result.order_id
    assert order_id is not None and order_id != "", (
        "Submitted order must have a non-empty order_id for cancellation"
    )

    # Cancel the pending order
    cancelled = adapter.cancel_order(order_id)
    assert cancelled, (
        f"cancel_order({order_id!r}) returned False. "
        "Order may have already expired or been cancelled by gateway."
    )


# ---------------------------------------------------------------------------
# Test 8: Reconciliation format -- matches TradeStation schema
# ---------------------------------------------------------------------------

@pytest.mark.ibkr_paper
def test_reconciliation_format(ibkr_connection) -> None:
    """Verify position format matches the TradeStation reconciliation schema.

    The IBKRPositionProvider must return positions in the exact same format
    as TradeStationOrderAdapter.get_positions() so that gates, the
    accumulation watchdog, and reconciliation auditor work with either
    broker without conditional logic.

    Expected schema (per BrokerAdapterProtocol and position_provider.py):
        {
            "symbol": str,           # e.g. "MESH26" (localSymbol from IBKR)
            "quantity": int,         # signed (positive=long, negative=short)
            "average_price": float,  # average entry price (from avgCost)
            "long_short": str,       # "Long" or "Short"
        }

    The TradeStation schema uses the same 4 fields.  This test verifies:
    - All 4 required keys are present in each position dict
    - quantity is signed int (not float, not string)
    - long_short is exactly "Long" or "Short" (capital L/S, no plural)
    - average_price is a float (can be 0.0 for flat positions, but those
      are excluded by the provider)
    - symbol is a non-empty string
    """
    from brokers.ibkr.position_provider import IBKRPositionProvider

    provider = IBKRPositionProvider(ibkr_connection, cache_ttl=15.0)
    positions = provider.get_positions()

    assert isinstance(positions, list), (
        f"get_positions() must return list[dict], got {type(positions).__name__}"
    )

    # Schema enforcement for every position returned
    required_schema: dict[str, type] = {
        "symbol": str,
        "quantity": int,
        "average_price": float,
        "long_short": str,
    }

    for i, pos in enumerate(positions):
        assert isinstance(pos, dict), (
            f"Position[{i}] must be dict, got {type(pos).__name__}"
        )

        for field, expected_type in required_schema.items():
            assert field in pos, (
                f"Position[{i}] missing required field '{field}'. "
                f"Full position: {pos}"
            )
            assert isinstance(pos[field], expected_type), (
                f"Position[{i}]['{field}'] must be {expected_type.__name__}, "
                f"got {type(pos[field]).__name__}: {pos[field]!r}"
            )

        # Semantic checks (beyond type correctness)
        assert pos["symbol"] != "", (
            f"Position[{i}]['symbol'] must be non-empty string"
        )
        assert pos["quantity"] != 0, (
            f"Position[{i}]['quantity'] == 0 -- provider should filter flat positions"
        )
        assert pos["long_short"] in ("Long", "Short"), (
            f"Position[{i}]['long_short'] must be 'Long' or 'Short', "
            f"got {pos['long_short']!r}"
        )

        # Verify sign consistency: positive qty == Long, negative qty == Short
        if pos["quantity"] > 0:
            assert pos["long_short"] == "Long", (
                f"Position[{i}]: quantity={pos['quantity']} (positive) but "
                f"long_short={pos['long_short']!r} -- expected 'Long'"
            )
        else:
            assert pos["long_short"] == "Short", (
                f"Position[{i}]: quantity={pos['quantity']} (negative) but "
                f"long_short={pos['long_short']!r} -- expected 'Short'"
            )
