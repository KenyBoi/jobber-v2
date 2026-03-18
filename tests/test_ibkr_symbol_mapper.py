"""Tests for IBKRSymbolMapper -- symbol resolution and caching.

Tests cover:
- All 5 symbols map to correct exchanges
- Cache prevents duplicate API calls within TTL
- Expired cache triggers fresh lookup
- Unknown symbol raises SymbolMappingError
- No contracts returned raises SymbolMappingError
- resolve() returns Future (not ContFuture)
- resolve_continuous() returns ContFuture

All tests mock ib_async -- no live IB Gateway required.
"""

from __future__ import annotations

import sys
import time
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Mock ib_async before importing symbol_mapper, since ib_async may not
# be installed in the test environment.
# ---------------------------------------------------------------------------

_mock_ib_async = MagicMock()


class _MockFuture:
    """Mimics ib_async.Future with constructor kwargs stored as attributes."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)
        # Default attributes that IBKR would populate after qualification
        self.conId = kwargs.get("conId", 0)
        self.localSymbol = kwargs.get("localSymbol", "")


class _MockContFuture:
    """Mimics ib_async.ContFuture with constructor kwargs stored as attributes."""

    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


# Wire mock classes into the fake ib_async module
_mock_ib_async.Future = _MockFuture
_mock_ib_async.ContFuture = _MockContFuture

sys.modules["ib_async"] = _mock_ib_async

from brokers.ibkr.symbol_mapper import (
    CONTRACT_CACHE_TTL,
    EXCHANGE_MAP,
    IBKRSymbolMapper,
    SymbolMappingError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_ib_async_mock():
    """Ensure sys.modules['ib_async'] points to THIS file's mock before each test.

    Multiple IBKR test files set sys.modules['ib_async'] at module level or
    via autouse fixtures.  Restoring here prevents cross-file mock collision.
    """
    sys.modules["ib_async"] = _mock_ib_async
    yield


def _make_contract_detail(
    symbol: str, expiry: str, exchange: str, con_id: int = 12345
) -> SimpleNamespace:
    """Build a mock ContractDetails object matching ib_async structure."""
    contract = SimpleNamespace(
        symbol=symbol,
        lastTradeDateOrContractMonth=expiry,
        exchange=exchange,
        currency="USD",
        conId=con_id,
        localSymbol=f"{symbol}{expiry[-4:]}",
    )
    return SimpleNamespace(contract=contract)


def _make_qualified_future(
    symbol: str, expiry: str, exchange: str, con_id: int = 12345
) -> _MockFuture:
    """Build a mock qualified Future that would be returned by qualifyContractsAsync."""
    f = _MockFuture(
        symbol=symbol,
        lastTradeDateOrContractMonth=expiry,
        exchange=exchange,
        currency="USD",
    )
    f.conId = con_id
    f.localSymbol = f"{symbol}{expiry[-4:]}"
    return f


@pytest.fixture
def mock_conn() -> MagicMock:
    """Create a mock IBKRConnectionManager with run_async and ib attributes."""
    conn = MagicMock()
    conn.ib = MagicMock()
    # run_async executes the coroutine argument (which is actually a mock
    # return value since we mock the async method)
    conn.run_async = MagicMock(side_effect=lambda coro: coro)
    return conn


@pytest.fixture
def mapper(mock_conn: MagicMock) -> IBKRSymbolMapper:
    """Create an IBKRSymbolMapper with mock connection and default TTL."""
    return IBKRSymbolMapper(mock_conn)


# ---------------------------------------------------------------------------
# Test: All 5 symbols map to correct exchanges
# ---------------------------------------------------------------------------


class TestExchangeMapping:
    """Verify that all 5 supported symbols map to the correct IBKR exchange."""

    @pytest.mark.parametrize(
        "symbol,expected_exchange",
        [
            ("MES", "CME"),
            ("MNQ", "CME"),
            ("M2K", "CME"),
            ("MGC", "COMEX"),
            ("MCL", "NYMEX"),
        ],
    )
    def test_exchange_map_contains_all_symbols(
        self, symbol: str, expected_exchange: str
    ) -> None:
        assert EXCHANGE_MAP[symbol] == expected_exchange

    def test_exchange_map_has_exactly_5_entries(self) -> None:
        assert len(EXCHANGE_MAP) == 5

    @pytest.mark.parametrize(
        "symbol,expected_exchange",
        [
            ("MES", "CME"),
            ("MNQ", "CME"),
            ("M2K", "CME"),
            ("MGC", "COMEX"),
            ("MCL", "NYMEX"),
        ],
    )
    def test_resolve_uses_correct_exchange(
        self,
        mock_conn: MagicMock,
        symbol: str,
        expected_exchange: str,
    ) -> None:
        """Verify resolve() builds ContFuture with the correct exchange."""
        detail = _make_contract_detail(symbol, "20260320", expected_exchange)
        qualified = _make_qualified_future(symbol, "20260320", expected_exchange)

        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve(symbol)

        assert result.exchange == expected_exchange
        assert result.symbol == symbol
        assert result.conId == 12345


# ---------------------------------------------------------------------------
# Test: Cache behavior
# ---------------------------------------------------------------------------


class TestCaching:
    """Verify cache prevents duplicate API calls within TTL."""

    def test_cache_hit_prevents_duplicate_api_calls(
        self, mock_conn: MagicMock
    ) -> None:
        """Second resolve() call within TTL should NOT call reqContractDetails."""
        detail = _make_contract_detail("MES", "20260320", "CME")
        qualified = _make_qualified_future("MES", "20260320", "CME")

        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        mapper = IBKRSymbolMapper(mock_conn, cache_ttl=3600.0)

        # First call -- should hit API
        result1 = mapper.resolve("MES")
        assert mock_conn.run_async.call_count == 2  # reqContractDetails + qualify

        # Second call -- should use cache (no additional API calls)
        result2 = mapper.resolve("MES")
        assert mock_conn.run_async.call_count == 2  # unchanged
        assert result1 is result2  # same object from cache

    def test_expired_cache_triggers_fresh_lookup(
        self, mock_conn: MagicMock
    ) -> None:
        """After TTL expires, resolve() should call the API again."""
        detail = _make_contract_detail("MES", "20260320", "CME")
        qualified = _make_qualified_future("MES", "20260320", "CME")

        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        # Use a very short TTL so we can trigger expiry
        mapper = IBKRSymbolMapper(mock_conn, cache_ttl=0.01)

        # First call
        mapper.resolve("MES")
        assert mock_conn.run_async.call_count == 2

        # Wait for cache to expire
        time.sleep(0.02)

        # Second call -- should trigger fresh lookup
        mapper.resolve("MES")
        assert mock_conn.run_async.call_count == 4  # 2 more calls

    def test_different_symbols_cached_independently(
        self, mock_conn: MagicMock
    ) -> None:
        """Each symbol should have its own cache entry."""
        detail_mes = _make_contract_detail("MES", "20260320", "CME", con_id=111)
        qualified_mes = _make_qualified_future("MES", "20260320", "CME", con_id=111)

        detail_mnq = _make_contract_detail("MNQ", "20260320", "CME", con_id=222)
        qualified_mnq = _make_qualified_future("MNQ", "20260320", "CME", con_id=222)

        # Set up mock to return different values based on call order
        mock_conn.ib.reqContractDetailsAsync.side_effect = [
            [detail_mes],
            [detail_mnq],
        ]
        mock_conn.ib.qualifyContractsAsync.side_effect = [
            [qualified_mes],
            [qualified_mnq],
        ]

        mapper = IBKRSymbolMapper(mock_conn, cache_ttl=3600.0)

        result_mes = mapper.resolve("MES")
        result_mnq = mapper.resolve("MNQ")

        assert result_mes.conId == 111
        assert result_mnq.conId == 222

        # Both should be cached now -- 4 total run_async calls (2 per symbol)
        assert mock_conn.run_async.call_count == 4

        # Resolve again -- should use cache
        mapper.resolve("MES")
        mapper.resolve("MNQ")
        assert mock_conn.run_async.call_count == 4  # unchanged


# ---------------------------------------------------------------------------
# Test: Error paths
# ---------------------------------------------------------------------------


class TestErrorPaths:
    """Verify error handling for unknown symbols and missing contracts."""

    def test_unknown_symbol_raises_symbol_mapping_error(
        self, mock_conn: MagicMock
    ) -> None:
        """resolve() with unsupported symbol should raise SymbolMappingError."""
        mapper = IBKRSymbolMapper(mock_conn)

        with pytest.raises(SymbolMappingError, match="Unknown symbol: FAKE"):
            mapper.resolve("FAKE")

    def test_unknown_symbol_lists_supported_symbols(
        self, mock_conn: MagicMock
    ) -> None:
        """Error message should list supported symbols for debugging."""
        mapper = IBKRSymbolMapper(mock_conn)

        with pytest.raises(SymbolMappingError) as exc_info:
            mapper.resolve("INVALID")

        error_msg = str(exc_info.value)
        for symbol in EXCHANGE_MAP:
            assert symbol in error_msg

    def test_no_contracts_returned_raises_symbol_mapping_error(
        self, mock_conn: MagicMock
    ) -> None:
        """Empty contract details list should raise SymbolMappingError."""
        mock_conn.ib.reqContractDetailsAsync.return_value = []

        mapper = IBKRSymbolMapper(mock_conn)

        with pytest.raises(
            SymbolMappingError, match="No contracts found for MES"
        ):
            mapper.resolve("MES")

    def test_qualification_failure_raises_symbol_mapping_error(
        self, mock_conn: MagicMock
    ) -> None:
        """Empty qualification result should raise SymbolMappingError."""
        detail = _make_contract_detail("MES", "20260320", "CME")
        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = []

        mapper = IBKRSymbolMapper(mock_conn)

        with pytest.raises(
            SymbolMappingError, match="Failed to qualify MES"
        ):
            mapper.resolve("MES")

    def test_symbol_mapping_error_is_value_error(self) -> None:
        """SymbolMappingError should be a subclass of ValueError."""
        assert issubclass(SymbolMappingError, ValueError)


# ---------------------------------------------------------------------------
# Test: Return types
# ---------------------------------------------------------------------------


class TestReturnTypes:
    """Verify resolve() returns Future and resolve_continuous() returns ContFuture."""

    def test_resolve_returns_future_not_cont_future(
        self, mock_conn: MagicMock
    ) -> None:
        """resolve() must return a Future (specific expiry), never ContFuture."""
        detail = _make_contract_detail("MES", "20260320", "CME")
        qualified = _make_qualified_future("MES", "20260320", "CME")

        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve("MES")

        # The result should be a _MockFuture (our stand-in for ib_async.Future)
        assert isinstance(result, _MockFuture)
        assert not isinstance(result, _MockContFuture)
        # Must have a specific expiry
        assert hasattr(result, "lastTradeDateOrContractMonth")
        assert result.lastTradeDateOrContractMonth == "20260320"

    def test_resolve_continuous_returns_cont_future(
        self, mock_conn: MagicMock
    ) -> None:
        """resolve_continuous() must return a ContFuture for data subscriptions."""
        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve_continuous("MES")

        assert isinstance(result, _MockContFuture)
        assert result.symbol == "MES"
        assert result.exchange == "CME"
        assert result.currency == "USD"

    def test_resolve_continuous_unknown_symbol_raises(
        self, mock_conn: MagicMock
    ) -> None:
        """resolve_continuous() with unknown symbol should raise SymbolMappingError."""
        mapper = IBKRSymbolMapper(mock_conn)

        with pytest.raises(SymbolMappingError, match="Unknown symbol: BOGUS"):
            mapper.resolve_continuous("BOGUS")


# ---------------------------------------------------------------------------
# Test: Front-month selection
# ---------------------------------------------------------------------------


class TestFrontMonthSelection:
    """Verify that the mapper selects the nearest expiry (front month)."""

    def test_selects_nearest_expiry_from_multiple_contracts(
        self, mock_conn: MagicMock
    ) -> None:
        """When multiple expiries are returned, the nearest should be selected."""
        detail_far = _make_contract_detail("MES", "20260620", "CME", con_id=200)
        detail_near = _make_contract_detail("MES", "20260320", "CME", con_id=100)
        detail_far2 = _make_contract_detail("MES", "20260919", "CME", con_id=300)

        # Return in non-sorted order to verify sorting works
        mock_conn.ib.reqContractDetailsAsync.return_value = [
            detail_far,
            detail_near,
            detail_far2,
        ]

        qualified = _make_qualified_future("MES", "20260320", "CME", con_id=100)
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve("MES")

        assert result.lastTradeDateOrContractMonth == "20260320"
        assert result.conId == 100

    def test_single_contract_returned(
        self, mock_conn: MagicMock
    ) -> None:
        """When only one expiry is returned, it should be used directly."""
        detail = _make_contract_detail("MGC", "20260428", "COMEX", con_id=500)
        qualified = _make_qualified_future("MGC", "20260428", "COMEX", con_id=500)

        mock_conn.ib.reqContractDetailsAsync.return_value = [detail]
        mock_conn.ib.qualifyContractsAsync.return_value = [qualified]

        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve("MGC")

        assert result.lastTradeDateOrContractMonth == "20260428"
        assert result.exchange == "COMEX"


# ---------------------------------------------------------------------------
# Test: resolve_continuous for all symbols
# ---------------------------------------------------------------------------


class TestResolveContinuousAllSymbols:
    """Verify resolve_continuous() works for every supported symbol."""

    @pytest.mark.parametrize(
        "symbol,expected_exchange",
        [
            ("MES", "CME"),
            ("MNQ", "CME"),
            ("M2K", "CME"),
            ("MGC", "COMEX"),
            ("MCL", "NYMEX"),
        ],
    )
    def test_resolve_continuous_all_symbols(
        self,
        mock_conn: MagicMock,
        symbol: str,
        expected_exchange: str,
    ) -> None:
        mapper = IBKRSymbolMapper(mock_conn)
        result = mapper.resolve_continuous(symbol)

        assert isinstance(result, _MockContFuture)
        assert result.symbol == symbol
        assert result.exchange == expected_exchange
        assert result.currency == "USD"
