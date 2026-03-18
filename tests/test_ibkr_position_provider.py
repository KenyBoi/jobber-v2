"""Tests for IBKRPositionProvider.

Tests cover:
- Connected: returns normalized position list
- Cached: returns cached data without API call within TTL
- Cache expired: fetches fresh after TTL
- Invalidate: next call fetches fresh
- Disconnected: raises RuntimeError (NOT returns []) -- MOST IMPORTANT TEST
- Flat positions (qty=0) filtered out
- Symbol normalization: MESH26 -> MES, MNQH26 -> MNQ, etc.
- Thread safety of cache operations
- Error propagation from connection manager

All tests mock ib_async -- no live broker connection required.

Requirements covered: 4.1, 4.2, 4.3, 4.5, 4.6, 8.1, 8.2, 8.4, 18.2
"""

import threading
import time
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from brokers.ibkr.position_provider import (
    IBKRPositionProvider,
    extract_base_symbol,
)


# ---------------------------------------------------------------------------
# Helpers: mock IBKR Position objects
# ---------------------------------------------------------------------------

def _make_mock_position(
    local_symbol: str,
    quantity: float,
    avg_cost: float,
    symbol: str = "",
) -> MagicMock:
    """Create a mock ib_async.Position object.

    Args:
        local_symbol: Contract localSymbol (e.g., "MESH26").
        quantity: Position quantity (signed: positive=long, negative=short).
        avg_cost: Average cost per contract.
        symbol: Fallback contract symbol (used when localSymbol is empty).
    """
    pos = MagicMock()
    pos.position = quantity
    pos.avgCost = avg_cost
    pos.contract = MagicMock()
    pos.contract.localSymbol = local_symbol
    pos.contract.symbol = symbol or local_symbol
    return pos


def _make_mock_connection_manager(
    is_connected: bool = True,
    run_async_return: list | None = None,
    run_async_side_effect: Exception | None = None,
) -> MagicMock:
    """Create a mock IBKRConnectionManager.

    Args:
        is_connected: Value for the is_connected property.
        run_async_return: Return value for run_async().
        run_async_side_effect: Exception to raise from run_async().
    """
    conn = MagicMock()
    type(conn).is_connected = PropertyMock(return_value=is_connected)
    conn.ib = MagicMock()

    if run_async_side_effect is not None:
        conn.run_async = MagicMock(side_effect=run_async_side_effect)
    elif run_async_return is not None:
        conn.run_async = MagicMock(return_value=run_async_return)
    else:
        conn.run_async = MagicMock(return_value=[])

    return conn


# ---------------------------------------------------------------------------
# extract_base_symbol unit tests
# ---------------------------------------------------------------------------

class TestExtractBaseSymbol:
    """Tests for the extract_base_symbol helper function."""

    def test_mesh26_to_mes(self):
        """Standard micro E-mini S&P symbol."""
        assert extract_base_symbol("MESH26") == "MES"

    def test_mnqh26_to_mnq(self):
        """Micro NASDAQ-100 symbol."""
        assert extract_base_symbol("MNQH26") == "MNQ"

    def test_mgcg26_to_mgc(self):
        """Micro Gold with February contract month."""
        assert extract_base_symbol("MGCG26") == "MGC"

    def test_m2kh26_to_m2k(self):
        """Micro Russell 2000 (contains digit in base)."""
        assert extract_base_symbol("M2KH26") == "M2K"

    def test_mclh26_to_mcl(self):
        """Micro Crude Oil."""
        assert extract_base_symbol("MCLH26") == "MCL"

    def test_esh26_to_es(self):
        """Full-size E-mini S&P."""
        assert extract_base_symbol("ESH26") == "ES"

    def test_nqm26_to_nq(self):
        """Full-size NASDAQ with June contract."""
        assert extract_base_symbol("NQM26") == "NQ"

    def test_gcj26_to_gc(self):
        """Full-size Gold with April contract."""
        assert extract_base_symbol("GCJ26") == "GC"

    def test_clz25_to_cl(self):
        """Crude Oil December 2025 contract."""
        assert extract_base_symbol("CLZ25") == "CL"

    def test_december_contract(self):
        """December contract month code Z."""
        assert extract_base_symbol("MESZ26") == "MES"

    def test_january_contract(self):
        """January contract month code F."""
        assert extract_base_symbol("MESF27") == "MES"

    def test_no_match_returns_original(self):
        """Non-standard symbol returns unchanged."""
        assert extract_base_symbol("MES") == "MES"

    def test_empty_string(self):
        """Empty string returns empty."""
        assert extract_base_symbol("") == ""

    def test_continuous_contract(self):
        """Continuous contract format has no month/year suffix."""
        assert extract_base_symbol("MES_CONT") == "MES_CONT"


# ---------------------------------------------------------------------------
# IBKRPositionProvider: core functionality
# ---------------------------------------------------------------------------

class TestGetPositions:
    """Tests for get_positions() -- live position fetch."""

    def test_returns_normalized_position_list(self):
        """Connected: returns normalized position list with correct schema."""
        raw = [
            _make_mock_position("MESH26", 1, 5050.25),
            _make_mock_position("MNQH26", -2, 18200.50),
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 2

        # First position: MES long
        assert result[0]["symbol"] == "MESH26"
        assert result[0]["quantity"] == 1
        assert result[0]["average_price"] == 5050.25
        assert result[0]["long_short"] == "Long"

        # Second position: MNQ short
        assert result[1]["symbol"] == "MNQH26"
        assert result[1]["quantity"] == -2
        assert result[1]["average_price"] == 18200.50
        assert result[1]["long_short"] == "Short"

    def test_flat_positions_filtered_out(self):
        """Positions with quantity == 0 must be excluded."""
        raw = [
            _make_mock_position("MESH26", 1, 5050.0),
            _make_mock_position("MNQH26", 0, 18200.0),  # flat
            _make_mock_position("MGCG26", -1, 2050.0),
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 2
        symbols = [p["symbol"] for p in result]
        assert "MNQH26" not in symbols

    def test_empty_positions(self):
        """No positions returns empty list (when connected)."""
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=[]
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert result == []

    def test_local_symbol_fallback(self):
        """When localSymbol is empty, falls back to contract.symbol."""
        pos = _make_mock_position("", 1, 5000.0, symbol="MES")
        pos.contract.localSymbol = ""
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=[pos]
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 1
        assert result[0]["symbol"] == "MES"

    def test_updates_cache_after_fetch(self):
        """Successful fetch should update the internal cache."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        provider.get_positions()

        # Cache should now be populated
        assert provider._cache_time > 0
        assert len(provider._cache) == 1


# ---------------------------------------------------------------------------
# CRITICAL: Disconnected behavior (fail-closed)
# ---------------------------------------------------------------------------

class TestDisconnectedFailClosed:
    """MOST IMPORTANT TESTS: verify fail-closed on disconnect.

    The 1000+ contract accumulation incident (2026-02-16) was caused by
    returning [] when disconnected, which gates interpreted as "no
    positions, allow more entries."  get_positions() MUST raise
    RuntimeError on disconnect.
    """

    def test_disconnected_raises_runtime_error(self):
        """CRITICAL: Disconnected MUST raise RuntimeError, NOT return []."""
        conn = _make_mock_connection_manager(is_connected=False)
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        with pytest.raises(RuntimeError, match="not active"):
            provider.get_positions()

    def test_disconnected_never_returns_empty_list(self):
        """Verify we never silently return [] on disconnect."""
        conn = _make_mock_connection_manager(is_connected=False)
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        # Must raise, not return []
        raised = False
        try:
            result = provider.get_positions()
            # If we get here, the test FAILS -- should have raised
            assert False, (
                f"get_positions() returned {result!r} instead of raising "
                f"RuntimeError on disconnect -- FAIL-OPEN CATASTROPHE"
            )
        except RuntimeError:
            raised = True

        assert raised, "RuntimeError was not raised on disconnect"

    def test_connection_error_raises_runtime_error(self):
        """ConnectionError from run_async wraps into RuntimeError."""
        conn = _make_mock_connection_manager(
            is_connected=True,
            run_async_side_effect=ConnectionError("IB connection lost"),
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        with pytest.raises(RuntimeError, match="position query failed"):
            provider.get_positions()

    def test_timeout_error_raises_runtime_error(self):
        """TimeoutError from run_async wraps into RuntimeError."""
        conn = _make_mock_connection_manager(
            is_connected=True,
            run_async_side_effect=TimeoutError("30s timeout exceeded"),
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        with pytest.raises(RuntimeError, match="position query failed"):
            provider.get_positions()

    def test_runtime_error_from_run_async_propagates(self):
        """RuntimeError from run_async (e.g., loop not running) propagates."""
        conn = _make_mock_connection_manager(
            is_connected=True,
            run_async_side_effect=RuntimeError("IB event loop is not running"),
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        with pytest.raises(RuntimeError, match="event loop"):
            provider.get_positions()

    def test_cached_call_raises_on_stale_disconnect(self):
        """get_positions_cached() raises when cache is stale and fetch fails."""
        conn = _make_mock_connection_manager(is_connected=False)
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)
        # No cache populated, so it will try live fetch and fail
        with pytest.raises(RuntimeError):
            provider.get_positions_cached()


# ---------------------------------------------------------------------------
# Cache behavior
# ---------------------------------------------------------------------------

class TestCacheBehavior:
    """Tests for TTL caching logic."""

    def test_cached_returns_data_within_ttl(self):
        """get_positions_cached() returns cached data without API call within TTL."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        # First call populates cache
        result1 = provider.get_positions_cached()
        assert len(result1) == 1
        assert conn.run_async.call_count == 1

        # Second call within TTL should use cache (no new API call)
        result2 = provider.get_positions_cached()
        assert len(result2) == 1
        assert conn.run_async.call_count == 1  # Still 1 -- cache hit

    def test_cached_returns_defensive_copy(self):
        """Cached result is a copy, not a reference to internal state."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result1 = provider.get_positions_cached()
        result2 = provider.get_positions_cached()

        # Modifying one should not affect the other
        assert result1 is not result2

    def test_cache_expired_fetches_fresh(self):
        """get_positions_cached() fetches fresh data after TTL expiry."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        # Use very short TTL for testing
        provider = IBKRPositionProvider(conn, cache_ttl=0.01)

        # First call populates cache
        provider.get_positions_cached()
        assert conn.run_async.call_count == 1

        # Wait for TTL to expire
        time.sleep(0.02)

        # Second call should fetch fresh
        provider.get_positions_cached()
        assert conn.run_async.call_count == 2

    def test_invalidate_forces_fresh_fetch(self):
        """invalidate_cache() forces the next cached call to fetch fresh."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=300.0)  # Long TTL

        # Populate cache
        provider.get_positions_cached()
        assert conn.run_async.call_count == 1

        # Invalidate
        provider.invalidate_cache()

        # Next call should fetch fresh despite long TTL
        provider.get_positions_cached()
        assert conn.run_async.call_count == 2

    def test_invalidate_resets_cache_time(self):
        """invalidate_cache() sets cache_time to 0."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        # Populate cache
        provider.get_positions()
        assert provider._cache_time > 0

        # Invalidate
        provider.invalidate_cache()
        assert provider._cache_time == 0.0

    def test_default_ttl_is_15_seconds(self):
        """Default cache TTL matches TradeStation adapter (15 seconds)."""
        conn = _make_mock_connection_manager()
        provider = IBKRPositionProvider(conn)
        assert provider._cache_ttl == 15.0

    def test_custom_ttl(self):
        """Cache TTL is configurable."""
        conn = _make_mock_connection_manager()
        provider = IBKRPositionProvider(conn, cache_ttl=30.0)
        assert provider._cache_ttl == 30.0

    def test_empty_cache_triggers_fetch(self):
        """When cache_time is 0 (never populated), fetch is triggered."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        assert provider._cache_time == 0.0
        result = provider.get_positions_cached()
        assert len(result) == 1
        assert conn.run_async.call_count == 1


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

class TestThreadSafety:
    """Tests for thread-safe cache access."""

    def test_concurrent_cache_reads_do_not_crash(self):
        """Multiple threads reading cache concurrently is safe."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=300.0)

        # Populate cache
        provider.get_positions()

        errors = []

        def reader():
            try:
                for _ in range(100):
                    result = provider.get_positions_cached()
                    assert len(result) == 1
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=reader) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Thread errors: {errors}"

    def test_concurrent_invalidate_and_read(self):
        """Concurrent invalidate + read does not cause data corruption."""
        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=300.0)

        # Populate cache
        provider.get_positions()

        errors = []

        def reader():
            try:
                for _ in range(50):
                    result = provider.get_positions_cached()
                    # Result should be either empty (fresh fetch returned [])
                    # or the cached value
                    assert isinstance(result, list)
            except Exception as e:
                errors.append(e)

        def invalidator():
            try:
                for _ in range(50):
                    provider.invalidate_cache()
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=reader),
            threading.Thread(target=reader),
            threading.Thread(target=invalidator),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors, f"Thread errors: {errors}"


# ---------------------------------------------------------------------------
# Position normalization edge cases
# ---------------------------------------------------------------------------

class TestPositionNormalization:
    """Tests for position data normalization."""

    def test_all_five_micro_symbols(self):
        """All 5 traded micro futures symbols normalize correctly."""
        raw = [
            _make_mock_position("MESH26", 1, 5050.0),
            _make_mock_position("MNQH26", 2, 18200.0),
            _make_mock_position("MGCG26", -1, 2050.0),
            _make_mock_position("M2KH26", 3, 2100.0),
            _make_mock_position("MCLH26", -2, 72.50),
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 5
        symbols = [p["symbol"] for p in result]
        assert "MESH26" in symbols
        assert "MNQH26" in symbols
        assert "MGCG26" in symbols
        assert "M2KH26" in symbols
        assert "MCLH26" in symbols

    def test_long_short_derived_from_quantity(self):
        """long_short field is 'Long' for positive, 'Short' for negative."""
        raw = [
            _make_mock_position("MESH26", 3, 5050.0),   # long
            _make_mock_position("MNQH26", -2, 18200.0),  # short
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert result[0]["long_short"] == "Long"
        assert result[0]["quantity"] == 3
        assert result[1]["long_short"] == "Short"
        assert result[1]["quantity"] == -2

    def test_avgcost_converted_to_float(self):
        """average_price is always a float, even if avgCost is int-like."""
        pos = _make_mock_position("MESH26", 1, 5050)  # int avgCost
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=[pos]
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert isinstance(result[0]["average_price"], float)
        assert result[0]["average_price"] == 5050.0

    def test_quantity_converted_to_int(self):
        """quantity is always an int, even if position is float-like."""
        pos = _make_mock_position("MESH26", 1.0, 5050.0)  # float qty
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=[pos]
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert isinstance(result[0]["quantity"], int)
        assert result[0]["quantity"] == 1

    def test_multiple_flat_positions_all_filtered(self):
        """Multiple flat positions (qty=0) are all excluded."""
        raw = [
            _make_mock_position("MESH26", 0, 5050.0),
            _make_mock_position("MNQH26", 0, 18200.0),
            _make_mock_position("MGCG26", 0, 2050.0),
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert result == []

    def test_mixed_flat_and_active_positions(self):
        """Only active (non-zero qty) positions are returned."""
        raw = [
            _make_mock_position("MESH26", 1, 5050.0),    # active
            _make_mock_position("MNQH26", 0, 18200.0),   # flat
            _make_mock_position("MGCG26", -1, 2050.0),   # active
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 2
        assert result[0]["symbol"] == "MESH26"
        assert result[1]["symbol"] == "MGCG26"


# ---------------------------------------------------------------------------
# Output format compatibility with TradeStation adapter
# ---------------------------------------------------------------------------

class TestTradeStationFormatCompatibility:
    """Verify output dict schema matches TradeStationOrderAdapter.get_positions()."""

    def test_dict_keys_match_tradestation(self):
        """Position dicts have exactly the same keys as TradeStation output."""
        expected_keys = {"symbol", "quantity", "average_price", "long_short"}

        raw = [_make_mock_position("MESH26", 1, 5050.0)]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert len(result) == 1
        assert set(result[0].keys()) == expected_keys

    def test_long_short_values_match_tradestation(self):
        """long_short uses 'Long'/'Short' (title case) like TradeStation."""
        raw = [
            _make_mock_position("MESH26", 1, 5050.0),
            _make_mock_position("MNQH26", -1, 18200.0),
        ]
        conn = _make_mock_connection_manager(
            is_connected=True, run_async_return=raw
        )
        provider = IBKRPositionProvider(conn, cache_ttl=15.0)

        result = provider.get_positions()

        assert result[0]["long_short"] == "Long"
        assert result[1]["long_short"] == "Short"
