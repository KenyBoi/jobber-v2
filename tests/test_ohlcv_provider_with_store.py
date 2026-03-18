"""Tests for OHLCVProvider with HistoricalBarStore integration."""

from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest

from ai-ml.backtester.bar_store import HistoricalBarStore
from ai-ml.backtester.data_providers import OHLCVProvider
from ai-ml.backtester.models import OHLCVBar


def _make_bar(ts_str: str, close: float = 100.0) -> OHLCVBar:
    return OHLCVBar(
        timestamp=datetime.fromisoformat(ts_str).replace(tzinfo=timezone.utc),
        open=close - 1,
        high=close + 1,
        low=close - 2,
        close=close,
        volume=500.0,
    )


def _make_raw_bar(ts_str: str, close: float = 100.0) -> list:
    """Create a raw bar list as DataAccessRouter.get_ohlcv() returns."""
    ts = datetime.fromisoformat(ts_str).replace(tzinfo=timezone.utc)
    ts_ms = int(ts.timestamp() * 1000)
    return [ts_ms, close - 1, close + 1, close - 2, close, 500.0]


class TestCacheHit:
    """Cache hit returns local data without calling the API."""

    def test_cache_hit_skips_api(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-15T10:00:00", 100.0),
            _make_bar("2025-06-15T10:01:00", 101.0),
        ]
        store.write_bars("MES", bars)

        router = MagicMock()
        provider = OHLCVProvider(router, bar_store=store)

        result = provider.fetch_bars("MES", date(2025, 6, 15), date(2025, 6, 15))
        assert len(result) == 2
        assert result[0].close == 100.0

        # DataAccessRouter should NOT have been called.
        router.get_ohlcv.assert_not_called()


class TestCacheMiss:
    """Cache miss fetches from API and stores the result."""

    def test_cache_miss_fetches_and_stores(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")

        router = MagicMock()
        router.get_ohlcv.return_value = [
            _make_raw_bar("2025-06-15T10:00:00", 100.0),
            _make_raw_bar("2025-06-15T10:01:00", 101.0),
        ]

        provider = OHLCVProvider(router, bar_store=store)
        result = provider.fetch_bars("MES", date(2025, 6, 15), date(2025, 6, 15))

        assert len(result) == 2
        router.get_ohlcv.assert_called_once()

        # Bars should now be in the cache.
        cached = store.read_bars("MES", start=date(2025, 6, 15), end=date(2025, 6, 15))
        assert len(cached) == 2


class TestNoStore:
    """bar_store=None preserves the original API-only behaviour."""

    def test_no_store_works_as_before(self):
        router = MagicMock()
        router.get_ohlcv.return_value = [
            _make_raw_bar("2025-06-15T10:00:00", 100.0),
        ]

        provider = OHLCVProvider(router)  # No bar_store
        result = provider.fetch_bars("MES", date(2025, 6, 15), date(2025, 6, 15))

        assert len(result) == 1
        router.get_ohlcv.assert_called_once()


class TestCacheWriteFailure:
    """Cache write failure should not break the fetch."""

    def test_cache_write_oserror_is_non_fatal(self, tmp_path):
        store = MagicMock(spec=HistoricalBarStore)
        store.read_bars.return_value = []  # Cache miss.
        store.write_bars.side_effect = OSError("disk full")

        router = MagicMock()
        router.get_ohlcv.return_value = [
            _make_raw_bar("2025-06-15T10:00:00", 100.0),
        ]

        provider = OHLCVProvider(router, bar_store=store)
        result = provider.fetch_bars("MES", date(2025, 6, 15), date(2025, 6, 15))

        # Should still return bars despite cache write failure.
        assert len(result) == 1
