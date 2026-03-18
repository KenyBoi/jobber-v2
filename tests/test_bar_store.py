"""Tests for backtester.bar_store — HistoricalBarStore."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from ai-ml.backtester.bar_store import CoverageInfo, HistoricalBarStore
from ai-ml.backtester.models import OHLCVBar


def _make_bar(ts_str: str, close: float = 100.0) -> OHLCVBar:
    """Helper to create a bar from an ISO timestamp string."""
    return OHLCVBar(
        timestamp=datetime.fromisoformat(ts_str).replace(tzinfo=timezone.utc),
        open=close - 1,
        high=close + 1,
        low=close - 2,
        close=close,
        volume=500.0,
    )


class TestWriteAndRead:
    """Write/read round-trip tests."""

    def test_write_and_read_roundtrip(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-15T10:00:00", 100.0),
            _make_bar("2025-06-15T10:01:00", 101.0),
            _make_bar("2025-06-15T10:02:00", 102.0),
        ]
        written = store.write_bars("MES", bars)
        assert written == 3

        result = store.read_bars("MES")
        assert len(result) == 3
        assert result[0].close == 100.0
        assert result[2].close == 102.0
        # Timestamps should be UTC-aware.
        assert result[0].timestamp.tzinfo is not None

    def test_write_across_months(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-30T23:59:00", 100.0),
            _make_bar("2025-07-01T00:00:00", 101.0),
        ]
        store.write_bars("MES", bars)

        # Should create two parquet files (under the bar_type subdirectory).
        files = list((tmp_path / "bars" / "MES" / "1m").glob("*.parquet"))
        assert len(files) == 2

        # Reading all should return both.
        result = store.read_bars("MES")
        assert len(result) == 2


class TestMergeAppendDedup:
    """Merge-append and dedup behaviour."""

    def test_dedup_by_timestamp(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars1 = [
            _make_bar("2025-06-15T10:00:00", 100.0),
            _make_bar("2025-06-15T10:01:00", 101.0),
        ]
        store.write_bars("MES", bars1)

        # Write overlapping bars — the duplicate should be deduped,
        # and the new bar added.
        bars2 = [
            _make_bar("2025-06-15T10:01:00", 999.0),  # dup (updated close)
            _make_bar("2025-06-15T10:02:00", 102.0),   # new
        ]
        store.write_bars("MES", bars2)

        result = store.read_bars("MES")
        assert len(result) == 3
        # The duplicate keeps "last" — so the updated bar should win.
        bar_at_01 = [b for b in result if b.timestamp.minute == 1][0]
        assert bar_at_01.close == 999.0

    def test_dedup_within_single_write(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-15T10:00:00", 100.0),
            _make_bar("2025-06-15T10:00:00", 200.0),  # duplicate in same batch
        ]
        store.write_bars("MES", bars)
        result = store.read_bars("MES")
        assert len(result) == 1


class TestDateRangeFilter:
    """Date-range filtering on read_bars."""

    def test_filter_by_date_range(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-10T10:00:00", 100.0),
            _make_bar("2025-06-15T10:00:00", 101.0),
            _make_bar("2025-06-20T10:00:00", 102.0),
        ]
        store.write_bars("MES", bars)

        result = store.read_bars(
            "MES",
            start=date(2025, 6, 12),
            end=date(2025, 6, 18),
        )
        assert len(result) == 1
        assert result[0].close == 101.0

    def test_filter_with_datetime_boundaries(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-15T09:30:00", 100.0),
            _make_bar("2025-06-15T10:00:00", 101.0),
            _make_bar("2025-06-15T10:30:00", 102.0),
        ]
        store.write_bars("MES", bars)

        start = datetime(2025, 6, 15, 9, 45, tzinfo=timezone.utc)
        end = datetime(2025, 6, 15, 10, 15, tzinfo=timezone.utc)
        result = store.read_bars("MES", start=start, end=end)
        assert len(result) == 1
        assert result[0].close == 101.0


class TestCoverage:
    """get_coverage tests."""

    def test_coverage_single_symbol(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        bars = [
            _make_bar("2025-06-15T10:00:00", 100.0),
            _make_bar("2025-06-15T10:01:00", 101.0),
            _make_bar("2025-07-01T10:00:00", 102.0),
        ]
        store.write_bars("MES", bars)

        coverage = store.get_coverage("MES")
        assert len(coverage) == 1
        info = coverage[0]
        assert info.symbol == "MES"
        assert info.bar_count == 3
        assert info.file_count == 2
        assert info.total_bytes > 0

    def test_coverage_all_symbols(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        store.write_bars("MES", [_make_bar("2025-06-15T10:00:00")])
        store.write_bars("MNQ", [_make_bar("2025-06-15T10:00:00")])

        coverage = store.get_coverage()
        assert len(coverage) == 2
        symbols = {c.symbol for c in coverage}
        assert symbols == {"MES", "MNQ"}

    def test_coverage_empty_store(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        assert store.get_coverage() == []


class TestPurge:
    """Purge tests."""

    def test_purge_single_symbol(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        store.write_bars("MES", [_make_bar("2025-06-15T10:00:00")])
        store.write_bars("MNQ", [_make_bar("2025-06-15T10:00:00")])

        removed = store.purge("MES")
        assert removed == 1
        assert store.read_bars("MES") == []
        assert len(store.read_bars("MNQ")) == 1

    def test_purge_all(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        store.write_bars("MES", [_make_bar("2025-06-15T10:00:00")])
        store.write_bars("MNQ", [_make_bar("2025-06-15T10:00:00")])

        removed = store.purge()
        assert removed == 2
        assert store.get_coverage() == []


class TestEdgeCases:
    """Edge cases."""

    def test_empty_write(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        assert store.write_bars("MES", []) == 0

    def test_read_nonexistent_symbol(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        assert store.read_bars("UNKNOWN") == []

    def test_symbol_case_normalized(self, tmp_path):
        store = HistoricalBarStore(tmp_path / "bars")
        store.write_bars("mes", [_make_bar("2025-06-15T10:00:00")])
        result = store.read_bars("MES")
        assert len(result) == 1
