#!/usr/bin/env python3
"""
Unit tests for Entry Price Level Features.

Tests verify:
- Correct calculation of entry_in_range_pct
- Correct calculation of entry_vs_open_pct
- Edge cases: single-price days, missing data, invalid inputs
- No data leakage (all calculations use entry-time data only)
- Range verification (0-100% for range, unbounded for vs_open)
"""

import pytest
from typing import List, Dict, Any
import sys
from pathlib import Path

# Add parent paths for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / 'research' / 'ml'))

from features.entry_price_level_features import (
    EntryPriceLevelFeatureCalculator,
    _get_daily_high_low_from_history,
    _get_open_price_at_entry,
)


class TestGetDailyHighLowFromHistory:
    """Test helper function _get_daily_high_low_from_history."""

    def test_normal_bars(self):
        """Test extraction of high/low from normal bar history."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms + 0, 5000, 5010, 4990, 5005, 1000],       # low=4990, high=5010
            [base_ts_ms + 60000, 5005, 5015, 4995, 5010, 1100],   # low=4995, high=5015
            [base_ts_ms + 120000, 5010, 5020, 5000, 5015, 1200],  # low=5000, high=5020
        ]

        day_high, day_low = _get_daily_high_low_from_history(
            bar_history, (base_ts_ms + 120000) / 1000
        )

        assert day_high == 5020, f"Expected high=5020, got {day_high}"
        assert day_low == 4990, f"Expected low=4990, got {day_low}"

    def test_single_bar(self):
        """Test with single bar in history."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4950, 5025, 1000],
        ]

        day_high, day_low = _get_daily_high_low_from_history(
            bar_history, (base_ts_ms) / 1000
        )

        assert day_high == 5050
        assert day_low == 4950

    def test_empty_history(self):
        """Test with empty bar history."""
        day_high, day_low = _get_daily_high_low_from_history([], 1704729000)
        assert day_high is None
        assert day_low is None

    def test_future_bars_ignored(self):
        """Test that future bars (after entry) are ignored."""
        base_ts_ms = 1704729000000
        entry_ts_sec = (base_ts_ms + 60000) / 1000  # Entry at 2nd bar

        bar_history = [
            [base_ts_ms, 5000, 5010, 4990, 5005, 1000],          # Before entry
            [base_ts_ms + 60000, 5005, 5100, 4900, 5010, 1100],  # At entry (use this)
            [base_ts_ms + 120000, 5010, 6000, 3000, 5015, 1200], # Future (ignore)
        ]

        day_high, day_low = _get_daily_high_low_from_history(bar_history, entry_ts_sec)

        # Should exclude 3rd bar's 6000 high and 3000 low
        assert day_high == 5100, f"Expected high=5100 (from 1st and 2nd bars), got {day_high}"
        assert day_low == 4900, f"Expected low=4900 (from 1st and 2nd bars), got {day_low}"

    def test_invalid_bar_data(self):
        """Test handling of malformed bars."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms],  # Missing OHLCV data
            [base_ts_ms + 60000, 5000, None, 4990, 5005, 1000],  # None high
        ]

        day_high, day_low = _get_daily_high_low_from_history(
            bar_history, (base_ts_ms + 60000) / 1000
        )

        # Should handle gracefully
        assert day_high is None or day_high == 4990
        assert day_low is None or day_low == 4990


class TestGetOpenPriceAtEntry:
    """Test helper function _get_open_price_at_entry."""

    def test_exact_entry_bar(self):
        """Test extraction of open from bar at exact entry time."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5010, 4990, 5005, 1000],
            [base_ts_ms + 60000, 5010, 5020, 5000, 5015, 1100],
        ]

        open_price = _get_open_price_at_entry(bar_history, (base_ts_ms + 60000) / 1000)
        assert open_price == 5010

    def test_closest_bar_before_entry(self):
        """Test that closest bar before entry is used."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5010, 4990, 5005, 1000],
            [base_ts_ms + 60000, 5010, 5020, 5000, 5015, 1100],
        ]

        # Entry is between 1st and 2nd bar
        entry_ts_sec = (base_ts_ms + 30000) / 1000
        open_price = _get_open_price_at_entry(bar_history, entry_ts_sec)

        # Should return open of closest bar (1st bar)
        assert open_price == 5000

    def test_empty_history(self):
        """Test with empty history."""
        open_price = _get_open_price_at_entry([], 1704729000)
        assert open_price is None

    def test_all_bars_after_entry(self):
        """Test when all bars are after entry time."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms + 60000, 5010, 5020, 5000, 5015, 1100],
            [base_ts_ms + 120000, 5020, 5030, 5010, 5025, 1200],
        ]

        entry_ts_sec = base_ts_ms / 1000  # Entry before any bars
        open_price = _get_open_price_at_entry(bar_history, entry_ts_sec)

        assert open_price is None


class TestEntryInRangePercentage:
    """Test entry_in_range_pct feature calculation."""

    def test_entry_at_day_low(self):
        """Test entry exactly at day low."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5000,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(0.0, abs=0.01), \
            f"Entry at low should be ~0%, got {entry_range}%"

    def test_entry_at_day_high(self):
        """Test entry exactly at day high."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5050,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(100.0, abs=0.01), \
            f"Entry at high should be ~100%, got {entry_range}%"

    def test_entry_at_day_midpoint(self):
        """Test entry at day midpoint."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5025,  # (5000 + 5050) / 2
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(50.0, abs=0.01), \
            f"Entry at midpoint should be ~50%, got {entry_range}%"

    def test_entry_range_clamped_to_100(self):
        """Test that entry outside range is clamped to 100%."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5100,  # Above day high
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(100.0, abs=0.01), \
            f"Entry above high should be clamped to ~100%, got {entry_range}%"

    def test_entry_range_clamped_to_0(self):
        """Test that entry outside range is clamped to 0%."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 4900,  # Below day low
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(0.0, abs=0.01), \
            f"Entry below low should be clamped to ~0%, got {entry_range}%"

    def test_single_price_day(self):
        """Test single-price day (high = low) defaults to 50%."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5025, 5025, 5025, 5025, 1000],  # All prices same
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5025,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(50.0, abs=0.01), \
            f"Single-price day should default to 50%, got {entry_range}%"


class TestEntryVsOpenPercentage:
    """Test entry_vs_open_pct feature calculation."""

    def test_entry_above_open(self):
        """Test bullish entry above open."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5050,  # 1% above open
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_vs_open = features['test_001']['entry_vs_open_pct']
        assert entry_vs_open == pytest.approx(1.0, abs=0.01), \
            f"1% above open should give ~1.0%, got {entry_vs_open}%"

    def test_entry_below_open(self):
        """Test bearish entry below open."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 4950,  # 1% below open
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_vs_open = features['test_001']['entry_vs_open_pct']
        assert entry_vs_open == pytest.approx(-1.0, abs=0.01), \
            f"1% below open should give ~-1.0%, got {entry_vs_open}%"

    def test_entry_at_open(self):
        """Test entry exactly at open."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5000,  # Exactly at open
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_vs_open = features['test_001']['entry_vs_open_pct']
        assert entry_vs_open == pytest.approx(0.0, abs=0.01), \
            f"Entry at open should give ~0%, got {entry_vs_open}%"

    def test_large_move_from_open(self):
        """Test large move from open."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5100, 4900, 5050, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5100,  # 2% above open
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        entry_vs_open = features['test_001']['entry_vs_open_pct']
        assert entry_vs_open == pytest.approx(2.0, abs=0.01), \
            f"2% above open should give ~2.0%, got {entry_vs_open}%"


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_missing_bar_history(self):
        """Test trade with missing bar_history."""
        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5000,
                'bar_history': [],  # Empty
                'entry_timestamp_utc': 1704729000,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None

    def test_invalid_entry_price(self):
        """Test trade with invalid entry price."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': None,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None

    def test_zero_entry_price(self):
        """Test trade with zero entry price."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 0,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None

    def test_negative_entry_price(self):
        """Test trade with negative entry price."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': -100,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None

    def test_missing_entry_timestamp(self):
        """Test trade with missing entry timestamp."""
        bar_history = [
            [1704729000000, 5000, 5050, 4990, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5025,
                'bar_history': bar_history,
                'entry_timestamp_utc': None,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None

    def test_malformed_bar(self):
        """Test with malformed bar data."""
        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5025,
                'bar_history': [[1704729000000]],  # Missing OHLCV
                'entry_timestamp_utc': 1704729000,
            }
        ])

        assert features['test_001']['entry_in_range_pct'] is None
        assert features['test_001']['entry_vs_open_pct'] is None


class TestNoDataLeakage:
    """Test that no data leakage occurs."""

    def test_future_bars_not_used(self):
        """Test that bars after entry time are not used for range calculation."""
        base_ts_ms = 1704729000000
        entry_ts_sec = (base_ts_ms + 60000) / 1000  # Entry at 2nd bar

        # Bar 3 has extreme values that shouldn't be used
        bar_history = [
            [base_ts_ms, 5000, 5010, 4990, 5005, 1000],           # low=4990, high=5010
            [base_ts_ms + 60000, 5005, 5015, 4995, 5010, 1100],   # low=4995, high=5015
            [base_ts_ms + 120000, 5010, 10000, 1000, 5015, 1200], # Future - extreme values
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5010,
                'bar_history': bar_history,
                'entry_timestamp_utc': entry_ts_sec,
            }
        ])

        # entry_in_range should be based on day_high=5015, day_low=4990
        # (5010 - 4990) / (5015 - 4990) * 100 = 80%
        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range == pytest.approx(80.0, abs=1.0), \
            f"Future bars shouldn't affect calculation, expected ~80%, got {entry_range}%"

    def test_uses_only_bar_history(self):
        """Test that feature calculation uses only bar_history, not other fields."""
        base_ts_ms = 1704729000000
        bar_history = [
            [base_ts_ms, 5000, 5050, 4950, 5025, 1000],
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features([
            {
                'position_id': 'test_001',
                'entry_price': 5025,
                'bar_history': bar_history,
                'entry_timestamp_utc': base_ts_ms / 1000,
                'exit_price': 5100,  # Should not affect entry level features
                'exit_timestamp_utc': (base_ts_ms + 3600000) / 1000,
            }
        ])

        # Should calculate correctly ignoring exit data
        entry_range = features['test_001']['entry_in_range_pct']
        assert entry_range is not None


class TestBatchCalculation:
    """Test batch feature calculation."""

    def test_multiple_trades(self):
        """Test calculating features for multiple trades."""
        base_ts_ms = 1704729000000

        trades = [
            {
                'position_id': 'test_001',
                'entry_price': 5000,
                'bar_history': [
                    [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
                ],
                'entry_timestamp_utc': base_ts_ms / 1000,
            },
            {
                'position_id': 'test_002',
                'entry_price': 5025,
                'bar_history': [
                    [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
                ],
                'entry_timestamp_utc': base_ts_ms / 1000,
            },
            {
                'position_id': 'test_003',
                'entry_price': 5050,
                'bar_history': [
                    [base_ts_ms, 5000, 5050, 5000, 5025, 1000],
                ],
                'entry_timestamp_utc': base_ts_ms / 1000,
            },
        ]

        calculator = EntryPriceLevelFeatureCalculator()
        features = calculator.calculate_features(trades)

        assert len(features) == 3
        # test_001: entry at low (0%)
        assert features['test_001']['entry_in_range_pct'] == pytest.approx(0.0, abs=0.01)
        # test_002: entry at mid (50%)
        assert features['test_002']['entry_in_range_pct'] == pytest.approx(50.0, abs=0.01)
        # test_003: entry at high (100%)
        assert features['test_003']['entry_in_range_pct'] == pytest.approx(100.0, abs=0.01)

    def test_feature_names(self):
        """Test that feature names are correct."""
        calculator = EntryPriceLevelFeatureCalculator()
        names = calculator.get_feature_names()

        assert names == ['entry_in_range_pct', 'entry_vs_open_pct']
        assert len(names) == 2


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
